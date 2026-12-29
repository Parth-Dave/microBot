// Transparent per-step telemetry logger & run reader for microbot training and evaluation.
// Writes open, inspectable run directories: run.json + steps.jsonl + eval.json + checkpoints/*.mbot
import fs from 'node:fs';
import path from 'node:path';

function safeId(str) {
  return String(str ?? 'run')
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 64) || 'run';
}

function writeJsonAtomic(file, obj) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const tmp = `${file}.tmp.${process.pid}.${Date.now()}`;
  fs.writeFileSync(tmp, JSON.stringify(obj, null, 2) + '\n', 'utf8');
  fs.renameSync(tmp, file);
}

/**
 * Aggregate an array of game-engine episode metric objects into means, mins, maxes, and optional action entropy.
 */
export function aggregateMetrics(episodes = [], actionCounts = null) {
  if (!episodes.length) return {};
  const keys = new Set();
  for (const ep of episodes) {
    if (!ep || typeof ep !== 'object') continue;
    for (const k of Object.keys(ep)) {
      if (typeof ep[k] === 'number' && Number.isFinite(ep[k])) keys.add(k);
    }
  }
  const out = {};
  for (const k of keys) {
    let sum = 0;
    let count = 0;
    for (const ep of episodes) {
      const v = ep?.[k];
      if (typeof v === 'number' && Number.isFinite(v)) {
        sum += v;
        count++;
      }
    }
    if (count > 0) out[k] = Number((sum / count).toFixed(4));
  }
  if (actionCounts && actionCounts.length) {
    const total = actionCounts.reduce((a, b) => a + b, 0);
    if (total > 0) {
      let ent = 0;
      for (let i = 0; i < actionCounts.length; i++) {
        if (actionCounts[i] > 0) {
          const p = actionCounts[i] / total;
          ent -= p * Math.log2(p);
        }
      }
      out.actionEntropy = Number(ent.toFixed(4));
    }
  }
  return out;
}

export function readControl(runDir) {
  const file = path.join(runDir, 'control.json');
  if (!fs.existsSync(file)) return { state: 'running', updatedAt: null };
  try {
    const parsed = JSON.parse(fs.readFileSync(file, 'utf8'));
    const s = parsed?.state;
    return {
      state: s === 'paused' || s === 'stop' ? s : 'running',
      updatedAt: parsed?.updatedAt ?? null,
    };
  } catch {
    return { state: 'running', updatedAt: null };
  }
}

export function writeControl(runDir, state) {
  const clean = state === 'paused' || state === 'stop' ? state : 'running';
  const payload = { state: clean, updatedAt: new Date().toISOString() };
  writeJsonAtomic(path.join(runDir, 'control.json'), payload);
  return payload;
}

/**
 * Cooperative pause/stop gate called between training steps.
 * Polls control.json every 200 ms while paused; returns 'running' or 'stop'.
 */
export async function waitWhilePaused(runDir, logger = null, pollMs = 200) {
  let ctrl = readControl(runDir);
  if (ctrl.state === 'stop') return 'stop';
  if (ctrl.state !== 'paused') return 'running';

  if (logger) logger.updateMeta({ status: 'paused' });
  while (ctrl.state === 'paused') {
    await new Promise((r) => setTimeout(r, pollMs));
    ctrl = readControl(runDir);
  }
  if (ctrl.state === 'stop') return 'stop';
  if (logger) logger.updateMeta({ status: 'running' });
  return 'running';
}

/**
 * Create a flush-safe run logger that streams every training step immediately to steps.jsonl.
 * Pass `resume: true` to continue an existing run without wiping previous steps.
 */
export function createRunLogger({ dir, runId = null, meta = {}, overwrite = true, resume = false }) {
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  const id = safeId(runId ?? `${meta.game ?? 'game'}-${meta.stage ?? 'run'}-${stamp}`);
  const runDir = path.join(dir, id);
  fs.mkdirSync(runDir, { recursive: true });

  const runFile = path.join(runDir, 'run.json');
  const stepsFile = path.join(runDir, 'steps.jsonl');
  const evalFile = path.join(runDir, 'eval.json');
  const existingMeta = resume && fs.existsSync(runFile)
    ? (() => { try { return JSON.parse(fs.readFileSync(runFile, 'utf8')); } catch { return null; } })()
    : null;

  if (!existingMeta && overwrite && fs.existsSync(stepsFile)) fs.unlinkSync(stepsFile);
  const startedAt = existingMeta?.startedAt ?? new Date().toISOString();
  const prevTotalMs = existingMeta?.totalMs ?? 0;
  const startWallMs = Date.now();

  const totals = {
    steps: existingMeta?.totalSteps ?? 0,
    acceptedSteps: existingMeta?.acceptedSteps ?? 0,
    evals: existingMeta?.totalEvals ?? 0,
    episodes: existingMeta?.totalEpisodes ?? 0,
    forwardPasses: existingMeta?.totalForwardPasses ?? 0,
    macs: existingMeta?.totalMacs ?? 0,
    bestScore: Number.isFinite(existingMeta?.bestScore) ? existingMeta.bestScore : -Infinity,
  };

  if (existingMeta && fs.existsSync(stepsFile) && totals.steps === 0) {
    const lines = fs.readFileSync(stepsFile, 'utf8').split(/\r?\n/).filter((l) => l.trim());
    totals.steps = lines.length;
  }

  const runMeta = existingMeta ? { ...existingMeta, status: 'running', finishedAt: null } : {
    id,
    game: meta.game ?? 'unknown',
    gameLabel: meta.gameLabel ?? meta.game ?? 'Unknown Game',
    stage: meta.stage ?? 'train',
    title: meta.title ?? id,
    modelName: meta.modelName ?? 'model',
    arch: meta.arch ?? 'custom',
    quant: meta.quant ?? 'i8',
    size: meta.size ?? 'custom',
    params: meta.params ?? 0,
    wireBytes: meta.wireBytes ?? 0,
    gzBytes: meta.gzBytes ?? 0,
    arenaBytes: meta.arenaBytes ?? 0,
    macsPerForward: meta.macsPerForward ?? 0,
    backend: meta.backend ?? 'js',
    config: meta.config ?? {},
    metricDefs: meta.metricDefs ?? {},
    status: 'running',
    startedAt,
    finishedAt: null,
    totalMs: 0,
    totalSteps: 0,
    acceptedSteps: 0,
    totalEvals: 0,
    totalEpisodes: 0,
    totalForwardPasses: 0,
    totalMacs: 0,
    bestScore: null,
    summary: {},
  };

  writeJsonAtomic(runFile, runMeta);

  function logStep({
    step,
    stage = runMeta.stage,
    score = 0,
    bestScore = null,
    accepted = true,
    stepMs = 0,
    elapsedMs = null,
    compute = {},
    metrics = {},
    elo = null,
    note = null,
  }) {
    const evals = Math.max(0, Number(compute.evals ?? 0));
    const episodes = Math.max(0, Number(compute.episodes ?? 0));
    const forwardPasses = Math.max(0, Number(compute.forwardPasses ?? 0));
    const macs = Math.max(0, Number(compute.macs ?? 0));

    totals.steps += 1;
    if (accepted) totals.acceptedSteps += 1;
    totals.evals += evals;
    totals.episodes += episodes;
    totals.forwardPasses += forwardPasses;
    totals.macs += macs;
    if (Number.isFinite(score) && score > totals.bestScore) totals.bestScore = score;
    if (Number.isFinite(bestScore) && bestScore > totals.bestScore) totals.bestScore = bestScore;

    const record = {
      step,
      stage,
      ts: new Date().toISOString(),
      elapsedMs: Math.round(elapsedMs ?? (prevTotalMs + (Date.now() - startWallMs))),
      stepMs: Number(Number(stepMs).toFixed(2)),
      score: Number.isFinite(score) ? Number(score.toFixed(4)) : null,
      bestScore: Number.isFinite(bestScore ?? totals.bestScore) ? Number((bestScore ?? totals.bestScore).toFixed(4)) : null,
      accepted: Boolean(accepted),
      compute: {
        evals,
        episodes,
        forwardPasses,
        macs,
        backend: compute.backend ?? runMeta.backend,
      },
      metrics,
    };
    if (elo !== null && elo !== undefined) record.elo = Number(Number(elo).toFixed(1));
    if (note) record.note = String(note);

    fs.appendFileSync(stepsFile, JSON.stringify(record) + '\n', 'utf8');
    return record;
  }

  function saveCheckpoint(filename, bytes) {
    const clean = path.basename(String(filename));
    const cpDir = path.join(runDir, 'checkpoints');
    fs.mkdirSync(cpDir, { recursive: true });
    const full = path.join(cpDir, clean);
    fs.writeFileSync(full, bytes);
    return full;
  }

  function updateMeta(patch = {}) {
    Object.assign(runMeta, patch);
    writeJsonAtomic(runFile, runMeta);
  }

  function finish({ status = 'completed', summary = {}, evalData = null, metaPatch = {} } = {}) {
    Object.assign(runMeta, metaPatch, {
      status,
      finishedAt: new Date().toISOString(),
      totalMs: prevTotalMs + (Date.now() - startWallMs),
      totalSteps: totals.steps,
      acceptedSteps: totals.acceptedSteps,
      totalEvals: totals.evals,
      totalEpisodes: totals.episodes,
      totalForwardPasses: totals.forwardPasses,
      totalMacs: totals.macs,
      bestScore: Number.isFinite(totals.bestScore) ? Number(totals.bestScore.toFixed(4)) : null,
      summary,
    });
    writeJsonAtomic(runFile, runMeta);
    if (evalData !== null) writeJsonAtomic(evalFile, evalData);
    return runMeta;
  }

  return {
    id,
    dir: runDir,
    logStep,
    saveCheckpoint,
    updateMeta,
    finish,
    getTotals: () => ({ ...totals }),
    getLastStep: () => totals.steps,
  };
}

/** Read a single run directory into { run, steps, eval }. */
export function readRun(runDir) {
  const runFile = path.join(runDir, 'run.json');
  if (!fs.existsSync(runFile)) return null;
  const run = JSON.parse(fs.readFileSync(runFile, 'utf8'));
  const stepsFile = path.join(runDir, 'steps.jsonl');
  const steps = [];
  if (fs.existsSync(stepsFile)) {
    const lines = fs.readFileSync(stepsFile, 'utf8').split(/\r?\n/);
    for (const line of lines) {
      if (!line.trim()) continue;
      try { steps.push(JSON.parse(line)); } catch { /* ignore partial trailing line */ }
    }
  }
  const evalFile = path.join(runDir, 'eval.json');
  let evalData = null;
  if (fs.existsSync(evalFile)) {
    try { evalData = JSON.parse(fs.readFileSync(evalFile, 'utf8')); } catch { evalData = null; }
  }
  return { run, steps, eval: evalData };
}

/** Discover all valid runs under `runsDir`, sorted newest first. */
export function listRuns(runsDir) {
  if (!runsDir || !fs.existsSync(runsDir)) return [];
  const entries = fs.readdirSync(runsDir, { withFileTypes: true });
  const runs = [];
  for (const ent of entries) {
    if (!ent.isDirectory()) continue;
    const runFile = path.join(runsDir, ent.name, 'run.json');
    if (!fs.existsSync(runFile)) continue;
    try {
      const meta = JSON.parse(fs.readFileSync(runFile, 'utf8'));
      runs.push(meta);
    } catch { /* ignore unreadable */ }
  }
  runs.sort((a, b) => String(b.startedAt ?? '').localeCompare(String(a.startedAt ?? '')));
  return runs;
}
