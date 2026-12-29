// MicroBot Studio — zero-dependency localhost training observatory & live run launcher.
// Usage: node microbot/studio/server.mjs [--runs artifacts/microbot-runs] [--port 4340]
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { listRuns, readControl, readRun, writeControl } from '../src/telemetry.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const HTML_PATH = path.join(HERE, 'studio.html');
const SUITE_SCRIPT = path.resolve(HERE, '../examples/run-suite.mjs');
const WORKER_SCRIPT = path.resolve(HERE, 'trainer-worker.mjs');
const REPO = path.resolve(HERE, '..');
const sampleGrades = JSON.parse(fs.readFileSync(path.join(REPO, 'examples/results/grades.json'), 'utf8'));

const ALLOWED_GAMES = new Set(['tactics', 'dodge', 'waves']);
const ALLOWED_STAGES = new Set(['es', 'bc', 'rl', 'league', 'personality']);
const SAFE_ID_RE = /^[a-zA-Z0-9_-]{1,80}$/;

function parseArgs(argv) {
  const args = { runs: path.join(REPO, 'artifacts/microbot-runs'), port: Number(process.env.PORT || 4340) };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--runs' && argv[i + 1]) args.runs = path.resolve(argv[++i]);
    else if (argv[i] === '--port' && argv[i + 1]) args.port = Number(argv[++i]);
  }
  return args;
}

function sendJson(res, code, data) {
  res.writeHead(code, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
  res.end(JSON.stringify(data));
}

function readBody(req, limit = 16384) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on('data', (c) => {
      size += c.length;
      if (size > limit) { reject(new Error('Body too large')); req.destroy(); return; }
      chunks.push(c);
    });
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

export function createStudioServer({ runsDir = path.join(REPO, 'artifacts/microbot-runs'), host = '127.0.0.1' } = {}) {
  const resolvedRuns = path.resolve(runsDir);
  let activeJob = null;
  const activeRunJobs = new Map();

  function resolveSafeRunDir(rawId) {
    let id = rawId;
    try { id = decodeURIComponent(rawId); } catch { return null; }
    if (!SAFE_ID_RE.test(id)) return null;
    const full = path.resolve(resolvedRuns, id);
    if (!full.startsWith(resolvedRuns + path.sep)) return null;
    return { id, full };
  }

  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url || '/', `http://${host}`);
    const p = url.pathname;

    if (req.method === 'GET' && p === '/') {
      try {
        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' });
        res.end(fs.readFileSync(HTML_PATH, 'utf8'));
      } catch {
        res.writeHead(500);
        res.end('studio.html missing');
      }
      return;
    }

    if (req.method === 'GET' && p === '/api/runs') {
      const runs = listRuns(resolvedRuns);
      sendJson(res, 200, { runs, activeJob });
      return;
    }

    if (req.method === 'GET' && p === '/api/overview') {
      const runList = listRuns(resolvedRuns);
      const games = [];
      const isoByte = [];
      const archCompare = [];
      let sizeLadder = [];
      const dialSweeps = {};

      for (const meta of runList) {
        const full = readRun(path.join(resolvedRuns, meta.id));
        const ev = full?.eval;
        if (!ev) continue;
        const comp = ev.comparison ?? [];
        const staticRow = comp.find((c) => c.kind === 'static');
        const baseRow = comp.find((c) => c.kind === 'base');
        const chips = comp.filter((c) => c.kind === 'personality');
        const primaryMetric = baseRow?.metrics?.winRate !== undefined
          ? 'winRate'
          : 'score';
        const bestChip = chips.length
          ? [...chips].sort((a, b) => (b.metrics?.[primaryMetric] ?? -Infinity) - (a.metrics?.[primaryMetric] ?? -Infinity))[0]
          : null;

        games.push({
          runId: meta.id,
          game: meta.game,
          gameLabel: meta.gameLabel ?? ev.gameLabel ?? meta.game,
          arch: meta.arch,
          gzBytes: meta.gzBytes || meta.wireBytes,
          wireBytes: meta.wireBytes,
          params: meta.params,
          totalSteps: meta.totalSteps ?? full.steps.length,
          totalMs: meta.totalMs ?? 0,
          totalForwardPasses: meta.totalForwardPasses ?? 0,
          primaryMetric,
          staticVal: staticRow?.metrics?.[primaryMetric] ?? null,
          baseVal: baseRow?.metrics?.[primaryMetric] ?? null,
          bestChipLabel: bestChip?.label ?? null,
          bestChipVal: bestChip?.metrics?.[primaryMetric] ?? null,
          humanAcc: baseRow?.humanAcc ?? meta.summary?.humanAlignPct ?? null,
          bestElo: ev.league?.bestElo ?? null,
        });

        for (const r of ev.isoByte ?? []) {
          isoByte.push({ game: meta.game, gameLabel: meta.gameLabel ?? meta.game, runId: meta.id, ...r });
        }
        for (const a of ev.archCompare ?? []) {
          archCompare.push({ game: meta.game, gameLabel: meta.gameLabel ?? meta.game, runId: meta.id, ...a });
        }
        if ((ev.scaling?.length ?? 0) > sizeLadder.length && ev.scaling.some((s) => s.size === 'xl')) {
          sizeLadder = ev.scaling.map((s) => ({ game: meta.game, gameLabel: meta.gameLabel ?? meta.game, runId: meta.id, ...s }));
        }
        if (ev.dialSweeps) {
          dialSweeps[meta.game] = { gameLabel: meta.gameLabel ?? meta.game, runId: meta.id, ...ev.dialSweeps };
        }
      }

      sendJson(res, 200, { games, isoByte, archCompare, sizeLadder, dialSweeps, sampleGrades });
      return;
    }

    const streamMatch = p.match(/^\/api\/runs\/([^/]+)\/stream$/);
    if (req.method === 'GET' && streamMatch) {
      const target = resolveSafeRunDir(streamMatch[1]);
      if (!target) { sendJson(res, 400, { error: 'Invalid run id' }); return; }
      if (!fs.existsSync(path.join(target.full, 'run.json'))) {
        sendJson(res, 404, { error: 'Run not found' });
        return;
      }

      res.writeHead(200, {
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-cache',
        Connection: 'keep-alive',
      });
      res.write(': connected\n\n');

      const stepsFile = path.join(target.full, 'steps.jsonl');
      const runFile = path.join(target.full, 'run.json');
      const evalFile = path.join(target.full, 'eval.json');
      let sentLines = 0;
      let lastStatus = null;
      let lastEvalMtime = 0;
      const pushNew = () => {
        if (fs.existsSync(stepsFile)) {
          const lines = fs.readFileSync(stepsFile, 'utf8').split(/\r?\n/).filter((l) => l.trim());
          while (sentLines < lines.length) {
            res.write(`event: step\ndata: ${lines[sentLines]}\n\n`);
            sentLines++;
          }
        }
        try {
          if (fs.existsSync(evalFile)) {
            const mt = fs.statSync(evalFile).mtimeMs;
            if (mt !== lastEvalMtime) {
              lastEvalMtime = mt;
              res.write(`event: eval\ndata: ${JSON.stringify({ updatedAt: mt })}\n\n`);
            }
          }
          const meta = JSON.parse(fs.readFileSync(runFile, 'utf8'));
          if (meta.status !== lastStatus) {
            lastStatus = meta.status;
            res.write(`event: status\ndata: ${JSON.stringify({ status: meta.status })}\n\n`);
          }
          if (meta.status === 'completed' || meta.status === 'failed' || meta.status === 'stopped') {
            res.write(`event: done\ndata: ${JSON.stringify({ status: meta.status })}\n\n`);
          }
        } catch { /* ignore transient write */ }
      };

      pushNew();
      const timer = setInterval(pushNew, 400);
      req.on('close', () => clearInterval(timer));
      return;
    }

    const ctrlMatch = p.match(/^\/api\/runs\/([^/]+)\/(pause|resume|stop)$/);
    if (req.method === 'POST' && ctrlMatch) {
      const target = resolveSafeRunDir(ctrlMatch[1]);
      if (!target) { sendJson(res, 400, { ok: false, error: 'Invalid run id' }); return; }
      if (!fs.existsSync(path.join(target.full, 'run.json'))) {
        sendJson(res, 404, { ok: false, error: 'Run not found' });
        return;
      }
      const action = ctrlMatch[2];
      const nextState = action === 'pause' ? 'paused' : (action === 'stop' ? 'stop' : 'running');
      const ctrl = writeControl(target.full, nextState);
      sendJson(res, 200, { ok: true, id: target.id, ...ctrl });
      return;
    }

    const contMatch = p.match(/^\/api\/runs\/([^/]+)\/continue$/);
    if (req.method === 'POST' && contMatch) {
      const target = resolveSafeRunDir(contMatch[1]);
      if (!target) { sendJson(res, 400, { ok: false, error: 'Invalid run id' }); return; }
      if (!fs.existsSync(path.join(target.full, 'run.json'))) {
        sendJson(res, 404, { ok: false, error: 'Run not found' });
        return;
      }
      const existing = activeRunJobs.get(target.id);
      if (existing && existing.status === 'running') {
        sendJson(res, 409, { ok: false, error: `Run '${target.id}' is already continuing` });
        return;
      }
      try {
        const body = JSON.parse(await readBody(req) || '{}');
        const extraSteps = Math.max(1, Math.min(100, Math.round(Number(body?.extraSteps ?? 10) || 10)));
        const stage = body?.stage ?? 'es';
        const game = readRun(target.full)?.run?.game;
        if (!ALLOWED_GAMES.has(game) || !ALLOWED_STAGES.has(stage)
          || (stage === 'league' && game !== 'tactics') || (stage === 'rl' && game === 'dodge')) {
          sendJson(res, 400, { ok: false, error: 'This training stage is unavailable for the selected game' });
          return;
        }
        const prompt = typeof body?.prompt === 'string' && body.prompt.trim()
          ? body.prompt.trim().slice(0, 180)
          : null;

        writeControl(target.full, 'running');
        const spawnArgs = [WORKER_SCRIPT, '--runs', resolvedRuns, '--run-id', target.id, '--steps', String(extraSteps), '--stage', stage];
        if (prompt) spawnArgs.push('--prompt', prompt);

        const job = { runId: target.id, extraSteps, stage, prompt, status: 'running', startedAt: new Date().toISOString(), exitCode: null };
        activeRunJobs.set(target.id, job);
        const child = spawn(process.execPath, spawnArgs, { stdio: 'ignore' });
        child.on('exit', (code) => {
          const cur = activeRunJobs.get(target.id) ?? job;
          activeRunJobs.set(target.id, { ...cur, status: code === 0 ? 'completed' : 'failed', exitCode: code, finishedAt: new Date().toISOString() });
        });
        child.on('error', () => {
          const cur = activeRunJobs.get(target.id) ?? job;
          activeRunJobs.set(target.id, { ...cur, status: 'failed', exitCode: -1, finishedAt: new Date().toISOString() });
        });
        sendJson(res, 202, { ok: true, job });
      } catch (err) {
        sendJson(res, 400, { ok: false, error: String(err?.message ?? err) });
      }
      return;
    }

    if (req.method === 'GET' && p === '/api/championship') {
      const chosenId = 'apex-racer-championship';
      const reportFile = path.join(resolvedRuns, chosenId, 'report.json');
      if (!fs.existsSync(reportFile)) {
        sendJson(res, 404, { error: 'Championship report not generated yet' });
        return;
      }
      const replayFile = path.join(resolvedRuns, chosenId, 'replays.json');
      const report = JSON.parse(fs.readFileSync(reportFile, 'utf8'));
      let replaysMeta = [];
      if (fs.existsSync(replayFile)) {
        try {
          const all = JSON.parse(fs.readFileSync(replayFile, 'utf8'));
          replaysMeta = (all.replays ?? []).map((r, idx) => ({
            idx, id: r.id, category: r.category, mapType: r.mapType, label: r.label,
            ticks: r.ticks, cars: r.cars?.length ?? 0,
          }));
        } catch { replaysMeta = []; }
      }
      sendJson(res, 200, { runId: chosenId, report, replaysMeta });
      return;
    }

    const replayMatch = p.match(/^\/api\/runs\/([^/]+)\/replays$/);
    if (req.method === 'GET' && replayMatch) {
      const target = resolveSafeRunDir(replayMatch[1]);
      if (!target) { sendJson(res, 400, { error: 'Invalid run id' }); return; }
      const file = path.join(target.full, 'replays.json');
      if (!fs.existsSync(file)) { sendJson(res, 404, { error: 'No replays for this run' }); return; }
      res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
      res.end(fs.readFileSync(file, 'utf8'));
      return;
    }

    const reportMatch = p.match(/^\/api\/runs\/([^/]+)\/report$/);
    if (req.method === 'GET' && reportMatch) {
      const target = resolveSafeRunDir(reportMatch[1]);
      if (!target) { sendJson(res, 400, { error: 'Invalid run id' }); return; }
      const file = path.join(target.full, 'report.json');
      if (!fs.existsSync(file)) { sendJson(res, 404, { error: 'No report for this run' }); return; }
      res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
      res.end(fs.readFileSync(file, 'utf8'));
      return;
    }

    const runMatch = p.match(/^\/api\/runs\/([^/]+)$/);
    if (req.method === 'GET' && runMatch) {
      const target = resolveSafeRunDir(runMatch[1]);
      if (!target) { sendJson(res, 400, { error: 'Invalid run id' }); return; }
      const data = readRun(target.full);
      if (!data) { sendJson(res, 404, { error: 'Run not found' }); return; }
      sendJson(res, 200, { ...data, control: readControl(target.full), job: activeRunJobs.get(target.id) ?? null });
      return;
    }

    if (req.method === 'POST' && p === '/api/launch') {
      try {
        const body = JSON.parse(await readBody(req));
        const game = String(body?.game ?? '').toLowerCase();
        if (!ALLOWED_GAMES.has(game)) {
          sendJson(res, 400, { ok: false, error: `Invalid game '${game}'. Allowed: tactics, dodge, waves` });
          return;
        }
        if (activeJob && activeJob.status === 'running') {
          sendJson(res, 409, { ok: false, error: `Job '${activeJob.game}' is already running` });
          return;
        }
        const prompt = typeof body?.prompt === 'string' && body.prompt.trim()
          ? body.prompt.trim().slice(0, 180)
          : null;
        const spawnArgs = [SUITE_SCRIPT, '--game', game, '--out', resolvedRuns, '--quick'];
        if (prompt) spawnArgs.push('--prompt', prompt);

        activeJob = { game, prompt, status: 'running', startedAt: new Date().toISOString(), exitCode: null };
        const child = spawn(process.execPath, spawnArgs, { stdio: 'ignore' });
        child.on('exit', (code) => {
          activeJob = { ...activeJob, status: code === 0 ? 'completed' : 'failed', exitCode: code, finishedAt: new Date().toISOString() };
        });
        child.on('error', () => {
          activeJob = { ...activeJob, status: 'failed', exitCode: -1, finishedAt: new Date().toISOString() };
        });
        sendJson(res, 202, { ok: true, job: activeJob });
      } catch (err) {
        sendJson(res, 400, { ok: false, error: String(err?.message ?? err) });
      }
      return;
    }

    sendJson(res, 404, { error: 'Not found' });
  });

  return server;
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const args = parseArgs(process.argv.slice(2));
  const server = createStudioServer({ runsDir: args.runs, host: '127.0.0.1' });
  server.listen(args.port, '127.0.0.1', () => {
    console.log(`MicroBot Studio listening at http://127.0.0.1:${args.port} (runs: ${args.runs})`);
  });
}
