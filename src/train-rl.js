// Zero-dependency RL policy-gradient post-trainer (REINFORCE + baseline + entropy + KL-to-ref)
// and Bot-vs-Bot Self-Play League trainer with Elo ratings and snapshot pools.
const nowMs = () => (globalThis.performance?.now ? globalThis.performance.now() : Date.now());
import { mulberry32 } from './agent.js';
import { estimateGraphMacs } from './graph.js';
import { MicroBot } from './runtime.js';
import {
  backwardDiff,
  createDiffState,
  forwardDiff,
  materializeDiffSpec,
  stepAdam,
  zeroGrads,
} from './train-bc.js';
import { trainES } from './train-es.js';

function clamp(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

function softmaxFloat(logits) {
  const n = logits.length;
  let mx = -Infinity;
  for (let i = 0; i < n; i++) if (logits[i] > mx) mx = logits[i];
  const exps = new Float32Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(clamp(logits[i] - mx, -30, 0));
    exps[i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 1 / n;
  for (let i = 0; i < n; i++) exps[i] *= inv;
  return exps;
}

function syncQuantCache(diffState, baseSpec) {
  const { spec } = materializeDiffSpec(baseSpec, { ...diffState, freezeBase: false, trainChipName: null });
  for (const p of diffState.params) {
    if (!p.wQuant) continue;
    const op = spec.ops[p.opIndex];
    if (!op?.weights) continue;
    if (p.ternary) {
      for (let i = 0; i < op.weights.length; i++) p.wQuant[i] = op.weights[i];
    } else {
      for (let i = 0; i < op.weights.length; i++) p.wQuant[i] = op.weights[i] / 127;
    }
  }
}

function expectedElo(ra, rb) {
  return 1 / (1 + Math.pow(10, (rb - ra) / 400));
}

function updateElo(ra, rb, scoreA, k = 24) {
  const ea = expectedElo(ra, rb);
  return {
    a: ra + k * (scoreA - ea),
    b: rb + k * ((1 - scoreA) - (1 - ea)),
  };
}

/**
 * REINFORCE policy-gradient post-trainer with baseline-normalized discounted returns,
 * entropy bonus, and optional KL penalty toward `refSpec` (keeps RL aligned to base/human data).
 *
 * collectRollout(model, seed) -> {
 *   steps: Array<{ inputs, extraWrites?, entityCount?, action: number, reward: number }>,
 *   metrics?: Record<string, number>,
 *   win?: number,
 * }
 */
export function trainRL({
  baseSpec,
  collectRollout,
  refSpec = null,
  klBeta = 0.05,
  entropyCoef = 0.02,
  gamma = 0.95,
  logitScale = 16,
  updates = 20,
  episodesPerUpdate = 12,
  lr = 0.008,
  l2 = 1e-4,
  freezeBase = false,
  trainChipName = null,
  initGamma = null,
  initBeta = null,
  dials = {},
  wasmModule = null,
  seed = 9001,
  stage = 'rl-pg',
  logger = null,
  onStep = null,
}) {
  const tStart = nowMs();
  const macsPerFwd = estimateGraphMacs(baseSpec);
  const diffState = createDiffState(baseSpec, { freezeBase, trainChipName, initGamma, initBeta });
  const refState = refSpec ? createDiffState(refSpec, { freezeBase: true }) : null;
  if (refState) syncQuantCache(refState, refSpec);

  let bestSpec = materializeDiffSpec(baseSpec, diffState, { dials }).spec;
  let bestScore = -Infinity;
  let bestMetrics = {};
  const history = [];

  for (let u = 1; u <= updates; u++) {
    const t0 = nowMs();
    syncQuantCache(diffState, baseSpec);
    const { spec: curSpec } = materializeDiffSpec(baseSpec, diffState, { dials });
    const bot = MicroBot.load(curSpec, { wasmModule });
    const chipArg = trainChipName ?? undefined;

    const allSteps = [];
    const returns = [];
    const epMetrics = [];
    let winSum = 0;
    let winCnt = 0;
    let retSum = 0;

    for (let ep = 0; ep < episodesPerUpdate; ep++) {
      const epSeed = seed + u * 10007 + ep * 313;
      const roll = collectRollout(bot, epSeed, chipArg);
      const steps = roll?.steps ?? [];
      if (roll?.metrics) epMetrics.push(roll.metrics);
      if (typeof roll?.win === 'number') { winSum += roll.win; winCnt++; }

      let g = 0;
      const epRet = new Float32Array(steps.length);
      for (let t = steps.length - 1; t >= 0; t--) {
        g = (steps[t].reward ?? 0) + gamma * g;
        epRet[t] = g;
      }
      if (steps.length > 0) retSum += epRet[0];
      for (let t = 0; t < steps.length; t++) {
        allSteps.push({ ...steps[t], ret: epRet[t] });
        returns.push(epRet[t]);
      }
    }

    // Standardize returns (baseline subtraction + variance scaling)
    let rMean = 0;
    for (let i = 0; i < returns.length; i++) rMean += returns[i];
    rMean /= Math.max(1, returns.length);
    let rVar = 0;
    for (let i = 0; i < returns.length; i++) rVar += (returns[i] - rMean) ** 2;
    const rStd = Math.sqrt(rVar / Math.max(1, returns.length)) || 1;

    zeroGrads(diffState);
    let pgLossSum = 0;
    let entSum = 0;
    let klSum = 0;
    const outDim = baseSpec.meta?.outputDim ?? 1;
    const dLogits = new Float32Array(outDim);

    for (let s = 0; s < allSteps.length; s++) {
      const st = allSteps[s];
      const adv = clamp((st.ret - rMean) / rStd, -3, 3);
      const { logits, tape } = forwardDiff(baseSpec, diffState, st);
      const scaled = new Float32Array(outDim);
      for (let j = 0; j < outDim; j++) scaled[j] = logits[j] / logitScale;
      const p = softmaxFloat(scaled);

      let ent = 0;
      for (let j = 0; j < outDim; j++) if (p[j] > 1e-7) ent -= p[j] * Math.log(p[j]);
      entSum += ent / Math.log(2);

      let q = null;
      let kl = 0;
      if (refState && klBeta > 0) {
        const refOut = forwardDiff(refSpec, refState, st);
        const refScaled = new Float32Array(outDim);
        for (let j = 0; j < outDim; j++) refScaled[j] = refOut.logits[j] / logitScale;
        q = softmaxFloat(refScaled);
        for (let j = 0; j < outDim; j++) {
          if (p[j] > 1e-7) kl += p[j] * (Math.log(p[j]) - Math.log(Math.max(1e-7, q[j])));
        }
        klSum += kl;
      }

      const a = st.action ?? 0;
      pgLossSum += -Math.log(Math.max(1e-7, p[a])) * adv;

      for (let j = 0; j < outDim; j++) {
        let gLogit = adv * (p[j] - (j === a ? 1 : 0));
        if (entropyCoef > 0) {
          gLogit += entropyCoef * p[j] * (Math.log(Math.max(1e-7, p[j])) + ent);
        }
        if (q && klBeta > 0) {
          gLogit += klBeta * p[j] * (Math.log(Math.max(1e-7, p[j])) - Math.log(Math.max(1e-7, q[j])) - kl);
        }
        dLogits[j] = gLogit / logitScale;
      }
      backwardDiff(baseSpec, tape, dLogits, diffState);
    }

    if (allSteps.length > 0) {
      stepAdam(diffState, { lr, l2, batchScale: 1 / allSteps.length });
    }

    const avgReturn = retSum / Math.max(1, episodesPerUpdate);
    const winRate = winCnt > 0 ? winSum / winCnt : 0;
    const avgEnt = entSum / Math.max(1, allSteps.length);
    const avgKl = klSum / Math.max(1, allSteps.length);
    const avgPg = pgLossSum / Math.max(1, allSteps.length);

    // Aggregate game-engine metrics across the rollout batch
    const agg = {};
    if (epMetrics.length) {
      const keys = new Set();
      for (const m of epMetrics) for (const k of Object.keys(m)) if (typeof m[k] === 'number') keys.add(k);
      for (const k of keys) {
        let sm = 0;
        let cn = 0;
        for (const m of epMetrics) if (typeof m[k] === 'number' && Number.isFinite(m[k])) { sm += m[k]; cn++; }
        if (cn) agg[k] = Number((sm / cn).toFixed(4));
      }
    }

    const score = winCnt > 0 ? winRate * 100 + avgReturn * 0.2 : avgReturn;
    const accepted = score >= bestScore;
    if (accepted) {
      bestScore = score;
      bestSpec = curSpec;
      bestMetrics = { ...agg, avgReturn: Number(avgReturn.toFixed(4)), winRate: Number(winRate.toFixed(4)), entropy: Number(avgEnt.toFixed(4)), klToRef: Number(avgKl.toFixed(4)) };
    }

    const stepMs = nowMs() - t0;
    const fwdPasses = allSteps.length * (refState ? 2 : 1) + allSteps.length;
    const row = {
      step: u,
      stage,
      score: Number(score.toFixed(4)),
      bestScore: Number(bestScore.toFixed(4)),
      accepted,
      stepMs: Number(stepMs.toFixed(2)),
      compute: {
        evals: episodesPerUpdate,
        episodes: episodesPerUpdate,
        forwardPasses: fwdPasses,
        macs: fwdPasses * macsPerFwd,
        backend: bot.backend,
      },
      metrics: {
        ...agg,
        avgReturn: Number(avgReturn.toFixed(4)),
        winRate: Number(winRate.toFixed(4)),
        policyLoss: Number(avgPg.toFixed(4)),
        klToRef: Number(avgKl.toFixed(4)),
        entropy: Number(avgEnt.toFixed(4)),
      },
    };
    history.push(row);
    if (logger) logger.logStep(row);
    if (onStep) onStep(row);
  }

  return {
    bestSpec,
    bestScore: Number(bestScore.toFixed(4)),
    bestMetrics,
    totalParams: diffState.totalParams,
    elapsedMs: Math.round(nowMs() - tStart),
    history,
  };
}

/**
 * Self-Play League trainer: evolves a contender bot against existing static bots AND rolling
 * past snapshots of itself, tracking Elo ratings and a full head-to-head win-rate matrix.
 *
 * staticOpponents: Array<{ name: string, act: (state, rng) => action, elo?: number }>
 * playMatch(contenderSpec, opponent, seed, role) -> { win: 0|0.5|1, score: number, metrics?: {}, forwardPasses?: number }
 */
export function trainLeague({
  baseSpec,
  playMatch,
  staticOpponents = [],
  rounds = 12,
  matchesPerPair = 6,
  postTrain = 'es',
  postTrainOpts = {},
  snapshotEvery = 3,
  maxSnapshots = 4,
  wasmModule = null,
  seed = 2026,
  logger = null,
  onRound = null,
}) {
  const tStart = nowMs();
  const rng = mulberry32(seed);
  const macsPerFwd = estimateGraphMacs(baseSpec);

  const cloneSpec = (s) => ({
    ...s,
    ops: s.ops.map((o) => ({
      ...o,
      weights: o.weights ? Int8Array.from(o.weights) : undefined,
      bias: o.bias ? Int16Array.from(o.bias) : undefined,
      gamma: o.gamma ? Int8Array.from(o.gamma) : undefined,
      beta: o.beta ? Int8Array.from(o.beta) : undefined,
    })),
    chips: (s.chips ?? []).map((c) => ({ ...c, gamma: c.gamma ? Int8Array.from(c.gamma) : undefined, beta: c.beta ? Int8Array.from(c.beta) : undefined })),
  });

  const pool = [];
  for (const opp of staticOpponents) {
    pool.push({ id: opp.name, kind: 'static', elo: opp.elo ?? 1000, opp });
  }
  pool.push({ id: 'base-frozen', kind: 'snapshot', elo: 1000, spec: cloneSpec(baseSpec) });

  let curSpec = cloneSpec(baseSpec);
  let bestSpec = cloneSpec(baseSpec);
  let contenderElo = 1000;
  let bestElo = 1000;
  const eloHistory = [{ round: 0, contender: 1000, pool: Object.fromEntries(pool.map((p) => [p.id, p.elo])) }];
  const history = [];

  for (let round = 1; round <= rounds; round++) {
    const t0 = nowMs();
    // Sample opponents for this round's post-training (prioritize strongest + newest snapshots)
    const activeOpps = [...pool].sort((a, b) => b.elo - a.elo).slice(0, Math.min(3, pool.length));
    let trainEpisodes = 0;
    let trainFwd = 0;

    if (postTrain === 'es') {
      const es = trainES({
        baseSpec: curSpec,
        generations: postTrainOpts.generations ?? 2,
        popSize: postTrainOpts.popSize ?? 6,
        sigma: postTrainOpts.sigma ?? 0.08,
        lr: postTrainOpts.lr ?? 0.06,
        seed: seed + round * 1999,
        stage: 'league-es',
        evaluate: (candSpec, evalSeed) => {
          let wSum = 0;
          let sSum = 0;
          let epCount = 0;
          let fwd = 0;
          for (let oi = 0; oi < activeOpps.length; oi++) {
            const opp = activeOpps[oi];
            const perOpp = postTrainOpts.matchesPerOpp ?? 2;
            for (let m = 0; m < perOpp; m++) {
              const res = playMatch(candSpec, opp, evalSeed + oi * 71 + m * 13);
              wSum += res.win ?? 0;
              sSum += res.score ?? 0;
              epCount++;
              fwd += res.forwardPasses ?? 0;
            }
          }
          trainEpisodes += epCount;
          trainFwd += fwd;
          return {
            score: (wSum / Math.max(1, epCount)) * 100 + (sSum / Math.max(1, epCount)) * 0.25,
            episodes: epCount,
            forwardPasses: fwd,
          };
        },
      });
      curSpec = es.bestSpec;
    }

    // Evaluate head-to-head against every opponent in the league pool and update Elos
    const winRates = {};
    const aggMetrics = {};
    let totalWins = 0;
    let totalMatches = 0;
    let evalFwd = 0;
    const epMetricList = [];

    for (let oi = 0; oi < pool.length; oi++) {
      const opp = pool[oi];
      let wins = 0;
      for (let m = 0; m < matchesPerPair; m++) {
        const res = playMatch(curSpec, opp, seed + round * 5003 + oi * 109 + m * 17);
        const w = res.win ?? 0;
        wins += w;
        totalWins += w;
        totalMatches++;
        evalFwd += res.forwardPasses ?? 0;
        if (res.metrics) epMetricList.push(res.metrics);
        const upd = updateElo(contenderElo, opp.elo, w, 16);
        contenderElo = upd.a;
        opp.elo = upd.b;
      }
      winRates[opp.id] = Number((wins / Math.max(1, matchesPerPair)).toFixed(3));
    }

    if (epMetricList.length) {
      const keys = new Set();
      for (const m of epMetricList) for (const k of Object.keys(m)) if (typeof m[k] === 'number') keys.add(k);
      for (const k of keys) {
        let sm = 0;
        let cn = 0;
        for (const m of epMetricList) if (typeof m[k] === 'number' && Number.isFinite(m[k])) { sm += m[k]; cn++; }
        if (cn) aggMetrics[k] = Number((sm / cn).toFixed(4));
      }
    }

    const overallWinRate = totalWins / Math.max(1, totalMatches);
    const accepted = contenderElo >= bestElo;
    if (accepted) {
      bestElo = contenderElo;
      bestSpec = cloneSpec(curSpec);
    }

    // Periodically archive a frozen self-play snapshot into the league
    if (snapshotEvery > 0 && round % snapshotEvery === 0 && round < rounds) {
      pool.push({ id: `snap-r${round}`, kind: 'snapshot', elo: contenderElo, spec: cloneSpec(curSpec) });
      const snaps = pool.filter((p) => p.kind === 'snapshot' && p.id !== 'base-frozen');
      if (snaps.length > maxSnapshots) {
        const dropId = snaps[0].id;
        const idx = pool.findIndex((p) => p.id === dropId);
        if (idx >= 0) pool.splice(idx, 1);
      }
    }

    eloHistory.push({
      round,
      contender: Number(contenderElo.toFixed(1)),
      pool: Object.fromEntries(pool.map((p) => [p.id, Number(p.elo.toFixed(1))])),
    });

    const stepMs = nowMs() - t0;
    const totalFwd = trainFwd + evalFwd;
    const row = {
      step: round,
      stage: 'league-selfplay',
      score: Number((overallWinRate * 100).toFixed(2)),
      bestScore: Number(bestElo.toFixed(1)),
      accepted,
      elo: Number(contenderElo.toFixed(1)),
      stepMs: Number(stepMs.toFixed(2)),
      compute: {
        evals: pool.length,
        episodes: trainEpisodes + totalMatches,
        forwardPasses: totalFwd,
        macs: totalFwd * macsPerFwd,
        backend: wasmModule ? 'wasm-simd' : 'js',
      },
      metrics: {
        ...aggMetrics,
        winRate: Number(overallWinRate.toFixed(4)),
        elo: Number(contenderElo.toFixed(1)),
        poolSize: pool.length,
        ...Object.fromEntries(Object.entries(winRates).map(([k, v]) => [`vs_${k}`, v])),
      },
      note: `vs pool: ${Object.entries(winRates).map(([k, v]) => `${k}=${Math.round(v * 100)}%`).join(', ')}`,
    };
    history.push(row);
    if (logger) logger.logStep(row);
    if (onRound) onRound(row);
  }

  return {
    bestSpec,
    finalSpec: curSpec,
    bestElo: Number(bestElo.toFixed(1)),
    finalElo: Number(contenderElo.toFixed(1)),
    pool: pool.map((p) => ({ id: p.id, kind: p.kind, elo: Number(p.elo.toFixed(1)) })),
    eloHistory,
    elapsedMs: Math.round(nowMs() - tStart),
    history,
  };
}

function gaussianSample(rng) {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function buildCriticObs(step, maxDim = 64) {
  if (step.criticObs) return Float32Array.from(step.criticObs);
  const src = step.inputs;
  const n = Math.min(maxDim, src ? src.length : 0);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = (src[i] ?? 0) / 127;
  return out;
}

function createCritic(inDim, hidden = 32, seed = 777) {
  const rng = mulberry32(seed);
  const w1 = new Float32Array(hidden * inDim);
  const b1 = new Float32Array(hidden);
  const w2 = new Float32Array(hidden);
  const s1 = Math.sqrt(1 / Math.max(1, inDim));
  for (let i = 0; i < w1.length; i++) w1[i] = (rng() * 2 - 1) * s1;
  for (let i = 0; i < w2.length; i++) w2[i] = (rng() * 2 - 1) * 0.2;
  return {
    inDim, hidden, w1, b1, w2, b2: 0,
    mw1: new Float32Array(w1.length), vw1: new Float32Array(w1.length),
    mb1: new Float32Array(hidden), vb1: new Float32Array(hidden),
    mw2: new Float32Array(hidden), vw2: new Float32Array(hidden),
    mb2: 0, vb2: 0, step: 0,
  };
}

function criticForward(c, x) {
  const h = new Float32Array(c.hidden);
  let v = c.b2;
  for (let j = 0; j < c.hidden; j++) {
    let s = c.b1[j];
    const row = j * c.inDim;
    for (let i = 0; i < c.inDim; i++) s += c.w1[row + i] * (x[i] ?? 0);
    const a = Math.tanh(s);
    h[j] = a;
    v += c.w2[j] * a;
  }
  return { v, h };
}

function criticUpdate(c, xs, targets, lr = 0.008) {
  const n = xs.length;
  if (!n) return 0;
  const gw1 = new Float32Array(c.w1.length);
  const gb1 = new Float32Array(c.hidden);
  const gw2 = new Float32Array(c.hidden);
  let gb2 = 0;
  let loss = 0;
  for (let k = 0; k < n; k++) {
    const x = xs[k];
    const { v, h } = criticForward(c, x);
    const err = v - targets[k];
    loss += err * err;
    const dv = (2 * err) / n;
    gb2 += dv;
    for (let j = 0; j < c.hidden; j++) {
      gw2[j] += dv * h[j];
      const dh = dv * c.w2[j] * (1 - h[j] * h[j]);
      gb1[j] += dh;
      const row = j * c.inDim;
      for (let i = 0; i < c.inDim; i++) gw1[row + i] += dh * (x[i] ?? 0);
    }
  }
  c.step += 1;
  const b1 = 0.9;
  const b2 = 0.999;
  const eps = 1e-8;
  const b1c = 1 - Math.pow(b1, c.step);
  const b2c = 1 - Math.pow(b2, c.step);
  const upd = (arr, m, v, g) => {
    for (let i = 0; i < arr.length; i++) {
      m[i] = b1 * m[i] + (1 - b1) * g[i];
      v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
      arr[i] -= lr * (m[i] / b1c) / (Math.sqrt(v[i] / b2c) + eps);
    }
  };
  upd(c.w1, c.mw1, c.vw1, gw1);
  upd(c.b1, c.mb1, c.vb1, gb1);
  upd(c.w2, c.mw2, c.vw2, gw2);
  c.mb2 = b1 * c.mb2 + (1 - b1) * gb2;
  c.vb2 = b2 * c.vb2 + (1 - b2) * gb2 * gb2;
  c.b2 -= lr * (c.mb2 / b1c) / (Math.sqrt(c.vb2 / b2c) + eps);
  return loss / n;
}

/**
 * Proximal Policy Optimization (PPO) with lightweight float Critic + GAE(lambda).
 * Supports BOTH `actionType: 'continuous'` (diagonal Gaussian policy) and `'discrete'` (categorical),
 * plus KL-to-ref anchoring, full-base OR frozen-base FiLM chip updates, and stateful `memState` steps.
 *
 * `collectRollout(bot, seed, helpers)` returns:
 *   { steps: Array<{ inputs, extraWrites?, entityCount?, memState?, criticObs?, action, reward }>, score?, metrics? }
 * Where `helpers.sampleAction(rawI32)` samples an action matching the current policy & std.
 */
export function trainPPO({
  baseSpec,
  collectRollout,
  actionType = 'continuous',
  refSpec = null,
  klBeta = 0.08,
  entropyCoef = 0.01,
  clipEps = 0.2,
  gamma = 0.96,
  gaeLambda = 0.92,
  ppoEpochs = 3,
  updates = 16,
  episodesPerUpdate = 6,
  actionStd = 0.28,
  minActionStd = 0.08,
  outputScale = 64,
  logitScale = 16,
  lr = 0.004,
  criticLr = 0.008,
  l2 = 1e-4,
  freezeBase = false,
  trainChipName = null,
  initGamma = null,
  initBeta = null,
  dials = {},
  wasmModule = null,
  seed = 12345,
  stage = 'ppo',
  logger = null,
  onStep = null,
}) {
  const tStart = nowMs();
  const rng = mulberry32(seed);
  const outDim = baseSpec.meta?.outputDim ?? 1;
  const invS = 1 / (outputScale || 1);
  const macsPerFwd = estimateGraphMacs(baseSpec);
  const diffState = createDiffState(baseSpec, { freezeBase, trainChipName, initGamma, initBeta });
  const refState = refSpec ? createDiffState(refSpec, { freezeBase: true }) : null;
  if (refState) syncQuantCache(refState, refSpec);

  let critic = null;
  let bestSpec = materializeDiffSpec(baseSpec, diffState, { dials }).spec;
  let bestScore = -Infinity;
  let bestMetrics = {};
  const history = [];

  for (let u = 1; u <= updates; u++) {
    const t0 = nowMs();
    const frac = updates > 1 ? (u - 1) / (updates - 1) : 1;
    const std = actionStd + (minActionStd - actionStd) * frac;
    const invVar = 1 / Math.max(1e-4, std * std);

    syncQuantCache(diffState, baseSpec);
    const { spec: curSpec } = materializeDiffSpec(baseSpec, diffState, { dials });
    const bot = MicroBot.load(curSpec, { wasmModule });
    const chipArg = trainChipName ?? undefined;

    const batch = [];
    const criticXs = [];
    const criticTargets = [];
    const epMetrics = [];
    let scoreSum = 0;
    let totalFwd = 0;

    for (let ep = 0; ep < episodesPerUpdate; ep++) {
      if (bot.resetMemory) bot.resetMemory();
      const sampleAction = (rawI32) => {
        if (actionType === 'continuous') {
          const out = new Float32Array(rawI32.length);
          for (let j = 0; j < rawI32.length; j++) {
            out[j] = clamp(rawI32[j] * invS + gaussianSample(rng) * std, -1, 1);
          }
          return out;
        }
        const scaled = new Float32Array(rawI32.length);
        for (let j = 0; j < rawI32.length; j++) scaled[j] = rawI32[j] / logitScale;
        const probs = softmaxFloat(scaled);
        let r = rng();
        for (let j = 0; j < probs.length; j++) {
          r -= probs[j];
          if (r <= 0) return j;
        }
        return probs.length - 1;
      };

      const epRes = collectRollout(bot, seed + u * 1009 + ep * 37, { std, sampleAction, chip: chipArg });
      const steps = epRes?.steps ?? [];
      if (!steps.length) continue;
      totalFwd += steps.length;
      if (epRes.metrics) epMetrics.push(epRes.metrics);
      const epRet = epRes.score !== undefined ? epRes.score : steps.reduce((s, st) => s + (st.reward ?? 0), 0);
      scoreSum += epRet;

      // Lazy-init critic to exact obs vector dimension
      const obsList = steps.map((st) => buildCriticObs(st));
      if (!critic) critic = createCritic(obsList[0].length, 32, seed + 555);
      const values = obsList.map((x) => criticForward(critic, x).v);

      // Compute GAE(lambda) advantages & returns
      const T = steps.length;
      const advs = new Float32Array(T);
      let lastGae = 0;
      for (let t = T - 1; t >= 0; t--) {
        const nextV = t === T - 1 ? 0 : values[t + 1];
        const delta = (steps[t].reward ?? 0) + gamma * nextV - values[t];
        lastGae = delta + gamma * gaeLambda * lastGae;
        advs[t] = lastGae;
      }

      // Compute exact oldLogProb & refMu under policy snapshot
      for (let t = 0; t < T; t++) {
        const st = steps[t];
        const { logits } = forwardDiff(baseSpec, diffState, st);
        let oldLogP = 0;
        let refMu = null;
        if (actionType === 'continuous') {
          for (let j = 0; j < outDim; j++) {
            const mu = logits[j] * invS;
            const d = (st.action[j] ?? 0) - mu;
            oldLogP += -0.5 * d * d * invVar;
          }
          if (refState) {
            const rLog = forwardDiff(refSpec, refState, st).logits;
            refMu = new Float32Array(outDim);
            for (let j = 0; j < outDim; j++) refMu[j] = rLog[j] * invS;
          }
        } else {
          const scaled = new Float32Array(outDim);
          for (let j = 0; j < outDim; j++) scaled[j] = logits[j] / logitScale;
          const probs = softmaxFloat(scaled);
          oldLogP = Math.log(Math.max(1e-7, probs[st.action] ?? 1e-7));
          if (refState) {
            const rLog = forwardDiff(refSpec, refState, st).logits;
            const rSc = new Float32Array(outDim);
            for (let j = 0; j < outDim; j++) rSc[j] = rLog[j] / logitScale;
            refMu = softmaxFloat(rSc);
          }
        }
        batch.push({ step: st, adv: advs[t], oldLogP, refMu });
        criticXs.push(obsList[t]);
        criticTargets.push(advs[t] + values[t]);
      }
    }

    if (!batch.length) continue;

    // Normalize advantages across the batch
    let aMean = 0;
    for (let i = 0; i < batch.length; i++) aMean += batch[i].adv;
    aMean /= batch.length;
    let aVar = 0;
    for (let i = 0; i < batch.length; i++) aVar += (batch[i].adv - aMean) ** 2;
    const aStd = Math.sqrt(aVar / batch.length) + 1e-6;
    for (let i = 0; i < batch.length; i++) batch[i].adv = clamp((batch[i].adv - aMean) / aStd, -4, 4);

    // Update critic once per rollout
    const criticLoss = criticUpdate(critic, criticXs, criticTargets, criticLr);

    // PPO clipped surrogate epochs
    const dLogits = new Float32Array(outDim);
    let klSum = 0;
    let clipCnt = 0;
    for (let e = 0; e < ppoEpochs; e++) {
      zeroGrads(diffState);
      klSum = 0;
      clipCnt = 0;
      for (let i = 0; i < batch.length; i++) {
        const { step: st, adv, oldLogP, refMu } = batch[i];
        const { logits, tape } = forwardDiff(baseSpec, diffState, st);
        totalFwd += 1;
        dLogits.fill(0);

        if (actionType === 'continuous') {
          let newLogP = 0;
          for (let j = 0; j < outDim; j++) {
            const mu = logits[j] * invS;
            const d = (st.action[j] ?? 0) - mu;
            newLogP += -0.5 * d * d * invVar;
          }
          const ratio = Math.exp(clamp(newLogP - oldLogP, -8, 8));
          const unclipped = (adv >= 0 && ratio <= 1 + clipEps) || (adv < 0 && ratio >= 1 - clipEps);
          if (!unclipped) clipCnt += 1;
          for (let j = 0; j < outDim; j++) {
            const mu = logits[j] * invS;
            let dL_dMu = 0;
            if (unclipped) {
              dL_dMu += -(ratio * adv) * ((st.action[j] ?? 0) - mu) * invVar;
            }
            if (refMu && klBeta > 0) {
              const dm = mu - refMu[j];
              klSum += 0.5 * dm * dm * invVar;
              dL_dMu += klBeta * dm * invVar;
            }
            dLogits[j] = dL_dMu * invS;
          }
        } else {
          const scaled = new Float32Array(outDim);
          for (let j = 0; j < outDim; j++) scaled[j] = logits[j] / logitScale;
          const probs = softmaxFloat(scaled);
          const a = st.action ?? 0;
          const newLogP = Math.log(Math.max(1e-7, probs[a] ?? 1e-7));
          const ratio = Math.exp(clamp(newLogP - oldLogP, -8, 8));
          const unclipped = (adv >= 0 && ratio <= 1 + clipEps) || (adv < 0 && ratio >= 1 - clipEps);
          if (!unclipped) clipCnt += 1;
          for (let j = 0; j < outDim; j++) {
            let g = 0;
            if (unclipped) {
              g += (ratio * adv) * (probs[j] - (j === a ? 1 : 0)) / logitScale;
            }
            if (entropyCoef > 0) {
              const lp = Math.log(Math.max(1e-7, probs[j]));
              g += entropyCoef * probs[j] * (lp + 1) / logitScale;
            }
            if (refMu && klBeta > 0) {
              klSum += probs[j] * Math.log(Math.max(1e-7, probs[j]) / Math.max(1e-7, refMu[j]));
              g += klBeta * (probs[j] - refMu[j]) / logitScale;
            }
            dLogits[j] = g;
          }
        }
        backwardDiff(baseSpec, tape, dLogits, diffState);
      }
      stepAdam(diffState, { lr, l2, batchScale: 1 / Math.max(1, batch.length) });
      syncQuantCache(diffState, baseSpec);
    }

    const avgScore = scoreSum / Math.max(1, episodesPerUpdate);
    const { spec: candSpec } = materializeDiffSpec(baseSpec, diffState, { dials });
    const accepted = avgScore >= bestScore;
    if (accepted) {
      bestScore = avgScore;
      bestSpec = candSpec;
      bestMetrics = { avgScore: Number(avgScore.toFixed(3)), criticLoss: Number(criticLoss.toFixed(4)) };
    }

    const row = {
      step: u,
      stage,
      score: Number(avgScore.toFixed(3)),
      bestScore: Number(bestScore.toFixed(3)),
      accepted,
      stepMs: Number((nowMs() - t0).toFixed(2)),
      compute: {
        evals: 1,
        episodes: episodesPerUpdate,
        forwardPasses: totalFwd,
        macs: totalFwd * macsPerFwd,
        backend: bot.backend,
      },
      metrics: {
        avgReturn: Number(avgScore.toFixed(3)),
        criticLoss: Number(criticLoss.toFixed(4)),
        klRef: Number((klSum / Math.max(1, batch.length)).toFixed(4)),
        clipFrac: Number((clipCnt / Math.max(1, batch.length)).toFixed(4)),
        actionStd: Number(std.toFixed(4)),
      },
    };
    history.push(row);
    if (logger) logger.logStep(row);
    if (onStep) onStep(row);
  }

  return {
    bestSpec,
    finalSpec: materializeDiffSpec(baseSpec, diffState, { dials }).spec,
    bestScore: Number(bestScore.toFixed(3)),
    bestMetrics,
    elapsedMs: Math.round(nowMs() - tStart),
    history,
  };
}
