// Generic Node/JS Evolution Strategies (ES) trainer with Float master weights, QAT/STE,
// FiLM Personality fine-tuning, Human-Data alignment, and transparent per-step telemetry.
const nowMs = () => (globalThis.performance?.now ? globalThis.performance.now() : Date.now());
import { mulberry32 } from './agent.js';
import { estimateGraphMacs } from './graph.js';
import {
  FMT_I8,
  FMT_TERNARY_B3,
  OP_DENSE_I8,
  OP_DENSE_TERNARY,
  OP_FILM,
  OP_POLAR_CONV1D,
  OP_SET_ATTN,
  OP_SET_POOL,
  quantizeInt8,
  quantizeTernary,
} from './pack.js';
import { MicroBot } from './runtime.js';
import { evaluateDataset, trainBC } from './train-bc.js';

function gaussian(rng) {
  const u = Math.max(1e-7, rng());
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function clamp(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

function unpackEval(res) {
  if (typeof res === 'number') {
    return { score: res, metrics: {}, episodes: 1, forwardPasses: 0 };
  }
  return {
    score: Number(res?.score ?? 0),
    metrics: res?.metrics ?? {},
    episodes: Number(res?.episodes ?? 1),
    forwardPasses: Number(res?.forwardPasses ?? 0),
  };
}

/**
 * Extract trainable float master arrays from a model spec (dense/polar/set weights & biases).
 */
export function buildTrainableState(spec) {
  const params = [];
  for (let k = 0; k < spec.ops.length; k++) {
    const op = spec.ops[k];
    const trainable = op.op === OP_DENSE_I8
      || op.op === OP_DENSE_TERNARY
      || op.op === OP_POLAR_CONV1D
      || op.op === OP_SET_ATTN
      || op.op === OP_SET_POOL;
    if (!trainable || !op.weights) continue;
    const wMaster = Float32Array.from(op.weights, (v) => (op.op === OP_DENSE_TERNARY ? v : v / 127));
    const bMaster = op.bias ? Float32Array.from(op.bias) : null;
    params.push({
      opIndex: k,
      ternary: op.op === OP_DENSE_TERNARY,
      wMaster,
      bMaster,
      scaleOverride: op.op === OP_DENSE_TERNARY ? 0.45 : 1.0,
    });
  }
  return params;
}

/** Clone spec and materialize quantized weights from float master state (with optional noise perturbation). */
export function materializeSpec(baseSpec, state, noise = null, sigma = 0, sign = 0) {
  const ops = baseSpec.ops.map((o) => ({ ...o }));
  let offset = 0;
  for (const p of state) {
    const op = ops[p.opIndex];
    const wn = p.wMaster.length;
    const wTmp = new Float32Array(wn);
    for (let i = 0; i < wn; i++) {
      wTmp[i] = noise ? p.wMaster[i] + sign * sigma * noise[offset + i] : p.wMaster[i];
    }
    offset += wn;

    if (p.ternary) {
      op.weights = quantizeTernary(wTmp, p.scaleOverride).trits;
      op.weightFmt = FMT_TERNARY_B3;
    } else {
      op.weights = quantizeInt8(wTmp, 1.0).q;
      op.weightFmt = FMT_I8;
    }

    if (p.bMaster) {
      const bn = p.bMaster.length;
      const bOut = new Int16Array(bn);
      for (let i = 0; i < bn; i++) {
        const val = noise ? p.bMaster[i] + sign * sigma * 64 * noise[offset + i] : p.bMaster[i];
        bOut[i] = Math.max(-32767, Math.min(32767, Math.round(val)));
      }
      offset += bn;
      op.bias = bOut;
    }
  }
  return { ...baseSpec, ops };
}

/**
 * Antithetic Evolution Strategies optimizing any JS game callback `evaluate(spec, evalSeed)`.
 * `evaluate` may return either a plain number OR `{ score, metrics?, episodes?, forwardPasses? }`.
 */
export function trainES({
  baseSpec,
  evaluate,
  validate = evaluate,
  generations = 20,
  popSize = 8,
  sigma = 0.08,
  lr = 0.05,
  seed = 1337,
  stage = 'es',
  valSeed = null,
  logger = null,
  backend = 'js',
  stepOffset = 0,
  onGen = null,
}) {
  const rng = mulberry32(seed);
  const state = buildTrainableState(baseSpec);
  const totalParams = state.reduce((s, p) => s + p.wMaster.length + (p.bMaster?.length ?? 0), 0);
  const macsPerFwd = estimateGraphMacs(baseSpec);

  const tStart = nowMs();
  let bestSpec = materializeSpec(baseSpec, state);
  const initEval = unpackEval(validate(bestSpec, valSeed ?? seed));
  let bestScore = initEval.score;
  let bestMetrics = initEval.metrics;
  const history = [{
    gen: 0,
    step: 0,
    stage,
    score: Number(bestScore.toFixed(4)),
    base: Number(bestScore.toFixed(4)),
    best: Number(bestScore.toFixed(4)),
    bestScore: Number(bestScore.toFixed(4)),
    accepted: true,
    stepMs: 0,
    compute: { evals: 1, episodes: initEval.episodes, forwardPasses: initEval.forwardPasses, macs: initEval.forwardPasses * macsPerFwd, backend },
    metrics: initEval.metrics,
  }];
  if (logger) logger.logStep(history[0]);

  for (let gen = 1; gen <= generations; gen++) {
    const t0 = nowMs();
    const evalSeed = seed + gen * 1009;
    const noises = [];
    const rewards = new Float64Array(popSize * 2);
    let genEpisodes = 0;
    let genFwd = 0;

    for (let k = 0; k < popSize; k++) {
      const eps = new Float32Array(totalParams);
      for (let i = 0; i < totalParams; i++) eps[i] = gaussian(rng);
      noises.push(eps);
      const posSpec = materializeSpec(baseSpec, state, eps, sigma, +1);
      const negSpec = materializeSpec(baseSpec, state, eps, sigma, -1);
      const rPos = unpackEval(evaluate(posSpec, evalSeed));
      const rNeg = unpackEval(evaluate(negSpec, evalSeed));
      rewards[k * 2] = rPos.score;
      rewards[k * 2 + 1] = rNeg.score;
      genEpisodes += rPos.episodes + rNeg.episodes;
      genFwd += rPos.forwardPasses + rNeg.forwardPasses;
    }

    let mean = 0;
    for (let i = 0; i < rewards.length; i++) mean += rewards[i];
    mean /= rewards.length;
    let varSum = 0;
    for (let i = 0; i < rewards.length; i++) varSum += (rewards[i] - mean) ** 2;
    const std = Math.sqrt(varSum / rewards.length) || 1;

    let offset = 0;
    const coeff = lr / (popSize * sigma);
    for (const p of state) {
      const wn = p.wMaster.length;
      for (let i = 0; i < wn; i++) {
        let grad = 0;
        for (let k = 0; k < popSize; k++) {
          const diff = (rewards[k * 2] - rewards[k * 2 + 1]) / std;
          grad += diff * noises[k][offset + i];
        }
        p.wMaster[i] = clamp(p.wMaster[i] + coeff * grad, -2, 2);
      }
      offset += wn;

      if (p.bMaster) {
        const bn = p.bMaster.length;
        for (let i = 0; i < bn; i++) {
          let grad = 0;
          for (let k = 0; k < popSize; k++) {
            const diff = (rewards[k * 2] - rewards[k * 2 + 1]) / std;
            grad += diff * noises[k][offset + i];
          }
          p.bMaster[i] = clamp(p.bMaster[i] + coeff * 48 * grad, -16000, 16000);
        }
        offset += bn;
      }
    }

    const candSpec = materializeSpec(baseSpec, state);
    const checkSeed = valSeed ?? evalSeed;
    const candEval = unpackEval(validate(candSpec, checkSeed));
    const baseEval = unpackEval(validate(bestSpec, checkSeed));
    genEpisodes += candEval.episodes + baseEval.episodes;
    genFwd += candEval.forwardPasses + baseEval.forwardPasses;

    const accepted = candEval.score >= baseEval.score;
    if (accepted) {
      bestSpec = candSpec;
      bestScore = candEval.score;
      bestMetrics = candEval.metrics;
    }

    const stepMs = nowMs() - t0;
    const evals = popSize * 2 + 2;
    const row = {
      gen: stepOffset + gen,
      step: stepOffset + gen,
      stage,
      score: Number(candEval.score.toFixed(4)),
      base: Number(baseEval.score.toFixed(4)),
      best: Number(bestScore.toFixed(4)),
      bestScore: Number(bestScore.toFixed(4)),
      accepted,
      stepMs: Number(stepMs.toFixed(2)),
      compute: {
        evals,
        episodes: genEpisodes,
        forwardPasses: genFwd,
        macs: genFwd * macsPerFwd,
        backend,
      },
      metrics: {
        ...candEval.metrics,
        popMean: Number(mean.toFixed(4)),
        popStd: Number(std.toFixed(4)),
      },
    };
    history.push(row);
    if (logger) logger.logStep(row);
    if (onGen) onGen(row);
  }

  return {
    bestSpec,
    bestScore: Number(bestScore.toFixed(4)),
    bestMetrics,
    totalParams,
    elapsedMs: Math.round(nowMs() - tStart),
    history,
  };
}

function attachChip(baseSpec, chipName, gamma, beta, dials = {}, textPrompt = null, embedding = null) {
  const chips = (baseSpec.chips ?? []).map((c) => ({
    ...c,
    gamma: c.gamma ? Int8Array.from(c.gamma) : undefined,
    beta: c.beta ? Int8Array.from(c.beta) : undefined,
    dials: { ...(c.dials ?? {}) },
  }));
  const chipDials = { ...dials };
  if (textPrompt) chipDials.textPrompt = textPrompt;
  if (embedding) chipDials.embedding = Array.from(embedding);
  const chipObj = { name: chipName, gamma: Int8Array.from(gamma), beta: Int8Array.from(beta), dials: chipDials };
  const idx = chips.findIndex((c) => c.name === chipName);
  if (idx >= 0) chips[idx] = chipObj;
  else chips.push(chipObj);
  return { ...baseSpec, chips };
}

/**
 * Freeze all base model weights (0-bit identical!) and fine-tune ONLY a lightweight FiLM personality chip.
 * Optionally warm-starts (gamma, beta) from a text-aligned embedding (`initGamma`, `initBeta`).
 */
export function trainPersonality({
  baseSpec,
  chipName,
  dials = {},
  initGamma = null,
  initBeta = null,
  textPrompt = null,
  embedding = null,
  evaluate,
  generations = 20,
  popSize = 8,
  sigma = 6.0,
  lr = 5.0,
  seed = 777,
  logger = null,
  backend = 'js',
  stepOffset = 0,
  onGen = null,
}) {
  const filmOps = (baseSpec.ops ?? []).filter((o) => o.op === OP_FILM);
  if (!filmOps.length) throw new Error('trainPersonality requires a model spec with an OP_FILM layer');
  const dim = filmOps.reduce((s, o) => s + o.p0, 0);
  const rng = mulberry32(seed);
  const macsPerFwd = estimateGraphMacs(baseSpec);
  const stage = `personality:${chipName}`;

  const existing = (baseSpec.chips ?? []).find((c) => c.name === chipName);
  const baseConcatG = new Int8Array(dim);
  const baseConcatB = new Int8Array(dim);
  let bo = 0;
  for (const fo of filmOps) {
    if (fo.gamma) baseConcatG.set(fo.gamma, bo);
    if (fo.beta) baseConcatB.set(fo.beta, bo);
    bo += fo.p0;
  }
  const gMaster = Float32Array.from({ length: dim }, (_, i) => initGamma?.[i] ?? existing?.gamma?.[i] ?? baseConcatG[i] ?? 0);
  const bMaster = Float32Array.from({ length: dim }, (_, i) => initBeta?.[i] ?? existing?.beta?.[i] ?? baseConcatB[i] ?? 0);

  const packFilm = (gArr, bArr) => {
    const g = Int8Array.from(gArr, (v) => clamp(Math.round(v), -120, 120));
    const b = Int8Array.from(bArr, (v) => clamp(Math.round(v), -96, 96));
    return attachChip(baseSpec, chipName, g, b, dials, textPrompt, embedding);
  };

  const tStart = nowMs();
  let bestSpec = packFilm(gMaster, bMaster);
  const initEval = unpackEval(evaluate(bestSpec, seed, chipName));
  let bestScore = initEval.score;
  let bestMetrics = initEval.metrics;
  const history = [{
    gen: stepOffset,
    step: stepOffset,
    stage,
    score: Number(bestScore.toFixed(4)),
    bestScore: Number(bestScore.toFixed(4)),
    accepted: true,
    stepMs: 0,
    compute: { evals: 1, episodes: initEval.episodes, forwardPasses: initEval.forwardPasses, macs: initEval.forwardPasses * macsPerFwd, backend },
    metrics: initEval.metrics,
  }];
  if (logger) logger.logStep(history[0]);

  let curSigma = sigma;
  for (let gen = 1; gen <= generations; gen++) {
    const t0 = nowMs();
    const evalSeed = seed + gen * 977;
    const gNoises = [];
    const bNoises = [];
    const rewards = new Float64Array(popSize * 2);
    let genEpisodes = 0;
    let genFwd = 0;

    for (let k = 0; k < popSize; k++) {
      const gn = new Float32Array(dim);
      const bn = new Float32Array(dim);
      for (let i = 0; i < dim; i++) {
        gn[i] = gaussian(rng);
        bn[i] = gaussian(rng);
      }
      gNoises.push(gn);
      bNoises.push(bn);

      const gPos = Float32Array.from(gMaster, (v, i) => v + curSigma * gn[i]);
      const bPos = Float32Array.from(bMaster, (v, i) => v + curSigma * 0.65 * bn[i]);
      const gNeg = Float32Array.from(gMaster, (v, i) => v - curSigma * gn[i]);
      const bNeg = Float32Array.from(bMaster, (v, i) => v - curSigma * 0.65 * bn[i]);

      const rPos = unpackEval(evaluate(packFilm(gPos, bPos), evalSeed, chipName));
      const rNeg = unpackEval(evaluate(packFilm(gNeg, bNeg), evalSeed, chipName));
      rewards[k * 2] = rPos.score;
      rewards[k * 2 + 1] = rNeg.score;
      genEpisodes += rPos.episodes + rNeg.episodes;
      genFwd += rPos.forwardPasses + rNeg.forwardPasses;
    }

    let mean = 0;
    for (let i = 0; i < rewards.length; i++) mean += rewards[i];
    mean /= rewards.length;
    let varSum = 0;
    for (let i = 0; i < rewards.length; i++) varSum += (rewards[i] - mean) ** 2;
    const rawStd = Math.sqrt(varSum / rewards.length);
    const std = rawStd || 1;

    // Plateau escape: widen exploration noise if all candidates tie identically
    if (rawStd < 1e-5) curSigma = Math.min(42, curSigma * 1.4);
    else curSigma = Math.max(sigma, curSigma * 0.9);

    const coeff = lr / popSize;
    for (let i = 0; i < dim; i++) {
      let gg = 0;
      let bg = 0;
      for (let k = 0; k < popSize; k++) {
        const diff = (rewards[k * 2] - rewards[k * 2 + 1]) / std;
        gg += diff * gNoises[k][i];
        bg += diff * bNoises[k][i];
      }
      gMaster[i] = clamp(gMaster[i] + coeff * gg, -120, 120);
      bMaster[i] = clamp(bMaster[i] + coeff * 0.65 * bg, -96, 96);
    }

    const candSpec = packFilm(gMaster, bMaster);
    const candEval = unpackEval(evaluate(candSpec, evalSeed, chipName));
    const baseEval = unpackEval(evaluate(bestSpec, evalSeed, chipName));
    genEpisodes += candEval.episodes + baseEval.episodes;
    genFwd += candEval.forwardPasses + baseEval.forwardPasses;

    const accepted = candEval.score >= baseEval.score;
    if (accepted) {
      bestSpec = candSpec;
      bestScore = candEval.score;
      bestMetrics = candEval.metrics;
    }

    const stepMs = nowMs() - t0;
    const row = {
      gen: stepOffset + gen,
      step: stepOffset + gen,
      stage,
      score: Number(candEval.score.toFixed(4)),
      bestScore: Number(bestScore.toFixed(4)),
      accepted,
      stepMs: Number(stepMs.toFixed(2)),
      compute: {
        evals: popSize * 2 + 2,
        episodes: genEpisodes,
        forwardPasses: genFwd,
        macs: genFwd * macsPerFwd,
        backend,
      },
      metrics: {
        ...candEval.metrics,
        popMean: Number(mean.toFixed(4)),
        popStd: Number(std.toFixed(4)),
      },
    };
    history.push(row);
    if (logger) logger.logStep(row);
    if (onGen) onGen(row);
  }

  const chip = bestSpec.chips.find((c) => c.name === chipName);
  return {
    bestSpec,
    chip,
    chipBytes: dim * 2,
    bestScore: Number(bestScore.toFixed(4)),
    bestMetrics,
    totalParams: dim * 2,
    elapsedMs: Math.round(nowMs() - tStart),
    history,
  };
}

/**
 * Two-stage human-data alignment pipeline:
 *   Stage 1: Behavioral Cloning (`trainBC`) warm-start on human demonstrations.
 *   Stage 2: ES fine-tuning optimizing `taskScore + humanWeight * humanAcc`.
 */
export function alignWithHumanData({
  baseSpec,
  humanDataset,
  valDataset = null,
  evaluate,
  humanWeight = 1.5,
  bcEpochs = 16,
  bcLr = 0.015,
  esGenerations = 16,
  esPopSize = 8,
  esSigma = 0.09,
  esLr = 0.06,
  wasmModule = null,
  seed = 42,
  logger = null,
  onStep = null,
}) {
  const valSet = valDataset && valDataset.length ? valDataset : humanDataset;
  const bcRes = trainBC({
    baseSpec,
    dataset: humanDataset,
    valDataset: valSet,
    epochs: bcEpochs,
    lr: bcLr,
    wasmModule,
    seed,
    stage: 'align-bc',
    logger,
    onStep,
  });

  const esRes = trainES({
    baseSpec: bcRes.bestSpec,
    generations: esGenerations,
    popSize: esPopSize,
    sigma: esSigma,
    lr: esLr,
    seed: seed + 500,
    stage: 'align-es',
    logger,
    onGen: onStep,
    evaluate: (spec, evalSeed) => {
      const task = unpackEval(evaluate(spec, evalSeed));
      const bot = MicroBot.load(spec, { wasmModule });
      const h = evaluateDataset(bot, valSet);
      return {
        score: task.score + humanWeight * h.acc,
        episodes: task.episodes,
        forwardPasses: task.forwardPasses + h.forwardPasses,
        metrics: {
          ...task.metrics,
          taskScore: Number(task.score.toFixed(4)),
          humanAlign: h.acc,
          humanLoss: h.loss,
          entropy: h.entropy,
        },
      };
    },
  });

  return {
    bestSpec: esRes.bestSpec,
    bestScore: esRes.bestScore,
    bestMetrics: esRes.bestMetrics,
    bcHistory: bcRes.history,
    esHistory: esRes.history,
    history: [...bcRes.history, ...esRes.history],
  };
}
