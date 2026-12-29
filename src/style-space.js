// Learned, game-agnostic Style Translator (z -> FiLM gamma/beta).
// Zero hardcoded game words: every style axis comes directly from the game's own scoreboard `metricDefs`.
// Persists cleanly inside `.mbot` v1 `spec.meta.styleTranslator` (~300-800 B quantized Int8).
import { mulberry32 } from './agent.js';
import { OP_FILM, quantizeInt8 } from './pack.js';
import { MicroBot } from './runtime.js';
import { backwardDiff, createDiffState, forwardDiff, materializeDiffSpec } from './train-bc.js';

const nowMs = () => (globalThis.performance?.now ? globalThis.performance.now() : Date.now());
const NEGATORS = new Set(['not', 'no', 'never', 'avoid', 'without', 'zero', 'less', 'low', 'minimize', 'prevent', 'stop']);
const HIGH_WORDS = new Set(['high', 'more', 'max', 'maximize', 'very', 'extra', 'heavy', 'boost', 'focus', 'strong', 'lots']);
const LOW_WORDS = new Set(['low', 'less', 'min', 'minimize', 'few', 'zero', 'avoid', 'minimal', 'reduced', 'no']);

function clamp(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

function gaussian(rng) {
  const u = Math.max(1e-7, rng());
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function softmaxFloat(arr) {
  const n = arr.length;
  let mx = -Infinity;
  for (let i = 0; i < n; i++) if (arr[i] > mx) mx = arr[i];
  const exps = new Float32Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(clamp(arr[i] - mx, -30, 0));
    exps[i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 1 / n;
  for (let i = 0; i < n; i++) exps[i] *= inv;
  return exps;
}

function tokenize(text) {
  return String(text ?? '')
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, ' ')
    .split(/\s+/)
    .filter(Boolean);
}

function cosine(a, b) {
  let dot = 0;
  let na = 0;
  let nb = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return na > 0 && nb > 0 ? dot / (Math.sqrt(na) * Math.sqrt(nb)) : 0;
}

/**
 * Normalize a list of game metric definition objects into canonical array form:
 * [{ key, label, desc, keywords, higherIsBetter, mean, std }]
 */
function normalizeMetricDefs(metricDefs = []) {
  if (Array.isArray(metricDefs)) {
    return metricDefs.map((d) => ({
      key: d.key,
      label: d.label ?? d.key,
      desc: d.desc ?? d.label ?? d.key,
      keywords: Array.isArray(d.keywords) ? d.keywords.map((w) => String(w).toLowerCase()) : [],
      higherIsBetter: d.higherIsBetter ?? true,
      mean: Number.isFinite(d.mean) ? d.mean : 0,
      std: Number.isFinite(d.std) && d.std > 1e-6 ? d.std : 1,
    }));
  }
  return Object.entries(metricDefs).map(([key, d]) => ({
    key,
    label: d?.label ?? key,
    desc: d?.desc ?? d?.label ?? key,
    keywords: Array.isArray(d?.keywords) ? d.keywords.map((w) => String(w).toLowerCase()) : [],
    higherIsBetter: d?.higherIsBetter ?? true,
    mean: Number.isFinite(d?.mean) ? d.mean : 0,
    std: Number.isFinite(d?.std) && d.std > 1e-6 ? d.std : 1,
  }));
}

/**
 * Compute mean/std statistics across recorded episodes for a game's own scoreboard metrics.
 * Returns { defs, encode(metrics) -> Float32Array, decode(z) -> Record<string, number> }.
 */
export function normalizeMetricStats(episodesMetrics = [], metricDefs = []) {
  const defs = normalizeMetricDefs(metricDefs);
  const stats = defs.map((d) => {
    const vals = [];
    for (let i = 0; i < episodesMetrics.length; i++) {
      const v = episodesMetrics[i]?.[d.key];
      if (typeof v === 'number' && Number.isFinite(v)) vals.push(v);
    }
    if (!vals.length) return { ...d, mean: d.mean, std: d.std };
    const mean = vals.reduce((s, v) => s + v, 0) / vals.length;
    const variance = vals.reduce((s, v) => s + (v - mean) * (v - mean), 0) / vals.length;
    const std = Math.sqrt(variance) || 1;
    return { ...d, mean, std };
  });

  function encode(metrics = {}) {
    const z = new Float32Array(stats.length);
    for (let i = 0; i < stats.length; i++) {
      const s = stats[i];
      const v = metrics[s.key];
      if (typeof v === 'number' && Number.isFinite(v)) {
        z[i] = clamp(Math.tanh(((v - s.mean) / s.std) * 0.75), -1, 1);
      }
    }
    return z;
  }

  function decode(z) {
    const out = {};
    for (let i = 0; i < stats.length; i++) {
      const s = stats[i];
      out[s.key] = s.mean + (z[i] ?? 0) * s.std;
    }
    return out;
  }

  return { defs: stats, encode, decode };
}

/**
 * Map plain English directly onto the GAME'S OWN `metricDefs` dimensions (zero hardcoded game vocabulary!).
 * Matches prompt tokens against each metric's own `key`, `label`, `desc`, and optional `keywords`
 * (with a 2-token negation window), or uses an optional external `embedder(text) -> Float32Array`.
 */
export function promptToStyleVector(prompt, metricDefs = [], { embedder = null } = {}) {
  const defs = normalizeMetricDefs(metricDefs);
  const z = new Float32Array(defs.length);
  const matched = [];
  if (!defs.length) return { z, byKey: {}, matched };

  if (typeof embedder === 'function') {
    const pVec = embedder(String(prompt ?? ''));
    for (let i = 0; i < defs.length; i++) {
      const d = defs[i];
      const aVec = embedder(`${d.label}. ${d.desc}. ${d.keywords.join(' ')}`);
      z[i] = clamp(cosine(pVec, aVec) * 2, -1, 1);
    }
  } else {
    const tokens = tokenize(prompt);
    const axisTerms = defs.map((d) => {
      const terms = new Set([
        ...tokenize(d.key.replace(/([a-z])([A-Z])/g, '$1 $2')),
        ...tokenize(d.label),
        ...tokenize(d.desc),
        ...d.keywords.flatMap((kw) => tokenize(kw)),
      ]);
      terms.delete('the'); terms.delete('and'); terms.delete('for'); terms.delete('per');
      return terms;
    });

    const raw = new Float32Array(defs.length);
    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      if (tok.length < 2) continue;
      let sign = 1;
      for (let back = 1; back <= 2; back++) {
        const prev = tokens[i - back];
        if (!prev) continue;
        if (NEGATORS.has(prev) || LOW_WORDS.has(prev)) { sign = -1; break; }
        if (HIGH_WORDS.has(prev)) { sign = 1.25; }
      }
      for (let a = 0; a < defs.length; a++) {
        if (axisTerms[a].has(tok)) {
          raw[a] += 0.7 * sign;
          matched.push(`${sign >= 0 ? '+' : '-'}${tok}(${defs[a].key})`);
        }
      }
    }
    for (let a = 0; a < defs.length; a++) {
      z[a] = clamp(Math.tanh(raw[a]), -1, 1);
    }
  }

  const byKey = {};
  for (let i = 0; i < defs.length; i++) byKey[defs[i].key] = Number(z[i].toFixed(4));
  return { z, byKey, matched: [...new Set(matched)] };
}

function packTranslator(wGammaF, wBetaF, bGammaF, bBetaF, styleDim, hiddenDim, defs, mode) {
  const wg = quantizeInt8(wGammaF);
  const wb = quantizeInt8(wBetaF);
  const bg = quantizeInt8(bGammaF);
  const bb = quantizeInt8(bBetaF);
  return {
    version: 1,
    mode,
    styleDim,
    hiddenDim,
    metricDefs: defs.map(({ key, label, desc, keywords, higherIsBetter, mean, std }) => ({
      key, label, desc, keywords, higherIsBetter, mean, std,
    })),
    wGammaScale: Number(wg.scale.toFixed(6)),
    wBetaScale: Number(wb.scale.toFixed(6)),
    bGammaScale: Number(bg.scale.toFixed(6)),
    bBetaScale: Number(bb.scale.toFixed(6)),
    wGamma: Array.from(wg.q),
    wBeta: Array.from(wb.q),
    bGamma: Array.from(bg.q),
    bBeta: Array.from(bb.q),
  };
}

/**
 * Project a normalized style vector `z` through a learned StyleTranslator into FiLM `{ gamma, beta }` Int8 arrays.
 */
export function projectStyleToFilm(translator, z) {
  if (!translator || !translator.wGamma || !translator.wBeta) {
    throw new Error('Missing or invalid styleTranslator object');
  }
  const styleDim = translator.styleDim;
  const hiddenDim = translator.hiddenDim;
  const gamma = new Int8Array(hiddenDim);
  const beta = new Int8Array(hiddenDim);
  const wgs = translator.wGammaScale ?? 1;
  const wbs = translator.wBetaScale ?? 1;
  const bgs = translator.bGammaScale ?? 1;
  const bbs = translator.bBetaScale ?? 1;

  for (let j = 0; j < hiddenDim; j++) {
    let g = (translator.bGamma?.[j] ?? 0) * bgs;
    let b = (translator.bBeta?.[j] ?? 0) * bbs;
    for (let d = 0; d < styleDim; d++) {
      const zv = d < z.length ? z[d] : 0;
      g += (translator.wGamma[d * hiddenDim + j] ?? 0) * wgs * zv;
      b += (translator.wBeta[d * hiddenDim + j] ?? 0) * wbs * zv;
    }
    gamma[j] = clamp(Math.round(g), -120, 120);
    beta[j] = clamp(Math.round(b), -96, 96);
  }
  return { gamma, beta };
}

/**
 * Apply a style vector `z` (array, Float32Array, or `{ key: value }` map) to a live MicroBot model
 * using its embedded `meta.styleTranslator` (or an explicit `translator`).
 */
export function applyStyleVector(modelOrSpec, zOrObj, translatorOverride = null) {
  const meta = modelOrSpec?.meta ?? modelOrSpec?.spec?.meta ?? {};
  const translator = translatorOverride ?? meta.styleTranslator;
  if (!translator) throw new Error('Model has no embedded meta.styleTranslator; run trainStyleTranslator() first');

  let z;
  if (ArrayBuffer.isView(zOrObj) || Array.isArray(zOrObj)) {
    z = Float32Array.from(zOrObj, (v) => clamp(Number(v) || 0, -1, 1));
  } else if (zOrObj && typeof zOrObj === 'object') {
    const defs = translator.metricDefs ?? [];
    z = new Float32Array(translator.styleDim);
    for (let i = 0; i < defs.length; i++) {
      if (zOrObj[defs[i].key] !== undefined) z[i] = clamp(Number(zOrObj[defs[i].key]) || 0, -1, 1);
    }
  } else {
    z = new Float32Array(translator.styleDim);
  }

  const film = projectStyleToFilm(translator, z);
  if (typeof modelOrSpec?.useChip === 'function') {
    modelOrSpec.useChip(film);
  }
  return film;
}

/**
 * Train a shared, game-agnostic StyleTranslator (`z -> FiLM gamma/beta`) directly from:
 *   - `mode: 'hindsight'` (supervised replays where each sample carries `styleZ`, learned via exact Adam backprop!)
 *   - `mode: 'multigoal'` (ES over random target style vectors `z` scored by `evaluateEpisode`)
 *
 * Embeds the compact quantized translator in `spec.meta.styleTranslator` so `.mbot` v1 stays 100% compatible.
 */
export function trainStyleTranslator({
  baseSpec,
  metricDefs,
  mode = 'hindsight',
  dataset = [],
  evaluateEpisode = null,
  lossType = 'ce',
  logitScale = 16,
  outputScale = 1,
  epochs = 20,
  batchSize = 24,
  generations = 18,
  popSize = 8,
  lr = 0.08,
  sigma = 4.0,
  freezeBase = true,
  wasmModule = null,
  seed = 77,
  logger = null,
}) {
  const filmOp = (baseSpec.ops ?? []).find((o) => o.op === OP_FILM);
  if (!filmOp) throw new Error('trainStyleTranslator requires a model spec with an OP_FILM layer');

  const defs = normalizeMetricDefs(metricDefs);
  const styleDim = defs.length;
  const hiddenDim = filmOp.p0;
  if (styleDim <= 0) throw new Error('trainStyleTranslator requires at least 1 metricDef');

  const rng = mulberry32(seed);
  const wLen = styleDim * hiddenDim;
  const wGamma = new Float32Array(wLen);
  const wBeta = new Float32Array(wLen);
  const bGamma = new Float32Array(hiddenDim);
  const bBeta = new Float32Array(hiddenDim);

  // Small deterministic symmetry-breaking init
  const initScaleG = 14 / Math.sqrt(Math.max(1, styleDim));
  const initScaleB = 6 / Math.sqrt(Math.max(1, styleDim));
  for (let i = 0; i < wLen; i++) {
    wGamma[i] = (rng() * 2 - 1) * initScaleG;
    wBeta[i] = (rng() * 2 - 1) * initScaleB;
  }

  const tStart = nowMs();
  const history = [];

  if (mode === 'hindsight') {
    if (!dataset.length) throw new Error('hindsight mode requires a non-empty dataset with styleZ per sample');
    const diffState = createDiffState(baseSpec, { freezeBase });
    if (!freezeBase) {
      // Sync quant cache
      materializeDiffSpec(baseSpec, diffState);
    } else {
      // Populate wQuant from baseSpec
      for (const p of diffState.params) {
        if (!p.wQuant) continue;
        const op = baseSpec.ops[p.opIndex];
        for (let i = 0; i < op.weights.length; i++) p.wQuant[i] = p.ternary ? op.weights[i] : op.weights[i] / 127;
      }
    }

    const outDim = baseSpec.meta?.outputDim ?? 1;
    const dLogits = new Float32Array(outDim);
    const gmW = new Float32Array(wLen), gvW = new Float32Array(wLen), ggW = new Float32Array(wLen);
    const gmB = new Float32Array(wLen), gvB = new Float32Array(wLen), ggB = new Float32Array(wLen);
    const bmg = new Float32Array(hiddenDim), bvg = new Float32Array(hiddenDim), bgg = new Float32Array(hiddenDim);
    const bmb = new Float32Array(hiddenDim), bvb = new Float32Array(hiddenDim), bgb = new Float32Array(hiddenDim);
    const idxOrder = Array.from({ length: dataset.length }, (_, i) => i);
    const gammaF = new Float32Array(hiddenDim);
    const betaF = new Float32Array(hiddenDim);

    let adamStep = 0;
    let bestLoss = Infinity;
    let bestWeights = null;

    const applyAdam = (arr, m, v, g, step, rate, invB, clip) => {
      const b1 = 0.9, b2 = 0.999, eps = 1e-8;
      const b1c = 1 - Math.pow(b1, step);
      const b2c = 1 - Math.pow(b2, step);
      for (let i = 0; i < arr.length; i++) {
        const gi = g[i] * invB;
        m[i] = b1 * m[i] + (1 - b1) * gi;
        v[i] = b2 * v[i] + (1 - b2) * gi * gi;
        arr[i] = clamp(arr[i] - rate * ((m[i] / b1c) / (Math.sqrt(v[i] / b2c) + eps)), -clip, clip);
      }
    };

    for (let ep = 1; ep <= epochs; ep++) {
      const t0 = nowMs();
      for (let i = idxOrder.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        const tmp = idxOrder[i]; idxOrder[i] = idxOrder[j]; idxOrder[j] = tmp;
      }

      let lossSum = 0;
      let correct = 0;
      let wSum = 0;

      for (let start = 0; start < idxOrder.length; start += batchSize) {
        const end = Math.min(idxOrder.length, start + batchSize);
        ggW.fill(0); ggB.fill(0); bgg.fill(0); bgb.fill(0);
        let bCount = 0;

        for (let bi = start; bi < end; bi++) {
          const item = dataset[idxOrder[bi]];
          const z = item.styleZ;
          if (!z) continue;
          const wt = item.weight ?? 1;
          bCount += wt;
          wSum += wt;

          for (let j = 0; j < hiddenDim; j++) {
            let g = bGamma[j];
            let b = bBeta[j];
            for (let d = 0; d < styleDim; d++) {
              const zv = z[d] ?? 0;
              g += wGamma[d * hiddenDim + j] * zv;
              b += wBeta[d * hiddenDim + j] * zv;
            }
            gammaF[j] = clamp(g, -120, 120);
            betaF[j] = clamp(b, -96, 96);
          }

          const { logits, tape } = forwardDiff(baseSpec, diffState, {
            ...item,
            filmOverride: { gamma: gammaF, beta: betaF },
          });

          if (lossType === 'mse' && item.targetValues) {
            const invS = 1 / (outputScale || 1);
            let mse = 0;
            for (let j = 0; j < outDim; j++) {
              const diff = logits[j] * invS - (item.targetValues[j] ?? 0);
              mse += diff * diff;
              dLogits[j] = ((2 * diff * invS) / outDim) * wt;
            }
            lossSum += (mse / outDim) * wt;
          } else {
            const scaled = new Float32Array(outDim);
            for (let j = 0; j < outDim; j++) scaled[j] = logits[j] / logitScale;
            const probs = softmaxFloat(scaled);
            const target = item.targetAction ?? 0;
            let bestA = 0;
            for (let j = 1; j < outDim; j++) if (probs[j] > probs[bestA]) bestA = j;
            if (bestA === target) correct += wt;
            lossSum += -Math.log(Math.max(1e-7, probs[target] ?? 1e-7)) * wt;
            for (let j = 0; j < outDim; j++) dLogits[j] = ((probs[j] - (j === target ? 1 : 0)) / logitScale) * wt;
          }

          const back = backwardDiff(baseSpec, tape, dLogits, diffState);
          const fg = back?.filmGrads?.[0];
          if (fg) {
            for (let j = 0; j < hiddenDim; j++) {
              const dg = gammaF[j] <= -120 || gammaF[j] >= 120 ? 0 : fg.dGamma[j];
              const db = betaF[j] <= -96 || betaF[j] >= 96 ? 0 : fg.dBeta[j];
              bgg[j] += dg;
              bgb[j] += db;
              for (let d = 0; d < styleDim; d++) {
                const zv = z[d] ?? 0;
                if (zv === 0) continue;
                ggW[d * hiddenDim + j] += dg * zv;
                ggB[d * hiddenDim + j] += db * zv;
              }
            }
          }
        }

        if (bCount > 0) {
          adamStep += 1;
          const invB = 1 / bCount;
          applyAdam(wGamma, gmW, gvW, ggW, adamStep, lr * 18, invB, 110);
          applyAdam(wBeta, gmB, gvB, ggB, adamStep, lr * 10, invB, 80);
          applyAdam(bGamma, bmg, bvg, bgg, adamStep, lr * 10, invB, 80);
          applyAdam(bBeta, bmb, bvb, bgb, adamStep, lr * 6, invB, 64);
        }
      }

      const avgLoss = lossSum / Math.max(1, wSum);
      const acc = correct / Math.max(1, wSum);
      const accepted = avgLoss <= bestLoss;
      if (accepted) {
        bestLoss = avgLoss;
        bestWeights = {
          wGamma: wGamma.slice(), wBeta: wBeta.slice(),
          bGamma: bGamma.slice(), bBeta: bBeta.slice(),
        };
      }
      const row = {
        step: ep,
        stage: 'style-hindsight',
        score: Number((-avgLoss).toFixed(4)),
        bestScore: Number((-bestLoss).toFixed(4)),
        accepted,
        stepMs: Number((nowMs() - t0).toFixed(2)),
        compute: { evals: 1, episodes: dataset.length, forwardPasses: dataset.length, macs: 0, backend: 'js-diff' },
        metrics: { styleLoss: Number(avgLoss.toFixed(4)), ...(lossType === 'ce' ? { styleAcc: Number(acc.toFixed(4)) } : {}) },
      };
      history.push(row);
      if (logger) logger.logStep(row);
    }

    const useW = bestWeights ?? { wGamma, wBeta, bGamma, bBeta };
    const translator = packTranslator(useW.wGamma, useW.wBeta, useW.bGamma, useW.bBeta, styleDim, hiddenDim, defs, 'hindsight');
    const outSpec = { ...baseSpec, meta: { ...(baseSpec.meta ?? {}), styleTranslator: translator } };
    return {
      spec: outSpec,
      translator,
      bestScore: Number((-bestLoss).toFixed(4)),
      elapsedMs: Math.round(nowMs() - tStart),
      history,
    };
  }

  // Multi-goal ES mode: sample extreme/random target style vectors z and optimize (W_gamma, W_beta, b_gamma, b_beta)
  if (typeof evaluateEpisode !== 'function') {
    throw new Error('multigoal mode requires evaluateEpisode(model, z, seed)');
  }
  const bot = MicroBot.load(baseSpec, { wasmModule });
  const totalP = wLen * 2 + hiddenDim * 2;
  const packVec = (wg, wb, bg, bb) => {
    const out = new Float32Array(totalP);
    out.set(wg, 0);
    out.set(wb, wLen);
    out.set(bg, wLen * 2);
    out.set(bb, wLen * 2 + hiddenDim);
    return out;
  };
  const unpackToTranslator = (vec) => packTranslator(
    vec.subarray(0, wLen),
    vec.subarray(wLen, wLen * 2),
    vec.subarray(wLen * 2, wLen * 2 + hiddenDim),
    vec.subarray(wLen * 2 + hiddenDim, totalP),
    styleDim,
    hiddenDim,
    defs,
    'multigoal',
  );

  const theta = packVec(wGamma, wBeta, bGamma, bBeta);
  const evalTranslator = (vec, evalSeed, zList) => {
    const tr = unpackToTranslator(vec);
    let scoreSum = 0;
    for (let zi = 0; zi < zList.length; zi++) {
      const z = zList[zi];
      const film = projectStyleToFilm(tr, z);
      bot.useChip(film);
      const res = evaluateEpisode(bot, z, evalSeed + zi * 97);
      const metrics = res?.metrics ?? {};
      for (let d = 0; d < styleDim; d++) {
        const def = defs[d];
        const mv = metrics[def.key];
        if (typeof mv === 'number' && Number.isFinite(mv)) {
          const normM = (mv - def.mean) / (def.std || 1);
          scoreSum += z[d] * normM;
        }
      }
    }
    return scoreSum / Math.max(1, zList.length * styleDim);
  };

  // Probe goals: +1 and -1 along each metric axis
  const probeGoals = [];
  for (let d = 0; d < styleDim; d++) {
    const pos = new Float32Array(styleDim); pos[d] = 1;
    const neg = new Float32Array(styleDim); neg[d] = -1;
    probeGoals.push(pos, neg);
  }

  let bestVec = theta.slice();
  let bestScore = evalTranslator(bestVec, seed, probeGoals);

  for (let gen = 1; gen <= generations; gen++) {
    const t0 = nowMs();
    const evalSeed = seed + gen * 1009;
    const noises = [];
    const rewards = new Float64Array(popSize * 2);

    for (let k = 0; k < popSize; k++) {
      const eps = new Float32Array(totalP);
      for (let i = 0; i < totalP; i++) eps[i] = gaussian(rng);
      noises.push(eps);
      const pos = new Float32Array(totalP);
      const neg = new Float32Array(totalP);
      for (let i = 0; i < totalP; i++) {
        pos[i] = clamp(theta[i] + sigma * eps[i], -110, 110);
        neg[i] = clamp(theta[i] - sigma * eps[i], -110, 110);
      }
      rewards[k * 2] = evalTranslator(pos, evalSeed, probeGoals);
      rewards[k * 2 + 1] = evalTranslator(neg, evalSeed, probeGoals);
    }

    let mean = 0;
    for (let i = 0; i < rewards.length; i++) mean += rewards[i];
    mean /= rewards.length;
    let varS = 0;
    for (let i = 0; i < rewards.length; i++) varS += (rewards[i] - mean) ** 2;
    const std = Math.sqrt(varS / rewards.length);

    if (std > 1e-6) {
      const coeff = (lr * 25) / (popSize * sigma);
      for (let i = 0; i < totalP; i++) {
        let grad = 0;
        for (let k = 0; k < popSize; k++) {
          grad += ((rewards[k * 2] - rewards[k * 2 + 1]) / std) * noises[k][i];
        }
        theta[i] = clamp(theta[i] + coeff * grad, -110, 110);
      }
    }

    const candScore = evalTranslator(theta, seed, probeGoals);
    const accepted = candScore >= bestScore;
    if (accepted) {
      bestScore = candScore;
      bestVec = theta.slice();
    }
    const row = {
      step: gen,
      stage: 'style-multigoal',
      score: Number(candScore.toFixed(4)),
      bestScore: Number(bestScore.toFixed(4)),
      accepted,
      stepMs: Number((nowMs() - t0).toFixed(2)),
      compute: { evals: popSize * 2 + 1, episodes: (popSize * 2 + 1) * probeGoals.length, forwardPasses: 0, macs: 0, backend: bot.backend },
      metrics: { alignmentScore: Number(candScore.toFixed(4)), popStd: Number(std.toFixed(4)) },
    };
    history.push(row);
    if (logger) logger.logStep(row);
  }

  const translator = unpackToTranslator(bestVec);
  const outSpec = { ...baseSpec, meta: { ...(baseSpec.meta ?? {}), styleTranslator: translator } };
  return {
    spec: outSpec,
    translator,
    bestScore: Number(bestScore.toFixed(4)),
    elapsedMs: Math.round(nowMs() - tStart),
    history,
  };
}

/**
 * Zero-shot verification test: sweeps +1 vs -1 on each metric axis through the LEARNED
 * StyleTranslator (zero retraining!) and checks how much gameplay actually shifts.
 */
export function evaluateZeroShotStyle({
  spec,
  metricDefs = null,
  evaluateEpisode,
  wasmModule = null,
  seed = 505,
}) {
  const translator = spec?.meta?.styleTranslator;
  if (!translator) throw new Error('evaluateZeroShotStyle requires spec.meta.styleTranslator');
  const defs = normalizeMetricDefs(metricDefs ?? translator.metricDefs ?? []);
  const bot = MicroBot.load(spec, { wasmModule });
  const axes = [];
  let gainSum = 0;

  for (let d = 0; d < defs.length; d++) {
    const def = defs[d];
    const zPos = new Float32Array(translator.styleDim); zPos[d] = 1;
    const zNeg = new Float32Array(translator.styleDim); zNeg[d] = -1;

    bot.useChip(projectStyleToFilm(translator, zPos));
    const rPos = evaluateEpisode(bot, zPos, seed + d * 17);
    const vPos = rPos?.metrics?.[def.key] ?? 0;

    bot.useChip(projectStyleToFilm(translator, zNeg));
    const rNeg = evaluateEpisode(bot, zNeg, seed + d * 17);
    const vNeg = rNeg?.metrics?.[def.key] ?? 0;

    const delta = vPos - vNeg;
    const normDelta = delta / (def.std || 1);
    gainSum += normDelta;
    axes.push({
      key: def.key,
      label: def.label,
      valNeg: Number(vNeg.toFixed(4)),
      valPos: Number(vPos.toFixed(4)),
      delta: Number(delta.toFixed(4)),
      normDelta: Number(normDelta.toFixed(4)),
      aligned: delta > 0,
    });
  }

  return {
    axes,
    avgControlGain: Number((gainSum / Math.max(1, axes.length)).toFixed(4)),
    alignedAxes: axes.filter((a) => a.aligned).length,
    totalAxes: axes.length,
  };
}
