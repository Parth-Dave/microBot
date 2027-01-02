// Game-agnostic 3-function agent contract wrapper with Fun Dials & 128-byte Fast-Weights.
import { OP_FAST_APPLY } from './pack.js';

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function rand() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function softmaxSample(scores, temperature = 0.5, rng = Math.random) {
  const n = scores.length;
  if (n === 0) return -1;
  if (n === 1) return 0;
  if (temperature <= 1e-4) {
    let best = 0;
    for (let i = 1; i < n; i++) if (scores[i] > scores[best]) best = i;
    return best;
  }
  let maxS = -Infinity;
  for (let i = 0; i < n; i++) if (scores[i] > maxS) maxS = scores[i];
  const exps = new Float64Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(Math.max(-30, (scores[i] - maxS) / temperature));
    exps[i] = e;
    sum += e;
  }
  let r = rng() * sum;
  for (let i = 0; i < n; i++) {
    r -= exps[i];
    if (r <= 0) return i;
  }
  return n - 1;
}

/**
 * Create a deterministic game-agnostic AI agent from a MicroBot model and a 3-function adapter.
 * adapter:
 *   observe(state)                     -> { inputs, extraWrites?, fastFeat? }
 *   propose(state)                     -> Array<candidateAction>
 *   score(logits, candidate, idx)      -> number (optional; defaults to logits[idx] ?? 0)
 *   simulate?(state, action, oppPred)  -> number (optional engine rollout score)
 *   extractOutcome?(state, outcome)    -> { featI8, errI8 } | null
 */
export function createAgent({ model, opponentModel = null, adapter, dials = {} }) {
  const cfg = {
    searchK: Math.max(1, dials.searchK ?? 1),
    temperature: dials.temperature ?? 0.35,
    adaptRate: dials.adaptRate ?? 1, // 0 = frozen, 1 = normal, 2 = fast
    lrShift: dials.lrShift ?? 7,
    decayQ8: dials.decayQ8 ?? 250,
    chip: dials.chip ?? null,
    seed: dials.seed ?? 1,
    repeatPenalty: dials.repeatPenalty ?? 0,
    reactionMs: Math.max(0, dials.reactionMs ?? 0),
    observationCutoff: Math.min(1, Math.max(0, dials.observationCutoff ?? 1.0)),
    clearOutput: dials.clearOutput ?? (model.ops?.[model.ops.length - 1]?.op === OP_FAST_APPLY),
  };
  let rng = mulberry32(cfg.seed);
  const recent = [];

  if (cfg.chip !== null && cfg.chip !== undefined) model.useChip(cfg.chip);

  function decide(state) {
    const obs = adapter.observe(state, {
      reactionMs: cfg.reactionMs,
      observationCutoff: cfg.observationCutoff,
    });
    const candidates = adapter.propose(state);
    if (!candidates.length) return null;

    const logits = model.run({
      inputs: obs.inputs,
      extraWrites: obs.extraWrites,
      chip: cfg.chip,
      clearOutput: cfg.clearOutput,
    });

    const priorScores = new Float64Array(candidates.length);
    for (let i = 0; i < candidates.length; i++) {
      const base = adapter.score ? adapter.score(logits, candidates[i], i, state) : (logits?.[i] ?? 0);
      const id = candidates[i]?.id ?? i;
      const reps = cfg.repeatPenalty > 0 ? recent.filter((r) => r === id).length : 0;
      priorScores[i] = base - reps * cfg.repeatPenalty;
    }

    let chosenIdx = 0;
    if (cfg.searchK > 1 && adapter.simulate) {
      const order = Array.from({ length: candidates.length }, (_, i) => i)
        .sort((a, b) => priorScores[b] - priorScores[a])
        .slice(0, Math.min(cfg.searchK, candidates.length));
      const oppPred = opponentModel
        ? opponentModel.run({ inputs: obs.oppInputs ?? obs.inputs, extraWrites: obs.oppExtraWrites })
        : null;
      const rollScores = new Float64Array(order.length);
      for (let j = 0; j < order.length; j++) {
        const idx = order[j];
        rollScores[j] = adapter.simulate(state, candidates[idx], oppPred, priorScores[idx]);
      }
      chosenIdx = order[softmaxSample(rollScores, cfg.temperature, rng)];
    } else {
      chosenIdx = softmaxSample(priorScores, cfg.temperature, rng);
    }

    const chosen = candidates[chosenIdx];
    recent.push(chosen?.id ?? chosenIdx);
    if (recent.length > 6) recent.shift();
    return chosen;
  }

  function observeOutcome(state, outcome) {
    if (cfg.adaptRate <= 0 || !adapter.extractOutcome) return false;
    const target = opponentModel ?? model;
    const pair = adapter.extractOutcome(state, outcome);
    if (!pair) return false;
    const shift = Math.max(4, cfg.lrShift - (cfg.adaptRate >= 2 ? 1 : 0));
    target.adaptFast(pair.featI8, pair.errI8, { lrShift: shift, decayQ8: cfg.decayQ8 });
    return true;
  }

  function reset(seed = cfg.seed) {
    rng = mulberry32(seed);
    recent.length = 0;
    for (const bot of [model, opponentModel]) {
      bot?.resetFast();
      bot?.resetMemory?.();
    }
  }

  return {
    decide,
    observeOutcome,
    reset,
    exportMind: () => (opponentModel ?? model).exportMind(),
    importMind: (tok) => (opponentModel ?? model).importMind(tok),
    setDials: (next) => {
      Object.assign(cfg, next);
      if (Object.prototype.hasOwnProperty.call(next ?? {}, 'chip')) {
        model.useChip(cfg.chip);
      }
    },
    getDials: () => ({ ...cfg }),
  };
}
