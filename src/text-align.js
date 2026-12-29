// Text-to-Embedding & Text-to-Personality alignment for microbot.
// Zero-dependency deterministic semantic encoder that maps plain-English descriptions
// (e.g. "aggressive late-braker, bold corner entry, avoid crashes") directly into:
//   1. An aligned Int8 trait embedding vector
//   2. Initial FiLM (gamma, beta) weights
//   3. Fun Dials (temperature, searchK, repeatPenalty, adaptRate, reactionMs)
//   4. Linear reward-shaping weights over game-engine KPIs
import { mulberry32 } from './agent.js';
import { OP_FILM } from './pack.js';
import { evaluateDataset } from './train-bc.js';
import { trainPersonality } from './train-es.js';
import { MicroBot } from './runtime.js';

function clamp(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

const NEGATORS = new Set(['not', 'no', 'never', 'avoid', 'without', 'zero', 'less', 'low', 'minimize', 'prevent']);

/**
 * Default interpretable behavioral trait space shared across games.
 * Games can extend or override axes via `defineTraitSpace()`.
 */
export const DEFAULT_TRAIT_SPACE = {
  aggression: {
    pos: ['aggressive', 'aggro', 'bold', 'attack', 'attacking', 'fearless', 'fast', 'push', 'rush', 'rusher', 'slugger', 'power', 'hit', 'hitter', 'loft', 'lofted', 'six', 'damage', 'kill', 'melee', 'frontline', 'late-braker', 'overtake', 'risky'],
    neg: ['passive', 'timid', 'calm', 'gentle', 'slow', 'safe', 'cautious', 'defensive', 'anchor'],
    desc: 'Aggressive, bold, high-tempo, risk-taking play style focused on scoring or fast wins.',
  },
  caution: {
    pos: ['defensive', 'safe', 'cautious', 'conservative', 'patient', 'smooth', 'clean', 'careful', 'survive', 'survival', 'fortress', 'anchor', 'ground', 'grounded', 'cover', 'protect', 'zero', 'low-risk', 'steady', 'control', 'reliable'],
    neg: ['reckless', 'wild', 'risky', 'crash', 'crashes', 'wicket', 'wickets', 'yolo', 'greedy'],
    desc: 'Patient, safe, low-risk play style protecting survival, cover, or clean lines.',
  },
  creativity: {
    pos: ['creative', 'stylish', 'flashy', 'drifter', 'drift', 'slip', 'trickster', 'unpredictable', 'varied', 'variety', 'flanker', 'flank', 'mobile', 'agile', 'clever', 'angles', 'chaotic', 'wild', 'mix'],
    neg: ['rigid', 'repetitive', 'linear', 'strict', 'robotic', 'boring', 'straight'],
    desc: 'Stylish, unpredictable, high-variety play style exploring creative lines and angles.',
  },
  adaptation: {
    pos: ['adaptive', 'adapt', 'smart', 'clever', 'read', 'reader', 'counter', 'finisher', 'tactical', 'balanced', 'reactive', 'learn', 'learning', 'observe'],
    neg: ['stubborn', 'static', 'blind', 'fixed', 'ignorant'],
    desc: 'Adaptive tactical play style that reads opponent patterns and adjusts live.',
  },
  humanLike: {
    pos: ['human', 'realistic', 'natural', 'authentic', 'organic', 'fair', 'imperfect', 'relatable', 'believable'],
    neg: ['godbot', 'superhuman', 'perfect', 'robot', 'machine', 'aimbot'],
    desc: 'Natural human-like timing, pacing, and decision balance.',
  },
  speed: {
    pos: ['speed', 'fast', 'quick', 'rapid', 'braker', 'sprint', 'turbo', 'pace', 'tempo', 'blitz', 'rush'],
    neg: ['slow', 'deliberate', 'methodical', 'crawl', 'brake'],
    desc: 'High speed and fast pace preference.',
  },
};

export function defineTraitSpace(customAxes = {}, { includeDefaults = true } = {}) {
  const base = includeDefaults ? { ...DEFAULT_TRAIT_SPACE } : {};
  for (const [k, v] of Object.entries(customAxes)) {
    base[k] = {
      pos: v.pos ?? [],
      neg: v.neg ?? [],
      desc: v.desc ?? k,
    };
  }
  return base;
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
 * Deterministically encode a plain-English personality prompt into an aligned trait embedding.
 * Handles simple negations within a 2-token window (e.g. "avoid crashes", "not aggressive").
 * Optionally accepts an external `embedder(text) -> Float32Array` for neural text embeddings.
 */
export function embedText(prompt, { traitSpace = DEFAULT_TRAIT_SPACE, dim = 8, embedder = null } = {}) {
  const axes = Object.keys(traitSpace);
  const rawScores = {};
  const matchedKeywords = [];
  for (const axis of axes) rawScores[axis] = 0;

  if (typeof embedder === 'function') {
    const pVec = embedder(String(prompt ?? ''));
    for (const axis of axes) {
      const aVec = embedder(traitSpace[axis].desc ?? axis);
      rawScores[axis] = clamp(cosine(pVec, aVec) * 2, -1, 1);
    }
  } else {
    const tokens = tokenize(prompt);
    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      const neg1 = i > 0 && NEGATORS.has(tokens[i - 1]);
      const neg2 = i > 1 && NEGATORS.has(tokens[i - 2]);
      const sign = (neg1 || neg2) ? -1 : 1;

      for (const axis of axes) {
        const def = traitSpace[axis];
        if (def.pos?.includes(tok)) {
          rawScores[axis] += 0.55 * sign;
          matchedKeywords.push(sign > 0 ? `+${tok}(${axis})` : `-${tok}(${axis})`);
        }
        if (def.neg?.includes(tok)) {
          rawScores[axis] -= 0.55 * sign;
          matchedKeywords.push(sign > 0 ? `-${tok}(${axis})` : `+${tok}(${axis})`);
        }
      }
    }
  }

  // Build normalized traits in [-1, 1] and aligned fixed-length embedding vector
  const traits = {};
  const vector = new Float32Array(dim);
  const vectorI8 = new Int8Array(dim);
  for (let i = 0; i < axes.length; i++) {
    const a = axes[i];
    const v = clamp(Math.tanh(rawScores[a]), -1, 1);
    traits[a] = Number(v.toFixed(4));
    if (i < dim) vector[i] = v;
  }

  // Normalize vector lightly if non-zero so dot products stay well-scaled
  let normSq = 0;
  for (let i = 0; i < dim; i++) normSq += vector[i] * vector[i];
  const norm = Math.sqrt(normSq);
  if (norm > 1e-6) {
    const scale = Math.min(1, 1.4 / norm);
    for (let i = 0; i < dim; i++) {
      vector[i] = clamp(vector[i] * scale, -1, 1);
      vectorI8[i] = clamp(Math.round(vector[i] * 127), -127, 127);
    }
  }

  return {
    prompt: String(prompt ?? ''),
    vector,
    vectorI8,
    traits,
    matchedKeywords: [...new Set(matchedKeywords)],
  };
}

/**
 * Deterministically project an aligned text embedding into initial FiLM (gamma, beta) weights
 * using a seeded Rademacher basis so similar prompts land in nearby FiLM regions.
 */
export function textToFilmInit(embedding, hiddenDim, { scaleGamma = 26, scaleBeta = 10, seed = 101 } = {}) {
  const vec = embedding?.vector ?? embedding;
  const rng = mulberry32(seed);
  const gamma = new Int8Array(hiddenDim);
  const beta = new Int8Array(hiddenDim);
  const d = vec.length;
  const invSqrt = 1 / Math.sqrt(Math.max(1, d));

  for (let j = 0; j < hiddenDim; j++) {
    let g = 0;
    let b = 0;
    for (let i = 0; i < d; i++) {
      const rg = rng() * 2 - 1;
      const rb = rng() * 2 - 1;
      g += vec[i] * rg;
      b += vec[i] * rb;
    }
    gamma[j] = clamp(Math.round(g * invSqrt * scaleGamma), -64, 64);
    beta[j] = clamp(Math.round(b * invSqrt * scaleBeta), -32, 32);
  }
  return { gamma, beta };
}

/**
 * Translate extracted text traits into Fun Dials for `createAgent()`.
 */
export function textToDials(traits = {}, baseDials = {}) {
  const agg = traits.aggression ?? 0;
  const caut = traits.caution ?? 0;
  const creat = traits.creativity ?? 0;
  const adapt = traits.adaptation ?? 0;
  const human = traits.humanLike ?? 0;

  return {
    ...baseDials,
    temperature: Number(clamp((baseDials.temperature ?? 0.35) + creat * 0.35 + human * 0.15 - caut * 0.12, 0.08, 1.25).toFixed(3)),
    repeatPenalty: Number(clamp((baseDials.repeatPenalty ?? 0.25) + creat * 0.45 + adapt * 0.2, 0, 1.5).toFixed(3)),
    adaptRate: adapt > 0.35 ? 2 : (adapt < -0.35 ? 0 : (baseDials.adaptRate ?? 1)),
    searchK: caut > 0.4 || adapt > 0.4 ? Math.max(baseDials.searchK ?? 2, 2) : (agg > 0.55 ? (baseDials.searchK ?? 1) : (baseDials.searchK ?? 2)),
    reactionMs: Math.round(clamp((baseDials.reactionMs ?? 55) + human * 45 - (traits.speed ?? 0) * 15, 15, 180)),
  };
}

/**
 * Compute linear reward-shaping weights over game-engine KPIs from text traits.
 * metricMap example:
 *   {
 *     base: { winRate: 100, score: 1 },
 *     traits: {
 *       aggression: { avgSpeed: 4, damageDealt: 1.5 },
 *       caution: { offTrackPct: -120, crashRate: -80, hpRemaining: 1.5 },
 *     }
 *   }
 */
export function textToRewardWeights(traits = {}, metricMap = {}) {
  const weights = { ...(metricMap.base ?? {}) };
  const tMap = metricMap.traits ?? {};
  for (const [trait, mWeights] of Object.entries(tMap)) {
    const tv = traits[trait] ?? 0;
    if (Math.abs(tv) < 1e-4) continue;
    for (const [metric, w] of Object.entries(mWeights)) {
      weights[metric] = Number(((weights[metric] ?? 0) + tv * w).toFixed(4));
    }
  }
  return weights;
}

/**
 * Score a game-engine metrics dictionary using a reward weight map.
 */
export function scoreMetrics(metrics = {}, weights = {}) {
  let total = 0;
  for (const [k, w] of Object.entries(weights)) {
    const v = metrics[k];
    if (typeof v === 'number' && Number.isFinite(v)) total += v * w;
  }
  return total;
}

/**
 * One-call text-to-bot personality creator:
 *   prompt -> aligned Int8 embedding -> FiLM init -> Fun Dials -> reward weights -> frozen-base FiLM post-training.
 */
export function createBotFromText({
  baseSpec,
  prompt,
  chipName = null,
  traitSpace = DEFAULT_TRAIT_SPACE,
  metricMap = {},
  baseDials = {},
  evaluateEpisode,
  humanDataset = null,
  humanWeight = 0.25,
  generations = 18,
  popSize = 8,
  sigma = 7.0,
  lr = 5.5,
  wasmModule = null,
  logger = null,
  seed = 42,
}) {
  const filmOp = (baseSpec.ops ?? []).find((o) => o.op === OP_FILM);
  if (!filmOp) throw new Error('createBotFromText requires a model spec with an OP_FILM layer');

  const safeName = chipName ?? (String(prompt ?? 'persona')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 24) || 'persona');

  const embedding = embedText(prompt, { traitSpace, dim: Math.max(8, Object.keys(traitSpace).length) });
  const initFilm = textToFilmInit(embedding, filmOp.p0);
  const dials = textToDials(embedding.traits, baseDials);
  const rewardWeights = textToRewardWeights(embedding.traits, metricMap);

  const res = trainPersonality({
    baseSpec,
    chipName: safeName,
    dials: { ...dials, textPrompt: prompt },
    initGamma: initFilm.gamma,
    initBeta: initFilm.beta,
    textPrompt: prompt,
    embedding: embedding.vectorI8,
    generations,
    popSize,
    sigma,
    lr,
    seed,
    logger,
    backend: wasmModule ? 'wasm-simd' : 'js',
    evaluate: (candSpec, evalSeed, cName) => {
      const ev = evaluateEpisode(candSpec, evalSeed, cName, dials);
      const shaped = ev.metrics ? scoreMetrics(ev.metrics, rewardWeights) : (ev.score ?? 0);
      let hAcc = 0;
      let hFwd = 0;
      if (humanDataset && humanDataset.length && humanWeight > 0) {
        const bot = MicroBot.load(candSpec, { wasmModule });
        const h = evaluateDataset(bot, humanDataset, { chip: cName });
        hAcc = h.acc;
        hFwd = h.forwardPasses;
      }
      return {
        score: shaped + (humanDataset?.length ? humanWeight * hAcc * 100 : 0),
        episodes: ev.episodes ?? 1,
        forwardPasses: (ev.forwardPasses ?? 0) + hFwd,
        metrics: {
          ...(ev.metrics ?? {}),
          ...(humanDataset?.length ? { humanAlign: hAcc } : {}),
        },
      };
    },
  });

  return {
    spec: res.bestSpec,
    chip: res.chip,
    chipName: safeName,
    chipBytes: res.chipBytes,
    profile: {
      prompt,
      traits: embedding.traits,
      matchedKeywords: embedding.matchedKeywords,
      dials,
      rewardWeights,
      embeddingI8: Array.from(embedding.vectorI8),
    },
    embedding,
    bestScore: res.bestScore,
    metrics: res.bestMetrics,
    history: res.history,
  };
}
