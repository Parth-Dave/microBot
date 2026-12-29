// Contractive 128-byte Fast-Weights Predictor with orthogonal channel basis.
// Keeps per-channel online expectations inside 2 CPU cache lines (64 x int16_t)
// without saturating or drifting across long episodes.
// Generalized from Quicket's pace/spin predictive stance prior (`fw-prior.mjs`).
import { FAST_LEN, FAST_OFF, FMT_I8, IO_OFF, OP_FAST_APPLY, packModel } from './pack.js';
import { MicroBot } from './runtime.js';

function clampI8(v) {
  const r = Math.round(v);
  return r < -127 ? -127 : (r > 127 ? 127 : r);
}

/**
 * Create a contractive orthogonal-channel Fast-Weights predictor (128 B live state).
 * Default `lrShift=8, decayQ8=250` gives step = (127*127)/(256*128) = 0.492 (strictly contractive EMA).
 */
export function createFastPredictor({
  channels = 2,
  dim = 8,
  shift = 7,
  lrShift = 8,
  decayQ8 = 250,
  wasmModule = null,
  forceBackend = undefined,
} = {}) {
  const inDim = Math.max(1, Math.min(8, channels | 0));
  const outDim = Math.max(1, Math.min(8, dim | 0));
  if (inDim * outDim > FAST_LEN) {
    throw new RangeError(`createFastPredictor: ${inDim}x${outDim}=${inDim * outDim} exceeds FAST_LEN (${FAST_LEN})`);
  }

  const outOff = IO_OFF + 64;
  const spec = {
    meta: {
      name: 'fast-predictor',
      arch: 'fast-only',
      inputOff: IO_OFF,
      outputOff: outOff,
      outputDim: outDim,
      channels: inDim,
      dim: outDim,
    },
    chips: [],
    ops: [{
      op: OP_FAST_APPLY,
      actMode: 0,
      mul: 1,
      shift,
      p0: inDim,
      p1: outDim,
      p2: 0,
      inOff: IO_OFF,
      outOff,
      weightFmt: FMT_I8,
    }],
  };

  const bot = MicroBot.load(packModel(spec), { wasmModule, forceBackend });
  const channelCounts = new Int32Array(inDim);
  let totalSeen = 0;

  const basisFor = (channelIdx) => {
    const idx = Math.max(0, Math.min(inDim - 1, channelIdx | 0));
    const f = new Int8Array(inDim);
    f[idx] = 127;
    return { idx, feat: f };
  };

  const toTargetI8 = (target) => {
    const t = new Int8Array(outDim);
    for (let k = 0; k < outDim; k += 1) {
      const v = target?.[k] ?? 0;
      if (!Number.isFinite(v)) continue;
      // Accept either Int8 values (|v| > 1.5) or normalized floats in [-1, 1]
      const isFloatNorm = target instanceof Float32Array || target instanceof Float64Array
        || (Array.isArray(target) && Math.abs(v) <= 1.0 && target.some((x) => !Number.isInteger(x)));
      t[k] = isFloatNorm ? clampI8(Math.max(-1, Math.min(1, v)) * 127) : clampI8(v);
    }
    return t;
  };

  return {
    channels: inDim,
    dim: outDim,
    backend: bot.backend,
    seenCount: (channelIdx = null) => (channelIdx === null ? totalSeen : (channelCounts[Math.max(0, Math.min(inDim - 1, channelIdx | 0))] ?? 0)),

    reset() {
      totalSeen = 0;
      channelCounts.fill(0);
      bot.resetFast();
    },

    /** Predict expected Int8 vector [-127, 127] for `channelIdx`. Returns zeros if unseen. */
    predict(channelIdx = 0) {
      const { idx, feat } = basisFor(channelIdx);
      const out = new Int8Array(outDim);
      if (channelCounts[idx] < 1) return out;
      const raw = bot.run({ inputs: feat, clearOutput: true });
      for (let k = 0; k < outDim; k += 1) out[k] = clampI8(raw[k] ?? 0);
      return out;
    },

    /** Predict expected normalized Float32 vector [-1, 1] for `channelIdx`. */
    predictFloat(channelIdx = 0) {
      const p = this.predict(channelIdx);
      const f = new Float32Array(outDim);
      for (let k = 0; k < outDim; k += 1) f[k] = p[k] / 127;
      return f;
    },

    /** Observe one real outcome vector for `channelIdx` and update the 128 B fast weights contractively. */
    observe(channelIdx, targetI8OrFloat, opts = {}) {
      const active = opts.active ?? true;
      const { idx, feat } = basisFor(channelIdx);
      totalSeen += 1;
      channelCounts[idx] += 1;
      if (!active) return null;
      const target = toTargetI8(targetI8OrFloat);
      const predRaw = bot.run({ inputs: feat, clearOutput: true });
      const err = new Int8Array(outDim);
      for (let k = 0; k < outDim; k += 1) err[k] = clampI8(target[k] - Math.round(predRaw[k] ?? 0));
      bot.adaptFast(feat, err, {
        lrShift: opts.lrShift ?? lrShift,
        decayQ8: opts.decayQ8 ?? decayQ8,
      });
      return err;
    },

    exportBytes: () => new Uint8Array(bot.b.u8.subarray(FAST_OFF, FAST_OFF + 128)),
    importBytes: (bytes) => {
      if (!bytes || bytes.length !== 128) throw new RangeError(`Expected 128 bytes, got ${bytes?.length ?? 0}`);
      bot.b.u8.set(bytes, FAST_OFF);
    },
    exportBase64: () => bot.exportMind(),
    importBase64: (b64) => { bot.importMind(b64); },
  };
}
