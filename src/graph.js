// Aligned Graph Builder, quick-model presets, spec validator, and MAC estimator for microbot.
import { mulberry32 } from './agent.js';
import {
  ACT_HARDTANH,
  ACT_LINEAR,
  ACT_RELU,
  ARENA_BYTES,
  FAST_LEN,
  FAST_OFF,
  FMT_I8,
  FMT_TERNARY_B3,
  IO_OFF,
  MEM_LEN,
  OP_ADD,
  OP_DENSE_I8,
  OP_DENSE_TERNARY,
  OP_EMA_STATE,
  OP_FAST_APPLY,
  OP_FILM,
  OP_POLAR_CONV1D,
  OP_POLAR_POOL,
  OP_SET_ATTN,
  OP_SET_POOL,
  SCRATCH_A_OFF,
  SCRATCH_B_OFF,
  align16,
  packModel,
  quantizeInt8,
  quantizeTernary,
} from './pack.js';

const SCRATCH_SIZE = SCRATCH_B_OFF - SCRATCH_A_OFF; // 8 KB each
const IO_LIMIT = FAST_OFF; // 0x35000 (4 KB IO region)

function randWeights(rng, n, scale = 0.35) {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = (rng() * 2 - 1) * scale;
  return out;
}

function initDenseWeights(rng, inDim, outDim, ternary, scale = null) {
  const fan = Math.max(1, inDim);
  const s = scale ?? (ternary ? Math.min(1.0, 1.4 / Math.sqrt(fan)) : Math.min(0.85, 2.0 / Math.sqrt(fan)));
  const raw = randWeights(rng, inDim * outDim, s);
  if (ternary) return quantizeTernary(raw, 0.45).trits;
  return quantizeInt8(raw, 1.0).q;
}

function initConvWeights(rng, rays, cIn, cOut, scale = null) {
  const fan = Math.max(1, 3 * cIn);
  const s = scale ?? Math.min(0.85, 1.8 / Math.sqrt(fan));
  return quantizeInt8(randWeights(rng, cOut * 3 * cIn, s), 1.0).q;
}

function opOutBytes(op) {
  switch (op.op) {
    case OP_DENSE_I8:
    case OP_DENSE_TERNARY:
      return op.p1 * (op.actMode === ACT_LINEAR ? 4 : 1);
    case OP_POLAR_CONV1D:
      return op.p0 * op.p2 * (op.actMode === ACT_LINEAR ? 4 : 1);
    case OP_POLAR_POOL:
      return op.p1 * 2;
    case OP_SET_POOL:
    case OP_SET_ATTN:
      return op.p2 * 2;
    case OP_FILM:
    case OP_ADD:
    case OP_EMA_STATE:
      return op.p0;
    case OP_FAST_APPLY:
      return op.p1 * 4;
    default:
      return 0;
  }
}

function opInBytes(op) {
  switch (op.op) {
    case OP_DENSE_I8:
    case OP_DENSE_TERNARY:
      return op.p0;
    case OP_POLAR_CONV1D:
      return op.p0 * op.p1;
    case OP_POLAR_POOL:
      return op.p0 * op.p1;
    case OP_SET_POOL:
    case OP_SET_ATTN:
      return op.p0 * op.p1;
    case OP_FILM:
    case OP_ADD:
    case OP_EMA_STATE:
      return op.p0;
    case OP_FAST_APPLY:
      return op.p0;
    default:
      return 0;
  }
}

/**
 * Estimate total integer MACs/operations per single forward pass across all ops in a model spec.
 */
export function estimateGraphMacs(spec) {
  const ops = spec?.ops ?? [];
  let total = 0;
  for (let i = 0; i < ops.length; i++) {
    const o = ops[i];
    switch (o.op) {
      case OP_DENSE_I8:
      case OP_DENSE_TERNARY:
        total += (o.p0 ?? 0) * (o.p1 ?? 0);
        break;
      case OP_POLAR_CONV1D:
        total += (o.p0 ?? 0) * 3 * (o.p1 ?? 0) * (o.p2 ?? 0);
        break;
      case OP_POLAR_POOL:
        total += (o.p0 ?? 0) * (o.p1 ?? 0);
        break;
      case OP_SET_POOL:
        total += (o.p0 ?? 0) * (o.p1 ?? 0) * (o.p2 ?? 0);
        break;
      case OP_SET_ATTN:
        total += (o.p0 ?? 0) * (o.p1 ?? 0) * ((o.p2 ?? 0) + 1);
        break;
      case OP_FILM:
      case OP_ADD:
      case OP_EMA_STATE:
        total += (o.p0 ?? 0);
        break;
      case OP_FAST_APPLY:
        total += (o.p0 ?? 0) * (o.p1 ?? 0);
        break;
      default:
        break;
    }
  }
  return total;
}

/**
 * Validate a .mbot model spec against opcode, alignment, dimension, weight/bias, and arena bounds.
 * Throws descriptive Error / RangeError on any invalid field.
 */
export function validateSpec(spec) {
  if (!spec || typeof spec !== 'object') {
    throw new TypeError('Model spec must be an object');
  }
  if (!Array.isArray(spec.ops) || spec.ops.length === 0) {
    throw new Error('Model spec must contain a non-empty ops array');
  }

  const filmDims = [];
  for (let k = 0; k < spec.ops.length; k++) {
    const op = spec.ops[k];
    if (!op || typeof op !== 'object') throw new TypeError(`op[${k}] must be an object`);
    const code = op.op;
    if (!Number.isInteger(code) || code < OP_DENSE_I8 || code > OP_SET_ATTN) {
      throw new Error(`op[${k}] has invalid opcode: ${code}`);
    }
    const p0 = op.p0;
    const p1 = op.p1;
    const p2 = op.p2;
    const inOff = op.inOff;
    const outOff = op.outOff;

    if (!Number.isInteger(inOff) || inOff < 0 || inOff >= ARENA_BYTES) {
      throw new RangeError(`op[${k}] (code ${code}) invalid inOff: ${inOff}`);
    }
    if (!Number.isInteger(outOff) || outOff < 0 || outOff >= ARENA_BYTES) {
      throw new RangeError(`op[${k}] (code ${code}) invalid outOff: ${outOff}`);
    }

    if (code === OP_DENSE_I8 || code === OP_DENSE_TERNARY) {
      if (!Number.isInteger(p0) || p0 <= 0 || !Number.isInteger(p1) || p1 <= 0) {
        throw new RangeError(`op[${k}] (dense) requires positive integer p0 (inDim) and p1 (outDim), got p0=${p0}, p1=${p1}`);
      }
      const act = op.actMode ?? ACT_LINEAR;
      if (act !== ACT_LINEAR && act !== ACT_RELU && act !== ACT_HARDTANH) {
        throw new RangeError(`op[${k}] (dense) invalid actMode: ${act}`);
      }
      if (act === ACT_LINEAR && (outOff & 3) !== 0) {
        throw new RangeError(`op[${k}] (dense linear) outOff ${outOff} must be 4-byte aligned for Int32 output`);
      }
      const expectedW = p0 * p1;
      if (!op.weights || op.weights.length !== expectedW) {
        throw new RangeError(`op[${k}] (dense) expects ${expectedW} weights, got ${op.weights?.length ?? 0}`);
      }
      if (op.bias && op.bias.length > 0 && op.bias.length !== p1) {
        throw new RangeError(`op[${k}] (dense) expects ${p1} biases, got ${op.bias.length}`);
      }
    } else if (code === OP_POLAR_CONV1D) {
      if (!Number.isInteger(p0) || p0 <= 0 || !Number.isInteger(p1) || p1 <= 0 || !Number.isInteger(p2) || p2 <= 0) {
        throw new RangeError(`op[${k}] (polar_conv1d) requires positive p0 (rays), p1 (cIn), p2 (cOut)`);
      }
      const act = op.actMode ?? ACT_LINEAR;
      if (act === ACT_LINEAR && (outOff & 3) !== 0) {
        throw new RangeError(`op[${k}] (polar_conv1d linear) outOff ${outOff} must be 4-byte aligned`);
      }
      const expectedW = p2 * 3 * p1;
      if (!op.weights || op.weights.length !== expectedW) {
        throw new RangeError(`op[${k}] (polar_conv1d) expects ${expectedW} weights, got ${op.weights?.length ?? 0}`);
      }
      if (op.bias && op.bias.length > 0 && op.bias.length !== p2) {
        throw new RangeError(`op[${k}] (polar_conv1d) expects ${p2} biases, got ${op.bias.length}`);
      }
    } else if (code === OP_POLAR_POOL) {
      if (!Number.isInteger(p0) || p0 <= 0 || !Number.isInteger(p1) || p1 <= 0) {
        throw new RangeError(`op[${k}] (polar_pool) requires positive p0 (rays) and p1 (channels)`);
      }
    } else if (code === OP_SET_POOL) {
      if (!Number.isInteger(p0) || p0 < 0 || !Number.isInteger(p1) || p1 <= 0 || !Number.isInteger(p2) || p2 <= 0) {
        throw new RangeError(`op[${k}] (set_pool) requires p0>=0 (items), p1>0 (dIn), p2>0 (dOut)`);
      }
      const expectedW = p2 * p1;
      if (!op.weights || op.weights.length !== expectedW) {
        throw new RangeError(`op[${k}] (set_pool) expects ${expectedW} weights, got ${op.weights?.length ?? 0}`);
      }
      if (op.bias && op.bias.length > 0 && op.bias.length !== p2) {
        throw new RangeError(`op[${k}] (set_pool) expects ${p2} biases, got ${op.bias.length}`);
      }
    } else if (code === OP_FILM) {
      if (!Number.isInteger(p0) || p0 <= 0) {
        throw new RangeError(`op[${k}] (film) requires positive p0 (dim)`);
      }
      if (op.gamma && op.gamma.length !== p0) {
        throw new RangeError(`op[${k}] (film) gamma length ${op.gamma.length} !== dim ${p0}`);
      }
      if (op.beta && op.beta.length !== p0) {
        throw new RangeError(`op[${k}] (film) beta length ${op.beta.length} !== dim ${p0}`);
      }
      filmDims.push(p0);
    } else if (code === OP_FAST_APPLY) {
      if (!Number.isInteger(p0) || p0 <= 0 || !Number.isInteger(p1) || p1 <= 0) {
        throw new RangeError(`op[${k}] (fast_apply) requires positive p0 (inDim) and p1 (outDim), got p0=${p0}, p1=${p1}`);
      }
      if (p0 * p1 > FAST_LEN) {
        throw new RangeError(`op[${k}] (fast_apply) ${p0}x${p1}=${p0 * p1} exceeds 128-byte Fast-Weights capacity (${FAST_LEN} int16)`);
      }
      if ((outOff & 3) !== 0) {
        throw new RangeError(`op[${k}] (fast_apply) outOff ${outOff} must be 4-byte aligned for Int32 output`);
      }
    } else if (code === OP_ADD) {
      if (!Number.isInteger(p0) || p0 <= 0) {
        throw new RangeError(`op[${k}] (add) requires positive p0 (dim)`);
      }
      const s2 = op.src2Off ?? 0;
      if (!Number.isInteger(s2) || s2 < 0 || s2 + p0 > ARENA_BYTES) {
        throw new RangeError(`op[${k}] (add) invalid src2Off: ${s2}`);
      }
    } else if (code === OP_EMA_STATE) {
      if (!Number.isInteger(p0) || p0 <= 0) {
        throw new RangeError(`op[${k}] (ema_state) requires positive p0 (dim)`);
      }
      if (!Number.isInteger(p1) || p1 < 0 || p1 + p0 > MEM_LEN) {
        throw new RangeError(`op[${k}] (ema_state) memory slot [${p1}, ${p1 + p0}) exceeds MEM_LEN (${MEM_LEN})`);
      }
      if (!op.weights || op.weights.length !== p0) {
        throw new RangeError(`op[${k}] (ema_state) expects ${p0} gate weights, got ${op.weights?.length ?? 0}`);
      }
    } else if (code === OP_SET_ATTN) {
      if (!Number.isInteger(p0) || p0 < 0 || !Number.isInteger(p1) || p1 <= 0 || !Number.isInteger(p2) || p2 <= 0) {
        throw new RangeError(`op[${k}] (set_attn) requires p0>=0 (items), p1>0 (dIn), p2>0 (dOut)`);
      }
      const expectedW = (p2 + 1) * p1;
      if (!op.weights || op.weights.length !== expectedW) {
        throw new RangeError(`op[${k}] (set_attn) expects ${expectedW} weights, got ${op.weights?.length ?? 0}`);
      }
      if (op.bias && op.bias.length > 0 && op.bias.length !== p2 + 1) {
        throw new RangeError(`op[${k}] (set_attn) expects ${p2 + 1} biases, got ${op.bias.length}`);
      }
    }

    const inEnd = inOff + opInBytes(op);
    const outEnd = outOff + opOutBytes(op);
    if (inEnd > ARENA_BYTES) {
      throw new RangeError(`op[${k}] input range [${inOff}, ${inEnd}) exceeds arena (${ARENA_BYTES})`);
    }
    if (outEnd > ARENA_BYTES) {
      throw new RangeError(`op[${k}] output range [${outOff}, ${outEnd}) exceeds arena (${ARENA_BYTES})`);
    }
  }

  if (spec.chips && !Array.isArray(spec.chips)) {
    throw new TypeError('spec.chips must be an array');
  }
  for (const chip of spec.chips ?? []) {
    if (!chip || typeof chip.name !== 'string') throw new TypeError('Each chip must have a string name');
    if (chip.layers && Array.isArray(chip.layers)) {
      for (const layer of chip.layers) {
        if (layer.gamma && layer.beta && layer.gamma.length !== layer.beta.length) {
          throw new RangeError(`Chip '${chip.name}' layer gamma/beta length mismatch`);
        }
      }
    } else if (filmDims.length > 0 && chip.gamma && chip.beta) {
      if (chip.gamma.length !== chip.beta.length) {
        throw new RangeError(`Chip '${chip.name}' gamma (${chip.gamma.length}) !== beta (${chip.beta.length})`);
      }
      const sumFilm = filmDims.reduce((s, d) => s + d, 0);
      if (chip.gamma.length !== filmDims[0] && chip.gamma.length !== sumFilm) {
        throw new RangeError(`Chip '${chip.name}' length (${chip.gamma.length}) must match single slot (${filmDims[0]}) or total Dual-FiLM (${sumFilm})`);
      }
    }
  }

  return true;
}

/**
 * Fluent Graph Builder that automatically allocates 16-byte-aligned IO and ping-pong scratch
 * buffers inside the 256 KB static MicroBot arena.
 */
export function createGraph({ name = 'microbot-model', arch = 'custom', inputOff = IO_OFF, meta = {} } = {}) {
  let ioCursor = align16(inputOff);
  let scratchA = SCRATCH_A_OFF;
  let scratchB = SCRATCH_B_OFF;
  let bank = 0; // ping-pong between A (0) and B (1)

  const ops = [];
  const chips = [];
  const inputs = {};
  const tensors = {};
  let firstInputOff = null;
  let outputOff = null;
  let outputDim = 0;

  function allocIO(bytes, label) {
    const off = align16(ioCursor);
    const next = align16(off + bytes);
    if (next > IO_LIMIT) {
      throw new RangeError(`IO region overflow allocating '${label}' (${bytes} B at 0x${off.toString(16)})`);
    }
    ioCursor = next;
    return off;
  }

  function allocScratch(bytes, preferredBank = null, label = 'scratch') {
    const useBank = preferredBank === null ? bank : preferredBank;
    if (useBank === 0) {
      const off = align16(scratchA);
      const next = align16(off + bytes);
      if (next > SCRATCH_A_OFF + SCRATCH_SIZE) {
        throw new RangeError(`Scratch A overflow allocating '${label}' (${bytes} B)`);
      }
      scratchA = next;
      bank = 1;
      return off;
    }
    const off = align16(scratchB);
    const next = align16(off + bytes);
    if (next > SCRATCH_B_OFF + SCRATCH_SIZE) {
      throw new RangeError(`Scratch B overflow allocating '${label}' (${bytes} B)`);
    }
    scratchB = next;
    bank = 0;
    return off;
  }

  function resolveFrom(from) {
    if (typeof from === 'number') return from;
    if (from && typeof from.off === 'number') return from.off;
    if (typeof from === 'string' && tensors[from]) return tensors[from].off;
    throw new Error(`Invalid tensor handle 'from': ${String(from)}`);
  }

  const builder = {
    input(tensorName, byteLen) {
      const off = allocIO(byteLen, tensorName);
      if (firstInputOff === null) firstInputOff = off;
      const handle = { name: tensorName, off, bytes: byteLen, dim: byteLen, dtype: 'i8' };
      inputs[tensorName] = off;
      tensors[tensorName] = handle;
      return handle;
    },

    reserveContiguous(groupName, parts, { inIO = false } = {}) {
      let total = 0;
      for (const p of parts) total += p.bytes;
      const baseOff = inIO ? allocIO(total, groupName) : allocScratch(total, 1, groupName);
      let cursor = baseOff;
      const partMap = {};
      for (const p of parts) {
        partMap[p.name] = { name: p.name, off: cursor, bytes: p.bytes, dim: p.bytes, dtype: 'i8' };
        tensors[p.name] = partMap[p.name];
        if (inIO) inputs[p.name] = cursor;
        cursor += p.bytes;
      }
      const handle = { name: groupName, off: baseOff, bytes: total, dim: total, dtype: 'i8', parts: partMap };
      tensors[groupName] = handle;
      return handle;
    },

    polarConv1d({
      name: opName = `polar_conv_${ops.length}`,
      from,
      rays,
      cIn,
      cOut,
      actMode = ACT_RELU,
      mul = 2,
      shift = 6,
      weights = null,
      bias = null,
      seed = 42 + ops.length * 17,
      outOff = null,
    }) {
      const inOff = resolveFrom(from);
      const bytes = rays * cOut * (actMode === ACT_LINEAR ? 4 : 1);
      const targetOff = outOff !== null ? outOff : allocScratch(bytes, 0, opName);
      const rng = mulberry32(seed);
      const w = weights ?? initConvWeights(rng, rays, cIn, cOut);
      const b = bias ?? new Int16Array(cOut);
      ops.push({
        op: OP_POLAR_CONV1D, actMode, mul, shift,
        p0: rays, p1: cIn, p2: cOut,
        inOff, outOff: targetOff,
        weightFmt: FMT_I8, weights: w, bias: b,
      });
      const handle = { name: opName, off: targetOff, bytes, dim: rays * cOut, dtype: actMode === ACT_LINEAR ? 'i32' : 'i8' };
      tensors[opName] = handle;
      return handle;
    },

    polarPool({
      name: opName = `polar_pool_${ops.length}`,
      from,
      rays,
      channels,
      outOff = null,
    }) {
      const inOff = resolveFrom(from);
      const bytes = channels * 2;
      const targetOff = outOff !== null ? outOff : allocScratch(bytes, 1, opName);
      ops.push({
        op: OP_POLAR_POOL, actMode: 0, mul: 1, shift: 0,
        p0: rays, p1: channels, p2: 0,
        inOff, outOff: targetOff, weightFmt: FMT_I8,
      });
      const handle = { name: opName, off: targetOff, bytes, dim: bytes, dtype: 'i8' };
      tensors[opName] = handle;
      return handle;
    },

    setPool({
      name: opName = `set_pool_${ops.length}`,
      from,
      maxItems,
      dIn,
      dOut,
      mul = 2,
      shift = 6,
      weights = null,
      bias = null,
      seed = 97 + ops.length * 19,
      outOff = null,
    }) {
      const inOff = resolveFrom(from);
      const bytes = dOut * 2;
      const targetOff = outOff !== null ? outOff : allocScratch(bytes, 1, opName);
      const rng = mulberry32(seed);
      const w = weights ?? initDenseWeights(rng, dIn, dOut, false);
      const b = bias ?? new Int16Array(dOut);
      ops.push({
        op: OP_SET_POOL, actMode: ACT_RELU, mul, shift,
        p0: maxItems, p1: dIn, p2: dOut,
        inOff, outOff: targetOff,
        weightFmt: FMT_I8, weights: w, bias: b,
      });
      const handle = { name: opName, off: targetOff, bytes, dim: bytes, dtype: 'i8', opIndex: ops.length - 1 };
      tensors[opName] = handle;
      return handle;
    },

    denseI8({
      name: opName = `dense_i8_${ops.length}`,
      from,
      inDim,
      outDim,
      actMode = ACT_RELU,
      mul = 2,
      shift = 6,
      weights = null,
      bias = null,
      seed = 131 + ops.length * 29,
      outOff = null,
      inIO = false,
    }) {
      const inOff = resolveFrom(from);
      const bytes = outDim * (actMode === ACT_LINEAR ? 4 : 1);
      const targetOff = outOff !== null ? outOff : (inIO ? allocIO(bytes, opName) : allocScratch(bytes, null, opName));
      const rng = mulberry32(seed);
      const w = weights ?? initDenseWeights(rng, inDim, outDim, false);
      const b = bias ?? new Int16Array(outDim);
      ops.push({
        op: OP_DENSE_I8, actMode, mul, shift,
        p0: inDim, p1: outDim, p2: 0,
        inOff, outOff: targetOff,
        weightFmt: FMT_I8, weights: w, bias: b,
      });
      const handle = { name: opName, off: targetOff, bytes, dim: outDim, dtype: actMode === ACT_LINEAR ? 'i32' : 'i8' };
      tensors[opName] = handle;
      return handle;
    },

    denseTernary({
      name: opName = `dense_t_${ops.length}`,
      from,
      inDim,
      outDim,
      actMode = ACT_RELU,
      mul = 3,
      shift = 4,
      weights = null,
      bias = null,
      seed = 211 + ops.length * 31,
      outOff = null,
      inIO = false,
    }) {
      const inOff = resolveFrom(from);
      const bytes = outDim * (actMode === ACT_LINEAR ? 4 : 1);
      const targetOff = outOff !== null ? outOff : (inIO ? allocIO(bytes, opName) : allocScratch(bytes, null, opName));
      const rng = mulberry32(seed);
      const w = weights ?? initDenseWeights(rng, inDim, outDim, true);
      const b = bias ?? new Int16Array(outDim);
      ops.push({
        op: OP_DENSE_TERNARY, actMode, mul, shift,
        p0: inDim, p1: outDim, p2: 0,
        inOff, outOff: targetOff,
        weightFmt: FMT_TERNARY_B3, weights: w, bias: b,
      });
      const handle = { name: opName, off: targetOff, bytes, dim: outDim, dtype: actMode === ACT_LINEAR ? 'i32' : 'i8' };
      tensors[opName] = handle;
      return handle;
    },

    setAttn({
      name: opName = `set_attn_${ops.length}`,
      from,
      maxItems,
      dIn,
      dOut,
      mul = 2,
      shift = 6,
      weights = null,
      bias = null,
      seed = 109 + ops.length * 19,
      outOff = null,
    }) {
      const inOff = resolveFrom(from);
      const bytes = dOut * 2;
      const targetOff = outOff !== null ? outOff : allocScratch(bytes, 1, opName);
      const rng = mulberry32(seed);
      const w = weights ?? initDenseWeights(rng, dIn, dOut + 1, false);
      const b = bias ?? new Int16Array(dOut + 1);
      ops.push({
        op: OP_SET_ATTN, actMode: ACT_RELU, mul, shift,
        p0: maxItems, p1: dIn, p2: dOut,
        inOff, outOff: targetOff,
        weightFmt: FMT_I8, weights: w, bias: b,
      });
      const handle = { name: opName, off: targetOff, bytes, dim: bytes, dtype: 'i8', opIndex: ops.length - 1 };
      tensors[opName] = handle;
      return handle;
    },

    add({
      name: opName = `add_${ops.length}`,
      from,
      from2,
      dim = null,
      shift = 1,
      actMode = ACT_RELU,
      outOff = null,
    }) {
      const inOff = resolveFrom(from);
      const src2Off = resolveFrom(from2);
      const d = dim ?? from.dim;
      const targetOff = outOff !== null ? outOff : allocScratch(d, null, opName);
      ops.push({
        op: OP_ADD, actMode, mul: 1, shift,
        p0: d, p1: 0, p2: 0,
        inOff, src2Off, outOff: targetOff, weightFmt: FMT_I8,
      });
      const handle = { name: opName, off: targetOff, bytes: d, dim: d, dtype: 'i8' };
      tensors[opName] = handle;
      return handle;
    },

    emaState({
      name: opName = `ema_${ops.length}`,
      from,
      dim = null,
      memOff = 0,
      actMode = ACT_HARDTANH,
      initGate = null,
      outOff = null,
    }) {
      const inOff = resolveFrom(from);
      const d = dim ?? from.dim;
      const targetOff = outOff !== null ? outOff : inOff;
      const w = initGate ? Int8Array.from(initGate) : new Int8Array(d); // 0 -> alpha=128 (0.5/0.5 EMA)
      ops.push({
        op: OP_EMA_STATE, actMode, mul: 1, shift: 0,
        p0: d, p1: memOff, p2: 0,
        inOff, outOff: targetOff, weightFmt: FMT_I8, weights: w,
      });
      const handle = { name: opName, off: targetOff, bytes: d, dim: d, dtype: 'i8', memOff };
      tensors[opName] = handle;
      return handle;
    },

    film({ target, dim = null, actMode = ACT_RELU, gamma = null, beta = null }) {
      const off = resolveFrom(target);
      const d = dim ?? target.dim;
      ops.push({
        op: OP_FILM, actMode, mul: 1, shift: 0,
        p0: d, p1: 0, p2: 0,
        inOff: off, outOff: off, weightFmt: FMT_I8,
        gamma: gamma ? Int8Array.from(gamma) : new Int8Array(d),
        beta: beta ? Int8Array.from(beta) : new Int8Array(d),
      });
      return { name: target.name ?? 'film', off, bytes: d, dim: d, dtype: 'i8', opIndex: ops.length - 1 };
    },

    fastApply({ from, to, inDim, outDim, shift = 7 }) {
      const inOff = resolveFrom(from);
      const outOff = resolveFrom(to);
      ops.push({
        op: OP_FAST_APPLY, actMode: ACT_LINEAR, mul: 1, shift,
        p0: inDim, p1: outDim, p2: 0,
        inOff, outOff, weightFmt: FMT_I8,
      });
      return { name: to.name ?? 'fast_out', off: outOff, bytes: outDim * 4, dim: outDim, dtype: 'i32' };
    },

    addChip({ name: chipName, gamma, beta, dials = {}, textPrompt = null, embedding = null }) {
      const chip = {
        name: chipName,
        gamma: gamma instanceof Int8Array ? gamma : Int8Array.from(gamma),
        beta: beta instanceof Int8Array ? beta : Int8Array.from(beta),
        dials: { ...dials },
      };
      if (textPrompt) chip.dials.textPrompt = textPrompt;
      if (embedding) chip.dials.embedding = Array.from(embedding);
      chips.push(chip);
      return builder;
    },

    output(handle, dim = null) {
      outputOff = resolveFrom(handle);
      outputDim = dim ?? handle.dim;
      return builder;
    },

    build() {
      const spec = {
        meta: {
          ...meta,
          name,
          arch,
          inputs,
          inputOff: firstInputOff ?? IO_OFF,
          outputOff: outputOff ?? (IO_OFF + 512),
          outputDim,
        },
        chips,
        ops,
      };
      spec.meta.macsPerForward = estimateGraphMacs(spec);
      validateSpec(spec);
      return spec;
    },
  };

  return builder;
}

export const SIZE_PRESETS = {
  nano: { hidden: [16], convOut: 4, setOut: 6 },
  tiny: { hidden: [24], convOut: 6, setOut: 8 },
  small: { hidden: [48, 32], convOut: 8, setOut: 12 },
  mid: { hidden: [64, 64], convOut: 12, setOut: 16 },
  large: { hidden: [112, 96], convOut: 16, setOut: 20 },
  xl: { hidden: [160, 144], convOut: 20, setOut: 24 },
};

function countSpecParams(spec) {
  let params = 0;
  for (const op of spec.ops ?? []) {
    if (op.weights) params += op.weights.length;
    if (op.bias) params += op.bias.length;
    if (op.gamma) params += op.gamma.length;
    if (op.beta) params += op.beta.length;
  }
  return params;
}

/**
 * One-call model builder for indie web games: supports 6 presets (nano/tiny/small/mid/large/xl),
 * custom `hidden` widths, Int8 or 1.58-bit Ternary, optional Polar Conv1D ring vision,
 * optional Set Pool variable-count entities, FiLM slot, and Fast-Weights head.
 */
export function buildQuickModel({
  name = 'quick-bot',
  inputDim = 8,
  outputDim = 4,
  size = 'small',
  hidden = null,     // optional explicit layer widths override, e.g. [80, 64]
  archLabel = null,  // optional custom arch label override
  quant = 'i8',
  polar = null,      // { rays, channels, cOut?, equivariant?, directionalHeads? }
  entities = null,   // { maxItems, dIn, dOut?, attention?: boolean }
  recurrent = false, // boolean or { memOff?, initGate? }
  residual = false,  // boolean: adds OP_ADD skip between same-width hidden layers
  dualFilm = false,  // boolean: inserts OP_FILM after first AND final hidden layer (concatenated chip)
  fastHead = false,  // boolean or { inDim, shift? }
  hiddenAct = ACT_RELU,
  seed = 42,
} = {}) {
  const preset = SIZE_PRESETS[size] ?? SIZE_PRESETS.small;
  const hiddenDims = Array.isArray(hidden) && hidden.length ? hidden : preset.hidden;
  const ternary = quant === 'ternary' || quant === '1.58b';
  const dirHeads = polar?.directionalHeads ? Math.max(0, polar.directionalHeads | 0) : 0;
  const isEquiv = Boolean(polar?.equivariant);
  const totalOutDim = outputDim + (polar && dirHeads > 0 ? polar.rays * dirHeads : 0);
  const defaultArch = `${polar ? (isEquiv ? 'equiv-' : 'polar-') : ''}${entities ? 'set-' : ''}${size}-${ternary ? 'ternary' : 'i8'}`;
  const g = createGraph({
    name,
    arch: archLabel ?? defaultArch,
    meta: { size, quant: ternary ? 'ternary' : 'i8', inputDim, outputDim: totalOutDim },
  });

  const parts = [];
  let polarConvOut = null;
  if (polar) {
    const cOut = polar.cOut ?? preset.convOut;
    const pIn = g.input('polar', polar.rays * polar.channels);
    const conv1 = g.polarConv1d({
      name: 'polar_conv',
      from: pIn,
      rays: polar.rays,
      cIn: polar.channels,
      cOut,
      actMode: hiddenAct,
      mul: 2,
      shift: 6,
      seed,
    });
    if (isEquiv) {
      const conv2 = g.polarConv1d({
        name: 'polar_conv2',
        from: conv1,
        rays: polar.rays,
        cIn: cOut,
        cOut,
        actMode: hiddenAct,
        mul: 2,
        shift: 6,
        seed: seed + 29,
      });
      polarConvOut = g.add({
        name: 'polar_skip',
        from: conv1,
        from2: conv2,
        dim: polar.rays * cOut,
        shift: 1,
        actMode: hiddenAct,
      });
    } else {
      polarConvOut = conv1;
    }
    parts.push({ name: 'polar_pool', bytes: cOut * 2, kind: 'polar', rays: polar.rays, channels: cOut, src: polarConvOut });
  }

  let entityIn = null;
  if (entities) {
    const dOut = entities.dOut ?? preset.setOut;
    entityIn = g.input('entities', entities.maxItems * entities.dIn);
    parts.push({ name: 'set_pool', bytes: dOut * 2, kind: entities.attention ? 'set_attn' : 'set', maxItems: entities.maxItems, dIn: entities.dIn, dOut, src: entityIn });
  }

  const scalarBytes = inputDim > 0 ? inputDim : 0;
  let denseInput = null;
  let denseInDim = 0;

  if (parts.length === 0) {
    denseInput = g.input('scalar', scalarBytes);
    denseInDim = scalarBytes;
  } else {
    const layoutParts = parts.map((p) => ({ name: p.name, bytes: p.bytes }));
    if (scalarBytes > 0) layoutParts.push({ name: 'scalar', bytes: scalarBytes });
    const concat = g.reserveContiguous('concat', layoutParts, { inIO: true });
    for (const p of parts) {
      if (p.kind === 'polar') {
        g.polarPool({ name: p.name, from: p.src, rays: p.rays, channels: p.channels, outOff: concat.parts[p.name].off });
      } else if (p.kind === 'set_attn') {
        g.setAttn({
          name: p.name, from: p.src, maxItems: p.maxItems, dIn: p.dIn, dOut: p.dOut,
          outOff: concat.parts[p.name].off, seed: seed + 53,
        });
      } else if (p.kind === 'set') {
        g.setPool({
          name: p.name, from: p.src, maxItems: p.maxItems, dIn: p.dIn, dOut: p.dOut,
          outOff: concat.parts[p.name].off, seed: seed + 53,
        });
      }
    }
    denseInput = concat;
    denseInDim = concat.bytes;
  }

  let cur = denseInput;
  let curDim = denseInDim;
  let prevH = null;
  let prevDim = 0;
  const useDualFilm = Boolean(dualFilm && hiddenDims.length >= 2);
  const filmDimsUsed = [];
  for (let i = 0; i < hiddenDims.length; i++) {
    const hDim = hiddenDims[i];
    const next = ternary
      ? g.denseTernary({
        name: `h${i + 1}`, from: cur, inDim: curDim, outDim: hDim,
        actMode: hiddenAct, mul: 3, shift: 4, seed: seed + 101 + i * 37,
      })
      : g.denseI8({
        name: `h${i + 1}`, from: cur, inDim: curDim, outDim: hDim,
        actMode: hiddenAct, mul: 2, shift: 6, seed: seed + 101 + i * 37,
      });
    if (residual && prevH && hDim === prevDim) {
      cur = g.add({ name: `res_${i + 1}`, from: next, from2: prevH, dim: hDim, shift: 1, actMode: hiddenAct });
    } else {
      cur = next;
    }
    if (useDualFilm && i === 0) {
      g.film({ target: cur, dim: hDim, actMode: hiddenAct });
      filmDimsUsed.push(hDim);
    }
    prevH = cur;
    prevDim = hDim;
    curDim = hDim;
  }

  if (recurrent) {
    const rOpts = typeof recurrent === 'object' ? recurrent : {};
    cur = g.emaState({
      name: 'ema_mem',
      from: cur,
      dim: curDim,
      memOff: rOpts.memOff ?? 0,
      actMode: hiddenAct,
      initGate: rOpts.initGate ?? null,
    });
  }

  g.film({ target: cur, dim: curDim, actMode: hiddenAct });
  filmDimsUsed.push(curDim);

  const outHandle = (polar && dirHeads > 0)
    ? g.reserveContiguous('out_buf', [{ name: 'global_out', bytes: outputDim * 4 }, { name: 'dir_out', bytes: polar.rays * dirHeads * 4 }], { inIO: true })
    : null;

  const out = ternary
    ? g.denseTernary({
      name: 'logits', from: cur, inDim: curDim, outDim: outputDim,
      actMode: ACT_LINEAR, mul: 2, shift: 3, seed: seed + 307,
      ...(outHandle ? { outOff: outHandle.parts.global_out.off } : { inIO: true }),
    })
    : g.denseI8({
      name: 'logits', from: cur, inDim: curDim, outDim: outputDim,
      actMode: ACT_LINEAR, mul: 1, shift: 4, seed: seed + 307,
      ...(outHandle ? { outOff: outHandle.parts.global_out.off } : { inIO: true }),
    });

  if (polar && dirHeads > 0 && polarConvOut) {
    g.polarConv1d({
      name: 'polar_dir_head',
      from: polarConvOut,
      rays: polar.rays,
      cIn: polar.cOut ?? preset.convOut,
      cOut: dirHeads,
      actMode: ACT_LINEAR,
      mul: 1,
      shift: 4,
      seed: seed + 419,
      outOff: outHandle.parts.dir_out.off,
    });
  }

  if (fastHead) {
    const fInDim = typeof fastHead === 'object' ? fastHead.inDim : Math.min(8, Math.floor(FAST_LEN / outputDim));
    const fShift = typeof fastHead === 'object' ? (fastHead.shift ?? 7) : 7;
    if (fInDim >= 1 && fInDim * outputDim <= FAST_LEN) {
      const fIn = g.input('fast', fInDim);
      g.fastApply({ from: fIn, to: out, inDim: fInDim, outDim: outputDim, shift: fShift });
    }
  }

  g.output(outHandle ?? out, totalOutDim);
  const spec = g.build();
  if (spec.meta.inputs.scalar !== undefined) spec.meta.scalarOff = spec.meta.inputs.scalar;
  else if (parts.length > 0 && scalarBytes > 0) {
    throw new Error('buildQuickModel internal error: scalarOff missing');
  }
  if (spec.meta.inputs.polar !== undefined) spec.meta.polarOff = spec.meta.inputs.polar;
  if (spec.meta.inputs.entities !== undefined) spec.meta.entitiesOff = spec.meta.inputs.entities;
  if (spec.meta.inputs.polar !== undefined) spec.meta.inputOff = spec.meta.inputs.polar;
  else if (spec.meta.inputs.entities !== undefined) spec.meta.inputOff = spec.meta.inputs.entities;
  else if (spec.meta.inputs.scalar !== undefined) spec.meta.inputOff = spec.meta.inputs.scalar;
  spec.meta.filmDim = curDim;
  spec.meta.filmTotalDim = filmDimsUsed.reduce((a, b) => a + b, 0);
  if (useDualFilm) spec.meta.dualFilm = true;
  if (recurrent) spec.meta.emaState = true;
  spec.meta.hiddenDims = [...hiddenDims];
  if (polar) {
    spec.meta.polar = {
      rays: polar.rays,
      channels: polar.channels,
      cOut: polar.cOut ?? preset.convOut,
      ...(isEquiv ? { equivariant: true } : {}),
      ...(dirHeads > 0 ? { directionalHeads: dirHeads } : {}),
    };
    if (dirHeads > 0) {
      spec.meta.globalOut = outputDim;
      spec.meta.convHeadOut = polar.rays * dirHeads;
    }
  }
  if (entities) spec.meta.entities = { maxItems: entities.maxItems, dIn: entities.dIn, dOut: entities.dOut ?? preset.setOut };
  return spec;
}

/**
 * Build a size-matched (Iso-Byte) pair of Int8 and 1.58-bit Ternary models whose actual packed
 * `.mbot` wire byte sizes land closest to `targetBytes`.
 * Because Base-3 ternary stores 5 trits/byte (~1.6 b/w), ternary receives ~2.8x-4.5x more parameters
 * inside the same download budget!
 */
export function buildByteMatchedPair({
  name = 'iso',
  targetBytes = 3000,
  inputDim = 8,
  outputDim = 4,
  polar = null,
  entities = null,
  fastHead = false,
  depth = 2,
  seed = 42,
} = {}) {
  const CANDIDATE_WIDTHS = [
    16, 24, 32, 40, 48, 56, 64, 72, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256,
  ];
  const makeHidden = (w) => (depth <= 1 ? [w] : [w, Math.max(16, Math.round((w * 0.75) / 8) * 8)]);

  function pickClosest(quant) {
    let best = null;
    for (const w of CANDIDATE_WIDTHS) {
      const hidden = makeHidden(w);
      const spec = buildQuickModel({
        name: `${name}-${targetBytes}b-${quant}`,
        inputDim,
        outputDim,
        hidden,
        size: `iso-${targetBytes}b`,
        quant,
        polar,
        entities,
        fastHead,
        seed,
      });
      const wireBytes = packModel(spec).length;
      const diff = Math.abs(wireBytes - targetBytes);
      if (!best || diff < best.diff) {
        best = {
          spec,
          wireBytes,
          params: countSpecParams(spec),
          hidden,
          diff,
        };
      }
    }
    return {
      spec: best.spec,
      wireBytes: best.wireBytes,
      params: best.params,
      hidden: best.hidden,
    };
  }

  const int8 = pickClosest('i8');
  const ternary = pickClosest('ternary');
  return {
    targetBytes,
    int8,
    ternary,
    paramMultiplier: Number((ternary.params / Math.max(1, int8.params)).toFixed(2)),
    wireRatio: Number((ternary.wireBytes / Math.max(1, int8.wireBytes)).toFixed(2)),
  };
}
