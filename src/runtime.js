// Unified MicroBot runtime: auto-selects WASM SIMD -> WASM Scalar -> Pure JS (0-bit exact).
import { JsMicroKernel } from './js-kernel.js';
import { estimateGraphMacs, validateSpec } from './graph.js';
import {
  ARENA_BYTES,
  FAST_LEN,
  FAST_OFF,
  IO_OFF,
  MEM_LEN,
  MEM_OFF,
  MODEL_LIMIT,
  OP_ADD,
  OP_DENSE_I8,
  OP_DENSE_TERNARY,
  OP_DESC_SIZE,
  OP_EMA_STATE,
  OP_FAST_APPLY,
  OP_FILM,
  OP_POLAR_CONV1D,
  OP_POLAR_POOL,
  OP_SET_ATTN,
  OP_SET_POOL,
  align16,
  fromBase64Url,
  packTernary2Bit,
  toBase64Url,
  unpackModel,
} from './pack.js';

function wrapWasmInstance(name, inst) {
  const ex = inst.exports;
  const base = ex.arena_ptr();
  return {
    name,
    ex,
    base,
    buffer: ex.memory.buffer,
    u8: new Uint8Array(ex.memory.buffer, base, ARENA_BYTES),
    i8: new Int8Array(ex.memory.buffer, base, ARENA_BYTES),
    i16: new Int16Array(ex.memory.buffer, base, ARENA_BYTES >> 1),
    i32: new Int32Array(ex.memory.buffer, base, ARENA_BYTES >> 2),
    dv: new DataView(ex.memory.buffer, base, ARENA_BYTES),
  };
}

function createJsBackend() {
  const js = new JsMicroKernel();
  return {
    name: 'js',
    ex: js,
    base: 0,
    buffer: js.buffer,
    u8: js.u8,
    i8: js.i8,
    i16: js.i16,
    i32: js.i32,
    dv: js.dv,
  };
}

function createBackend(wasmSimdBytes, wasmScalarBytes, forceBackend, wasmModule = null) {
  const WA = globalThis.WebAssembly;
  if (forceBackend !== 'js' && WA) {
    if (wasmModule) {
      const inst = new WA.Instance(wasmModule, {});
      const name = inst.exports.is_simd && inst.exports.is_simd() ? 'wasm-simd' : 'wasm-scalar';
      return wrapWasmInstance(name, inst);
    }
    if (wasmSimdBytes && (forceBackend === 'wasm-simd' || !forceBackend)) {
      try {
        const mod = new WA.Module(wasmSimdBytes);
        return wrapWasmInstance('wasm-simd', new WA.Instance(mod, {}));
      } catch (err) {
        if (forceBackend === 'wasm-simd') throw err;
      }
    }
    if (wasmScalarBytes && (forceBackend === 'wasm-scalar' || !forceBackend)) {
      try {
        const mod = new WA.Module(wasmScalarBytes);
        return wrapWasmInstance('wasm-scalar', new WA.Instance(mod, {}));
      } catch (err) {
        if (forceBackend === 'wasm-scalar') throw err;
      }
    }
  }
  return createJsBackend();
}

export class MicroBot {
  constructor(modelSpec, backend, opts = {}) {
    if (opts.validate !== false) validateSpec(modelSpec);
    this.spec = modelSpec;
    this.b = backend;
    this.backend = backend.name;
    this.meta = modelSpec.meta ?? {};
    this.chips = new Map();
    for (const c of modelSpec.chips ?? []) this.chips.set(c.name, c);
    this.ops = modelSpec.ops ?? [];
    this.descOff = 0;
    this.arenaUsed = 0;
    this.filmSlots = [];
    this.activeChip = null;
    this.activeChipKey = null;
    this.macsPerForward = estimateGraphMacs(modelSpec);
    this.statsCounters = { runs: 0, adapts: 0 };
    this.lastInputOff = this.meta.inputOff ?? IO_OFF;
    this.lastOutputOff = this.meta.outputOff ?? (IO_OFF + 512);
    this.lastOutputDim = this.meta.outputDim ?? 0;
    this.mountModel();
  }

  static load(mbotBytes, opts = {}) {
    const spec = mbotBytes instanceof Uint8Array || mbotBytes instanceof ArrayBuffer
      ? unpackModel(mbotBytes)
      : mbotBytes;
    const backend = createBackend(opts.wasmSimdBytes, opts.wasmScalarBytes, opts.forceBackend, opts.wasmModule ?? null);
    return new MicroBot(spec, backend, opts);
  }

  mountModel() {
    const { u8, i8, i16, dv } = this.b;
    const numOps = this.ops.length;
    this.descOff = 0;
    let cursor = align16(numOps * OP_DESC_SIZE);
    this.filmSlots = [];
    this.memoryBytes = 0;

    for (let k = 0; k < numOps; k++) {
      const op = this.ops[k];
      if (op.op === OP_EMA_STATE) {
        this.memoryBytes = Math.max(this.memoryBytes, (op.p1 ?? 0) + op.p0);
      }
      let wOff = 0;
      let bOff = 0;

      if (op.op === OP_ADD) {
        bOff = op.src2Off ?? 0;
      } else if (op.op === OP_FILM) {
        wOff = cursor;
        const dim = op.p0;
        cursor = align16(cursor + dim);
        bOff = cursor;
        cursor = align16(cursor + dim);
        if (cursor > MODEL_LIMIT) throw new RangeError('Model exceeds 192 KB L1 arena limit');
        const g = op.gamma ?? new Int8Array(dim);
        const bt = op.beta ?? new Int8Array(dim);
        for (let i = 0; i < dim; i++) i8[wOff + i] = g[i] ?? 0;
        for (let i = 0; i < dim; i++) i8[bOff + i] = bt[i] ?? 0;
        this.filmSlots.push({ opIndex: k, gOff: wOff, bOff, dim, baseGamma: g, baseBeta: bt });
      } else if (op.weights && op.weights.length) {
        wOff = cursor;
        if (op.op === OP_DENSE_TERNARY) {
          const packed = packTernary2Bit(op.weights, op.p0, op.p1);
          if (cursor + packed.length > MODEL_LIMIT) throw new RangeError('Model exceeds 192 KB L1 arena limit');
          u8.set(packed, wOff);
          cursor = align16(cursor + packed.length);
        } else {
          if (cursor + op.weights.length > MODEL_LIMIT) throw new RangeError('Model exceeds 192 KB L1 arena limit');
          i8.set(op.weights, wOff);
          cursor = align16(cursor + op.weights.length);
        }
        const biasLen = op.op === OP_EMA_STATE
          ? 0
          : (op.bias && op.bias.length
            ? op.bias.length
            : (op.op === OP_POLAR_CONV1D || op.op === OP_SET_POOL ? (op.p2 ?? 0) : (op.op === OP_SET_ATTN ? ((op.p2 ?? 0) + 1) : (op.p1 ?? 0))));
        if (biasLen > 0) {
          bOff = cursor;
          if (cursor + biasLen * 2 > MODEL_LIMIT) throw new RangeError('Model exceeds 192 KB L1 arena limit');
          const bBase = bOff >> 1;
          if (op.bias && op.bias.length) {
            for (let i = 0; i < biasLen; i++) i16[bBase + i] = op.bias[i];
          } else {
            for (let i = 0; i < biasLen; i++) i16[bBase + i] = 0;
          }
          cursor = align16(cursor + biasLen * 2);
        }
      }

      const d = this.descOff + k * OP_DESC_SIZE;
      dv.setUint8(d, op.op);
      dv.setUint8(d + 1, op.actMode ?? 0);
      dv.setUint8(d + 2, op.shift ?? 0);
      dv.setUint8(d + 3, 0);
      dv.setInt16(d + 4, op.mul ?? 1, true);
      dv.setUint16(d + 6, op.p0 ?? 0, true);
      dv.setUint16(d + 8, op.p1 ?? 0, true);
      dv.setUint16(d + 10, op.p2 ?? 0, true);
      dv.setUint32(d + 12, wOff, true);
      dv.setUint32(d + 16, bOff, true);
      dv.setUint32(d + 20, op.inOff ?? 0, true);
      dv.setUint32(d + 24, op.outOff ?? 0, true);
    }

    this.arenaUsed = cursor;
    this.b.ex.fast_reset();
    if (this.b.ex.mem_reset) this.b.ex.mem_reset();
  }

  /** Apply a named personality chip, composed recipe, or reset to base FiLM when null.
   *  Dynamic `{ gamma, beta }` or `{ layers }` objects are always copied into the arena. */
  composeChips(recipe, opts = {}) {
    const composed = composeChips(this, recipe, opts);
    if (opts.apply !== false) this.useChip(composed);
    return composed;
  }

  /** Apply a named personality chip (or reset to base FiLM when null).
   *  Dynamic `{ gamma, beta }` objects are always copied into the arena so live style sliders never hit stale cache. */
  useChip(nameOrObj) {
    const isCacheable = nameOrObj === null || nameOrObj === undefined || typeof nameOrObj === 'string';
    const chipKey = nameOrObj === null || nameOrObj === undefined
      ? '__base__'
      : (typeof nameOrObj === 'string' ? `name:${nameOrObj}` : null);
    if (isCacheable && chipKey === this.activeChipKey) return this.activeChip;

    const chip = typeof nameOrObj === 'string' ? (this.chips.get(nameOrObj) ?? null) : (nameOrObj ?? null);
    this.activeChip = chip;
    this.activeChipKey = isCacheable ? chipKey : null;
    if (!this.filmSlots.length) return chip;

    const { i8 } = this.b;
    const totalFilmDim = this.filmSlots.reduce((s, slot) => s + slot.dim, 0);
    const useFlatSplit = !chip?.layers && this.filmSlots.length > 1
      && chip?.gamma && chip?.beta
      && chip.gamma.length >= totalFilmDim && chip.beta.length >= totalFilmDim;
    let flatOff = 0;
    for (let s = 0; s < this.filmSlots.length; s++) {
      const slot = this.filmSlots[s];
      if (chip?.layers?.[s]?.gamma && chip?.layers?.[s]?.beta) {
        const layerChip = chip.layers[s];
        for (let i = 0; i < slot.dim; i++) {
          i8[slot.gOff + i] = layerChip.gamma[i] ?? slot.baseGamma[i] ?? 0;
          i8[slot.bOff + i] = layerChip.beta[i] ?? slot.baseBeta[i] ?? 0;
        }
      } else if (useFlatSplit) {
        for (let i = 0; i < slot.dim; i++) {
          i8[slot.gOff + i] = chip.gamma[flatOff + i] ?? slot.baseGamma[i] ?? 0;
          i8[slot.bOff + i] = chip.beta[flatOff + i] ?? slot.baseBeta[i] ?? 0;
        }
        flatOff += slot.dim;
      } else if (chip && chip.gamma && chip.beta) {
        for (let i = 0; i < slot.dim; i++) {
          i8[slot.gOff + i] = chip.gamma[i] ?? slot.baseGamma[i] ?? 0;
          i8[slot.bOff + i] = chip.beta[i] ?? slot.baseBeta[i] ?? 0;
        }
      } else {
        for (let i = 0; i < slot.dim; i++) {
          i8[slot.gOff + i] = slot.baseGamma[i] ?? 0;
          i8[slot.bOff + i] = slot.baseBeta[i] ?? 0;
        }
      }
    }
    return chip;
  }

  /** Update entity count dynamically for an OP_SET_POOL node. */
  setEntityCount(opIndex, nItems) {
    const d = this.descOff + opIndex * OP_DESC_SIZE;
    this.b.dv.setUint16(d + 6, Math.max(0, nItems | 0), true);
  }

  /** Write Int8 inputs to an arena offset. */
  writeI8(off, arr) {
    const i8 = this.b.i8;
    for (let i = 0; i < arr.length; i++) i8[off + i] = arr[i];
  }

  /** Read Int8 values from an arena offset. */
  readI8(off, len) {
    return new Int8Array(this.b.i8.subarray(off, off + len));
  }

  /** Read Int32 values from an arena offset. */
  readI32(off, len) {
    const base = off >> 2;
    return new Int32Array(this.b.i32.subarray(base, base + len));
  }

  /** Pass an exact-size Int32Array as output to reuse it. Otherwise return a fresh copy. */
  run({
    inputs = null, inputOff = this.lastInputOff, chip = undefined, extraWrites = null,
    outputOff = this.lastOutputOff, outputDim = this.lastOutputDim, clearOutput = false, output = null,
  } = {}) {
    if (output !== null && (!(output instanceof Int32Array) || output.length !== outputDim || output.buffer === this.b.buffer)) {
      throw new TypeError(`output must be an external Int32Array of length ${outputDim}`);
    }
    if (chip !== undefined) this.useChip(chip);
    if (clearOutput && outputDim > 0) {
      const base = outputOff >> 2;
      this.b.i32.fill(0, base, base + outputDim);
    }
    if (inputs) this.writeI8(inputOff, inputs);
    if (extraWrites) {
      for (let i = 0; i < extraWrites.length; i++) {
        this.writeI8(extraWrites[i].off, extraWrites[i].data);
      }
    }
    this.b.ex.run_graph(this.descOff, this.ops.length);
    this.statsCounters.runs += 1;
    if (output !== null) {
      const base = outputOff >> 2;
      for (let i = 0; i < outputDim; i++) output[i] = this.b.i32[base + i];
      return output;
    }
    return outputDim > 0 ? this.readI32(outputOff, outputDim) : null;
  }

  /**
   * Run the mounted graph using named input tensors from `this.meta.inputs` (no raw byte offsets required).
   * Supports optional `entityCount` for OP_SET_POOL nodes.
   */
  runNamed(namedInputs = {}, {
    entityCount = undefined, chip = undefined, clearOutput = undefined,
    outputOff = this.lastOutputOff, outputDim = this.lastOutputDim, output = null,
  } = {}) {
    const inputMap = this.meta.inputs ?? {};
    const extraWrites = [];
    let primaryData = null;
    let primaryOff = this.lastInputOff;

    for (const [name, data] of Object.entries(namedInputs ?? {})) {
      if (!data) continue;
      const off = inputMap[name];
      if (off === undefined) {
        if (name === 'scalar' && this.meta.scalarOff !== undefined) extraWrites.push({ off: this.meta.scalarOff, data });
        else if (name === 'polar' && this.meta.polarOff !== undefined) extraWrites.push({ off: this.meta.polarOff, data });
        else if (name === 'entities' && this.meta.entitiesOff !== undefined) extraWrites.push({ off: this.meta.entitiesOff, data });
        continue;
      }
      if (primaryData === null && off === this.lastInputOff) {
        primaryData = data;
        primaryOff = off;
      } else {
        extraWrites.push({ off, data });
      }
    }

    if (entityCount !== undefined) {
      const setPoolIdx = this.ops.findIndex((o) => o.op === OP_SET_POOL || o.op === OP_SET_ATTN);
      if (setPoolIdx >= 0) this.setEntityCount(setPoolIdx, entityCount);
    }

    const shouldClear = clearOutput ?? (this.ops?.[this.ops.length - 1]?.op === OP_FAST_APPLY);
    return this.run({
      inputs: primaryData,
      inputOff: primaryOff,
      extraWrites: extraWrites.length ? extraWrites : null,
      chip,
      clearOutput: shouldClear,
      outputOff,
      outputDim,
      output,
    });
  }

  /** Zero the 128-byte Fast-Weights memory. */
  resetFast() {
    this.b.ex.fast_reset();
  }

  /** Zero the 256-byte recurrent EMA state memory. */
  resetMemory() {
    if (this.b.ex.mem_reset) this.b.ex.mem_reset();
    else this.b.i8.fill(0, MEM_OFF, MEM_OFF + MEM_LEN);
  }

  /** Read a slice of the 256-byte recurrent EMA state memory. */
  readMemory(len = MEM_LEN, off = 0) {
    return new Int8Array(this.b.i8.subarray(MEM_OFF + off, MEM_OFF + off + len));
  }

  /** Apply 128-byte Fast-Weights directly to an Int32 output vector. */
  applyFast(featI8, out32Off, outShift = 7, featOff = null, outDim = null) {
    const resolvedFeatOff = featOff ?? this.meta.fastScratchOff ?? (IO_OFF + 3584);
    const inDim = featI8.length;
    const od = outDim ?? Math.floor(FAST_LEN / Math.max(1, inDim));
    this.writeI8(resolvedFeatOff, featI8);
    this.b.ex.fast_apply(resolvedFeatOff, out32Off, inDim, od, outShift);
  }

  /** Deterministic online gradient update on the 128-byte Fast-Weights (int16[64]). */
  adaptFast(featI8, errI8, { lrShift = 8, decayQ8 = 250, featOff = null, errOff = null } = {}) {
    const resolvedFeatOff = featOff ?? this.meta.fastScratchOff ?? (IO_OFF + 3584);
    const resolvedErrOff = errOff ?? (resolvedFeatOff + 128);
    if (featOff === null && errOff === null && this.meta.fastScratchOff === undefined) {
      const outEnd = (this.lastOutputOff ?? 0) + (this.lastOutputDim ?? 0) * 4;
      if (outEnd > resolvedFeatOff || resolvedErrOff + errI8.length > FAST_OFF) {
        throw new RangeError(
          `Fast-Weights scratch buffers [${resolvedFeatOff}, ${resolvedErrOff + errI8.length}) overlap model IO (end=${outEnd}); set meta.fastScratchOff or pass explicit featOff/errOff`,
        );
      }
    }
    this.writeI8(resolvedFeatOff, featI8);
    this.writeI8(resolvedErrOff, errI8);
    this.b.ex.fast_update(resolvedFeatOff, resolvedErrOff, featI8.length, errI8.length, lrShift, decayQ8);
    this.statsCounters.adapts += 1;
  }

  /** Read raw 128-byte Fast-Weights view (int16[64]). */
  getFastWeights() {
    const base = FAST_OFF >> 1;
    return new Int16Array(this.b.i16.subarray(base, base + FAST_LEN));
  }

  /** Export the 128-byte Fast-Weights mind as a ~171-char Base64URL string. */
  exportMind() {
    const bytes = new Uint8Array(128);
    bytes.set(this.b.u8.subarray(FAST_OFF, FAST_OFF + 128));
    return toBase64Url(bytes);
  }

  /** Import a previously exported 128-byte Fast-Weights mind token. */
  importMind(token) {
    const bytes = fromBase64Url(token);
    if (bytes.length !== 128) throw new RangeError(`Mind token must decode to 128 bytes, got ${bytes.length}`);
    this.b.u8.set(bytes, FAST_OFF);
  }

  /** Save learned state only. Keep the existing token format for non-recurrent bots. */
  saveMemory() {
    if (!this.memoryBytes) return this.exportMind();
    const ema = this.b.u8.subarray(MEM_OFF, MEM_OFF + this.memoryBytes);
    const fast = this.b.u8.subarray(FAST_OFF, FAST_OFF + 128);
    return `m1.${toBase64Url(ema)}.${fast.some(Boolean) ? toBase64Url(fast) : '-'}`;
  }

  /** Restore into the same model. Validate both banks before changing either. */
  loadMemory(token) {
    if (typeof token !== 'string') throw new TypeError('Expected a memory token');
    if (!token.startsWith('m1.')) {
      this.importMind(token);
      this.resetMemory();
      return;
    }
    const parts = token.split('.');
    if (!this.memoryBytes || parts.length !== 3) throw new RangeError('Incompatible memory token');
    const decode = (text, len) => {
      if (text.length !== Math.ceil(len * 4 / 3)) throw new RangeError('Wrong memory size');
      const bytes = fromBase64Url(text);
      if (toBase64Url(bytes) !== text) throw new RangeError('Invalid memory encoding');
      return bytes;
    };
    const ema = decode(parts[1], this.memoryBytes);
    const fast = parts[2] === '-' ? null : decode(parts[2], 128);
    this.resetMemory();
    this.b.u8.set(ema, MEM_OFF);
    if (fast) this.b.u8.set(fast, FAST_OFF);
    else this.resetFast();
  }

  stats() {
    const counts = {
      denseI8: 0, denseTernary: 0, polarConv1d: 0, polarPool: 0, setPool: 0, setAttn: 0, film: 0, fastApply: 0, add: 0, emaState: 0,
    };
    let paramCount = 0;
    for (const op of this.ops) {
      if (op.op === OP_DENSE_I8) counts.denseI8++;
      else if (op.op === OP_DENSE_TERNARY) counts.denseTernary++;
      else if (op.op === OP_POLAR_CONV1D) counts.polarConv1d++;
      else if (op.op === OP_POLAR_POOL) counts.polarPool++;
      else if (op.op === OP_SET_POOL) counts.setPool++;
      else if (op.op === OP_SET_ATTN) counts.setAttn++;
      else if (op.op === OP_FILM) counts.film++;
      else if (op.op === OP_FAST_APPLY) counts.fastApply++;
      else if (op.op === OP_ADD) counts.add++;
      else if (op.op === OP_EMA_STATE) counts.emaState++;
      if (op.weights) paramCount += op.weights.length;
      if (op.bias) paramCount += op.bias.length;
    }
    return {
      backend: this.backend,
      wireBytes: this.spec.wireBytes ?? 0,
      arenaUsedBytes: this.arenaUsed,
      fastWeightsBytes: 128,
      opCount: this.ops.length,
      chipCount: this.chips.size,
      paramCount,
      macsPerForward: this.macsPerForward,
      runs: this.statsCounters.runs,
      adapts: this.statsCounters.adapts,
      ops: counts,
    };
  }
}

/**
 * Browser-safe async WASM compilation (avoids synchronous >4 KB main-thread RangeError
 * in Chrome/Firefox/Safari). Compile once and pass `wasmModule` to multiple `MicroBot.load()` calls.
 */
export async function compileWasm(wasmSimdBytes, wasmScalarBytes = null, forceBackend = null) {
  const WA = globalThis.WebAssembly;
  if (forceBackend === 'js' || !WA) return { wasmModule: null, backend: 'js' };
  if (wasmSimdBytes && (forceBackend === 'wasm-simd' || !forceBackend)) {
    try {
      const mod = await WA.compile(wasmSimdBytes);
      return { wasmModule: mod, backend: 'wasm-simd' };
    } catch (err) {
      if (forceBackend === 'wasm-simd') throw err;
    }
  }
  if (wasmScalarBytes && (forceBackend === 'wasm-scalar' || !forceBackend)) {
    try {
      const mod = await WA.compile(wasmScalarBytes);
      return { wasmModule: mod, backend: 'wasm-scalar' };
    } catch (err) {
      if (forceBackend === 'wasm-scalar') throw err;
    }
  }
  return { wasmModule: null, backend: 'js' };
}

/** Browser-safe async loader with automatic wasm-simd -> wasm-scalar -> js fallback. */
export async function loadMicroBotAsync(mbotBytes, opts = {}) {
  const spec = mbotBytes instanceof Uint8Array || mbotBytes instanceof ArrayBuffer
    ? unpackModel(mbotBytes)
    : mbotBytes;
  if (opts.wasmModule || opts.forceBackend === 'js') {
    return MicroBot.load(spec, opts);
  }
  const { wasmModule } = await compileWasm(opts.wasmSimdBytes, opts.wasmScalarBytes, opts.forceBackend);
  if (!wasmModule) return new MicroBot(spec, createJsBackend(), opts);
  const WA = globalThis.WebAssembly;
  const inst = await WA.instantiate(wasmModule, {});
  const name = inst.exports.is_simd && inst.exports.is_simd() ? 'wasm-simd' : 'wasm-scalar';
  return new MicroBot(spec, wrapWasmInstance(name, inst), opts);
}

/**
 * Compose multiple FiLM personality chips at runtime with ZERO retraining and ZERO extra model bytes.
 * Supports:
 *   1. Weighted / mean-centered additive composition:
 *        composeChips(bot, [
 *          { name: 'easy', weight: 1.0 },
 *          { name: 'del',  weight: 0.8, center: ['mum','che','kol','ben','del','hyd','jai','ahm','dha','luc'] },
 *        ]) -> { gamma: Int8Array, beta: Int8Array }
 *   2. Layer-split Dual-FiLM composition (one chip or recipe per OP_FILM slot):
 *        composeChips(bot, { layers: ['easy', 'del'] })
 *        -> { layers: [{ gamma, beta }, { gamma, beta }] }
 */
export function composeChips(botOrChips, recipe, opts = {}) {
  const chipsMap = botOrChips?.chips instanceof Map
    ? botOrChips.chips
    : (botOrChips instanceof Map ? botOrChips : new Map(Object.entries(botOrChips ?? {})));
  const filmSlots = Array.isArray(botOrChips?.filmSlots) ? botOrChips.filmSlots : null;
  const clampI8 = (v) => {
    const r = Math.round(v);
    return r < -127 ? -127 : (r > 127 ? 127 : r);
  };
  const resolveChip = (ref) => {
    if (!ref) return null;
    if (typeof ref === 'string') return chipsMap.get(ref) ?? null;
    if (ref.gamma && ref.beta) return ref;
    if (ref.chip) return resolveChip(ref.chip);
    if (ref.name) return chipsMap.get(ref.name) ?? null;
    return null;
  };
  const computeMean = (groupNames, dim) => {
    const mg = new Float32Array(dim);
    const mb = new Float32Array(dim);
    let cnt = 0;
    for (const gn of groupNames ?? []) {
      const c = resolveChip(gn);
      if (!c?.gamma || !c?.beta) continue;
      for (let i = 0; i < dim; i += 1) {
        mg[i] += c.gamma[i] ?? 0;
        mb[i] += c.beta[i] ?? 0;
      }
      cnt += 1;
    }
    if (cnt > 0) {
      for (let i = 0; i < dim; i += 1) { mg[i] /= cnt; mb[i] /= cnt; }
    }
    return { mg, mb };
  };
  const buildFlat = (items) => {
    if (!Array.isArray(items) || items.length === 0) return null;
    let dim = opts.dim ?? (filmSlots?.length ? filmSlots.reduce((s, sl) => s + sl.dim, 0) : 0);
    if (!dim) {
      for (const it of items) {
        const c = resolveChip(typeof it === 'string' ? it : (it?.chip ?? it?.name ?? it));
        if (c?.gamma?.length) dim = Math.max(dim, c.gamma.length);
      }
    }
    if (!dim) return null;
    const accG = new Float32Array(dim);
    const accB = new Float32Array(dim);
    for (const rawItem of items) {
      if (!rawItem) continue;
      const item = typeof rawItem === 'string' ? { name: rawItem, weight: 1 } : rawItem;
      const c = resolveChip(item);
      if (!c?.gamma || !c?.beta) continue;
      const w = Number.isFinite(item.weight) ? item.weight : 1;
      const centerList = item.center ?? opts.centerGroup ?? null;
      const mean = centerList ? computeMean(centerList, dim) : null;
      for (let i = 0; i < dim; i += 1) {
        const g = (c.gamma[i] ?? 0) - (mean ? mean.mg[i] : 0);
        const b = (c.beta[i] ?? 0) - (mean ? mean.mb[i] : 0);
        accG[i] += w * g;
        accB[i] += w * b;
      }
    }
    const gamma = new Int8Array(dim);
    const beta = new Int8Array(dim);
    for (let i = 0; i < dim; i += 1) {
      gamma[i] = clampI8(accG[i]);
      beta[i] = clampI8(accB[i]);
    }
    return { gamma, beta };
  };

  if (recipe && !Array.isArray(recipe) && Array.isArray(recipe.layers)) {
    const slotDims = filmSlots?.length
      ? filmSlots.map((s) => s.dim)
      : recipe.layers.map((l) => {
        const flat = Array.isArray(l) ? buildFlat(l) : buildFlat([l]);
        return flat ? flat.gamma.length : 0;
      });
    const layers = [];
    let flatOff = 0;
    for (let s = 0; s < recipe.layers.length; s += 1) {
      const sd = slotDims[s] ?? 0;
      const spec = recipe.layers[s];
      if (!spec || sd === 0) {
        layers.push({ gamma: new Int8Array(sd), beta: new Int8Array(sd) });
        flatOff += sd;
        continue;
      }
      const items = Array.isArray(spec) ? spec : [spec];
      const flat = buildFlat(items);
      if (!flat) {
        layers.push({ gamma: new Int8Array(sd), beta: new Int8Array(sd) });
      } else if (flat.gamma.length >= flatOff + sd) {
        layers.push({
          gamma: new Int8Array(flat.gamma.subarray(flatOff, flatOff + sd)),
          beta: new Int8Array(flat.beta.subarray(flatOff, flatOff + sd)),
        });
      } else {
        layers.push({
          gamma: new Int8Array(flat.gamma.subarray(0, Math.min(sd, flat.gamma.length))),
          beta: new Int8Array(flat.beta.subarray(0, Math.min(sd, flat.beta.length))),
        });
      }
      flatOff += sd;
    }
    return { layers };
  }

  return buildFlat(Array.isArray(recipe) ? recipe : [recipe]);
}

MicroBot.compileWasm = compileWasm;
MicroBot.loadAsync = loadMicroBotAsync;
