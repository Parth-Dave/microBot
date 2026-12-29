// Pure-JS 0-bit-exact reference kernel matching microbot/wasm/kernel.c instruction-for-instruction.
import {
  ARENA_BYTES,
  FAST_LEN,
  FAST_OFF,
  MEM_LEN,
  MEM_OFF,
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
} from './pack.js';

function clampI8(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

function clampI16(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

function dotI8(bufI8, wOff, xOff, len) {
  let sum = 0;
  for (let i = 0; i < len; i++) {
    sum = (sum + Math.imul(bufI8[wOff + i], bufI8[xOff + i])) | 0;
  }
  return sum;
}

function dotTernary2b(bufU8, bufI8, wOff, xOff, len) {
  let sum = 0;
  for (let i = 0; i < len; i++) {
    const code = (bufU8[wOff + (i >> 2)] >> ((i & 3) << 1)) & 3;
    if (code === 1) sum = (sum + bufI8[xOff + i]) | 0;
    else if (code === 2) sum = (sum - bufI8[xOff + i]) | 0;
  }
  return sum;
}

export class JsMicroKernel {
  constructor() {
    this.buffer = new ArrayBuffer(ARENA_BYTES);
    this.u8 = new Uint8Array(this.buffer);
    this.i8 = new Int8Array(this.buffer);
    this.i16 = new Int16Array(this.buffer);
    this.i32 = new Int32Array(this.buffer);
    this.dv = new DataView(this.buffer);
  }

  arena_ptr() { return 0; }
  fast_ptr() { return FAST_OFF; }
  mem_ptr() { return MEM_OFF; }
  arena_bytes() { return ARENA_BYTES; }
  is_simd() { return 0; }

  mem_reset() {
    this.i8.fill(0, MEM_OFF, MEM_OFF + MEM_LEN);
  }

  op_dense_i8(wOff, bOff, inOff, outOff, inDim, outDim, mul, shift, actMode) {
    const lo = actMode === 1 ? 0 : -127;
    const bBase = bOff >> 1;
    const oBase32 = outOff >> 2;
    for (let j = 0; j < outDim; j++) {
      const acc = dotI8(this.i8, wOff + j * inDim, inOff, inDim);
      const t = ((acc >> 4) + this.i16[bBase + j]) | 0;
      const y = Math.imul(t, mul) >> shift;
      if (actMode === 0) this.i32[oBase32 + j] = y;
      else this.i8[outOff + j] = clampI8(y, lo, 127);
    }
  }

  op_dense_ternary(wOff, bOff, inOff, outOff, inDim, outDim, mul, shift, actMode) {
    const rowBytes = (inDim + 3) >> 2;
    const lo = actMode === 1 ? 0 : -127;
    const bBase = bOff >> 1;
    const oBase32 = outOff >> 2;
    for (let j = 0; j < outDim; j++) {
      const acc = dotTernary2b(this.u8, this.i8, wOff + j * rowBytes, inOff, inDim);
      const t = (acc + this.i16[bBase + j]) | 0;
      const y = Math.imul(t, mul) >> shift;
      if (actMode === 0) this.i32[oBase32 + j] = y;
      else this.i8[outOff + j] = clampI8(y, lo, 127);
    }
  }

  op_polar_conv1d(wOff, bOff, inOff, outOff, nRays, cIn, cOut, mul, shift, actMode) {
    if (nRays === 0) return;
    const kw = 3 * cIn;
    const lo = actMode === 1 ? 0 : -127;
    const bBase = bOff >> 1;
    const oBase32 = outOff >> 2;
    for (let r = 0; r < nRays; r++) {
      const rp = (r + nRays - 1) % nRays;
      const rn = (r + 1) % nRays;
      const xp = inOff + rp * cIn;
      const xc = inOff + r * cIn;
      const xn = inOff + rn * cIn;
      for (let co = 0; co < cOut; co++) {
        const wc = wOff + co * kw;
        const acc = (
          dotI8(this.i8, wc, xp, cIn) +
          dotI8(this.i8, wc + cIn, xc, cIn) +
          dotI8(this.i8, wc + 2 * cIn, xn, cIn)
        ) | 0;
        const t = ((acc >> 4) + this.i16[bBase + co]) | 0;
        const y = Math.imul(t, mul) >> shift;
        const idx = r * cOut + co;
        if (actMode === 0) this.i32[oBase32 + idx] = y;
        else this.i8[outOff + idx] = clampI8(y, lo, 127);
      }
    }
  }

  op_polar_pool(inOff, outOff, nRays, channels) {
    if (nRays === 0) {
      for (let c = 0; c < channels * 2; c++) this.i8[outOff + c] = 0;
      return;
    }
    for (let c = 0; c < channels; c++) {
      let sum = 0;
      let mx = -128;
      for (let r = 0; r < nRays; r++) {
        const v = this.i8[inOff + r * channels + c];
        sum = (sum + v) | 0;
        if (v > mx) mx = v;
      }
      const avg = Math.trunc(sum / nRays);
      this.i8[outOff + c] = clampI8(avg, -127, 127);
      this.i8[outOff + channels + c] = clampI8(mx, -127, 127);
    }
  }

  op_set_pool(wOff, bOff, inOff, outOff, nItems, dIn, dOut, mul, shift) {
    if (nItems === 0) {
      for (let j = 0; j < dOut * 2; j++) this.i8[outOff + j] = 0;
      return;
    }
    const bBase = bOff >> 1;
    for (let j = 0; j < dOut; j++) {
      const wj = wOff + j * dIn;
      const bj = this.i16[bBase + j];
      let sum = 0;
      let mx = 0;
      for (let n = 0; n < nItems; n++) {
        const acc = dotI8(this.i8, wj, inOff + n * dIn, dIn);
        const t = ((acc >> 4) + bj) | 0;
        let y = Math.imul(t, mul) >> shift;
        if (y < 0) y = 0;
        else if (y > 127) y = 127;
        sum = (sum + y) | 0;
        if (y > mx) mx = y;
      }
      const avg = Math.trunc(sum / nItems);
      this.i8[outOff + j] = avg;
      this.i8[outOff + dOut + j] = mx;
    }
  }

  op_film(bufOff, gOff, bOff, dim, actMode) {
    const lo = actMode === 1 ? 0 : -127;
    for (let j = 0; j < dim; j++) {
      const y = ((Math.imul(this.i8[bufOff + j], 128 + this.i8[gOff + j])) >> 7) + this.i8[bOff + j];
      this.i8[bufOff + j] = clampI8(y, lo, 127);
    }
  }

  fast_reset() {
    const base = FAST_OFF >> 1;
    for (let i = 0; i < FAST_LEN; i++) this.i16[base + i] = 0;
  }

  fast_apply(featOff, out32Off, inDim, outDim, outShift) {
    if (inDim * outDim > FAST_LEN) return;
    const fBase = FAST_OFF >> 1;
    const oBase = out32Off >> 2;
    for (let o = 0; o < outDim; o++) {
      let sum = 0;
      const row = fBase + o * inDim;
      for (let i = 0; i < inDim; i++) {
        sum = (sum + Math.imul(this.i16[row + i], this.i8[featOff + i])) | 0;
      }
      this.i32[oBase + o] = (this.i32[oBase + o] + (sum >> outShift)) | 0;
    }
  }

  fast_update(featOff, errOff, inDim, outDim, lrShift, decayQ8) {
    if (inDim * outDim > FAST_LEN) return;
    const fBase = FAST_OFF >> 1;
    for (let o = 0; o < outDim; o++) {
      const eo = this.i8[errOff + o];
      const row = fBase + o * inDim;
      for (let i = 0; i < inDim; i++) {
        const decayed = Math.imul(this.i16[row + i], decayQ8) >> 8;
        const delta = Math.imul(eo, this.i8[featOff + i]) >> lrShift;
        this.i16[row + i] = clampI16(decayed + delta, -1024, 1024);
      }
    }
  }

  op_add(inOff, src2Off, outOff, dim, shift, actMode) {
    const lo = actMode === 1 ? 0 : -127;
    for (let j = 0; j < dim; j++) {
      const y = ((this.i8[inOff + j] + this.i8[src2Off + j]) | 0) >> shift;
      this.i8[outOff + j] = clampI8(y, lo, 127);
    }
  }

  op_ema_state(wOff, inOff, outOff, dim, memSlot, actMode) {
    if (memSlot + dim > MEM_LEN) return;
    const lo = actMode === 1 ? 0 : -127;
    const mBase = MEM_OFF + memSlot;
    for (let j = 0; j < dim; j++) {
      let alpha = 128 + this.i8[wOff + j];
      if (alpha < 8) alpha = 8;
      else if (alpha > 248) alpha = 248;
      const y = ((Math.imul(this.i8[mBase + j], alpha) + Math.imul(this.i8[inOff + j], 256 - alpha)) | 0) >> 8;
      const h = clampI8(y, lo, 127);
      this.i8[mBase + j] = h;
      this.i8[outOff + j] = h;
    }
  }

  op_set_attn(wOff, bOff, inOff, outOff, nItems, dIn, dOut, mul, shift) {
    if (nItems === 0) {
      for (let j = 0; j < dOut * 2; j++) this.i8[outOff + j] = 0;
      return;
    }
    const cnt = nItems > 32 ? 32 : nItems;
    const bBase = bOff >> 1;
    const scores = new Int32Array(cnt);
    let sSum = 0;
    const ws = wOff + dOut * dIn;
    const bs = this.i16[bBase + dOut];
    for (let n = 0; n < cnt; n++) {
      const acc = dotI8(this.i8, ws, inOff + n * dIn, dIn);
      const t = ((acc >> 4) + bs) | 0;
      let s = Math.imul(t, mul) >> shift;
      if (s < 1) s = 1;
      else if (s > 127) s = 127;
      scores[n] = s;
      sSum = (sSum + s) | 0;
    }
    if (sSum < 1) sSum = 1;

    for (let j = 0; j < dOut; j++) {
      const wj = wOff + j * dIn;
      const bj = this.i16[bBase + j];
      let wsum = 0;
      let mx = 0;
      for (let n = 0; n < cnt; n++) {
        const acc = dotI8(this.i8, wj, inOff + n * dIn, dIn);
        const t = ((acc >> 4) + bj) | 0;
        let y = Math.imul(t, mul) >> shift;
        if (y < 0) y = 0;
        else if (y > 127) y = 127;
        wsum = (wsum + Math.imul(scores[n], y)) | 0;
        if (y > mx) mx = y;
      }
      this.i8[outOff + j] = Math.trunc(wsum / sSum);
      this.i8[outOff + dOut + j] = mx;
    }
  }

  run_graph(descOff, numOps) {
    for (let k = 0; k < numOps; k++) {
      const d = descOff + k * OP_DESC_SIZE;
      const op = this.dv.getUint8(d);
      const actMode = this.dv.getUint8(d + 1);
      const shift = this.dv.getUint8(d + 2);
      const mul = this.dv.getInt16(d + 4, true);
      const p0 = this.dv.getUint16(d + 6, true);
      const p1 = this.dv.getUint16(d + 8, true);
      const p2 = this.dv.getUint16(d + 10, true);
      const wOff = this.dv.getUint32(d + 12, true);
      const bOff = this.dv.getUint32(d + 16, true);
      const inOff = this.dv.getUint32(d + 20, true);
      const outOff = this.dv.getUint32(d + 24, true);
      switch (op) {
        case OP_DENSE_I8:
          this.op_dense_i8(wOff, bOff, inOff, outOff, p0, p1, mul, shift, actMode);
          break;
        case OP_DENSE_TERNARY:
          this.op_dense_ternary(wOff, bOff, inOff, outOff, p0, p1, mul, shift, actMode);
          break;
        case OP_POLAR_CONV1D:
          this.op_polar_conv1d(wOff, bOff, inOff, outOff, p0, p1, p2, mul, shift, actMode);
          break;
        case OP_POLAR_POOL:
          this.op_polar_pool(inOff, outOff, p0, p1);
          break;
        case OP_SET_POOL:
          this.op_set_pool(wOff, bOff, inOff, outOff, p0, p1, p2, mul, shift);
          break;
        case OP_FILM:
          this.op_film(inOff, wOff, bOff, p0, actMode);
          break;
        case OP_FAST_APPLY:
          this.fast_apply(inOff, outOff, p0, p1, shift);
          break;
        case OP_ADD:
          this.op_add(inOff, bOff, outOff, p0, shift, actMode);
          break;
        case OP_EMA_STATE:
          this.op_ema_state(wOff, inOff, outOff, p0, p1, actMode);
          break;
        case OP_SET_ATTN:
          this.op_set_attn(wOff, bOff, inOff, outOff, p0, p1, p2, mul, shift);
          break;
        default:
          break;
      }
    }
  }
}
