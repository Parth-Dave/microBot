// .mbot binary format packer, unpacker, FNV-1a checksum, and Base-3 / 2-bit ternary codecs.
// Zero dependencies, zero DOM assumptions, works in Browser, Node, and Workers.

export const MBOT_MAGIC = 'MBOT';
export const MBOT_VERSION = 1;

export const ARENA_BYTES = 262144;
export const MODEL_LIMIT = 0x30000;
export const SCRATCH_A_OFF = 0x30000;
export const SCRATCH_B_OFF = 0x32000;
export const IO_OFF = 0x34000;
export const FAST_OFF = 0x35000;
export const FAST_LEN = 64;
export const FILM_ACTIVE_OFF = 0x35080;
export const MEM_OFF = 0x36000;
export const MEM_LEN = 256;
export const OP_DESC_SIZE = 28;

export const OP_DENSE_I8 = 1;
export const OP_DENSE_TERNARY = 2;
export const OP_POLAR_CONV1D = 3;
export const OP_POLAR_POOL = 4;
export const OP_SET_POOL = 5;
export const OP_FILM = 6;
export const OP_FAST_APPLY = 7;
export const OP_ADD = 8;
export const OP_EMA_STATE = 9;
export const OP_SET_ATTN = 10;

export const FMT_I8 = 0;
export const FMT_TERNARY_B3 = 1;

export const ACT_LINEAR = 0;
export const ACT_RELU = 1;
export const ACT_HARDTANH = 2;

const te = new TextEncoder();
const td = new TextDecoder();

export function align16(n) {
  return (n + 15) & ~15;
}

export function fnv1a32(bytes, start = 0, end = bytes.length) {
  let h = 0x811c9dc5 >>> 0;
  for (let i = start; i < end; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

/**
 * Quantize Float32/Array weights to ternary trits {-1, 0, +1} using absmean thresholding.
 * Threshold = thresholdScale * mean(|w|). Returns { trits: Int8Array, scale: number, sparsity: number }.
 */
export function quantizeTernary(weights, thresholdScale = 0.5) {
  const n = weights.length;
  const trits = new Int8Array(n);
  if (n === 0) return { trits, scale: 1, sparsity: 1 };
  let absSum = 0;
  for (let i = 0; i < n; i++) absSum += Math.abs(weights[i]);
  const meanAbs = absSum / n;
  const thr = Math.max(1e-8, meanAbs * thresholdScale);
  let zeros = 0;
  for (let i = 0; i < n; i++) {
    const v = weights[i];
    if (v > thr) trits[i] = 1;
    else if (v < -thr) trits[i] = -1;
    else { trits[i] = 0; zeros++; }
  }
  return { trits, scale: meanAbs || 1, sparsity: zeros / n };
}

/** Quantize Float32/Array weights to symmetric Int8 [-127, 127]. */
export function quantizeInt8(weights, maxAbsOverride = null) {
  const n = weights.length;
  const out = new Int8Array(n);
  if (n === 0) return { q: out, scale: 1 };
  let maxAbs = maxAbsOverride ?? 0;
  if (maxAbsOverride === null) {
    for (let i = 0; i < n; i++) {
      const a = Math.abs(weights[i]);
      if (a > maxAbs) maxAbs = a;
    }
  }
  const scale = maxAbs > 1e-8 ? maxAbs / 127 : 1;
  for (let i = 0; i < n; i++) {
    let v = Math.round(weights[i] / scale);
    if (v < -127) v = -127;
    else if (v > 127) v = 127;
    out[i] = v;
  }
  return { q: out, scale };
}

/**
 * Base-3 wire packer: packs 5 trits {-1, 0, +1} per byte (1.60 bits/weight).
 * Mapping: -1 -> 0, 0 -> 1, +1 -> 2.
 */
export function packTernaryBase3(trits) {
  const count = trits.length;
  const out = new Uint8Array(Math.ceil(count / 5));
  for (let i = 0, o = 0; i < count; i += 5, o++) {
    let byte = 0;
    let pow = 1;
    for (let k = 0; k < 5; k++) {
      const idx = i + k;
      const t = idx < count ? trits[idx] : 0;
      const d = t < 0 ? 0 : (t > 0 ? 2 : 1);
      byte += d * pow;
      pow *= 3;
    }
    out[o] = byte;
  }
  return out;
}

/** Unpack Base-3 wire bytes back to `count` ternary trits {-1, 0, +1}. */
export function unpackTernaryBase3(bytes, count) {
  const expected = Math.ceil(count / 5);
  if (bytes.length < expected) {
    throw new RangeError(`Truncated Base-3 ternary data: need ${expected} B, got ${bytes.length} B`);
  }
  const out = new Int8Array(count);
  for (let i = 0, o = 0; i < count; i += 5, o++) {
    let byte = bytes[o];
    if (byte >= 243) throw new RangeError(`Invalid Base-3 byte ${byte} at offset ${o}`);
    for (let k = 0; k < 5 && i + k < count; k++) {
      const d = byte % 3;
      byte = (byte - d) / 3;
      out[i + k] = d - 1;
    }
  }
  return out;
}

/**
 * Pack flat ternary trits {-1, 0, +1} into 2-bit runtime rows for zero-multiply WASM SIMD.
 * Mapping: 0 -> 00, +1 -> 01, -1 -> 10.
 * Row stride = Math.ceil(inDim / 4) bytes.
 */
export function packTernary2Bit(trits, inDim = trits.length, outDim = 1) {
  const rowBytes = (inDim + 3) >> 2;
  const out = new Uint8Array(rowBytes * outDim);
  for (let r = 0; r < outDim; r++) {
    const srcBase = r * inDim;
    const dstBase = r * rowBytes;
    for (let i = 0; i < inDim; i++) {
      const t = trits[srcBase + i];
      const code = t > 0 ? 1 : (t < 0 ? 2 : 0);
      out[dstBase + (i >> 2)] |= code << ((i & 3) << 1);
    }
  }
  return out;
}

/** Base64URL encode bytes (no padding). */
export function toBase64Url(bytes) {
  const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_';
  let out = '';
  for (let i = 0; i < bytes.length; i += 3) {
    const b0 = bytes[i];
    const b1 = i + 1 < bytes.length ? bytes[i + 1] : 0;
    const b2 = i + 2 < bytes.length ? bytes[i + 2] : 0;
    const triple = (b0 << 16) | (b1 << 8) | b2;
    out += chars[(triple >> 18) & 63];
    out += chars[(triple >> 12) & 63];
    if (i + 1 < bytes.length) out += chars[(triple >> 6) & 63];
    if (i + 2 < bytes.length) out += chars[triple & 63];
  }
  return out;
}

/** Base64URL decode string to Uint8Array. */
export function fromBase64Url(str) {
  const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_';
  const clean = String(str ?? '').replace(/=+$/g, '');
  const outLen = Math.floor((clean.length * 3) / 4);
  const out = new Uint8Array(outLen);
  let buf = 0;
  let bits = 0;
  let pos = 0;
  for (let i = 0; i < clean.length; i++) {
    const idx = chars.indexOf(clean[i]);
    if (idx < 0) throw new RangeError(`Invalid Base64URL char '${clean[i]}'`);
    buf = (buf << 6) | idx;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      if (pos < outLen) out[pos++] = (buf >> bits) & 0xff;
    }
  }
  return out;
}

/**
 * Compute optimal fixed-point multiplier/shift pair approximating a positive float scale.
 * Returns { mul: int16, shift: uint8 } such that mul / 2^shift ~= scale.
 */
export function floatToFixedScale(scale, maxShift = 15) {
  const safe = Math.max(1e-6, Math.abs(scale));
  for (let s = maxShift; s >= 0; s--) {
    const m = Math.round(safe * (1 << s));
    if (m >= 1 && m <= 32767) return { mul: m, shift: s };
  }
  return { mul: 32767, shift: 0 };
}

/**
 * Serialize a MicroBot model specification into a self-describing .mbot Uint8Array.
 */
export function packModel(spec) {
  const ops = spec.ops ?? [];
  const chips = spec.chips ?? [];
  const metaBytes = te.encode(JSON.stringify(spec.meta ?? {}));
  const chunks = [];

  chunks.push(metaBytes);

  // Encode personality chips
  for (const chip of chips) {
    const nameBytes = te.encode(String(chip.name ?? 'chip'));
    const gamma = chip.gamma instanceof Int8Array ? chip.gamma : new Int8Array(chip.gamma ?? []);
    const beta = chip.beta instanceof Int8Array ? chip.beta : new Int8Array(chip.beta ?? []);
    const dim = Math.max(gamma.length, beta.length);
    const dialsBytes = te.encode(JSON.stringify(chip.dials ?? {}));
    const head = new Uint8Array(1 + nameBytes.length + 2 + dim * 2 + 2 + dialsBytes.length);
    const dv = new DataView(head.buffer);
    let o = 0;
    head[o++] = nameBytes.length;
    head.set(nameBytes, o); o += nameBytes.length;
    dv.setUint16(o, dim, true); o += 2;
    for (let i = 0; i < dim; i++) head[o++] = (gamma[i] ?? 0) & 0xff;
    for (let i = 0; i < dim; i++) head[o++] = (beta[i] ?? 0) & 0xff;
    dv.setUint16(o, dialsBytes.length, true); o += 2;
    head.set(dialsBytes, o);
    chunks.push(head);
  }

  // Encode ops
  for (const op of ops) {
    const fmt = op.weightFmt ?? (op.op === OP_DENSE_TERNARY ? FMT_TERNARY_B3 : FMT_I8);
    let wRaw = null;
    let wCount = 0;
    let bRaw = null;
    let bCount = 0;

    if (op.op === OP_ADD) {
      bCount = op.src2Off ?? 0;
    } else if (op.op === OP_FILM) {
      const g = op.gamma instanceof Int8Array ? op.gamma : new Int8Array(op.p0 ?? 0);
      const b = op.beta instanceof Int8Array ? op.beta : new Int8Array(op.p0 ?? 0);
      wCount = g.length;
      bCount = b.length;
      wRaw = new Uint8Array(g.buffer, g.byteOffset, g.byteLength);
      bRaw = new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
    } else if (op.weights) {
      const weights = op.weights instanceof Int8Array ? op.weights : Int8Array.from(op.weights);
      wCount = weights.length;
      if (fmt === FMT_TERNARY_B3) {
        wRaw = packTernaryBase3(weights);
      } else {
        wRaw = new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength);
      }
      if (op.bias) {
        const bias = op.bias instanceof Int16Array ? op.bias : Int16Array.from(op.bias);
        bCount = bias.length;
        bRaw = new Uint8Array(bCount * 2);
        const bdv = new DataView(bRaw.buffer);
        for (let i = 0; i < bCount; i++) bdv.setInt16(i * 2, bias[i], true);
      }
    }

    const hdr = new Uint8Array(28);
    const dv = new DataView(hdr.buffer);
    dv.setUint8(0, op.op);
    dv.setUint8(1, op.actMode ?? ACT_LINEAR);
    dv.setUint8(2, op.shift ?? 0);
    dv.setUint8(3, fmt);
    dv.setInt16(4, op.mul ?? 1, true);
    dv.setUint16(6, op.p0 ?? 0, true);
    dv.setUint16(8, op.p1 ?? 0, true);
    dv.setUint16(10, op.p2 ?? 0, true);
    dv.setUint32(12, op.inOff ?? 0, true);
    dv.setUint32(16, op.outOff ?? 0, true);
    dv.setUint32(20, wCount, true);
    dv.setUint32(24, bCount, true);
    chunks.push(hdr);
    if (wRaw && wRaw.length) chunks.push(wRaw);
    if (bRaw && bRaw.length) chunks.push(bRaw);
  }

  let bodyLen = 0;
  for (const c of chunks) bodyLen += c.length;
  const out = new Uint8Array(20 + bodyLen);
  const hdv = new DataView(out.buffer);
  out[0] = MBOT_MAGIC.charCodeAt(0);
  out[1] = MBOT_MAGIC.charCodeAt(1);
  out[2] = MBOT_MAGIC.charCodeAt(2);
  out[3] = MBOT_MAGIC.charCodeAt(3);
  hdv.setUint16(4, MBOT_VERSION, true);
  hdv.setUint16(6, spec.flags ?? 0, true);
  // checksum filled after copying body
  hdv.setUint16(12, ops.length, true);
  hdv.setUint16(14, chips.length, true);
  hdv.setUint32(16, metaBytes.length, true);

  let pos = 20;
  for (const c of chunks) {
    out.set(c, pos);
    pos += c.length;
  }
  const checksum = fnv1a32(out, 20, out.length);
  hdv.setUint32(8, checksum, true);
  return out;
}

/**
 * Deserialize and verify a .mbot Uint8Array back into a model spec.
 */
export function unpackModel(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.length < 20) throw new RangeError('Invalid .mbot: file shorter than 20-byte header');
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (magic !== MBOT_MAGIC) throw new Error(`Invalid .mbot magic: '${magic}'`);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = dv.getUint16(4, true);
  if (version !== MBOT_VERSION) throw new Error(`Unsupported .mbot version: ${version}`);
  const flags = dv.getUint16(6, true);
  const expectedSum = dv.getUint32(8, true);
  const actualSum = fnv1a32(bytes, 20, bytes.length);
  if (actualSum !== expectedSum) {
    throw new Error(`Corrupt .mbot checksum: expected 0x${expectedSum.toString(16)}, got 0x${actualSum.toString(16)}`);
  }
  const opCount = dv.getUint16(12, true);
  const chipCount = dv.getUint16(14, true);
  const metaLen = dv.getUint32(16, true);
  let pos = 20;
  if (pos + metaLen > bytes.length) throw new RangeError('Truncated .mbot metadata');
  const meta = JSON.parse(td.decode(bytes.subarray(pos, pos + metaLen)));
  pos += metaLen;

  const chips = [];
  for (let c = 0; c < chipCount; c++) {
    if (pos + 1 > bytes.length) throw new RangeError('Truncated .mbot chip name length');
    const nameLen = bytes[pos++];
    if (pos + nameLen + 2 > bytes.length) throw new RangeError('Truncated .mbot chip header');
    const name = td.decode(bytes.subarray(pos, pos + nameLen)); pos += nameLen;
    const dim = dv.getUint16(pos, true); pos += 2;
    if (pos + dim * 2 + 2 > bytes.length) throw new RangeError('Truncated .mbot chip FiLM payload');
    const gamma = new Int8Array(dim);
    const beta = new Int8Array(dim);
    for (let i = 0; i < dim; i++) gamma[i] = (bytes[pos++] << 24) >> 24;
    for (let i = 0; i < dim; i++) beta[i] = (bytes[pos++] << 24) >> 24;
    const dialsLen = dv.getUint16(pos, true); pos += 2;
    if (pos + dialsLen > bytes.length) throw new RangeError('Truncated .mbot chip dials JSON');
    const dials = JSON.parse(td.decode(bytes.subarray(pos, pos + dialsLen))); pos += dialsLen;
    chips.push({ name, gamma, beta, dials });
  }

  const ops = [];
  for (let k = 0; k < opCount; k++) {
    if (pos + 28 > bytes.length) throw new RangeError(`Truncated .mbot op header ${k}`);
    const op = dv.getUint8(pos);
    const actMode = dv.getUint8(pos + 1);
    const shift = dv.getUint8(pos + 2);
    const weightFmt = dv.getUint8(pos + 3);
    const mul = dv.getInt16(pos + 4, true);
    const p0 = dv.getUint16(pos + 6, true);
    const p1 = dv.getUint16(pos + 8, true);
    const p2 = dv.getUint16(pos + 10, true);
    const inOff = dv.getUint32(pos + 12, true);
    const outOff = dv.getUint32(pos + 16, true);
    const wCount = dv.getUint32(pos + 20, true);
    const bCount = dv.getUint32(pos + 24, true);
    pos += 28;

    const entry = { op, actMode, shift, weightFmt, mul, p0, p1, p2, inOff, outOff };
    if (op === OP_ADD) {
      entry.src2Off = bCount;
    } else if (op === OP_FILM) {
      if (pos + wCount + bCount > bytes.length) throw new RangeError(`Truncated .mbot FiLM op ${k}`);
      const gamma = new Int8Array(wCount);
      const beta = new Int8Array(bCount);
      for (let i = 0; i < wCount; i++) gamma[i] = (bytes[pos++] << 24) >> 24;
      for (let i = 0; i < bCount; i++) beta[i] = (bytes[pos++] << 24) >> 24;
      entry.gamma = gamma;
      entry.beta = beta;
    } else if (wCount > 0) {
      if (weightFmt === FMT_TERNARY_B3) {
        const wBytes = Math.ceil(wCount / 5);
        if (pos + wBytes > bytes.length) throw new RangeError(`Truncated .mbot ternary weights at op ${k}`);
        entry.weights = unpackTernaryBase3(bytes.subarray(pos, pos + wBytes), wCount);
        pos += wBytes;
      } else {
        if (pos + wCount > bytes.length) throw new RangeError(`Truncated .mbot Int8 weights at op ${k}`);
        const weights = new Int8Array(wCount);
        for (let i = 0; i < wCount; i++) weights[i] = (bytes[pos++] << 24) >> 24;
        entry.weights = weights;
      }
      if (bCount > 0) {
        if (pos + bCount * 2 > bytes.length) throw new RangeError(`Truncated .mbot biases at op ${k}`);
        const bias = new Int16Array(bCount);
        for (let i = 0; i < bCount; i++) {
          bias[i] = dv.getInt16(pos, true);
          pos += 2;
        }
        entry.bias = bias;
      }
    }
    ops.push(entry);
  }

  return { version, flags, checksum: expectedSum, wireBytes: bytes.length, meta, chips, ops };
}
