// Zero-dependency Pure-JS Behavioral Cloning + QAT/STE trainer for microbot graphs.
// Supports Int8, 1.58-bit Ternary, Polar Conv1D, Polar Pool, Set Pool, and FiLM personality chips.
const nowMs = () => (globalThis.performance?.now ? globalThis.performance.now() : Date.now());
import { mulberry32 } from './agent.js';
import { estimateGraphMacs } from './graph.js';
import {
  ACT_HARDTANH,
  ACT_LINEAR,
  ACT_RELU,
  ARENA_BYTES,
  FMT_I8,
  FMT_TERNARY_B3,
  IO_OFF,
  OP_ADD,
  OP_DENSE_I8,
  OP_DENSE_TERNARY,
  OP_EMA_STATE,
  OP_FILM,
  OP_POLAR_CONV1D,
  OP_POLAR_POOL,
  OP_SET_ATTN,
  OP_SET_POOL,
  quantizeInt8,
  quantizeTernary,
} from './pack.js';
import { MicroBot } from './runtime.js';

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

/**
 * Create a differentiable float master state mirroring every trainable op in `spec`.
 * Shared by train-bc.js (Behavioral Cloning) and train-rl.js (REINFORCE policy gradient).
 */
export function createDiffState(spec, { freezeBase = false, trainChipName = null, initGamma = null, initBeta = null } = {}) {
  const params = [];
  const ops = spec.ops ?? [];
  const chip = trainChipName ? (spec.chips ?? []).find((c) => c.name === trainChipName) : null;
  const allFilmDims = ops.filter((o) => o.op === OP_FILM).map((o) => o.p0);
  const totalFilmDim = allFilmDims.reduce((a, b) => a + b, 0);
  let filmOff = 0;
  let totalParams = 0;

  for (let k = 0; k < ops.length; k++) {
    const op = ops[k];
    if (op.op === OP_FILM) {
      const dim = op.p0;
      const sliceFrom = (arr) => {
        if (!arr) return null;
        if (allFilmDims.length > 1 && arr.length >= totalFilmDim) return arr.subarray(filmOff, filmOff + dim);
        return arr;
      };
      const gSrc = sliceFrom(initGamma) ?? sliceFrom(chip?.gamma) ?? op.gamma ?? new Int8Array(dim);
      const bSrc = sliceFrom(initBeta) ?? sliceFrom(chip?.beta) ?? op.beta ?? new Int8Array(dim);
      filmOff += dim;
      const gMaster = Float32Array.from({ length: dim }, (_, i) => gSrc[i] ?? 0);
      const bMaster = Float32Array.from({ length: dim }, (_, i) => bSrc[i] ?? 0);
      const trainFilm = !freezeBase || Boolean(trainChipName);
      params.push({
        opIndex: k,
        opType: op.op,
        trainable: trainFilm,
        gMaster,
        bMaster,
        gm: new Float32Array(dim),
        gv: new Float32Array(dim),
        bm: new Float32Array(dim),
        bv: new Float32Array(dim),
        gg: new Float32Array(dim),
        bg: new Float32Array(dim),
      });
      if (trainFilm) totalParams += dim * 2;
      continue;
    }

    const isWeighted = op.op === OP_DENSE_I8
      || op.op === OP_DENSE_TERNARY
      || op.op === OP_POLAR_CONV1D
      || op.op === OP_SET_POOL
      || op.op === OP_SET_ATTN
      || op.op === OP_EMA_STATE;
    if (!isWeighted || !op.weights) continue;

    const ternary = op.op === OP_DENSE_TERNARY;
    const isEma = op.op === OP_EMA_STATE;
    const outDim = isEma
      ? 0
      : (op.op === OP_POLAR_CONV1D || op.op === OP_SET_POOL
        ? op.p2
        : (op.op === OP_SET_ATTN ? op.p2 + 1 : op.p1));
    const wMaster = Float32Array.from(op.weights, (v) => (ternary ? v : v / 127));
    const bMaster = new Float32Array(outDim);
    if (op.bias) for (let i = 0; i < Math.min(outDim, op.bias.length); i++) bMaster[i] = op.bias[i];
    const trainable = !freezeBase;

    params.push({
      opIndex: k,
      opType: op.op,
      ternary,
      trainable,
      scaleOverride: ternary ? 0.45 : 1.0,
      wMaster,
      bMaster,
      wQuant: new Float32Array(wMaster.length), // STE forward weights in master scale
      wm: new Float32Array(wMaster.length),
      wv: new Float32Array(wMaster.length),
      bm: new Float32Array(outDim),
      bv: new Float32Array(outDim),
      wg: new Float32Array(wMaster.length),
      bg: new Float32Array(outDim),
    });
    if (trainable) totalParams += wMaster.length + outDim;
  }

  const byOp = new Map();
  for (const p of params) byOp.set(p.opIndex, p);
  return {
    params,
    byOp,
    totalParams,
    stepCount: 0,
    freezeBase,
    trainChipName,
    arenaF: new Float32Array(ARENA_BYTES),
    gradF: new Float32Array(ARENA_BYTES),
  };
}

function refreshQuantCache(diffState) {
  for (const p of diffState.params) {
    if (p.opType === OP_FILM) continue;
    if (p.ternary) {
      const { trits } = quantizeTernary(p.wMaster, p.scaleOverride);
      for (let i = 0; i < trits.length; i++) p.wQuant[i] = trits[i];
    } else {
      const { q } = quantizeInt8(p.wMaster, 1.0);
      for (let i = 0; i < q.length; i++) p.wQuant[i] = q[i] / 127;
    }
  }
}

export function zeroGrads(diffState) {
  for (const p of diffState.params) {
    if (p.opType === OP_FILM) {
      p.gg.fill(0);
      p.bg.fill(0);
    } else {
      p.wg.fill(0);
      p.bg.fill(0);
    }
  }
}

export function stepAdam(diffState, { lr = 0.01, l2 = 1e-4, batchScale = 1, clipNorm = 5.0, emaLrMult = 4.0 } = {}) {
  diffState.stepCount += 1;
  const b1 = 0.9;
  const b2 = 0.999;
  const eps = 1e-8;
  const b1c = 1 - Math.pow(b1, diffState.stepCount);
  const b2c = 1 - Math.pow(b2, diffState.stepCount);

  // Global grad norm clipping for stability
  let normSq = 0;
  for (const p of diffState.params) {
    if (!p.trainable) continue;
    if (p.opType === OP_FILM) {
      for (let i = 0; i < p.gg.length; i++) normSq += (p.gg[i] * batchScale) ** 2 + (p.bg[i] * batchScale) ** 2;
    } else {
      for (let i = 0; i < p.wg.length; i++) normSq += (p.wg[i] * batchScale) ** 2;
      for (let i = 0; i < p.bg.length; i++) normSq += (p.bg[i] * batchScale) ** 2;
    }
  }
  const norm = Math.sqrt(normSq);
  const gScale = norm > clipNorm ? (clipNorm / norm) * batchScale : batchScale;

  for (const p of diffState.params) {
    if (!p.trainable) continue;
    if (p.opType === OP_FILM) {
      for (let i = 0; i < p.gMaster.length; i++) {
        const gg = p.gg[i] * gScale + l2 * p.gMaster[i];
        p.gm[i] = b1 * p.gm[i] + (1 - b1) * gg;
        p.gv[i] = b2 * p.gv[i] + (1 - b2) * gg * gg;
        p.gMaster[i] = clamp(p.gMaster[i] - (lr * 24) * (p.gm[i] / b1c) / (Math.sqrt(p.gv[i] / b2c) + eps), -96, 96);

        const bg = p.bg[i] * gScale + l2 * p.bMaster[i];
        p.bm[i] = b1 * p.bm[i] + (1 - b1) * bg;
        p.bv[i] = b2 * p.bv[i] + (1 - b2) * bg * bg;
        p.bMaster[i] = clamp(p.bMaster[i] - (lr * 16) * (p.bm[i] / b1c) / (Math.sqrt(p.bv[i] / b2c) + eps), -64, 64);
      }
    } else {
      const wMax = p.ternary ? 1.5 : 1.0;
      const wLr = p.opType === OP_EMA_STATE ? lr * emaLrMult : lr;
      for (let i = 0; i < p.wMaster.length; i++) {
        const g = p.wg[i] * gScale + l2 * p.wMaster[i];
        p.wm[i] = b1 * p.wm[i] + (1 - b1) * g;
        p.wv[i] = b2 * p.wv[i] + (1 - b2) * g * g;
        p.wMaster[i] = clamp(p.wMaster[i] - wLr * (p.wm[i] / b1c) / (Math.sqrt(p.wv[i] / b2c) + eps), -wMax, wMax);
      }
      const bLr = lr * (p.ternary ? 28 : 48);
      for (let i = 0; i < p.bMaster.length; i++) {
        const g = p.bg[i] * gScale;
        p.bm[i] = b1 * p.bm[i] + (1 - b1) * g;
        p.bv[i] = b2 * p.bv[i] + (1 - b2) * g * g;
        p.bMaster[i] = clamp(p.bMaster[i] - bLr * (p.bm[i] / b1c) / (Math.sqrt(p.bv[i] / b2c) + eps), -8000, 8000);
      }
    }
  }
}

/** Materialize an exact quantized .mbot spec from differentiable float state. */
export function materializeDiffSpec(baseSpec, diffState, { dials = {} } = {}) {
  const ops = baseSpec.ops.map((o) => ({
    ...o,
    weights: o.weights ? Int8Array.from(o.weights) : undefined,
    bias: o.bias ? Int16Array.from(o.bias) : undefined,
    gamma: o.gamma ? Int8Array.from(o.gamma) : undefined,
    beta: o.beta ? Int8Array.from(o.beta) : undefined,
  }));
  const chips = (baseSpec.chips ?? []).map((c) => ({
    ...c,
    gamma: c.gamma ? Int8Array.from(c.gamma) : undefined,
    beta: c.beta ? Int8Array.from(c.beta) : undefined,
    dials: { ...(c.dials ?? {}) },
  }));

  const filmGammas = [];
  const filmBetas = [];
  let totalWeights = 0;
  let zeroWeights = 0;

  for (const p of diffState.params) {
    const op = ops[p.opIndex];
    if (p.opType === OP_FILM) {
      const g = Int8Array.from(p.gMaster, (v) => clamp(Math.round(v), -127, 127));
      const b = Int8Array.from(p.bMaster, (v) => clamp(Math.round(v), -127, 127));
      if (diffState.trainChipName) {
        filmGammas.push(g);
        filmBetas.push(b);
      } else {
        op.gamma = g;
        op.beta = b;
      }
      continue;
    }

    if (!diffState.freezeBase) {
      if (p.ternary) {
        const { trits } = quantizeTernary(p.wMaster, p.scaleOverride);
        op.weights = trits;
        op.weightFmt = FMT_TERNARY_B3;
        totalWeights += trits.length;
        for (let i = 0; i < trits.length; i++) if (trits[i] === 0) zeroWeights++;
      } else {
        const { q } = quantizeInt8(p.wMaster, 1.0);
        op.weights = q;
        op.weightFmt = FMT_I8;
        totalWeights += q.length;
        for (let i = 0; i < q.length; i++) if (q[i] === 0) zeroWeights++;
      }
      op.bias = op.op === OP_EMA_STATE
        ? undefined
        : Int16Array.from(p.bMaster, (v) => clamp(Math.round(v), -32767, 32767));
    }
  }

  if (diffState.trainChipName && filmGammas.length > 0) {
    const totalG = filmGammas.reduce((s, a) => s + a.length, 0);
    const filmGamma = new Int8Array(totalG);
    const filmBeta = new Int8Array(totalG);
    let fOff = 0;
    for (let i = 0; i < filmGammas.length; i++) {
      filmGamma.set(filmGammas[i], fOff);
      filmBeta.set(filmBetas[i], fOff);
      fOff += filmGammas[i].length;
    }
    const idx = chips.findIndex((c) => c.name === diffState.trainChipName);
    const chipObj = { name: diffState.trainChipName, gamma: filmGamma, beta: filmBeta, dials: { ...dials } };
    if (idx >= 0) chips[idx] = { ...chips[idx], ...chipObj, dials: { ...(chips[idx].dials ?? {}), ...dials } };
    else chips.push(chipObj);
  }

  const sparsity = totalWeights > 0 ? zeroWeights / totalWeights : 0;
  return { spec: { ...baseSpec, ops, chips }, sparsity };
}

/**
 * Differentiable forward pass over a MicroBot graph mirroring exact integer kernel scaling.
 * Returns { logits: Float32Array, tape } for backward().
 */
export function forwardDiff(baseSpec, diffState, item) {
  const arenaF = diffState.arenaF ?? new Float32Array(ARENA_BYTES);
  arenaF.fill(0, 0x30000, 0x35100);
  const inputOff = baseSpec.meta?.inputOff ?? IO_OFF;
  if (item.inputs) {
    for (let i = 0; i < item.inputs.length; i++) arenaF[inputOff + i] = item.inputs[i];
  }
  if (item.extraWrites) {
    for (let w = 0; w < item.extraWrites.length; w++) {
      const ew = item.extraWrites[w];
      for (let i = 0; i < ew.data.length; i++) arenaF[ew.off + i] = ew.data[i];
    }
  }

  const ops = baseSpec.ops;
  const tape = [];
  for (let k = 0; k < ops.length; k++) {
    const op = ops[k];
    const p = diffState.byOp.get(k);
    const act = op.actMode ?? ACT_LINEAR;
    const scalePow = (op.mul ?? 1) / (1 << (op.shift ?? 0));

    if (op.op === OP_DENSE_I8 || op.op === OP_DENSE_TERNARY) {
      const inDim = op.p0;
      const outDim = op.p1;
      const ternary = op.op === OP_DENSE_TERNARY;
      const wArr = p.wQuant;
      const bArr = p.bMaster;
      const wScale = ternary ? scalePow : scalePow * (127 / 16);
      const x = arenaF.subarray(op.inOff, op.inOff + inDim).slice();
      const pre = new Float32Array(outDim);
      const out = new Float32Array(outDim);
      const lo = act === ACT_RELU ? 0 : -127;
      for (let j = 0; j < outDim; j++) {
        let sum = 0;
        const row = j * inDim;
        for (let i = 0; i < inDim; i++) sum += wArr[row + i] * x[i];
        const y = sum * wScale + bArr[j] * scalePow;
        pre[j] = y;
        const val = act === ACT_LINEAR ? y : clamp(y, lo, 127);
        out[j] = val;
        arenaF[op.outOff + j] = val;
      }
      tape.push({ opIndex: k, op, p, x, pre, out, wScale, bScale: scalePow, act, lo });
    } else if (op.op === OP_POLAR_CONV1D) {
      const nRays = op.p0;
      const cIn = op.p1;
      const cOut = op.p2;
      const kw = 3 * cIn;
      const wArr = p.wQuant;
      const bArr = p.bMaster;
      const wScale = scalePow * (127 / 16);
      const x = arenaF.subarray(op.inOff, op.inOff + nRays * cIn).slice();
      const pre = new Float32Array(nRays * cOut);
      const lo = act === ACT_RELU ? 0 : -127;
      for (let r = 0; r < nRays; r++) {
        const rp = (r + nRays - 1) % nRays;
        const rn = (r + 1) % nRays;
        for (let co = 0; co < cOut; co++) {
          const wc = co * kw;
          let sum = 0;
          for (let ci = 0; ci < cIn; ci++) {
            sum += wArr[wc + ci] * x[rp * cIn + ci];
            sum += wArr[wc + cIn + ci] * x[r * cIn + ci];
            sum += wArr[wc + 2 * cIn + ci] * x[rn * cIn + ci];
          }
          const y = sum * wScale + bArr[co] * scalePow;
          const idx = r * cOut + co;
          pre[idx] = y;
          arenaF[op.outOff + idx] = act === ACT_LINEAR ? y : clamp(y, lo, 127);
        }
      }
      tape.push({ opIndex: k, op, p, x, pre, wScale, bScale: scalePow, act, lo });
    } else if (op.op === OP_POLAR_POOL) {
      const nRays = op.p0;
      const ch = op.p1;
      const maxIdx = new Int32Array(ch);
      for (let c = 0; c < ch; c++) {
        let sum = 0;
        let mx = -Infinity;
        let mi = 0;
        for (let r = 0; r < nRays; r++) {
          const v = arenaF[op.inOff + r * ch + c];
          sum += v;
          if (v > mx) { mx = v; mi = r; }
        }
        maxIdx[c] = mi;
        arenaF[op.outOff + c] = clamp(sum / Math.max(1, nRays), -127, 127);
        arenaF[op.outOff + ch + c] = clamp(mx, -127, 127);
      }
      tape.push({ opIndex: k, op, maxIdx });
    } else if (op.op === OP_SET_POOL) {
      const nItems = item.entityCount ?? op.p0;
      const dIn = op.p1;
      const dOut = op.p2;
      const wArr = p.wQuant;
      const bArr = p.bMaster;
      const wScale = scalePow * (127 / 16);
      const x = arenaF.subarray(op.inOff, op.inOff + nItems * dIn).slice();
      const itemAct = new Float32Array(nItems * dOut);
      const maxIdx = new Int32Array(dOut);
      if (nItems === 0) {
        for (let j = 0; j < dOut * 2; j++) arenaF[op.outOff + j] = 0;
      } else {
        for (let j = 0; j < dOut; j++) {
          const wj = j * dIn;
          let sum = 0;
          let mx = -1;
          let mi = 0;
          for (let n = 0; n < nItems; n++) {
            let dot = 0;
            const xn = n * dIn;
            for (let i = 0; i < dIn; i++) dot += wArr[wj + i] * x[xn + i];
            const y = clamp(dot * wScale + bArr[j] * scalePow, 0, 127);
            itemAct[n * dOut + j] = y;
            sum += y;
            if (y > mx) { mx = y; mi = n; }
          }
          maxIdx[j] = mi;
          arenaF[op.outOff + j] = sum / nItems;
          arenaF[op.outOff + dOut + j] = Math.max(0, mx);
        }
      }
      tape.push({ opIndex: k, op, p, x, itemAct, maxIdx, nItems, wScale, bScale: scalePow });
    } else if (op.op === OP_SET_ATTN) {
      const nItems = Math.min(32, item.entityCount ?? op.p0);
      const dIn = op.p1;
      const dOut = op.p2;
      const wArr = p.wQuant;
      const bArr = p.bMaster;
      const wScale = scalePow * (127 / 16);
      const x = arenaF.subarray(op.inOff, op.inOff + nItems * dIn).slice();
      const scores = new Float32Array(nItems);
      const itemAct = new Float32Array(nItems * dOut);
      const maxIdx = new Int32Array(dOut);
      let sSum = 0;
      if (nItems === 0) {
        for (let j = 0; j < dOut * 2; j++) arenaF[op.outOff + j] = 0;
      } else {
        const ws = dOut * dIn;
        for (let n = 0; n < nItems; n++) {
          let dot = 0;
          const xn = n * dIn;
          for (let i = 0; i < dIn; i++) dot += wArr[ws + i] * x[xn + i];
          const s = clamp(dot * wScale + bArr[dOut] * scalePow, 1, 127);
          scores[n] = s;
          sSum += s;
        }
        sSum = Math.max(1, sSum);
        for (let j = 0; j < dOut; j++) {
          const wj = j * dIn;
          let wsum = 0;
          let mx = -1;
          let mi = 0;
          for (let n = 0; n < nItems; n++) {
            let dot = 0;
            const xn = n * dIn;
            for (let i = 0; i < dIn; i++) dot += wArr[wj + i] * x[xn + i];
            const y = clamp(dot * wScale + bArr[j] * scalePow, 0, 127);
            itemAct[n * dOut + j] = y;
            wsum += scores[n] * y;
            if (y > mx) { mx = y; mi = n; }
          }
          maxIdx[j] = mi;
          arenaF[op.outOff + j] = wsum / sSum;
          arenaF[op.outOff + dOut + j] = Math.max(0, mx);
        }
      }
      tape.push({ opIndex: k, op, p, x, scores, sSum, itemAct, maxIdx, nItems, wScale, bScale: scalePow });
    } else if (op.op === OP_ADD) {
      const dim = op.p0;
      const s2 = op.src2Off ?? 0;
      const scale = 1 / (1 << (op.shift ?? 0));
      const pre = new Float32Array(dim);
      const lo = act === ACT_RELU ? 0 : -127;
      for (let j = 0; j < dim; j++) {
        const y = (arenaF[op.inOff + j] + arenaF[s2 + j]) * scale;
        pre[j] = y;
        arenaF[op.outOff + j] = clamp(y, lo, 127);
      }
      tape.push({ opIndex: k, op, s2, scale, pre, lo });
    } else if (op.op === OP_EMA_STATE) {
      const dim = op.p0;
      const memSlot = op.p1;
      const wArr = p.wQuant;
      const x = arenaF.subarray(op.inOff, op.inOff + dim).slice();
      const prevMem = new Float32Array(dim);
      if (item.memState) {
        for (let j = 0; j < dim; j++) prevMem[j] = item.memState[memSlot + j] ?? 0;
      }
      const alpha = new Float32Array(dim);
      const pre = new Float32Array(dim);
      const lo = act === ACT_RELU ? 0 : -127;
      for (let j = 0; j < dim; j++) {
        const a = clamp(128 + wArr[j] * 127, 8, 248) / 256;
        alpha[j] = a;
        const y = prevMem[j] * a + x[j] * (1 - a);
        pre[j] = y;
        arenaF[op.outOff + j] = clamp(y, lo, 127);
      }
      tape.push({ opIndex: k, op, p, x, prevMem, alpha, pre, lo });
    } else if (op.op === OP_FILM) {
      const dim = op.p0;
      const fo = item.filmOverride;
      const g = fo?.gamma ?? p.gMaster;
      const b = fo?.beta ?? p.bMaster;
      const x = arenaF.subarray(op.inOff, op.inOff + dim).slice();
      const pre = new Float32Array(dim);
      const lo = act === ACT_RELU ? 0 : -127;
      for (let j = 0; j < dim; j++) {
        const y = x[j] * ((128 + g[j]) / 128) + b[j];
        pre[j] = y;
        arenaF[op.inOff + j] = clamp(y, lo, 127);
      }
      tape.push({ opIndex: k, op, p, x, pre, lo, gUsed: g, filmOverride: Boolean(fo) });
    }
  }

  const outOff = baseSpec.meta?.outputOff ?? (IO_OFF + 512);
  const outDim = baseSpec.meta?.outputDim ?? 0;
  const logits = arenaF.subarray(outOff, outOff + outDim).slice();
  return { logits, tape };
}

/** Backpropagate `dLogits` through `tape` and accumulate gradients into `diffState`.
 *  Returns `{ filmGrads }` when `forwardDiff` ran with `item.filmOverride`, otherwise `null`. */
export function backwardDiff(baseSpec, tape, dLogits, diffState = null) {
  const gradF = diffState?.gradF ?? new Float32Array(ARENA_BYTES);
  gradF.fill(0, 0x30000, 0x35100);
  const outOff = baseSpec.meta?.outputOff ?? (IO_OFF + 512);
  for (let i = 0; i < dLogits.length; i++) gradF[outOff + i] += dLogits[i];
  let filmGrads = null;

  for (let t = tape.length - 1; t >= 0; t--) {
    const step = tape[t];
    const { op } = step;

    if (op.op === OP_DENSE_I8 || op.op === OP_DENSE_TERNARY) {
      const { p, x, pre, wScale, bScale, act, lo } = step;
      const inDim = op.p0;
      const outDim = op.p1;
      const wArr = p.wQuant;
      for (let j = 0; j < outDim; j++) {
        let dy = gradF[op.outOff + j];
        gradF[op.outOff + j] = 0;
        if (act !== ACT_LINEAR && (pre[j] <= lo || pre[j] >= 127)) dy = 0;
        if (dy === 0) continue;
        if (p.trainable) p.bg[j] += dy * bScale;
        const row = j * inDim;
        const scaled = dy * wScale;
        for (let i = 0; i < inDim; i++) {
          if (p.trainable) p.wg[row + i] += scaled * x[i];
          gradF[op.inOff + i] += scaled * wArr[row + i];
        }
      }
    } else if (op.op === OP_POLAR_CONV1D) {
      const { p, x, pre, wScale, bScale, act, lo } = step;
      const nRays = op.p0;
      const cIn = op.p1;
      const cOut = op.p2;
      const kw = 3 * cIn;
      const wArr = p.wQuant;
      for (let r = 0; r < nRays; r++) {
        const rp = (r + nRays - 1) % nRays;
        const rn = (r + 1) % nRays;
        for (let co = 0; co < cOut; co++) {
          const idx = r * cOut + co;
          let dy = gradF[op.outOff + idx];
          gradF[op.outOff + idx] = 0;
          if (act !== ACT_LINEAR && (pre[idx] <= lo || pre[idx] >= 127)) dy = 0;
          if (dy === 0) continue;
          if (p.trainable) p.bg[co] += dy * bScale;
          const wc = co * kw;
          const scaled = dy * wScale;
          for (let ci = 0; ci < cIn; ci++) {
            if (p.trainable) {
              p.wg[wc + ci] += scaled * x[rp * cIn + ci];
              p.wg[wc + cIn + ci] += scaled * x[r * cIn + ci];
              p.wg[wc + 2 * cIn + ci] += scaled * x[rn * cIn + ci];
            }
            gradF[op.inOff + rp * cIn + ci] += scaled * wArr[wc + ci];
            gradF[op.inOff + r * cIn + ci] += scaled * wArr[wc + cIn + ci];
            gradF[op.inOff + rn * cIn + ci] += scaled * wArr[wc + 2 * cIn + ci];
          }
        }
      }
    } else if (op.op === OP_POLAR_POOL) {
      const nRays = op.p0;
      const ch = op.p1;
      const { maxIdx } = step;
      for (let c = 0; c < ch; c++) {
        const dAvg = gradF[op.outOff + c];
        const dMax = gradF[op.outOff + ch + c];
        gradF[op.outOff + c] = 0;
        gradF[op.outOff + ch + c] = 0;
        const share = dAvg / Math.max(1, nRays);
        for (let r = 0; r < nRays; r++) gradF[op.inOff + r * ch + c] += share;
        gradF[op.inOff + maxIdx[c] * ch + c] += dMax;
      }
    } else if (op.op === OP_SET_POOL) {
      const { p, x, itemAct, maxIdx, nItems, wScale, bScale } = step;
      const dIn = op.p1;
      const dOut = op.p2;
      const wArr = p.wQuant;
      if (nItems === 0) {
        for (let j = 0; j < dOut * 2; j++) gradF[op.outOff + j] = 0;
        continue;
      }
      for (let j = 0; j < dOut; j++) {
        const dAvg = gradF[op.outOff + j];
        const dMax = gradF[op.outOff + dOut + j];
        gradF[op.outOff + j] = 0;
        gradF[op.outOff + dOut + j] = 0;
        const wj = j * dIn;
        for (let n = 0; n < nItems; n++) {
          let dh = dAvg / nItems + (n === maxIdx[j] ? dMax : 0);
          const a = itemAct[n * dOut + j];
          if (a <= 0 || a >= 127) dh = 0;
          if (dh === 0) continue;
          if (p.trainable) p.bg[j] += dh * bScale;
          const scaled = dh * wScale;
          const xn = n * dIn;
          for (let i = 0; i < dIn; i++) {
            if (p.trainable) p.wg[wj + i] += scaled * x[xn + i];
            gradF[op.inOff + xn + i] += scaled * wArr[wj + i];
          }
        }
      }
    } else if (op.op === OP_SET_ATTN) {
      const { p, x, scores, sSum, itemAct, maxIdx, nItems, wScale, bScale } = step;
      const dIn = op.p1;
      const dOut = op.p2;
      const wArr = p.wQuant;
      if (nItems === 0) {
        for (let j = 0; j < dOut * 2; j++) gradF[op.outOff + j] = 0;
        continue;
      }
      const dScore = new Float32Array(nItems);
      const invS = 1 / Math.max(1, sSum);
      for (let j = 0; j < dOut; j++) {
        const dAvg = gradF[op.outOff + j];
        const dMax = gradF[op.outOff + dOut + j];
        gradF[op.outOff + j] = 0;
        gradF[op.outOff + dOut + j] = 0;
        let wsum = 0;
        for (let n = 0; n < nItems; n++) wsum += scores[n] * itemAct[n * dOut + j];
        const avgVal = wsum * invS;
        const wj = j * dIn;
        for (let n = 0; n < nItems; n++) {
          const a = itemAct[n * dOut + j];
          dScore[n] += dAvg * (a - avgVal) * invS;
          let dh = dAvg * scores[n] * invS + (n === maxIdx[j] ? dMax : 0);
          if (a <= 0 || a >= 127) dh = 0;
          if (dh === 0) continue;
          if (p.trainable) p.bg[j] += dh * bScale;
          const scaled = dh * wScale;
          const xn = n * dIn;
          for (let i = 0; i < dIn; i++) {
            if (p.trainable) p.wg[wj + i] += scaled * x[xn + i];
            gradF[op.inOff + xn + i] += scaled * wArr[wj + i];
          }
        }
      }
      const ws = dOut * dIn;
      for (let n = 0; n < nItems; n++) {
        if (scores[n] <= 1 || scores[n] >= 127) continue;
        const ds = dScore[n];
        if (ds === 0) continue;
        if (p.trainable) p.bg[dOut] += ds * bScale;
        const scaled = ds * wScale;
        const xn = n * dIn;
        for (let i = 0; i < dIn; i++) {
          if (p.trainable) p.wg[ws + i] += scaled * x[xn + i];
          gradF[op.inOff + xn + i] += scaled * wArr[ws + i];
        }
      }
    } else if (op.op === OP_ADD) {
      const { s2, scale, pre, lo } = step;
      const dim = op.p0;
      for (let j = 0; j < dim; j++) {
        let dy = gradF[op.outOff + j];
        gradF[op.outOff + j] = 0;
        if (pre[j] <= lo || pre[j] >= 127) dy = 0;
        if (dy === 0) continue;
        const ds = dy * scale;
        gradF[op.inOff + j] += ds;
        gradF[s2 + j] += ds;
      }
    } else if (op.op === OP_EMA_STATE) {
      const { p, x, prevMem, alpha, pre, lo } = step;
      const dim = op.p0;
      for (let j = 0; j < dim; j++) {
        let dy = gradF[op.outOff + j];
        gradF[op.outOff + j] = 0;
        if (pre[j] <= lo || pre[j] >= 127) dy = 0;
        if (dy === 0) continue;
        const a = alpha[j];
        if (p.trainable) p.wg[j] += dy * (prevMem[j] - x[j]) * (127 / 256);
        gradF[op.inOff + j] += dy * (1 - a);
      }
    } else if (op.op === OP_FILM) {
      const { p, x, pre, lo, gUsed, filmOverride } = step;
      const dim = op.p0;
      const g = gUsed ?? p.gMaster;
      let dGamma = null;
      let dBeta = null;
      if (filmOverride) {
        dGamma = new Float32Array(dim);
        dBeta = new Float32Array(dim);
      }
      for (let j = 0; j < dim; j++) {
        let dy = gradF[op.inOff + j];
        gradF[op.inOff + j] = 0;
        if (pre[j] <= lo || pre[j] >= 127) dy = 0;
        if (dy === 0) continue;
        const dg = dy * (x[j] / 128);
        if (filmOverride) {
          dGamma[j] = dg;
          dBeta[j] = dy;
        } else if (p.trainable) {
          p.gg[j] += dg;
          p.bg[j] += dy;
        }
        gradF[op.inOff + j] = dy * ((128 + g[j]) / 128);
      }
      if (filmOverride) {
        if (!filmGrads) filmGrads = [];
        filmGrads.push({ opIndex: step.opIndex, dGamma, dBeta });
      }
    }
  }
  return filmGrads ? { filmGrads } : null;
}

/**
 * Evaluate exact integer MicroBot inference accuracy/loss/entropy (or MSE/MAE/R2 for regression).
 */
export function evaluateDataset(model, dataset, { lossType = 'ce', logitScale = 16, outputScale = 1, chip = undefined } = {}) {
  const n = dataset.length;
  if (n === 0) return { loss: 0, acc: 0, top2Acc: 0, entropy: 0, mae: 0, r2: 0, forwardPasses: 0 };

  const setPoolIdx = model.ops.findIndex((o) => o.op === OP_SET_POOL || o.op === OP_SET_ATTN);
  let lossSum = 0;
  let maeSum = 0;
  let correct = 0;
  let top2 = 0;
  let entSum = 0;
  let ySum = 0;
  let ySqSum = 0;
  let yCount = 0;
  const invOutScale = 1 / (outputScale || 1);

  for (let i = 0; i < n; i++) {
    const item = dataset[i];
    if (item.resetMem && model.resetMemory) model.resetMemory();
    if (setPoolIdx >= 0 && item.entityCount !== undefined) {
      model.setEntityCount(setPoolIdx, item.entityCount);
    }
    const raw = model.run({ inputs: item.inputs, extraWrites: item.extraWrites, chip });
    const k = raw.length;
    const scaled = new Float32Array(k);
    for (let j = 0; j < k; j++) scaled[j] = raw[j] / logitScale;
    const w = item.weight ?? 1;

    if (lossType === 'mse' && item.targetValues) {
      let mse = 0;
      let mae = 0;
      for (let j = 0; j < k; j++) {
        const y = item.targetValues[j] ?? 0;
        const pred = raw[j] * invOutScale;
        const d = pred - y;
        mse += d * d;
        mae += Math.abs(d);
        ySum += y * w;
        ySqSum += y * y * w;
        yCount += w;
      }
      lossSum += (mse / Math.max(1, k)) * w;
      maeSum += (mae / Math.max(1, k)) * w;
    } else {
      const probs = softmaxFloat(scaled);
      const target = item.targetAction ?? 0;
      const pTarget = Math.max(1e-7, probs[target] ?? 1e-7);
      if (item.targetProbs) {
        let ce = 0;
        for (let j = 0; j < k; j++) ce -= (item.targetProbs[j] ?? 0) * Math.log(Math.max(1e-7, probs[j]));
        lossSum += ce * w;
      } else {
        lossSum += -Math.log(pTarget) * w;
      }
      const order = Array.from({ length: k }, (_, j) => j).sort((a, b) => probs[b] - probs[a]);
      if (order[0] === target) correct += w;
      if (order[0] === target || order[1] === target) top2 += w;
      let ent = 0;
      for (let j = 0; j < k; j++) if (probs[j] > 1e-7) ent -= probs[j] * Math.log2(probs[j]);
      entSum += ent * w;
    }
  }

  const wSum = dataset.reduce((s, d) => s + (d.weight ?? 1), 0) || 1;
  if (lossType === 'mse') {
    const mseAvg = lossSum / wSum;
    const meanY = yCount > 0 ? ySum / yCount : 0;
    const varY = yCount > 0 ? Math.max(0, ySqSum / yCount - meanY * meanY) : 0;
    const r2 = varY > 1e-9 ? 1 - mseAvg / varY : 0;
    return {
      loss: Number(mseAvg.toFixed(4)),
      mae: Number((maeSum / wSum).toFixed(4)),
      r2: Number(r2.toFixed(4)),
      acc: 0,
      top2Acc: 0,
      entropy: 0,
      forwardPasses: n,
    };
  }
  return {
    loss: Number((lossSum / wSum).toFixed(4)),
    acc: Number((correct / wSum).toFixed(4)),
    top2Acc: Number((top2 / wSum).toFixed(4)),
    entropy: Number((entSum / wSum).toFixed(4)),
    forwardPasses: n,
  };
}

/**
 * Behavioral Cloning (human-data imitation) + QAT/STE trainer.
 * Optionally freezes base weights (`freezeBase: true, trainChipName: 'style'`) to learn a FiLM chip.
 */
export function trainBC({
  baseSpec,
  dataset,
  valDataset = null,
  lossType = 'ce',
  logitScale = 16,
  outputScale = 1,
  dimWeights = null,
  epochs = 25,
  batchSize = 32,
  lr = 0.015,
  lrSchedule = 'constant',
  l2 = 1e-4,
  freezeBase = false,
  trainChipName = null,
  initGamma = null,
  initBeta = null,
  dials = {},
  wasmModule = null,
  seed = 42,
  stage = 'bc-human',
  logger = null,
  onStep = null,
}) {
  const tStart = nowMs();
  const rng = mulberry32(seed);
  const valSet = valDataset && valDataset.length ? valDataset : dataset;
  const macsPerFwd = estimateGraphMacs(baseSpec);
  const diffState = createDiffState(baseSpec, { freezeBase, trainChipName, initGamma, initBeta });

  const idxOrder = Array.from({ length: dataset.length }, (_, i) => i);
  const outDim = baseSpec.meta?.outputDim ?? 1;
  const dLogits = new Float32Array(outDim);

  let bestSpec = materializeDiffSpec(baseSpec, diffState, { dials }).spec;
  let bestScore = -Infinity;
  let bestMetrics = {};
  const history = [];

  for (let epoch = 1; epoch <= epochs; epoch++) {
    const t0 = nowMs();
    const epochLr = lrSchedule === 'cosine'
      ? lr * (0.1 + 0.9 * 0.5 * (1 + Math.cos((Math.PI * (epoch - 1)) / Math.max(1, epochs - 1))))
      : lr;
    // Fisher-Yates shuffle
    for (let i = idxOrder.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = idxOrder[i];
      idxOrder[i] = idxOrder[j];
      idxOrder[j] = tmp;
    }

    let floatLossSum = 0;
    let wTotal = 0;
    let trainFwd = 0;
    refreshQuantCache(diffState);

    for (let start = 0; start < idxOrder.length; start += batchSize) {
      const end = Math.min(idxOrder.length, start + batchSize);
      zeroGrads(diffState);
      let bWeight = 0;

      for (let bi = start; bi < end; bi++) {
        const item = dataset[idxOrder[bi]];
        const w = item.weight ?? 1;
        bWeight += w;
        const { logits, tape } = forwardDiff(baseSpec, diffState, item);
        trainFwd += 1;

        if (lossType === 'mse' && item.targetValues) {
          const invS = 1 / (outputScale || 1);
          let mse = 0;
          for (let j = 0; j < outDim; j++) {
            const dw = dimWeights ? (dimWeights[j] ?? 1) : 1;
            const pred = logits[j] * invS;
            const diff = pred - (item.targetValues[j] ?? 0);
            mse += diff * diff;
            dLogits[j] = ((2 * diff * invS * dw) / outDim) * w;
          }
          floatLossSum += (mse / outDim) * w;
        } else {
          const scaled = new Float32Array(outDim);
          for (let j = 0; j < outDim; j++) scaled[j] = logits[j] / logitScale;
          const probs = softmaxFloat(scaled);
          if (item.targetProbs) {
            let ce = 0;
            for (let j = 0; j < outDim; j++) {
              const tp = item.targetProbs[j] ?? 0;
              ce -= tp * Math.log(Math.max(1e-7, probs[j]));
              dLogits[j] = ((probs[j] - tp) / logitScale) * w;
            }
            floatLossSum += ce * w;
          } else {
            const target = item.targetAction ?? 0;
            floatLossSum += -Math.log(Math.max(1e-7, probs[target] ?? 1e-7)) * w;
            for (let j = 0; j < outDim; j++) {
              dLogits[j] = ((probs[j] - (j === target ? 1 : 0)) / logitScale) * w;
            }
          }
        }
        wTotal += w;
        backwardDiff(baseSpec, tape, dLogits, diffState);
      }

      stepAdam(diffState, { lr: epochLr, l2, batchScale: 1 / Math.max(1, bWeight) });
      refreshQuantCache(diffState);
    }

    const { spec: candSpec, sparsity } = materializeDiffSpec(baseSpec, diffState, { dials });
    const bot = MicroBot.load(candSpec, { wasmModule });
    const valMetrics = evaluateDataset(bot, valSet, {
      lossType,
      logitScale,
      outputScale,
      chip: trainChipName ?? undefined,
    });

    const floatLoss = floatLossSum / Math.max(1, wTotal);
    const quantGap = Math.max(0, valMetrics.loss - floatLoss);
    const score = lossType === 'mse' ? -valMetrics.loss : valMetrics.acc - valMetrics.loss * 0.05;
    const accepted = score >= bestScore;
    if (accepted) {
      bestScore = score;
      bestSpec = candSpec;
      bestMetrics = { ...valMetrics, floatLoss: Number(floatLoss.toFixed(4)), quantGap: Number(quantGap.toFixed(4)), sparsity: Number(sparsity.toFixed(4)) };
    }

    const stepMs = nowMs() - t0;
    const totalFwd = trainFwd + valMetrics.forwardPasses;
    const metrics = {
      valLoss: valMetrics.loss,
      floatLoss: Number(floatLoss.toFixed(4)),
      quantGap: Number(quantGap.toFixed(4)),
      valAcc: valMetrics.acc,
      top2Acc: valMetrics.top2Acc,
      humanAlign: valMetrics.acc,
      ...(lossType === 'mse' ? { mae: valMetrics.mae, r2: valMetrics.r2 } : {}),
      entropy: valMetrics.entropy,
      sparsity: Number(sparsity.toFixed(4)),
    };

    const row = {
      step: epoch,
      stage,
      score: Number(score.toFixed(4)),
      bestScore: Number(bestScore.toFixed(4)),
      accepted,
      stepMs: Number(stepMs.toFixed(2)),
      compute: {
        evals: 1,
        episodes: dataset.length,
        forwardPasses: totalFwd,
        macs: totalFwd * macsPerFwd,
        backend: bot.backend,
      },
      metrics,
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
