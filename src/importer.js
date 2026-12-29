// Float MLP (PyTorch / JSON) -> deterministic quantized .mbot importer.
// Zero dependencies: converts float weights/biases into aligned Int8 or 1.58-bit Ternary graphs.
import { createGraph } from './graph.js';
import {
  ACT_HARDTANH,
  ACT_LINEAR,
  ACT_RELU,
  floatToFixedScale,
  packModel,
  quantizeInt8,
  quantizeTernary,
} from './pack.js';

function parseAct(act, fallback) {
  if (act === undefined || act === null) return fallback;
  if (typeof act === 'number') return act;
  const s = String(act).toLowerCase();
  if (s === 'linear' || s === 'none') return ACT_LINEAR;
  if (s === 'hardtanh' || s === 'tanh' || s === 'clip') return ACT_HARDTANH;
  return ACT_RELU;
}

/**
 * Import a float MLP JSON bundle (e.g. exported by `microbot/scripts/export_pytorch.py`) into a
 * validated, deterministic `.mbot` spec & wire bytes ready for WASM SIMD execution.
 *
 * Bundle shape:
 *   {
 *     name?: string,
 *     inputDim: number,
 *     outputDim: number,
 *     inputScale?: number, // float -> Int8 input divisor (default 1.0, i.e. inputs in [-1, 1] * 127)
 *     layers: [{ weight: number[][] | number[], bias?: number[], inDim?, outDim?, activation?: 'relu'|'hardtanh'|'linear' }]
 *   }
 */
export function importFloatModel(bundle, {
  name = null,
  quant = 'i8',
  hiddenAct = ACT_RELU,
  outputScale = 64,
} = {}) {
  if (!bundle || !Array.isArray(bundle.layers) || bundle.layers.length === 0) {
    throw new TypeError('importFloatModel requires a bundle with a non-empty layers array');
  }
  const ternary = quant === 'ternary' || quant === '1.58b';
  const inputDim = bundle.inputDim ?? (Array.isArray(bundle.layers[0].weight[0]) ? bundle.layers[0].weight[0].length : 0);
  if (!inputDim || inputDim <= 0) throw new RangeError('importFloatModel could not determine positive inputDim');

  const g = createGraph({
    name: name ?? bundle.name ?? `imported-${ternary ? 'ternary' : 'i8'}`,
    arch: `imported-mlp-${ternary ? 'ternary' : 'i8'}`,
    meta: { source: 'float-import', quant: ternary ? 'ternary' : 'i8', inputDim, outputScale },
  });

  let cur = g.input('scalar', inputDim);
  let curDim = inputDim;
  // Track current tensor real-world scale: value_real ~= q_int * curScale
  let curScale = (bundle.inputScale ?? 1.0) / 127;

  for (let li = 0; li < bundle.layers.length; li++) {
    const layer = bundle.layers[li];
    const isLast = li === bundle.layers.length - 1;
    const is2D = Array.isArray(layer.weight[0]);
    const outDim = layer.outDim ?? (is2D ? layer.weight.length : 0);
    const inDim = layer.inDim ?? (is2D ? layer.weight[0].length : curDim);
    if (!outDim || inDim !== curDim) {
      throw new RangeError(`Layer ${li} shape mismatch: expected inDim=${curDim}, got inDim=${inDim}, outDim=${outDim}`);
    }

    const flatW = new Float32Array(outDim * inDim);
    if (is2D) {
      for (let r = 0; r < outDim; r++) {
        for (let c = 0; c < inDim; c++) flatW[r * inDim + c] = Number(layer.weight[r][c]) || 0;
      }
    } else {
      for (let i = 0; i < flatW.length; i++) flatW[i] = Number(layer.weight[i]) || 0;
    }
    const flatB = new Float32Array(outDim);
    if (layer.bias) {
      for (let j = 0; j < Math.min(outDim, layer.bias.length); j++) flatB[j] = Number(layer.bias[j]) || 0;
    }

    const actMode = isLast ? ACT_LINEAR : parseAct(layer.activation, hiddenAct);

    let qWeights;
    let wScale;
    let accShiftDiv;
    if (ternary && !isLast) {
      const q = quantizeTernary(flatW, 0.5);
      qWeights = q.trits;
      wScale = q.scale;
      accShiftDiv = 1;
    } else {
      const q = quantizeInt8(flatW);
      qWeights = q.q;
      wScale = q.scale;
      accShiftDiv = 16; // kernel computes acc >> 4 before bias + mul/shift
    }

    // Kernel computes: t = (acc / accShiftDiv) + b_i16; y = (t * mul) >> shift
    const effScale = curScale * wScale * accShiftDiv; // real value per 1 unit of t
    const biasQ = new Int16Array(outDim);
    for (let j = 0; j < outDim; j++) {
      const bv = Math.round(flatB[j] / Math.max(1e-9, effScale));
      biasQ[j] = Math.max(-32767, Math.min(32767, bv));
    }

    const targetUnitScale = isLast ? (1 / outputScale) : (1 / 127);
    const ratio = effScale / targetUnitScale;
    const { mul, shift } = floatToFixedScale(ratio, 14);
    const actualOutRealScale = targetUnitScale * ((mul / (1 << shift)) / Math.max(1e-9, ratio));

    if (ternary && !isLast) {
      cur = g.denseTernary({
        name: `l${li}`, from: cur, inDim, outDim, actMode, mul, shift,
        weights: qWeights, bias: biasQ, inIO: isLast,
      });
    } else {
      cur = g.denseI8({
        name: `l${li}`, from: cur, inDim, outDim, actMode, mul, shift,
        weights: qWeights, bias: biasQ, inIO: isLast,
      });
    }
    curDim = outDim;
    curScale = isLast ? (1 / outputScale) : Math.max(1e-6, actualOutRealScale);
  }

  g.output(cur, curDim);
  const spec = g.build();
  spec.meta.outputDim = curDim;
  spec.meta.scalarOff = spec.meta.inputs.scalar;
  spec.meta.inputOff = spec.meta.inputs.scalar;
  const bytes = packModel(spec);
  return { spec, bytes, wireBytes: bytes.length };
}
