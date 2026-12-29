import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  ACT_HARDTANH,
  ACT_RELU,
  buildQuickModel,
  compileWasm,
  createWorkerPool,
  importFloatModel,
  MicroBot,
  mulberry32,
  OP_ADD,
  OP_EMA_STATE,
  OP_SET_ATTN,
  packModel,
  parallelMap,
  trainBC,
  trainPPO,
  unpackModel,
} from '../src/index.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DIST = path.resolve(HERE, '../dist');
const simdBytes = fs.readFileSync(path.join(DIST, 'microbot-simd.wasm'));
const scalarBytes = fs.readFileSync(path.join(DIST, 'microbot-scalar.wasm'));

test('ops (OP_SET_ATTN, OP_ADD, OP_EMA_STATE): pack/unpack round-trip, memory persistence & 0-bit parity', async () => {
  const { wasmModule: simdMod } = await compileWasm(simdBytes, null, 'wasm-simd');
  const { wasmModule: scalMod } = await compileWasm(null, scalarBytes, 'wasm-scalar');

  const spec = buildQuickModel({
    name: 'parity',
    inputDim: 8,
    outputDim: 4,
    hidden: [24, 24],
    quant: 'i8',
    hiddenAct: ACT_RELU,
    polar: { rays: 8, channels: 3, cOut: 4 },
    entities: { maxItems: 4, dIn: 4, dOut: 6, attention: true },
    residual: true,
    recurrent: true,
    seed: 77,
  });

  assert.ok(spec.ops.some((o) => o.op === OP_SET_ATTN), 'spec must contain OP_SET_ATTN');
  assert.ok(spec.ops.some((o) => o.op === OP_ADD), 'spec must contain OP_ADD');
  assert.ok(spec.ops.some((o) => o.op === OP_EMA_STATE), 'spec must contain OP_EMA_STATE');

  const packed = packModel(spec);
  const unpacked = unpackModel(packed);
  assert.equal(unpacked.ops.length, spec.ops.length);
  const addOrig = spec.ops.find((o) => o.op === OP_ADD);
  const addUnp = unpacked.ops.find((o) => o.op === OP_ADD);
  assert.equal(addUnp.src2Off, addOrig.src2Off, 'OP_ADD src2Off must survive .mbot pack/unpack');

  const bSimd = MicroBot.load(packed, { wasmModule: simdMod, forceBackend: 'wasm-simd' });
  const bScal = MicroBot.load(packed, { wasmModule: scalMod, forceBackend: 'wasm-scalar' });
  const bJs = MicroBot.load(packed, { forceBackend: 'js' });

  const rng = mulberry32(99);
  for (const nEnt of [0, 1, 3, 4]) {
    bSimd.resetMemory();
    bScal.resetMemory();
    bJs.resetMemory();
    for (let step = 0; step < 5; step++) {
      const polar = Int8Array.from({ length: 24 }, () => Math.round((rng() * 2 - 1) * 100));
      const scalar = Int8Array.from({ length: 8 }, () => Math.round((rng() * 2 - 1) * 100));
      const entities = Int8Array.from({ length: 16 }, () => Math.round((rng() * 2 - 1) * 100));
      const oSimd = Array.from(bSimd.runNamed({ polar, scalar, entities }, { entityCount: nEnt }));
      const oScal = Array.from(bScal.runNamed({ polar, scalar, entities }, { entityCount: nEnt }));
      const oJs = Array.from(bJs.runNamed({ polar, scalar, entities }, { entityCount: nEnt }));
      assert.deepEqual(oSimd, oJs, `SIMD vs JS mismatch at nEnt=${nEnt}, step=${step}`);
      assert.deepEqual(oScal, oJs, `Scalar vs JS mismatch at nEnt=${nEnt}, step=${step}`);
      assert.deepEqual(Array.from(bSimd.readMemory(24)), Array.from(bJs.readMemory(24)), 'EMA memory mismatch');
    }
  }
  assert.ok(bSimd.readMemory(24).some((v) => v !== 0), 'EMA memory must hold non-zero state after ticks');
  bSimd.resetMemory();
  assert.ok(bSimd.readMemory(24).every((v) => v === 0), 'resetMemory must zero EMA state');
});

test('trainBC converges on hybrid OP_SET_ATTN + OP_ADD + OP_EMA_STATE with dimWeights', async () => {
  const { wasmModule } = await compileWasm(simdBytes, null);
  const spec = buildQuickModel({
    name: 'bc-test',
    inputDim: 4,
    outputDim: 2,
    hidden: [16, 16],
    quant: 'i8',
    entities: { maxItems: 3, dIn: 3, dOut: 4, attention: true },
    residual: true,
    recurrent: true,
    seed: 12,
  });
  const rng = mulberry32(45);
  const dataset = Array.from({ length: 80 }, () => {
    const scalar = Int8Array.from({ length: 4 }, () => Math.round((rng() * 2 - 1) * 100));
    const entities = Int8Array.from({ length: 9 }, () => Math.round((rng() * 2 - 1) * 100));
    const targetValues = [scalar[0] / 127, scalar[1] / 127];
    return {
      inputs: entities,
      extraWrites: [{ off: spec.meta.scalarOff, data: scalar }],
      entityCount: 2,
      targetValues,
      weight: Math.abs(targetValues[1]) > 0.5 ? 2.5 : 1.0,
    };
  });
  const res = trainBC({
    baseSpec: spec,
    dataset,
    lossType: 'mse',
    outputScale: 64,
    dimWeights: [1.0, 2.5],
    epochs: 22,
    batchSize: 16,
    lr: 0.03,
    lrSchedule: 'cosine',
    wasmModule,
    seed: 7,
  });
  assert.ok(res.history[res.history.length - 1].metrics.valLoss < res.history[0].metrics.valLoss, 'BC loss must decrease');
  assert.ok(res.bestMetrics.r2 > 0.5, `expected R2 > 0.5 on graph, got ${res.bestMetrics.r2}`);
});

test('trainPPO improves both continuous and discrete policies with critic + GAE', async () => {
  const { wasmModule } = await compileWasm(simdBytes, null);

  // 1. Continuous 1D tracking: output action[0] should match sign/value of input[0]
  const cSpec = buildQuickModel({ inputDim: 4, outputDim: 2, hidden: [16], quant: 'i8', seed: 101 });
  const cRes = trainPPO({
    baseSpec: cSpec,
    actionType: 'continuous',
    updates: 12,
    episodesPerUpdate: 8,
    ppoEpochs: 2,
    lr: 0.015,
    criticLr: 0.02,
    actionStd: 0.35,
    minActionStd: 0.12,
    outputScale: 64,
    wasmModule,
    seed: 33,
    collectRollout: (bot, s, { sampleAction }) => {
      const r = mulberry32(s);
      const steps = [];
      let ret = 0;
      for (let t = 0; t < 6; t++) {
        const x0 = r() * 2 - 1;
        const inp = Int8Array.from([Math.round(x0 * 100), Math.round((r() * 2 - 1) * 40), 0, 0]);
        const raw = bot.run({ inputs: inp });
        const act = sampleAction(raw);
        const rew = -(Math.abs(act[0] - x0) + 0.1 * Math.abs(act[1]));
        ret += rew;
        steps.push({ inputs: inp, action: act, reward: rew });
      }
      return { steps, score: ret };
    },
  });
  const cEarly = cRes.history.slice(0, 3).reduce((s, h) => s + h.score, 0) / 3;
  const cLate = cRes.history.slice(-3).reduce((s, h) => s + h.score, 0) / 3;
  assert.ok(cLate > cEarly, `Continuous PPO must improve return: early=${cEarly.toFixed(2)}, late=${cLate.toFixed(2)}`);

  // 2. Discrete bandit: pick action 0 when inp[0] > 0 else action 1
  const dSpec = buildQuickModel({ inputDim: 4, outputDim: 2, hidden: [16], quant: 'i8', seed: 202 });
  const dRes = trainPPO({
    baseSpec: dSpec,
    actionType: 'discrete',
    updates: 12,
    episodesPerUpdate: 8,
    ppoEpochs: 2,
    lr: 0.02,
    criticLr: 0.02,
    wasmModule,
    seed: 44,
    collectRollout: (bot, s, { sampleAction }) => {
      const r = mulberry32(s);
      const steps = [];
      let ret = 0;
      for (let t = 0; t < 6; t++) {
        const x0 = r() < 0.5 ? 100 : -100;
        const inp = Int8Array.from([x0, 0, 0, 0]);
        const raw = bot.run({ inputs: inp });
        const act = sampleAction(raw);
        const rew = act === (x0 > 0 ? 0 : 1) ? 1 : -1;
        ret += rew;
        steps.push({ inputs: inp, action: act, reward: rew });
      }
      return { steps, score: ret };
    },
  });
  const dEarly = dRes.history.slice(0, 3).reduce((s, h) => s + h.score, 0) / 3;
  const dLate = dRes.history.slice(-3).reduce((s, h) => s + h.score, 0) / 3;
  assert.ok(dLate > dEarly, `Discrete PPO must improve return: early=${dEarly.toFixed(2)}, late=${dLate.toFixed(2)}`);
});

test('createWorkerPool & parallelMap execute tasks across worker threads and fall back cleanly', async () => {
  // Sequential fallback
  const seq = await parallelMap(null, [1, 2, 3], (x) => x * 10);
  assert.deepEqual(seq, [10, 20, 30]);

  // Real worker_threads pool
  const workerCode = `
    import { parentPort } from 'node:worker_threads';
    parentPort.on('message', ({ id, task }) => {
      parentPort.postMessage({ id, result: task * task + 1 });
    });
  `;
  const workerUrl = new URL(`data:text/javascript;base64,${Buffer.from(workerCode).toString('base64')}`);
  const pool = createWorkerPool(workerUrl, { workers: 2 });
  try {
    const res = await parallelMap(pool, [2, 3, 4, 5]);
    assert.deepEqual(res, [5, 10, 17, 26]);
  } finally {
    await pool.close();
  }
});

test('importFloatModel converts float MLP JSON to Int8 and Ternary .mbot with 0-bit WASM parity', async () => {
  const { wasmModule } = await compileWasm(simdBytes, null);
  const bundle = {
    name: 'tiny-pt',
    inputDim: 4,
    outputDim: 2,
    inputScale: 1.0,
    layers: [
      {
        weight: [
          [0.8, -0.3, 0.1, 0.0],
          [-0.7, 0.4, 0.0, 0.2],
          [0.2, 0.9, -0.1, 0.1],
          [-0.1, -0.8, 0.3, -0.2],
        ],
        bias: [0.05, 0.0, -0.05, 0.1],
        activation: 'relu',
      },
      {
        weight: [
          [0.9, -0.9, 0.2, -0.2],
          [-0.3, 0.2, 0.8, -0.8],
        ],
        bias: [0.0, 0.0],
        activation: 'linear',
      },
    ],
  };

  for (const quant of ['i8', 'ternary']) {
    const imp = importFloatModel(bundle, { quant, hiddenAct: quant === 'ternary' ? ACT_HARDTANH : ACT_RELU });
    assert.ok(imp.wireBytes > 40);
    const bSimd = MicroBot.load(imp.bytes, { wasmModule, forceBackend: 'wasm-simd' });
    const bJs = MicroBot.load(imp.bytes, { forceBackend: 'js' });
    const xPos = Int8Array.from([120, -40, 0, 0]);
    const xNeg = Int8Array.from([-120, 40, 0, 0]);
    const yPos = Array.from(bSimd.run({ inputs: xPos }));
    const yNeg = Array.from(bSimd.run({ inputs: xNeg }));
    assert.deepEqual(yPos, Array.from(bJs.run({ inputs: xPos })));
    assert.deepEqual(yNeg, Array.from(bJs.run({ inputs: xNeg })));
    assert.ok(yPos[0] > yNeg[0], `${quant} imported model must preserve sign response`);
  }
});
