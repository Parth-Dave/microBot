import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ACT_LINEAR,
  ACT_RELU,
  FMT_I8,
  IO_OFF,
  OP_DENSE_I8,
  OP_FAST_APPLY,
  buildByteMatchedPair,
  buildQuickModel,
  createGraph,
  createRunLogger,
  estimateGraphMacs,
  MicroBot,
  packModel,
  readRun,
  SIZE_PRESETS,
  supportsWasmSimd,
  unpackModel,
  validateSpec,
} from '../src/index.js';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

test('createGraph auto-aligns every buffer to 16 bytes and estimates MACs', () => {
  const g = createGraph({ name: 'aligned-demo', arch: 'polar-test' });
  const polar = g.input('polar', 12 * 4);
  const conv = g.polarConv1d({ from: polar, rays: 12, cIn: 4, cOut: 6 });
  const concat = g.reserveContiguous('concat', [{ name: 'pool', bytes: 12 }, { name: 'scalar', bytes: 5 }], { inIO: true });
  g.polarPool({ from: conv, rays: 12, channels: 6, outOff: concat.parts.pool.off });
  const h1 = g.denseI8({ from: concat, inDim: 17, outDim: 16 });
  g.film({ target: h1, dim: 16 });
  const out = g.denseI8({ from: h1, inDim: 16, outDim: 4, actMode: ACT_LINEAR, inIO: true });
  g.output(out, 4);

  const spec = g.build();
  assert.equal(polar.off % 16, 0);
  assert.equal(conv.off % 16, 0);
  assert.equal(concat.off % 16, 0);
  assert.equal(h1.off % 16, 0);
  assert.equal(out.off % 16, 0);
  assert.ok(spec.meta.macsPerForward > 0);
  assert.equal(spec.meta.macsPerForward, estimateGraphMacs(spec));
  assert.deepEqual(unpackModel(packModel(spec)).meta.name, 'aligned-demo');
});

test('buildQuickModel builds valid tiny/small/mid Int8 & Ternary models with polar, entities, and fastHead', () => {
  for (const size of ['tiny', 'small', 'mid']) {
    for (const quant of ['i8', 'ternary']) {
      const spec = buildQuickModel({
        name: `q-${size}-${quant}`,
        inputDim: 6,
        outputDim: 4,
        size,
        quant,
        polar: { rays: 12, channels: 3 },
        entities: { maxItems: 5, dIn: 4 },
        fastHead: true,
      });
      assert.equal(validateSpec(spec), true);
      assert.ok(Number.isInteger(spec.meta.scalarOff) && spec.meta.scalarOff >= 0x34000, `scalarOff should be in IO region, got ${spec.meta.scalarOff}`);
      const bot = MicroBot.load(packModel(spec), { forceBackend: 'js' });
      const res = bot.run({
        inputs: new Int8Array(12 * 3),
        extraWrites: [{ off: spec.meta.scalarOff, data: new Int8Array(6) }],
      });
      assert.equal(res.length, 4);
      assert.equal(bot.stats().runs, 1);
      assert.ok(bot.stats().macsPerForward > 0);
    }
  }
});

test('validateSpec rejects missing p0/p1, OOB offsets, misaligned Int32 outputs, and oversized fast_apply', () => {
  // Missing p0/p1 (exact bug that bit nn-bot.js!)
  assert.throws(() => validateSpec({
    ops: [{ op: OP_FAST_APPLY, inOff: IO_OFF, outOff: IO_OFF + 128, inDim: 8, outDim: 8 }],
  }), /p0|p1/i);

  // Misaligned Int32 output offset
  assert.throws(() => validateSpec({
    ops: [{
      op: OP_DENSE_I8, actMode: ACT_LINEAR, p0: 4, p1: 4,
      inOff: IO_OFF, outOff: IO_OFF + 1, weights: new Int8Array(16), bias: new Int16Array(4),
    }],
  }), /aligned/i);

  // Oversized fast_apply (> 64 int16)
  assert.throws(() => validateSpec({
    ops: [{ op: OP_FAST_APPLY, actMode: ACT_LINEAR, p0: 10, p1: 8, inOff: IO_OFF, outOff: IO_OFF + 128 }],
  }), /128-byte|capacity/i);

  // OOB arena offset
  assert.throws(() => validateSpec({
    ops: [{ op: OP_FAST_APPLY, actMode: ACT_LINEAR, p0: 4, p1: 4, inOff: 999999, outOff: IO_OFF + 128 }],
  }), /invalid inOff/i);
});

test('Omitted bias allocates clean zeroes instead of reading OpDesc table at offset 0', () => {
  const w = new Int8Array(4 * 4); // all zeros
  const spec = {
    meta: { inputOff: IO_OFF, outputOff: IO_OFF + 64, outputDim: 4 },
    ops: [{
      op: OP_DENSE_I8, actMode: ACT_LINEAR, mul: 1, shift: 0,
      p0: 4, p1: 4, inOff: IO_OFF, outOff: IO_OFF + 64, weightFmt: FMT_I8, weights: w,
    }],
  };
  const bot = MicroBot.load(spec, { forceBackend: 'js' });
  const out = bot.run({ inputs: Int8Array.from([127, 127, 127, 127]) });
  assert.deepEqual(out, new Int32Array([0, 0, 0, 0]));
});

test('supportsWasmSimd returns true in Node 22+', () => {
  assert.equal(supportsWasmSimd(), true);
});

test('All 6 SIZE_PRESETS (nano..xl) and buildByteMatchedPair produce valid iso-byte Int8 vs Ternary models', () => {
  assert.deepEqual(Object.keys(SIZE_PRESETS), ['nano', 'tiny', 'small', 'mid', 'large', 'xl']);
  for (const size of Object.keys(SIZE_PRESETS)) {
    const spec = buildQuickModel({
      name: `sz-${size}`, inputDim: 8, outputDim: 5, size, quant: 'i8',
      polar: { rays: 12, channels: 4 }, entities: { maxItems: 6, dIn: 5 },
    });
    assert.equal(validateSpec(spec), true);
    assert.ok(Number.isInteger(spec.meta.polarOff));
    assert.ok(Number.isInteger(spec.meta.entitiesOff));
    assert.ok(Number.isInteger(spec.meta.scalarOff));
  }

  const pair = buildByteMatchedPair({ name: 'iso-test', targetBytes: 3500, inputDim: 32, outputDim: 9, depth: 2 });
  assert.ok(pair.paramMultiplier >= 2.2, `expected ternary param multiplier >= 2.2, got ${pair.paramMultiplier}`);
  assert.ok(Math.abs(pair.int8.wireBytes - 3500) < 1200);
  assert.ok(Math.abs(pair.ternary.wireBytes - 3500) < 1200);
  assert.equal(validateSpec(pair.int8.spec), true);
  assert.equal(validateSpec(pair.ternary.spec), true);
});

test('createRunLogger overwrites stale steps.jsonl on re-run by default', () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'microbot-ow-'));
  try {
    const l1 = createRunLogger({ dir: tmp, runId: 'same-id', meta: { game: 'test' } });
    l1.logStep({ step: 1, score: 1, accepted: true });
    l1.logStep({ step: 2, score: 2, accepted: true });
    l1.finish();

    const l2 = createRunLogger({ dir: tmp, runId: 'same-id', meta: { game: 'test' } });
    l2.logStep({ step: 1, score: 10, accepted: true });
    l2.finish();

    const data = readRun(path.join(tmp, 'same-id'));
    assert.equal(data.steps.length, 1);
    assert.equal(data.steps[0].score, 10);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
