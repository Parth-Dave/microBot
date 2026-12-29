import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { mulberry32 } from '../src/agent.js';
import {
  ACT_HARDTANH,
  ACT_LINEAR,
  ACT_RELU,
  FMT_I8,
  FMT_TERNARY_B3,
  IO_OFF,
  OP_DENSE_I8,
  OP_DENSE_TERNARY,
  OP_FAST_APPLY,
  OP_FILM,
  OP_POLAR_CONV1D,
  OP_POLAR_POOL,
  OP_SET_POOL,
  SCRATCH_A_OFF,
  SCRATCH_B_OFF,
  packModel,
} from '../src/pack.js';
import { MicroBot } from '../src/runtime.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DIST = path.resolve(HERE, '../dist');
const wasmSimdBytes = fs.readFileSync(path.join(DIST, 'microbot-simd.wasm'));
const wasmScalarBytes = fs.readFileSync(path.join(DIST, 'microbot-scalar.wasm'));

function randI8(rng, n, lo = -127, hi = 127) {
  const a = new Int8Array(n);
  for (let i = 0; i < n; i++) a[i] = lo + Math.floor(rng() * (hi - lo + 1));
  return a;
}

function randI16(rng, n, lo = -200, hi = 200) {
  const a = new Int16Array(n);
  for (let i = 0; i < n; i++) a[i] = lo + Math.floor(rng() * (hi - lo + 1));
  return a;
}

function randTrits(rng, n) {
  const a = new Int8Array(n);
  for (let i = 0; i < n; i++) a[i] = Math.floor(rng() * 3) - 1;
  return a;
}

function loadAllBackends(bytes) {
  const simd = MicroBot.load(bytes, { wasmSimdBytes, forceBackend: 'wasm-simd' });
  const scalar = MicroBot.load(bytes, { wasmScalarBytes, forceBackend: 'wasm-scalar' });
  const js = MicroBot.load(bytes, { forceBackend: 'js' });
  assert.equal(simd.backend, 'wasm-simd');
  assert.equal(scalar.backend, 'wasm-scalar');
  assert.equal(js.backend, 'js');
  return [simd, scalar, js];
}

test('0-bit exact parity across wasm-simd, wasm-scalar, and js for OP_DENSE_I8 and OP_DENSE_TERNARY', () => {
  const rng = mulberry32(101);
  for (const [inDim, outDim] of [[13, 7], [37, 15], [48, 32], [64, 19]]) {
    for (const actMode of [ACT_LINEAR, ACT_RELU, ACT_HARDTANH]) {
      const i8Bytes = packModel({
        meta: { inputOff: IO_OFF, outputOff: IO_OFF + 512, outputDim: actMode === ACT_LINEAR ? outDim : 0 },
        ops: [{
          op: OP_DENSE_I8, actMode, shift: 7, mul: 3, p0: inDim, p1: outDim,
          inOff: IO_OFF, outOff: IO_OFF + 512, weightFmt: FMT_I8,
          weights: randI8(rng, inDim * outDim), bias: randI16(rng, outDim),
        }],
      });
      const [s1, s2, s3] = loadAllBackends(i8Bytes);
      const x = randI8(rng, inDim);
      s1.run({ inputs: x }); s2.run({ inputs: x }); s3.run({ inputs: x });
      if (actMode === ACT_LINEAR) {
        assert.deepEqual(s1.readI32(IO_OFF + 512, outDim), s3.readI32(IO_OFF + 512, outDim));
        assert.deepEqual(s2.readI32(IO_OFF + 512, outDim), s3.readI32(IO_OFF + 512, outDim));
      } else {
        assert.deepEqual(s1.readI8(IO_OFF + 512, outDim), s3.readI8(IO_OFF + 512, outDim));
        assert.deepEqual(s2.readI8(IO_OFF + 512, outDim), s3.readI8(IO_OFF + 512, outDim));
      }

      const tBytes = packModel({
        meta: { inputOff: IO_OFF, outputOff: IO_OFF + 512, outputDim: actMode === ACT_LINEAR ? outDim : 0 },
        ops: [{
          op: OP_DENSE_TERNARY, actMode, shift: 4, mul: 3, p0: inDim, p1: outDim,
          inOff: IO_OFF, outOff: IO_OFF + 512, weightFmt: FMT_TERNARY_B3,
          weights: randTrits(rng, inDim * outDim), bias: randI16(rng, outDim),
        }],
      });
      const [t1, t2, t3] = loadAllBackends(tBytes);
      // Include extreme -128 values to verify SIMD ternary has zero negation overflow
      const xt = randI8(rng, inDim, -128, 127);
      t1.run({ inputs: xt }); t2.run({ inputs: xt }); t3.run({ inputs: xt });
      if (actMode === ACT_LINEAR) {
        assert.deepEqual(t1.readI32(IO_OFF + 512, outDim), t3.readI32(IO_OFF + 512, outDim));
        assert.deepEqual(t2.readI32(IO_OFF + 512, outDim), t3.readI32(IO_OFF + 512, outDim));
      } else {
        assert.deepEqual(t1.readI8(IO_OFF + 512, outDim), t3.readI8(IO_OFF + 512, outDim));
        assert.deepEqual(t2.readI8(IO_OFF + 512, outDim), t3.readI8(IO_OFF + 512, outDim));
      }
    }
  }
});

test('OP_POLAR_CONV1D + OP_POLAR_POOL: 0-bit parity and circular wrap-around equivariance', () => {
  const rng = mulberry32(202);
  for (const [nRays, cIn, cOut] of [[12, 6, 8], [16, 4, 6]]) {
    const convW = randI8(rng, cOut * 3 * cIn);
    const convB = randI16(rng, cOut, -80, 80);
    const bytes = packModel({
      meta: { inputOff: IO_OFF, outputOff: SCRATCH_A_OFF, outputDim: 0 },
      ops: [
        {
          op: OP_POLAR_CONV1D, actMode: ACT_HARDTANH, shift: 7, mul: 2,
          p0: nRays, p1: cIn, p2: cOut, inOff: IO_OFF, outOff: SCRATCH_A_OFF,
          weightFmt: FMT_I8, weights: convW, bias: convB,
        },
        {
          op: OP_POLAR_POOL, actMode: 0, p0: nRays, p1: cOut,
          inOff: SCRATCH_A_OFF, outOff: SCRATCH_B_OFF,
        },
      ],
    });
    const [b1, b2, b3] = loadAllBackends(bytes);
    const x = randI8(rng, nRays * cIn);
    b1.run({ inputs: x }); b2.run({ inputs: x }); b3.run({ inputs: x });

    const conv1 = b1.readI8(SCRATCH_A_OFF, nRays * cOut);
    assert.deepEqual(conv1, b2.readI8(SCRATCH_A_OFF, nRays * cOut));
    assert.deepEqual(conv1, b3.readI8(SCRATCH_A_OFF, nRays * cOut));

    const pool1 = b1.readI8(SCRATCH_B_OFF, cOut * 2);
    assert.deepEqual(pool1, b2.readI8(SCRATCH_B_OFF, cOut * 2));
    assert.deepEqual(pool1, b3.readI8(SCRATCH_B_OFF, cOut * 2));

    // Verify circular rotation equivariance: rotating input ring by +3 rotates conv output by +3
    // and leaves pooled [mean, max] invariant!
    const shift = 3;
    const xRot = new Int8Array(nRays * cIn);
    for (let r = 0; r < nRays; r++) {
      const dst = ((r + shift) % nRays) * cIn;
      xRot.set(x.subarray(r * cIn, (r + 1) * cIn), dst);
    }
    b1.run({ inputs: xRot });
    const convRot = b1.readI8(SCRATCH_A_OFF, nRays * cOut);
    for (let r = 0; r < nRays; r++) {
      const srcSlice = conv1.subarray(r * cOut, (r + 1) * cOut);
      const dstStart = ((r + shift) % nRays) * cOut;
      assert.deepEqual(convRot.subarray(dstStart, dstStart + cOut), srcSlice);
    }
    assert.deepEqual(b1.readI8(SCRATCH_B_OFF, cOut * 2), pool1);
  }
});

test('OP_SET_POOL handles 0, 1, 5, and 11 entities with 0-bit parity', () => {
  const rng = mulberry32(303);
  const dIn = 5;
  const dOut = 8;
  const bytes = packModel({
    meta: { inputOff: IO_OFF, outputOff: SCRATCH_A_OFF, outputDim: 0 },
    ops: [{
      op: OP_SET_POOL, actMode: ACT_RELU, shift: 7, mul: 2,
      p0: 5, p1: dIn, p2: dOut, inOff: IO_OFF, outOff: SCRATCH_A_OFF,
      weightFmt: FMT_I8, weights: randI8(rng, dIn * dOut), bias: randI16(rng, dOut, -50, 50),
    }],
  });
  const [b1, b2, b3] = loadAllBackends(bytes);
  for (const count of [0, 1, 5, 11]) {
    const items = randI8(rng, count * dIn);
    b1.setEntityCount(0, count);
    b2.setEntityCount(0, count);
    b3.setEntityCount(0, count);
    b1.run({ inputs: items });
    b2.run({ inputs: items });
    b3.run({ inputs: items });
    const out1 = b1.readI8(SCRATCH_A_OFF, dOut * 2);
    assert.deepEqual(out1, b2.readI8(SCRATCH_A_OFF, dOut * 2));
    assert.deepEqual(out1, b3.readI8(SCRATCH_A_OFF, dOut * 2));
    if (count === 0) assert.deepEqual(out1, new Int8Array(dOut * 2));
  }
});

test('Full multi-op run_graph + FiLM + 128-byte Fast-Weights parity over 50 updates', () => {
  const rng = mulberry32(404);
  const nRays = 12;
  const cIn = 4;
  const cOut = 4;
  const scalarIn = 8;
  const featOff = IO_OFF;             // 48 B polar
  const scalarOff = IO_OFF + 64;      // 8 B scalar -> combined at SCRATCH_B_OFF
  const outOff = IO_OFF + 512;        // 8 i32 logits

  // Build graph: POLAR_CONV1D -> POLAR_POOL -> DENSE_TERNARY -> FILM -> DENSE_I8 -> FAST_APPLY
  const poolOut = SCRATCH_B_OFF;      // 8 B pooled
  const h1Out = SCRATCH_A_OFF + 1024; // 16 B
  const bytes = packModel({
    meta: { inputOff: featOff, outputOff: outOff, outputDim: 8 },
    chips: [{ name: 'bold', gamma: randI8(rng, 16, -40, 40), beta: randI8(rng, 16, -20, 20) }],
    ops: [
      {
        op: OP_POLAR_CONV1D, actMode: ACT_RELU, shift: 7, mul: 2,
        p0: nRays, p1: cIn, p2: cOut, inOff: featOff, outOff: SCRATCH_A_OFF,
        weightFmt: FMT_I8, weights: randI8(rng, cOut * 3 * cIn), bias: randI16(rng, cOut, -40, 40),
      },
      {
        op: OP_POLAR_POOL, actMode: 0, p0: nRays, p1: cOut,
        inOff: SCRATCH_A_OFF, outOff: poolOut,
      },
      {
        op: OP_DENSE_TERNARY, actMode: ACT_RELU, shift: 3, mul: 2,
        p0: cOut * 2, p1: 16, inOff: poolOut, outOff: h1Out,
        weightFmt: FMT_TERNARY_B3, weights: randTrits(rng, cOut * 2 * 16), bias: randI16(rng, 16, -40, 40),
      },
      {
        op: OP_FILM, actMode: ACT_RELU, p0: 16, inOff: h1Out, outOff: h1Out,
        gamma: new Int8Array(16), beta: new Int8Array(16),
      },
      {
        op: OP_DENSE_I8, actMode: ACT_LINEAR, shift: 4, mul: 1,
        p0: 16, p1: 8, inOff: h1Out, outOff,
        weightFmt: FMT_I8, weights: randI8(rng, 16 * 8), bias: randI16(rng, 8, -40, 40),
      },
      {
        op: OP_FAST_APPLY, actMode: 0, shift: 6,
        p0: scalarIn, p1: 8, inOff: scalarOff, outOff,
      },
    ],
  });

  const [b1, b2, b3] = loadAllBackends(bytes);
  for (let step = 0; step < 50; step++) {
    const polar = randI8(rng, nRays * cIn);
    const feat = randI8(rng, scalarIn);
    const err = randI8(rng, 8, -64, 64);
    const chip = step % 2 === 0 ? 'bold' : null;

    const r1 = b1.run({ inputs: polar, extraWrites: [{ off: scalarOff, data: feat }], chip });
    const r2 = b2.run({ inputs: polar, extraWrites: [{ off: scalarOff, data: feat }], chip });
    const r3 = b3.run({ inputs: polar, extraWrites: [{ off: scalarOff, data: feat }], chip });
    assert.deepEqual(r1, r3);
    assert.deepEqual(r2, r3);

    b1.adaptFast(feat, err, { lrShift: 7, decayQ8: 248 });
    b2.adaptFast(feat, err, { lrShift: 7, decayQ8: 248 });
    b3.adaptFast(feat, err, { lrShift: 7, decayQ8: 248 });
  }

  // Mind token export/import must match 0-bit across all 3 backends
  const tok1 = b1.exportMind();
  const tok2 = b2.exportMind();
  const tok3 = b3.exportMind();
  assert.equal(tok1, tok3);
  assert.equal(tok2, tok3);

  b3.resetFast();
  b3.importMind(tok1);
  assert.deepEqual(b3.getFastWeights(), b1.getFastWeights());
});

test('Browser-safe compileWasm(), loadAsync(), wasmModule reuse, and clearOutput maintain 0-bit parity', async () => {
  const featOff = IO_OFF;
  const outOff = IO_OFF + 128;
  const bytes = packModel({
    meta: { inputOff: featOff, outputOff: outOff, outputDim: 8 },
    ops: [{
      op: OP_FAST_APPLY, actMode: ACT_LINEAR, shift: 7,
      p0: 8, p1: 8, inOff: featOff, outOff, weightFmt: FMT_I8,
    }],
  });

  // Compile once, reuse across multiple MicroBot instances
  const { wasmModule, backend } = await MicroBot.compileWasm(wasmSimdBytes, wasmScalarBytes);
  assert.equal(backend, 'wasm-simd');
  assert.ok(wasmModule);

  const reusedSimd = MicroBot.load(bytes, { wasmModule });
  const asyncScalar = await MicroBot.loadAsync(bytes, { wasmScalarBytes, forceBackend: 'wasm-scalar' });
  const asyncJs = await MicroBot.loadAsync(bytes, { forceBackend: 'js' });
  assert.equal(reusedSimd.backend, 'wasm-simd');
  assert.equal(asyncScalar.backend, 'wasm-scalar');
  assert.equal(asyncJs.backend, 'js');

  const feat = Int8Array.from([127, -40, 20, 60, -10, 80, 15, -50]);
  const err = Int8Array.from([50, -30, 10, 80, -40, 20, 60, -10]);
  for (let i = 0; i < 6; i++) {
    reusedSimd.adaptFast(feat, err, { lrShift: 7, decayQ8: 250 });
    asyncScalar.adaptFast(feat, err, { lrShift: 7, decayQ8: 250 });
    asyncJs.adaptFast(feat, err, { lrShift: 7, decayQ8: 250 });
    // Calling run twice with clearOutput: true must return identical values (no accumulation drift)
    const r1a = reusedSimd.run({ inputs: feat, clearOutput: true });
    const r1b = reusedSimd.run({ inputs: feat, clearOutput: true });
    const r2 = asyncScalar.run({ inputs: feat, clearOutput: true });
    const r3 = asyncJs.run({ inputs: feat, clearOutput: true });
    assert.deepEqual(r1a, r1b);
    assert.deepEqual(r1a, r3);
    assert.deepEqual(r2, r3);
  }
  assert.equal(reusedSimd.exportMind(), asyncJs.exportMind());
});
