import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ACT_LINEAR,
  ACT_RELU,
  FMT_I8,
  FMT_TERNARY_B3,
  IO_OFF,
  OP_DENSE_I8,
  OP_DENSE_TERNARY,
  OP_FILM,
  fromBase64Url,
  packModel,
  packTernary2Bit,
  packTernaryBase3,
  quantizeTernary,
  toBase64Url,
  unpackModel,
  unpackTernaryBase3,
} from '../src/pack.js';

test('Base-3 ternary packing round-trips all 243 combinations and arbitrary lengths', () => {
  // Test all 3^5 = 243 combinations of 5 trits
  for (let code = 0; code < 243; code++) {
    const trits = new Int8Array(5);
    let v = code;
    for (let k = 0; k < 5; k++) {
      trits[k] = (v % 3) - 1;
      v = Math.floor(v / 3);
    }
    const packed = packTernaryBase3(trits);
    assert.equal(packed.length, 1);
    assert.equal(packed[0], code);
    assert.deepEqual(unpackTernaryBase3(packed, 5), trits);
  }

  for (const len of [0, 1, 4, 5, 7, 13, 16, 100, 1023]) {
    const trits = new Int8Array(len);
    for (let i = 0; i < len; i++) trits[i] = (i % 3) - 1;
    const packed = packTernaryBase3(trits);
    assert.equal(packed.length, Math.ceil(len / 5));
    assert.deepEqual(unpackTernaryBase3(packed, len), trits);
  }
});

test('2-bit row packing aligns every row cleanly', () => {
  const trits = Int8Array.from([
    1, 0, -1, 1, 0,
    -1, -1, 0, 1, 1,
  ]);
  const packed = packTernary2Bit(trits, 5, 2);
  assert.equal(packed.length, 4); // ceil(5/4) = 2 bytes per row * 2 rows
  const decode = (row, col) => {
    const c = (packed[row * 2 + (col >> 2)] >> ((col & 3) << 1)) & 3;
    return c === 1 ? 1 : (c === 2 ? -1 : 0);
  };
  for (let r = 0; r < 2; r++) {
    for (let c = 0; c < 5; c++) assert.equal(decode(r, c), trits[r * 5 + c]);
  }
});

test('.mbot container round-trips Int8, Ternary, FiLM chips, and metadata', () => {
  const denseW = Int8Array.from({ length: 16 * 8 }, (_, i) => ((i * 37) % 251) - 125);
  const ternRaw = Float32Array.from({ length: 8 * 4 }, (_, i) => Math.sin(i * 1.3));
  const ternW = quantizeTernary(ternRaw, 0.5).trits;
  const spec = {
    meta: { name: 'demo', inputDim: 16, outputDim: 4, inputOff: IO_OFF, outputOff: IO_OFF + 256 },
    chips: [
      { name: 'aggressive', gamma: Int8Array.from([10, -5, 12, 0, 8, -3, 4, 2]), beta: Int8Array.from([1, 2, -1, 0, 3, -2, 1, 0]), dials: { temperature: 0.6 } },
    ],
    ops: [
      { op: OP_DENSE_I8, actMode: ACT_RELU, shift: 7, mul: 1, p0: 16, p1: 8, inOff: IO_OFF, outOff: IO_OFF + 64, weightFmt: FMT_I8, weights: denseW, bias: Int16Array.from([0, 1, -2, 3, 4, -5, 6, -7]) },
      { op: OP_FILM, actMode: ACT_RELU, p0: 8, inOff: IO_OFF + 64, outOff: IO_OFF + 64, gamma: new Int8Array(8), beta: new Int8Array(8) },
      { op: OP_DENSE_TERNARY, actMode: ACT_LINEAR, shift: 4, mul: 3, p0: 8, p1: 4, inOff: IO_OFF + 64, outOff: IO_OFF + 256, weightFmt: FMT_TERNARY_B3, weights: ternW, bias: Int16Array.from([5, -5, 0, 10]) },
    ],
  };

  const packed = packModel(spec);
  const unpacked = unpackModel(packed);
  assert.equal(unpacked.version, 1);
  assert.deepEqual(unpacked.meta, spec.meta);
  assert.equal(unpacked.chips.length, 1);
  assert.equal(unpacked.chips[0].name, 'aggressive');
  assert.deepEqual(unpacked.chips[0].dials, { temperature: 0.6 });
  assert.deepEqual(unpacked.ops[0].weights, denseW);
  assert.deepEqual(unpacked.ops[2].weights, ternW);
  assert.equal(unpacked.ops[2].weightFmt, FMT_TERNARY_B3);

  // Corrupt one byte -> must throw checksum error
  const bad = packed.slice();
  bad[bad.length - 1] ^= 0xff;
  assert.throws(() => unpackModel(bad), /checksum/i);

  // Bad magic
  const badMagic = packed.slice();
  badMagic[0] = 0x58;
  assert.throws(() => unpackModel(badMagic), /magic/i);
});

test('Base64URL round-trip preserves exact 128-byte mind buffer', () => {
  const bytes = Uint8Array.from({ length: 128 }, (_, i) => (i * 19 + 7) & 0xff);
  const tok = toBase64Url(bytes);
  assert.equal(tok.length, 171);
  assert.deepEqual(fromBase64Url(tok), bytes);
});
