import assert from 'node:assert/strict';
import test from 'node:test';
import { defineStateSchema, quantI8, readPath } from '../src/schema.js';

test('defineStateSchema packs linear, center/scale, ratio, log2, bool, oneHot, vector, and custom read', () => {
  const schema = defineStateSchema([
    { path: 'a.lin', min: 0, max: 10 },
    { path: 'a.cs', center: 10, scale: 5 },
    { path: 'match.wicketsLeft', divideBy: 'match.maxWickets', min: 0, max: 1 },
    { path: 'match.totalBalls', log2From: 12, logSpan: 2.5 },
    { path: 'flags.pp', type: 'bool' },
    { path: 'role', type: 'oneHot', values: ['bat', 'bowl', 'field'] },
    { path: 'fast', type: 'vector', length: 3, scale: 127 },
    { name: 'custom.sum', read: (s) => s.a.lin + s.a.cs, min: 0, max: 20 },
  ]);

  assert.equal(schema.dim, 1 + 1 + 1 + 1 + 1 + 3 + 3 + 1);
  assert.equal(schema.names.length, schema.dim);
  assert.match(schema.hash, /^[0-9a-f]{8}$/);

  const buf = new Int8Array(schema.dim);
  const out = schema.pack({
    a: { lin: 10, cs: 5 },
    match: { wicketsLeft: 5, maxWickets: 5, totalBalls: 12 },
    flags: { pp: true },
    role: 'bowl',
    fast: [127, -64, 0],
  }, buf);

  assert.equal(out, buf); // Zero-allocation reuse
  assert.equal(out[0], 127);  // lin=10 at max
  assert.equal(out[1], -127); // cs=5 -> (5-10)/5 = -1
  assert.equal(out[2], 127);  // 5/5 = 1
  assert.equal(out[3], 0);    // log2(12/12) = 0
  assert.equal(out[4], 127);  // bool true
  assert.deepEqual(Array.from(out.slice(5, 8)), [-127, 127, -127]); // oneHot bowl
  assert.deepEqual(Array.from(out.slice(8, 11)), [127, -64, 0]);    // vector
  assert.equal(out[11], 64);  // sum=15 -> (15/20)*2-1 = 0.5 -> 64

  // Safe zero-denominator ratio handling & missing path fallback
  const zeroOut = schema.pack({
    a: {},
    match: { wicketsLeft: 2, maxWickets: 0, totalBalls: 60 },
    flags: { pp: false },
    role: 'field',
  });
  assert.equal(zeroOut[2], -127); // defaultVal=0 mapped on [0,1] -> -127
  assert.ok(zeroOut[3] > 100);    // log2(60/12)/2.5 ~= 0.93 -> ~118
  assert.equal(zeroOut[4], -127);
  assert.deepEqual(Array.from(zeroOut.slice(5, 8)), [-127, -127, 127]);
  assert.deepEqual(Array.from(zeroOut.slice(8, 11)), [0, 0, 0]);
});

test('defineStateSchema hash detects order/range changes and verify() fails loudly', () => {
  const s1 = defineStateSchema([
    { path: 'x', min: 0, max: 10 },
    { path: 'y', min: 0, max: 10 },
  ]);
  const s2 = defineStateSchema([
    { path: 'y', min: 0, max: 10 },
    { path: 'x', min: 0, max: 10 },
  ]);
  const s3 = defineStateSchema([
    { path: 'x', min: 0, max: 20 },
    { path: 'y', min: 0, max: 10 },
  ]);
  assert.notEqual(s1.hash, s2.hash);
  assert.notEqual(s1.hash, s3.hash);

  assert.equal(s1.verify({ scalarDim: 2, schemaHash: s1.hash }).ok, true);
  assert.throws(() => s1.verify({ scalarDim: 3, schemaHash: s1.hash }), /dim mismatch/);
  assert.throws(() => s1.verify({ scalarDim: 2, schemaHash: s3.hash }), /hash mismatch/);
  assert.throws(() => s1.pack({ x: 1, y: 2 }, new Int8Array(1)), /too small/);

  const json = s1.toJSON();
  assert.equal(json.dim, 2);
  assert.equal(json.hash, s1.hash);
  assert.deepEqual(json.names, ['x', 'y']);
});

test('quantI8 and readPath edge cases', () => {
  assert.equal(quantI8(NaN), 0);
  assert.equal(quantI8(5), 127);
  assert.equal(quantI8(-5), -127);
  assert.equal(readPath({ items: [{ v: 42 }] }, 'items[0].v'), 42);
  assert.equal(readPath({ items: [] }, 'items[2].v', -1), -1);
});
