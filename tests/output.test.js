import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { buildQuickModel, MicroBot, packModel } from '../src/index.js';

const bytes = packModel(buildQuickModel({
  inputDim: 4, hidden: [8], outputDim: 3, recurrent: true, seed: 13,
}));
const wasmSimdBytes = readFileSync(new URL('../dist/microbot-simd.wasm', import.meta.url));
const wasmScalarBytes = readFileSync(new URL('../dist/microbot-scalar.wasm', import.meta.url));

for (const forceBackend of ['wasm-simd', 'wasm-scalar', 'js']) {
  test(`${forceBackend} reuses caller outputs and keeps default results independent`, () => {
    const bot = MicroBot.load(bytes, { wasmSimdBytes, wasmScalarBytes, forceBackend });
    const ref = MicroBot.load(bytes, { forceBackend: 'js' });
    assert.equal(bot.backend, forceBackend);
    const storage = new Int32Array(5).fill(-77);
    const output = storage.subarray(1, 4);
    const inputs = Int8Array.of(12, -105, -29, 83);
    const first = bot.run({ inputs });
    const expected = ref.run({ inputs });
    for (let i = 0; i < 12; i++) {
      inputs[0] = 100 - 12 * i;
      const got = i % 2 ? bot.runNamed({ scalar: inputs }, { output }) : bot.run({ inputs, output });
      assert.equal(got, output);
      assert.deepEqual(output, ref.run({ inputs }));
      assert.deepEqual(first, expected);
    }
    assert.equal(storage[0], -77);
    assert.equal(storage[4], -77);
    const one = new Int32Array(1);
    bot.run({ inputs, outputOff: bot.lastOutputOff + 4, outputDim: 1, output: one });
    assert.equal(one[0], ref.run({ inputs })[1]);
  });
}

test('bad output buffers fail before a forward pass changes history', () => {
  const bot = MicroBot.load(bytes);
  const inputs = Int8Array.of(99, 89, 56, -105);
  for (const output of [new Int8Array(3), new Int32Array(2), new Int32Array(4), bot.b.i32.subarray(0, 3)]) {
    assert.throws(() => bot.run({ inputs, output }), /Int32Array/);
    assert.throws(() => bot.runNamed({ scalar: inputs }, { output }), /Int32Array/);
  }
  assert.equal(bot.statsCounters.runs, 0);
  assert.ok(!bot.readMemory().some(Boolean));
});
