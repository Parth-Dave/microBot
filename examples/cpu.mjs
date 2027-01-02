// Run the bundled policies on the same game states in each available CPU backend.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { cpus } from 'node:os';
import { gzipSync } from 'node:zlib';
import { compileWasm, defineStateSchema, MicroBot } from 'microbot';
import { cartpole } from './tasks/cartpole.mjs';
import { tictactoe } from './tasks/tictactoe.mjs';
import { tuned } from './tasks/refine-apex.mjs';

const read = (file) => readFileSync(new URL(file, import.meta.url));
const simd = read('../dist/microbot-simd.wasm');
const scalar = read('../dist/microbot-scalar.wasm');
const engines = [
  { backend: 'js', wasmModule: null },
  await compileWasm(null, scalar),
  await compileWasm(simd),
].filter((engine, i) => !i || engine.wasmModule);
const iterations = 4096, warmups = 4, batches = 9;
const firstSeed = 700000, episodes = 6;
const rows = [];

// Consume the result of each call. Rotate the order of the three timings each batch.
function time(cases) {
  const samples = cases.map(() => []);
  const sums = [];
  for (let round = 0; round < warmups + batches; round++) {
    for (let j = 0; j < cases.length; j++) {
      const k = (j + round) % cases.length;
      const { run, tape } = cases[k];
      let sum = 0;
      const start = performance.now();
      for (let i = 0; i < iterations; i++) sum += run(tape[i % tape.length]);
      const us = (performance.now() - start) * 1000 / iterations;
      if (round >= warmups) samples[k].push(us);
      assert.ok(Number.isFinite(sum));
      sums[k] ??= sum;
      assert.equal(sum, sums[k]);
    }
  }
  assert.equal(sums[1], sums[2]);
  return samples.map((times) => Number(times.sort((a, b) => a - b)[Math.floor(batches / 2)].toFixed(3)));
}

for (const task of [cartpole, tictactoe, tuned]) {
  const bytes = read(`results/${task.name}.mbot`);
  const schema = defineStateSchema(JSON.parse(read(`results/${task.name}.schema.json`)));
  const ref = MicroBot.load(bytes);
  schema.verify(ref.meta);
  assert.equal(ref.memoryBytes, 0, 'Replaying individual decisions requires a stateless policy');
  const states = [], inputs = [], logits = [];
  for (let i = 0; i < episodes; i++) {
    task.play(firstSeed + i, (view) => {
      const input = schema.pack(view);
      const scores = ref.run({ inputs: input });
      inputs.push(input);
      logits.push(scores);
      return scores;
    }, { test: true, capture: (state) => states.push(state) });
  }
  const consume = task === tuned ? (a) => a.steer + a.throttle - a.brake : Number;
  for (const { backend, wasmModule } of engines) {
    const bot = MicroBot.load(bytes, { wasmModule });
    assert.equal(bot.backend, backend);
    const output = new Int32Array(task.outputDim);
    for (let i = 0; i < inputs.length; i++) {
      assert.deepEqual(bot.run({ inputs: inputs[i] }), logits[i]);
      assert.deepEqual(bot.run({ inputs: inputs[i], output }), logits[i]);
    }
    const buffer = new Int8Array(schema.dim);
    const infer = (view) => bot.run({ inputs: schema.pack(view, buffer) });
    const reuse = (view) => bot.run({ inputs: schema.pack(view, buffer), output });
    const [passUs, decisionUs, reusedDecisionUs] = time([
      { tape: inputs, run: (x) => bot.run({ inputs: x })[0] },
      { tape: states, run: (s) => consume(task.decide(s, infer)) },
      { tape: states, run: (s) => consume(task.decide(s, reuse)) },
    ]);
    rows.push({
      game: task.name, backend, rawBytes: bytes.length, gzipBytes: gzipSync(bytes, { level: 9 }).length,
      states: states.length, passes: inputs.length, passUs, decisionUs, reusedDecisionUs,
    });
  }
}

const cpu = cpus()[0]?.model ?? 'unknown CPU', node = process.version;
if (process.argv.includes('--json')) {
  console.log(JSON.stringify({ cpu, node, firstSeed, episodes, warmups, batches, iterations, rows }, null, 2));
} else {
  console.log(`${cpu} · Node ${node} · CPU only · all replayed scores matched JS`);
  console.table(rows.map((r) => ({
    game: r.game, backend: r.backend, 'model B': r.rawBytes, 'gzip B': r.gzipBytes,
    'pass µs': r.passUs, 'decision µs': r.decisionUs, 'reuse µs': r.reusedDecisionUs,
  })));
  console.log('Pass starts with packed inputs. Decision includes observation, packing, all passes and action selection.');
  console.log('Reuse is the same decision with a reusable output buffer. Model sizes exclude runtime and schema.');
  console.log(`Median of ${batches} × ${iterations} calls after ${warmups} warm-up batches. Excludes loading, training, physics and rendering.`);
  console.log('Run npm run grade:models for scores against scripted opponents and baselines.');
}
