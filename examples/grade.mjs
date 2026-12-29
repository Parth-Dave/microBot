// Train, ship, then grade the reloaded policy. Never pass the test seeds to autoTrain.
import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { gzipSync } from 'node:zlib';
import { autoTrain, compileWasm, defineStateSchema, MicroBot, scoreGoals } from 'microbot';
import { tasks, trainingOptions } from './tasks/index.mjs';
import { preview } from './tasks/apex.mjs';
import { refineApex, tuned } from './tasks/refine-apex.mjs';

const simd = readFileSync(new URL('../dist/microbot-simd.wasm', import.meta.url));
const scalar = readFileSync(new URL('../dist/microbot-scalar.wasm', import.meta.url));
const { wasmModule, backend } = await compileWasm(simd, scalar);
const gzip = (bytes) => gzipSync(bytes, { level: 9 }).length;
const firstSeed = 700000;
const batches = 9;
const iterations = 4096;

// Median of batch means. No loading, compilation, logging, opponent or physics in the timed loop.
function measure(run, samples) {
  function batch() {
    const start = performance.now();
    for (let i = 0; i < iterations; i++) run(samples[i % samples.length]);
    return (performance.now() - start) * 1000 / iterations;
  }
  batch();
  batch();
  const times = Array.from({ length: batches }, batch).sort((a, b) => a - b);
  return Number(times[Math.floor(batches / 2)].toFixed(3));
}

function mean(rows) {
  return Object.fromEntries(Object.keys(rows[0]).map((key) => {
    const value = rows.reduce((sum, row) => sum + row[key], 0) / rows.length;
    assert.ok(Number.isFinite(value), `Invalid metric ${key}`);
    return [key, value];
  }));
}

export function grade(task, bytes, schema, trials = task.trials, start = firstSeed) {
  const bot = MicroBot.load(bytes, { wasmModule });
  const js = MicroBot.load(bytes, { forceBackend: 'js' });
  const sc = MicroBot.load(bytes, { wasmScalarBytes: scalar, forceBackend: 'wasm-scalar' });
  schema.verify(bot.meta);
  assert.equal(bot.meta.name, task.name);
  assert.equal(bot.meta.outputDim, task.outputDim);

  const learned = [], reference = [], states = [], inputs = [];
  let passes = 0;
  const check = (state) => {
    const input = schema.pack(state);
    const logits = bot.run({ inputs: input });
    const expected = js.run({ inputs: input });
    const fallback = sc.run({ inputs: input });
    for (let j = 0; j < logits.length; j++) {
      if (logits[j] !== expected[j] || fallback[j] !== expected[j]) {
        throw new Error(`Backend mismatch for ${task.name} on pass ${passes}, output ${j}`);
      }
    }
    if (inputs.length < 1024) inputs.push(input);
    passes++;
    return logits;
  };

  for (let i = 0; i < trials; i++) {
    const seed = start + i;
    for (const model of [bot, js, sc]) {
      model.resetMemory();
      model.resetFast();
    }
    const capture = states.length < 1024 ? (state) => states.push(state) : undefined;
    learned.push(task.play(seed, check, { test: true, capture }));
    reference.push(task.play(seed, null, { test: true }));
  }
  const metrics = mean(learned), baseline = mean(reference);
  const input = new Int8Array(schema.dim);
  const infer = (state) => bot.run({ inputs: schema.pack(state, input) });
  const budget = trainingOptions(task).budget;
  const gzBytes = gzip(bytes);
  const passed = task.pass(metrics, baseline) && gzBytes <= budget.maxGzBytes;
  return {
    name: task.name, passed, trials, firstSeed: start, metrics, reference: task.reference, baseline,
    winner: bot.meta.autoWinner, rawBytes: bytes.length, gzBytes, maxGzBytes: budget.maxGzBytes,
    checkedPasses: passes, backends: [...new Set([bot.backend, js.backend, sc.backend])],
    forwardUs: measure((x) => bot.run({ inputs: x }), inputs),
    decisionUs: measure((state) => task.decide(state, infer), states),
  };
}

async function main() {
  const { values } = parseArgs({ options: {
    game: { type: 'string', default: 'all' },
    out: { type: 'string', default: 'artifacts/grades' },
    models: { type: 'string' },
    repeat: { type: 'boolean' },
    quick: { type: 'boolean' },
    check: { type: 'boolean' },
  } });
  const selected = Object.values(tasks).filter((t) => values.game === 'all' || t.name === values.game);
  if (!selected.length) throw new Error(`Choose --game all, ${Object.keys(tasks).join(', ')}`);
  if (selected.includes(tasks.apex)) selected.push(preview, tuned);
  if (values.check && values.quick) throw new Error('Use full trials for --check');
  const out = resolve(values.out);
  mkdirSync(out, { recursive: true });
  const report = {
    cpu: cpus()[0].model, node: process.version, backend, batches, iterations,
    kernel: { simdBytes: simd.length, simdGz: gzip(simd), scalarBytes: scalar.length, scalarGz: gzip(scalar) },
    quick: Boolean(values.quick), games: [],
  };
  for (const task of selected) {
    const dir = values.models ?? out;
    const file = join(dir, task.name + '.mbot');
    const fields = join(dir, task.name + '.schema.json');
    let study;
    if (!values.models && task === tuned) {
      const schema = defineStateSchema(JSON.parse(readFileSync(join(dir, 'apex-preview.schema.json'), 'utf8')));
      const bytes = refineApex(readFileSync(join(dir, 'apex-preview.mbot')), schema, wasmModule);
      writeFileSync(file, bytes);
      writeFileSync(fields, JSON.stringify(schema.toJSON().fields, null, 2) + '\n');
      study = { trainer: 'bc', from: preview.name, rounds: 2, epochsPerRound: 12 };
    } else if (!values.models) {
      const config = trainingOptions(task, values.quick);
      const result = await autoTrain({ ...config, wasmModule });
      if (result.parity.exact === false) throw new Error('Training parity check failed');
      writeFileSync(file, result.mbotBytes);
      writeFileSync(fields, JSON.stringify(result.schema.toJSON().fields, null, 2) + '\n');
      study = {
        trainer: result.trainerUsed, seed: config.seed, budget: config.budget, goals: config.goals,
        candidates: result.architectureStudy.map(({ id, gzBytes, heldOutScore, fitsBudget }) => (
          { id, gzBytes, validationScore: heldOutScore, fitsBudget }
        )),
      };
    }
    const schema = defineStateSchema(JSON.parse(readFileSync(fields, 'utf8')));
    const row = grade(task, readFileSync(file), schema, values.quick ? 4 : task.trials, values.repeat ? 800000 : firstSeed);
    const score = scoreGoals(row.metrics, task.goals).total;
    console.log(`${task.name} · ${values.quick ? 'smoke test' : row.passed ? 'PASS' : 'MISS'} · ${row.winner} · ${row.gzBytes} B gzip · ${row.forwardUs} µs/pass · ${row.decisionUs} µs/decision (${backend})`);
    console.table({ learned: row.metrics, [row.reference]: row.baseline });
    report.games.push({ ...row, score, study });
    // The first two drivers are experiments. Only the final one is a release candidate.
    if (values.check && !row.passed && task !== tasks.apex && task !== preview) process.exitCode = 1;
  }
  writeFileSync(join(out, values.repeat ? 'repeat.json' : 'grades.json'), JSON.stringify(report, null, 2) + '\n');
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await main();
}
