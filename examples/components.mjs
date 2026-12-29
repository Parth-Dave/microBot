// Train one extra driving style, then try online prediction on a separate signal.
import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import {
  MicroBot, buildByteMatchedPair, compileWasm, createFastPredictor,
  defineStateSchema,
} from 'microbot';
import { trainCoach } from './experiments/pace.mjs';
import { tuned } from './tasks/refine-apex.mjs';

const read = (file) => readFileSync(new URL(file, import.meta.url));
const { wasmModule } = await compileWasm(read('../dist/microbot-simd.wasm'), read('../dist/microbot-scalar.wasm'));

// Compare two untrained networks at a similar raw download size.
const { int8, ternary } = buildByteMatchedPair({ inputDim: 7, outputDim: 2, targetBytes: 2048 });
console.log('Untrained networks with 7 inputs and 2 outputs (target 2,048 raw bytes)');
console.table([int8, ternary].map(({ spec, hidden, params, wireBytes }) => ({
  quant: spec.meta.quant, hidden: hidden.join(' x '), params, wireBytes,
  estimatedMACs: MicroBot.load(spec).stats().macsPerForward,
})));

const { base, bytes, fields, styled, drive } = trainCoach(wasmModule);
const dir = new URL('../artifacts/components/', import.meta.url);
mkdirSync(dir, { recursive: true });
const modelFile = new URL('apex-coach.mbot', dir);
const schemaFile = new URL('apex-coach.schema.json', dir);
writeFileSync(modelFile, styled);
writeFileSync(schemaFile, fields);
const bot = MicroBot.load(readFileSync(modelFile), { wasmModule });
defineStateSchema(JSON.parse(readFileSync(schemaFile))).verify(bot.meta);
const gzip = (data) => gzipSync(data, { level: 9 }).length;
console.log('Apex Racer with coach chip (' + bot.backend + ')');
console.table([
  { file: 'base', raw: bytes.length, gzip: gzip(bytes) },
  { file: 'base + coach', raw: styled.length, gzip: gzip(styled) },
]);

function grade(chip, firstSeed) {
  assert.equal(bot.useChip(chip)?.name ?? null, chip);
  let laps = 0;
  let offTrack = 0;
  let hits = 0;
  for (let i = 0; i < tuned.trials; i++) {
    const result = drive(bot, firstSeed + i, true);
    laps += result.laps;
    offTrack += result.offTrack;
    hits += result.hits;
  }
  return { laps: laps / tuned.trials, offTrack: offTrack / tuned.trials, hits };
}
for (const firstSeed of [900000, 910000]) {
  const coach = grade('coach', firstSeed);
  const normal = grade(null, firstSeed);
  const ratio = coach.laps / normal.laps;
  console.log('Mean laps and off-track fraction, total wall hits across', tuned.trials, 'trials from seed', firstSeed);
  console.table({ normal, coach });
  assert.deepEqual(drive(bot, firstSeed, true), drive(base, firstSeed, true));
  assert.ok(Math.abs(ratio - 0.8) <= 0.05, 'Coach should drive at 75–85% of normal pace');
  assert.ok(coach.hits === 0 && coach.offTrack <= 0.05, 'Coach should avoid walls and stay on track');
  console.log('PASS at ' + (100 * ratio).toFixed(1) + '% of normal pace');
}

// Separate toy signal. Predict a signed dodge direction before revealing it.
const predictor = createFastPredictor({ channels: 2, dim: 1, wasmModule });
console.log('Fast weights in bytes', predictor.exportBytes().length);
console.table([80, 80, 80, -80, -80, -80].map((actual) => {
  const before = predictor.predict(0)[0];
  predictor.observe(0, Int8Array.of(actual));
  return { before, actual, next: predictor.predict(0)[0], unseen: predictor.predict(1)[0] };
}));
predictor.reset();
assert.equal(predictor.predict(0)[0], 0);
