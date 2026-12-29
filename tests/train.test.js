import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {
  buildQuickModel,
  createBotFromText,
  createRunLogger,
  embedText,
  evaluateDataset,
  listRuns,
  MicroBot,
  mulberry32,
  OP_DENSE_I8,
  readRun,
  textToDials,
  textToFilmInit,
  trainBC,
  trainLeague,
  trainPersonality,
  trainRL,
} from '../src/index.js';

function makeToyDataset(n = 80, seed = 11) {
  const rng = mulberry32(seed);
  const data = [];
  for (let i = 0; i < n; i++) {
    const a = Math.round((rng() * 2 - 1) * 120);
    const b = Math.round((rng() * 2 - 1) * 120);
    // 4-class quadrant classification
    const cls = (a >= 0 ? 0 : 1) + (b >= 0 ? 0 : 2);
    data.push({ inputs: Int8Array.from([a, b, 0, 0]), targetAction: cls });
  }
  return data;
}

test('trainBC converges on Int8 and Ternary models and matches exact integer evaluation', () => {
  const data = makeToyDataset(100, 11);
  const val = makeToyDataset(40, 99);
  for (const quant of ['i8', 'ternary']) {
    const spec = buildQuickModel({ name: `toy-${quant}`, inputDim: 4, outputDim: 4, size: 'tiny', quant, seed: 7 });
    const res = trainBC({ baseSpec: spec, dataset: data, valDataset: val, epochs: 18, batchSize: 16, lr: 0.025, seed: 7 });
    const bot = MicroBot.load(res.bestSpec, { forceBackend: 'js' });
    const check = evaluateDataset(bot, val);
    assert.ok(check.acc >= 0.72, `expected ${quant} BC acc >= 0.72, got ${check.acc}`);
    assert.equal(res.history.length, 18);
    assert.ok(res.history[0].compute.forwardPasses > 0);
  }
});

test('trainPersonality freezes base weights bit-for-bit while optimizing FiLM chip', () => {
  const baseSpec = buildQuickModel({ name: 'p-base', inputDim: 4, outputDim: 4, size: 'tiny', quant: 'i8', seed: 13 });
  const baseW = baseSpec.ops.filter((o) => o.op === OP_DENSE_I8).map((o) => Int8Array.from(o.weights));

  const res = trainPersonality({
    baseSpec,
    chipName: 'prefer-zero',
    generations: 8,
    popSize: 6,
    seed: 55,
    evaluate: (spec, _seed, chipName) => {
      const bot = MicroBot.load(spec, { forceBackend: 'js' });
      const logits = bot.run({ inputs: Int8Array.from([60, -40, 20, 10]), chip: chipName });
      return { score: logits[0] - logits[1], forwardPasses: 1, metrics: { gap: logits[0] - logits[1] } };
    },
  });

  // Base weights must remain 100% unchanged!
  const afterW = res.bestSpec.ops.filter((o) => o.op === OP_DENSE_I8).map((o) => o.weights);
  assert.deepEqual(afterW, baseW);
  assert.ok(res.chip && res.chip.name === 'prefer-zero');
  assert.ok(res.chipBytes > 0);
  assert.ok(res.history.length === 9);
});

test('text-align handles negations, deterministic FiLM init, and createBotFromText', () => {
  const agg = embedText('aggressive bold fearless late-braker');
  const safe = embedText('not aggressive, avoid crashes, patient defensive');
  assert.ok(agg.traits.aggression > 0.3);
  assert.ok(safe.traits.aggression < 0);
  assert.ok(safe.traits.caution > 0.3);

  const f1 = textToFilmInit(agg, 24);
  const f2 = textToFilmInit(agg, 24);
  assert.deepEqual(f1.gamma, f2.gamma);
  assert.ok(textToDials(safe.traits).temperature < textToDials(embedText('creative wild unpredictable').traits).temperature);

  const baseSpec = buildQuickModel({ name: 'txt-base', inputDim: 4, outputDim: 4, size: 'tiny', quant: 'i8', seed: 21 });
  const created = createBotFromText({
    baseSpec,
    prompt: 'aggressive bold attack',
    chipName: 'aggro-chip',
    metricMap: { base: { score: 1 }, traits: { aggression: { dmg: 2 } } },
    generations: 4,
    popSize: 4,
    evaluateEpisode: (spec, _seed, chip) => {
      const bot = MicroBot.load(spec, { forceBackend: 'js' });
      const l = bot.run({ inputs: Int8Array.from([50, 50, 0, 0]), chip });
      return { score: l[0], metrics: { score: l[0], dmg: l[0] * 0.5 }, forwardPasses: 1 };
    },
  });
  assert.equal(created.chipName, 'aggro-chip');
  assert.ok(created.profile.traits.aggression > 0);
  assert.equal(created.profile.embeddingI8.length, 8);
});

test('trainRL tracks KL-to-ref and trainLeague updates Elo ratings', () => {
  const baseSpec = buildQuickModel({ name: 'rl-base', inputDim: 4, outputDim: 3, size: 'tiny', quant: 'i8', seed: 17 });
  const rl = trainRL({
    baseSpec,
    refSpec: baseSpec,
    klBeta: 0.05,
    updates: 4,
    episodesPerUpdate: 4,
    collectRollout: (bot, seed) => {
      const rng = mulberry32(seed);
      const inp = Int8Array.from([80, -40, 20, 0]);
      const logits = bot.run({ inputs: inp });
      const act = rng() < 0.5 ? (logits[0] >= logits[1] ? 0 : 1) : 2;
      return { steps: [{ inputs: inp, action: act, reward: act === 0 ? 1 : -1 }], win: act === 0 ? 1 : 0, metrics: { hit: act === 0 ? 1 : 0 } };
    },
  });
  assert.equal(rl.history.length, 4);
  assert.ok(Number.isFinite(rl.history[0].metrics.klToRef));

  const league = trainLeague({
    baseSpec,
    rounds: 3,
    matchesPerPair: 4,
    staticOpponents: [{ name: 'dummy', elo: 1000, act: () => 0 }],
    postTrainOpts: { generations: 1, popSize: 2, matchesPerOpp: 1 },
    playMatch: (spec, _opp, seed) => {
      const bot = MicroBot.load(spec, { forceBackend: 'js' });
      const l = bot.run({ inputs: Int8Array.from([80, -40, 20, 0]) });
      const w = l[0] >= l[1] ? 1 : 0;
      return { win: w, score: w * 10, forwardPasses: 1, metrics: { winRate: w * 100 } };
    },
  });
  assert.equal(league.eloHistory.length, 4);
  assert.ok(Number.isFinite(league.finalElo));
});

test('createRunLogger writes run.json, steps.jsonl, eval.json and listRuns/readRun round-trip', () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'microbot-tel-'));
  try {
    const logger = createRunLogger({ dir: tmp, runId: 'test-run', meta: { game: 'toy', params: 120, wireBytes: 300 } });
    logger.logStep({ step: 1, stage: 'bc', score: 0.5, bestScore: 0.5, accepted: true, stepMs: 4.2, compute: { evals: 1, episodes: 10, forwardPasses: 20, macs: 1000 }, metrics: { valAcc: 0.5 } });
    logger.logStep({ step: 2, stage: 'bc', score: 0.8, bestScore: 0.8, accepted: true, stepMs: 3.9, compute: { evals: 1, episodes: 10, forwardPasses: 20, macs: 1000 }, metrics: { valAcc: 0.8 } });
    logger.finish({ summary: { acc: 0.8 }, evalData: { comparison: [] } });

    const runs = listRuns(tmp);
    assert.equal(runs.length, 1);
    assert.equal(runs[0].totalSteps, 2);
    assert.equal(runs[0].totalForwardPasses, 40);
    const full = readRun(path.join(tmp, 'test-run'));
    assert.equal(full.steps.length, 2);
    assert.equal(full.steps[1].metrics.valAcc, 0.8);
    assert.deepEqual(full.eval, { comparison: [] });
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
