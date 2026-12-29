import { readFileSync } from 'node:fs';
import {
  composeChips, defineStateSchema, MicroBot, OP_FILM, packModel, trainPersonality,
} from 'microbot';
import { tuned } from '../tasks/refine-apex.mjs';
import { mean, round, size } from './summary.mjs';

const read = (file) => readFileSync(new URL('../results/' + file, import.meta.url));
const trainingSeeds = [64000, 64001, 64002, 64003];

export function trainCoach(wasmModule) {
  const bytes = read('apex-tuned.mbot');
  const fields = read('apex-tuned.schema.json');
  const base = MicroBot.load(bytes, { wasmModule });
  const schema = defineStateSchema(JSON.parse(fields));
  schema.verify(base.meta);
  const inputs = new Int8Array(schema.dim);
  function drive(bot, seed, test = false, throttleLimit = 1) {
    bot.resetMemory();
    const game = {
      ...tuned,
      decide(state, infer) {
        const action = tuned.decide(state, infer);
        action.throttle = Math.min(action.throttle, throttleLimit);
        return action;
      },
    };
    return game.play(seed, (state) => bot.run({ inputs: schema.pack(state, inputs) }), { test });
  }
  const targets = trainingSeeds.map((seed) => 0.8 * drive(base, seed).laps);
  const score = (bot, limit) => -mean(trainingSeeds.map((seed, i) => {
    const { laps, offTrack, hits } = drive(bot, seed, false, limit);
    return Math.abs(laps - targets[i]) + 2 * offTrack + 0.1 * hits;
  }));
  const { bestSpec } = trainPersonality({
    baseSpec: base.spec, chipName: 'coach', generations: 12, popSize: 4, seed: 42,
    evaluate(spec, _seed, name) {
      const bot = MicroBot.load(spec, { wasmModule });
      bot.useChip(name);
      return score(bot);
    },
  });
  return { base, bytes, fields, styled: packModel(bestSpec), drive, score };
}

export function paceStudy(wasmModule, firstSeed = 1300000, matches = 80) {
  const { base, styled, drive, score } = trainCoach(wasmModule);
  const bot = MicroBot.load(styled, { wasmModule });
  // Base offsets can be nonzero, so use the actual FiLM parameters as one endpoint.
  const original = bot.spec.ops.find((op) => op.op === OP_FILM);
  const limits = Array.from({ length: 40 }, (_, i) => (i + 1) / 40);
  const [best] = limits.map((limit) => ({ limit, score: score(base, limit) })).sort((a, b) => b.score - a.score);
  const races = (driver, limit) => Array.from({ length: matches }, (_, i) => drive(driver, firstSeed + i, true, limit));
  const reference = races(base);
  const laps = (runs) => mean(runs.map((r) => r.laps));
  function summarize(runs, target) {
    return {
      pacePct: round(100 * laps(runs) / laps(reference)),
      meanAbsoluteErrorPP: round(mean(runs.map((r, i) => Math.abs(100 * r.laps / reference[i].laps - target)))),
      offTrackPct: round(100 * mean(runs.map((r) => r.offTrack))),
      hits: runs.reduce((sum, r) => sum + r.hits, 0),
    };
  }
  const results = [];
  for (const amount of [0, 0.25, 0.5, 0.75, 1]) {
    const mix = composeChips(bot, [{ chip: original, weight: 1 - amount }, { name: 'coach', weight: amount }]);
    bot.useChip(mix);
    const target = 100 - 20 * amount;
    results.push({ amount, target, ...summarize(races(bot), target) });
  }
  return {
    firstSeed, matches, ...size(styled), results,
    throttle: { limit: best.limit, ...summarize(races(base, best.limit), 80) },
  };
}
