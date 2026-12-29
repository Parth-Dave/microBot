// Two corners, one dive per kick. Random tapes are shared by every keeper.
import { ACT_HARDTANH, buildQuickModel, MicroBot, mulberry32, packModel, trainBC } from 'microbot';
import { difference, mean, round, size } from './summary.mjs';

export const kicks = 48;
export const opponents = ['steady', 'switch', 'unbiased', 'partners', 'alternate', 'mixed'];
const scale = 64;

// Visible lean is an imperfect signal. The private target is revealed after the dive.
export function shootout(opponent, seed) {
  const rng = mulberry32(seed);
  const start = rng() < 0.5 ? -1 : 1;
  let previous = -start;
  return Array.from({ length: kicks }, (_, i) => {
    const striker = rng() < 0.5 ? 0 : 1;
    let favorite = start;
    if (opponent === 'switch' && i >= kicks / 2) favorite = -start;
    if (opponent === 'partners' && striker) favorite = -start;
    if (opponent === 'alternate' || (opponent === 'mixed' && i >= kicks / 2)) favorite = -previous;
    const shot = rng() < (opponent === 'unbiased' ? 0.5 : 0.9) ? favorite : -favorite;
    previous = shot;
    const reliability = rng() < 0.5 ? 0.6 : 0.8;
    const lean = rng() < reliability ? shot : -shot;
    return { view: { striker, lean, reliability }, shot, favorite };
  });
}

// Fit the score a neutral keeper would give each direction, before it knows its rival.
const encode = ({ lean, reliability }) => Int8Array.of(127 * lean, reliability > 0.7 ? 127 * lean : 0);
export function trainKeeper(wasmModule) {
  const dataset = [];
  for (const lean of [-1, 1]) {
    for (const reliability of [0.6, 0.8]) {
      const value = lean * (2 * reliability - 1);
      dataset.push({ inputs: encode({ lean, reliability }), targetValues: [-value, value] });
    }
  }
  const baseSpec = buildQuickModel({
    name: 'keeper', inputDim: 2, outputDim: 2, hidden: [8], hiddenAct: ACT_HARDTANH,
    fastHead: { inDim: 2 }, seed: 43,
  });
  const { bestSpec } = trainBC({
    baseSpec, dataset, lossType: 'mse', outputScale: scale, lr: 0.01,
    epochs: 120, batchSize: 4, seed: 44, wasmModule,
  });
  return packModel(bestSpec);
}

export const keepers = {
  frozen: {},
  running: { running: 0.25 },
  quickAverage: { running: 0.5 },
  runningStriker: { running: 0.25, key: 'striker' },
  runningPrevious: { running: 0.25, key: 'previous' },
  fast: { lrShift: 8 },
  slow: { lrShift: 10 },
  delayed: { lrShift: 8, delay: 3 },
  striker: { lrShift: 8, key: 'striker' },
  previous: { lrShift: 8, key: 'previous' },
};

const clip = (v) => Math.max(-127, Math.min(127, v));
const contexts = [Int8Array.of(127, 0), Int8Array.of(0, 127)];
export function playKeeper(bot, tape, mode) {
  const { lrShift, running, key, delay = 0 } = keepers[mode];
  bot.resetFast();
  const pending = [];
  let previous = 0;
  const average = [0, 0];
  let saved = 0;
  const turns = [];
  for (const kick of tape) {
    const { view } = kick;
    const index = key === 'striker' ? view.striker : key === 'previous' ? Number(previous > 0) : 0;
    const fast = contexts[index];
    const [left, right] = bot.runNamed({ scalar: encode(view), fast });
    // A simple scripted alternative: exponentially weighted mean of past shot signs.
    const margin = right - left + (running ? 2 * scale * average[index] : 0);
    const dive = Math.sign(margin) || view.lean;
    const { shot } = kick;
    if (dive === shot) saved++;
    turns.push({ dive, margin, saved });
    const hasContext = key !== 'previous' || previous !== 0;
    if (lrShift && hasContext) {
      const target = shot * scale;
      pending.push({ fast, error: Int8Array.of(clip(-target - left), clip(target - right)) });
      if (pending.length > delay) {
        const feedback = pending.shift();
        bot.adaptFast(feedback.fast, feedback.error, { lrShift });
      }
    }
    if (running && hasContext) average[index] += (shot - average[index]) * running;
    previous = shot;
  }
  return { saved, turns };
}

// Replay is valid here because the striker never reacts to a dive. Pick from
// past saves only. The current shot cannot enter the ranking until the next kick.
export function selectKeeper(candidates, window = 12) {
  let saved = 0;
  const turns = [];
  for (let k = 0; k < candidates[0].turns.length; k++) {
    const recent = candidates.map(({ turns }) =>
      (turns[k - 1]?.saved ?? 0) - (turns[k - 1 - window]?.saved ?? 0));
    const choice = recent.indexOf(Math.max(...recent));
    const stream = candidates[choice].turns;
    const { dive } = stream[k];
    saved += stream[k].saved - (stream[k - 1]?.saved ?? 0);
    turns.push({ dive, choice, saved });
  }
  return { saved, turns };
}

export function keeperStudy(wasmModule, firstSeed = 1000000, matches = 2048) {
  const bytes = trainKeeper(wasmModule);
  const bot = MicroBot.load(bytes, { wasmModule });
  const modes = [...Object.keys(keepers), 'select', 'selectRunning'];
  const results = {};
  const timeline = {};
  const afterSwitch = {};
  for (const opponent of opponents) {
    const totals = Object.fromEntries(modes.map((m) => [m, []]));
    const early = Object.fromEntries(modes.map((m) => [m, []]));
    const saves = modes.map(() => Array(kicks).fill(0));
    const newSide = modes.map(() => Array(kicks).fill(0));
    for (let i = 0; i < matches; i++) {
      const tape = shootout(opponent, firstSeed + i);
      const streams = {};
      for (const mode of Object.keys(keepers)) streams[mode] = playKeeper(bot, tape, mode);
      streams.select = selectKeeper([streams.frozen, streams.fast, streams.striker, streams.previous]);
      streams.selectRunning = selectKeeper([
        streams.frozen, streams.running, streams.runningStriker, streams.runningPrevious,
      ]);
      for (const [j, mode] of modes.entries()) {
        const { saved, turns } = streams[mode];
        totals[mode].push(100 * saved / kicks);
        if (opponent !== 'switch') continue;
        const before = kicks / 2 - 1;
        early[mode].push(100 * (turns[before + 4].saved - turns[before].saved) / 4);
        for (const [k, turn] of turns.entries()) {
          saves[j][k] += Number(turn.dive === tape[k].shot);
          newSide[j][k] += Number(turn.dive === tape[kicks - 1].favorite);
        }
      }
    }
    results[opponent] = {};
    for (const [j, mode] of modes.entries()) {
      const comparison = { striker: 'runningStriker', previous: 'runningPrevious', select: 'selectRunning' }[mode] ?? 'running';
      results[opponent][mode] = {
        savePct: round(mean(totals[mode])),
        vsFrozenPP: difference(totals[mode], totals.frozen),
        comparison, vsComparisonPP: difference(totals[mode], totals[comparison]),
      };
      if (opponent === 'switch') {
        const pct = (n) => round(100 * n / matches);
        timeline[mode] = { savePct: saves[j].map(pct), newSidePct: newSide[j].map(pct) };
        afterSwitch[mode] = {
          firstFourPct: round(mean(early[mode])), vsRunningPP: difference(early[mode], early.running),
        };
      }
    }
  }
  return { firstSeed, matches, kicks, ...size(bytes), results, afterSwitch, timeline };
}
