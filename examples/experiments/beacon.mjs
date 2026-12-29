// Intercept one of three lanes each tick. The beacon can go dark or misreport.
import { ACT_LINEAR, createGraph, MicroBot, mulberry32, packModel } from 'microbot';
import { difference, mean, round, size } from './summary.mjs';

export const conditions = {
  blackout: { change: 0.04, visible: 0.25, error: 0 },
  noisy: { change: 0.04, visible: 1, error: 0.3 },
  zigzag: { change: 1, visible: 1, error: 0 },
};
const ticks = 60;
const signals = [Int8Array.of(127, 0, 0), Int8Array.of(0, 127, 0), Int8Array.of(0, 0, 127), new Int8Array(3)];

export function beacons(seed, { change, visible, error }) {
  const rng = mulberry32(seed);
  let lane = Math.floor(3 * rng());
  return Array.from({ length: ticks }, () => {
    const turn = rng() < change;
    const offset = rng() < 0.5 ? 1 : 2;
    if (turn) lane = (lane + offset) % 3;
    const seen = rng() < visible;
    const wrong = rng() < error;
    const decoy = (lane + (rng() < 0.5 ? 1 : 2)) % 3;
    return { lane, signal: seen ? (wrong ? decoy : lane) : 3 };
  });
}

// Fixed identity readout isolates the effect of the EMA gate from training noise.
export function beaconGraph(gate) {
  const g = createGraph({ name: 'beacon' });
  const input = g.input('lanes', 3);
  const state = g.emaState({ from: input, initGate: [gate, gate, gate] });
  const logits = g.denseI8({
    from: state, inDim: 3, outDim: 3, actMode: ACT_LINEAR, mul: 1, shift: 0,
    weights: Int8Array.of(16, 0, 0, 0, 16, 0, 0, 0, 16),
  });
  return g.output(logits).build();
}

export function intercept(bot, frames, mode) {
  bot.resetMemory();
  let correct = 0;
  let last = 0;
  for (const { signal, lane } of frames) {
    if (signal < 3) last = signal;
    if (mode === 'reset') bot.resetMemory();
    const scores = bot.run({ inputs: signals[signal] });
    const guess = mode === 'last' ? last : scores.indexOf(Math.max(...scores));
    if (guess === lane) correct++;
  }
  return 100 * correct / frames.length;
}

export function beaconStudy(wasmModule, firstSeed = 1100000, matches = 1024) {
  const base = packModel(beaconGraph(0));
  const half = MicroBot.load(base, { wasmModule });
  const long = MicroBot.load(packModel(beaconGraph(96)), { wasmModule });
  const results = {};
  for (const [name, settings] of Object.entries(conditions)) {
    const rates = { reset: [], last: [], half: [], long: [] };
    for (let i = 0; i < matches; i++) {
      const frames = beacons(firstSeed + i, settings);
      for (const mode of Object.keys(rates)) rates[mode].push(intercept(mode === 'long' ? long : half, frames, mode));
    }
    results[name] = {};
    for (const [mode, values] of Object.entries(rates)) {
      results[name][mode] = {
        interceptPct: round(mean(values)), vsResetPP: difference(values, rates.reset),
        vsLastPP: difference(values, rates.last),
      };
    }
  }
  return { firstSeed, matches, ticks, ...size(base), results };
}
