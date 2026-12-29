// Eight ways to move in the same Bullet Dodge arena. No dash for any controller.
import { ACT_LINEAR, buildQuickModel, createGraph, MicroBot, packModel, trainBC } from 'microbot';
import { createDodgeState, DODGE_ACTIONS, stepDodge } from '../games/bullet-dodge.mjs';
import { difference, mean, round, size } from './summary.mjs';

const rays = 8;
const channels = 3;
const quantize = (x) => Math.min(127, Math.max(-127, Math.round(127 * x)));
const best = (values) => values.indexOf(Math.max(...values));

// Each ray reports alignment to the orb, projected projectile clearance and wall margin.
export function scan(state) {
  const ring = new Int8Array(rays * channels);
  const ox = state.orb.x - state.px;
  const oy = state.orb.y - state.py;
  const distance = Math.hypot(ox, oy) || 1;
  for (let i = 0; i < rays; i++) {
    const { dx, dy } = DODGE_ACTIONS[i];
    const x = state.px + 0.088 * dx;
    const y = state.py + 0.088 * dy;
    let nearest = 1;
    for (const p of state.projectiles) {
      nearest = Math.min(nearest, Math.hypot(x - p.x - p.vx, y - p.y - p.vy));
    }
    ring[3 * i] = quantize((ox * dx + oy * dy) / distance);
    ring[3 * i + 1] = quantize((nearest - 0.16) / 0.16);
    ring[3 * i + 2] = quantize((state.ringR - Math.hypot(x, y) - 0.06) / 0.14);
  }
  return ring;
}

// The teacher also only sees these 24 bytes.
function steer(ring) {
  const scores = [];
  for (let i = 0; i < ring.length; i += channels) {
    scores.push(ring[i] + 6 * Math.min(0, ring[i + 1] - 30) + 5 * Math.min(0, ring[i + 2]));
  }
  return best(scores);
}

function play(seed, choose) {
  const s = createDodgeState(seed);
  let reward = 0;
  while (!s.done) reward += stepDodge(s, choose(scan(s))).reward;
  return { reward, orbs: s.orbsCollected, hits: s.hitsTaken, ticks: s.tick };
}

function demos(firstSeed, count) {
  const rows = [];
  for (let i = 0; i < count; i++) {
    play(firstSeed + i, (inputs) => {
      const targetAction = steer(inputs);
      rows.push({ inputs, targetAction });
      return targetAction;
    });
  }
  return rows;
}

export function dodgeGraph(kind, seed) {
  if (kind === 'flat' || kind === 'ternary') {
    return buildQuickModel({
      inputDim: rays * channels, outputDim: rays, hidden: [16], seed,
      quant: kind === 'ternary' ? 'ternary' : 'i8',
    });
  }
  const g = createGraph({ name: 'dodge', arch: kind });
  const input = g.input('polar', rays * channels);
  const features = g.polarConv1d({ from: input, rays, cIn: channels, cOut: 6, seed });
  const linear = { actMode: ACT_LINEAR, mul: 1, shift: 4, seed: seed + 1 };
  // Share the same first layer design, change how directions reach the output.
  const out = kind === 'pooled'
    ? g.denseI8({
      from: g.polarPool({ from: features, rays, channels: 6 }), inDim: 12, outDim: rays, ...linear,
    })
    : g.polarConv1d({ from: features, rays, cIn: 6, cOut: 1, ...linear });
  return g.output(out).build();
}

export function dodgeStudy(wasmModule, firstSeed = 1200000, matches = 256, seeds = [42, 43, 44]) {
  const dataset = demos(21000, 12);
  const valDataset = demos(22000, 4);
  const playAll = (choose) => Array.from({ length: matches }, (_, i) => play(firstSeed + i, choose));
  const teacher = playAll(steer);
  const results = {};
  const samples = {};
  for (const kind of ['teacher', 'pooled', 'flat', 'ternary', 'directional']) {
    const runs = [];
    for (const seed of kind === 'teacher' ? [null] : seeds) {
      if (seed === null) {
        runs.push({ episodes: teacher });
        continue;
      }
      const fit = trainBC({
        baseSpec: dodgeGraph(kind, seed), dataset, valDataset, seed, wasmModule,
        epochs: 12, lr: 0.012, lrSchedule: 'cosine',
      });
      const bytes = packModel(fit.bestSpec);
      const bot = MicroBot.load(bytes, { wasmModule });
      const choose = (inputs) => best(bot.run({ inputs }));
      runs.push({ seed, ...size(bytes), episodes: playAll(choose) });
    }
    // Average initializations within each map seed before computing paired differences.
    const metric = (name) => teacher.map((_, i) => mean(runs.map((run) => run.episodes[i][name])));
    samples[kind] = metric('reward');
    results[kind] = {
      reward: round(mean(samples[kind])), orbs: round(mean(metric('orbs'))),
      hits: round(mean(metric('hits'))), ticks: round(mean(metric('ticks'))),
      runs: runs.map(({ episodes, ...model }) => ({ ...model, reward: round(mean(episodes.map((x) => x.reward))) })),
    };
  }
  for (const [k, scores] of Object.entries(samples)) results[k].vsFlat = difference(scores, samples.flat);
  return { firstSeed, matches, trainingRows: dataset.length, validationRows: valDataset.length, results };
}
