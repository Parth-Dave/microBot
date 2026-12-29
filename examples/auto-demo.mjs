// MicroBot Auto-Architect Demo: Target-Chase Arena
// Shows how a game developer only provides:
//   1. Declarative StateSchema (here including a deliberate dead `wind` feature)
//   2. A simulator callback returning game metrics
//   3. Optimization goals + optional personalities
// MicroBot automatically prunes `wind`, compares right-sized Int8 / Ternary / EMA architectures
// inside the byte budget, trains the winner, verifies JS == Scalar == SIMD parity + latency,
// and attaches FiLM personality chips (Dual FiLM for multi-layer candidates).
import { autoTrain, mulberry32 } from '../src/index.js';

const schema = [
  { path: 'dx', min: -10, max: 10 },        // horizontal offset to target
  { path: 'dy', min: -10, max: 10 },        // vertical offset to target
  { path: 'speed', min: 0, max: 2 },        // current player speed
  { path: 'hazardDist', min: 0, max: 10 },  // distance to hazard
  { path: 'wind', min: -1, max: 1 },        // deliberately constant / unused feature!
];

function simulateArena(bot, seed, ctx) {
  const rng = mulberry32(seed);
  let x = (rng() * 2 - 1) * 4;
  let y = (rng() * 2 - 1) * 4;
  let tx = (rng() * 2 - 1) * 7;
  let ty = (rng() * 2 - 1) * 7;
  const hx = (rng() * 2 - 1) * 5;
  const hy = (rng() * 2 - 1) * 5;
  let hits = 0;
  let hazards = 0;
  let distSum = 0;
  const STEPS = 18;

  for (let t = 0; t < STEPS; t += 1) {
    const raw = {
      dx: tx - x,
      dy: ty - y,
      speed: 1,
      hazardDist: Math.hypot(hx - x, hy - y),
      wind: 0, // dead constant!
    };
    ctx?.recordState?.(raw);
    const vec = ctx.schema.pack(raw);
    const out = bot.runNamed({ scalar: vec }, { chip: ctx.chip, clearOutput: true });
    // 4-way movement: 0=right, 1=left, 2=down, 3=up
    let act = 0;
    for (let k = 1; k < out.length; k += 1) if (out[k] > out[act]) act = k;
    if (act === 0) x += 1;
    else if (act === 1) x -= 1;
    else if (act === 2) y += 1;
    else y -= 1;

    const d = Math.hypot(tx - x, ty - y);
    distSum += d;
    if (d < 1.8) {
      hits += 1;
      tx = (rng() * 2 - 1) * 7;
      ty = (rng() * 2 - 1) * 7;
    }
    if (Math.hypot(hx - x, hy - y) < 1.5) hazards += 1;
  }

  return {
    episodeSteps: STEPS,
    metrics: {
      targetsHit: hits,
      hazardHits: hazards,
      avgDist: Number((distSum / STEPS).toFixed(3)),
    },
  };
}

const result = await autoTrain({
  name: 'arena-chase-bot',
  inputs: { schema },
  outputDim: 4,
  goals: [
    { metric: 'targetsHit', target: 'max', weight: 3.0 },
    { metric: 'avgDist', target: 'min', weight: 0.5 },
    { metric: 'hazardHits', target: 'min', weight: 1.5 },
  ],
  simulate: simulateArena,
  budget: {
    maxGzBytes: 4096,
    studyGenerations: 3,
    trainGenerations: 10,
    popSize: 6,
    personalityGenerations: 6,
    personalityPopSize: 6,
  },
  personalities: [
    {
      name: 'hunter',
      textPrompt: 'aggressive fast chase target',
      goals: [{ metric: 'targetsHit', target: 'max', weight: 4.0 }, { metric: 'avgDist', target: 'min', weight: 0.8 }],
    },
    {
      name: 'cautious',
      textPrompt: 'safe careful avoid hazard',
      goals: [{ metric: 'hazardHits', target: 'min', weight: 4.0 }, { metric: 'targetsHit', target: 'max', weight: 1.0 }],
    },
  ],
});

console.log(result.summaryMarkdown);
