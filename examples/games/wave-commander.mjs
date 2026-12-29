// Dynamic 3-Lane Wave Commander: real-time tactical defense + resource management for MicroBot.
// Dynamic mechanics:
//   - Variable 1..8 active enemies advancing down 3 lanes (Runner, Tank, Split-Bomber)
//   - Split-Bombers split into 2 fast Runners on normal kill unless hit by EMP blast!
//   - Shifting Lane Surge / Storm modifier every 8 ticks (2x zap damage on Surge, 0.5x on Storm)
//   - Regenerating energy (0..100), Base HP (100), and single-use breach Shield
//
// Supports 3 model architectures on the exact same engine:
//   - 'flat-mlp'    (28-dim flattened lane summaries)
//   - 'polar-conv'  (6x4 circular sector grid + 8 scalars)
//   - 'set-pool'    (variable 1..8 per-enemy entities x 6 + 8 scalars)
import {
  buildByteMatchedPair,
  buildQuickModel,
  MicroBot,
  mulberry32,
  OP_SET_POOL,
  softmaxSample,
} from '../../src/index.js';

export const WAVE_MAX_ENT = 8;
export const WAVE_ENT_DIM = 6;     // [lane, dist, hp, speed, isBomber, laneMod]
export const WAVE_SCALAR_DIM = 8;  // [hp, energy, shield, surgeLane, stormLane, enemyCnt, waveFrac, empThreat]
export const WAVE_FLAT_DIM = 28;   // 8 scalars + 3 lanes * 6 summary + 2 global
export const WAVE_SECTORS = 6;
export const WAVE_SECTOR_CH = 4;

export const WAVE_ACTIONS = ['zap-0', 'zap-1', 'zap-2', 'emp-blast', 'shield', 'overcharge'];
export const WAVE_ARCH_TYPES = ['flat-mlp', 'polar-conv', 'set-pool'];

export const WAVE_METRIC_DEFS = {
  score: { label: 'Defense Score', unit: 'pts', higherBetter: true },
  survivalPct: { label: 'Survival', unit: '%', higherBetter: true },
  baseHpLeft: { label: 'Base HP Left', unit: 'hp', higherBetter: true },
  kills: { label: 'Kills', unit: 'enemies', higherBetter: true },
  breaches: { label: 'Breaches', unit: 'hits', higherBetter: false },
  empEfficiency: { label: 'EMP Stops', unit: 'stops', higherBetter: true },
  actionEntropy: { label: 'Action Variety', unit: 'bits', higherBetter: true },
};

export const WAVE_METRIC_MAP = {
  base: { score: 1.0 },
  traits: {
    aggression: { kills: 10, breaches: -6 },
    caution: { baseHpLeft: 1.8, survivalPct: 0.9, breaches: -20 },
    creativity: { actionEntropy: 20, empEfficiency: 14 },
    adaptation: { empEfficiency: 16, baseHpLeft: 0.8 },
  },
};

const clamp = (v, lo, hi) => (v < lo ? lo : (v > hi ? hi : v));
const qI8 = (v) => clamp(Math.round(clamp(v, -1, 1) * 127), -127, 127);

function spawnEnemy(rng, wave) {
  const lane = Math.floor(rng() * 3);
  const roll = rng();
  if (roll < 0.28 && wave >= 1) {
    return { lane, dist: 1.0, hp: 28 + wave * 4, maxHp: 28 + wave * 4, speed: 0.085, kind: 'bomber', emp: false };
  }
  if (roll < 0.52) {
    return { lane, dist: 1.0, hp: 52 + wave * 6, maxHp: 52 + wave * 6, speed: 0.055, kind: 'tank', emp: false };
  }
  return { lane, dist: 1.0, hp: 22 + wave * 3, maxHp: 22 + wave * 3, speed: 0.115 + wave * 0.008, kind: 'runner', emp: false };
}

export function createWaveState(seed = 1) {
  const rng = mulberry32(seed);
  return {
    rng,
    tick: 0,
    maxTicks: 65,
    baseHp: 100,
    energy: 65,
    shield: false,
    surgeLane: Math.floor(rng() * 3),
    stormLane: 0,
    enemies: [spawnEnemy(rng, 0), spawnEnemy(rng, 0)],
    kills: 0,
    breaches: 0,
    empStops: 0,
    done: false,
  };
}

function laneMod(state, lane) {
  if (lane === state.surgeLane) return 2.0;
  if (lane === state.stormLane) return 0.5;
  return 1.0;
}

export function stepWave(state, actionId) {
  if (state.done) return { reward: 0, killed: 0, breached: 0 };
  const act = clamp(actionId, 0, WAVE_ACTIONS.length - 1);
  const wave = Math.floor(state.tick / 16);

  // Dynamic environmental surge/storm rotation every 8 ticks
  if (state.tick > 0 && state.tick % 8 === 0) {
    state.surgeLane = (state.surgeLane + 1) % 3;
    state.stormLane = (state.surgeLane + 2) % 3;
  } else {
    state.stormLane = (state.surgeLane + 2) % 3;
  }

  state.energy = Math.min(100, state.energy + 9);
  let killed = 0;
  let empStop = 0;
  let reward = 0.2;

  if (act <= 2) {
    const lane = act;
    if (state.energy >= 18) {
      state.energy -= 18;
      const dmg = Math.round(30 * laneMod(state, lane));
      // Target closest enemy in lane
      let bestIdx = -1; let bestD = Infinity;
      for (let i = 0; i < state.enemies.length; i++) {
        if (state.enemies[i].lane === lane && state.enemies[i].dist < bestD) {
          bestD = state.enemies[i].dist; bestIdx = i;
        }
      }
      if (bestIdx >= 0) {
        const e = state.enemies[bestIdx];
        e.hp -= dmg;
        reward += 0.8 * laneMod(state, lane);
        if (e.hp <= 0) {
          state.enemies.splice(bestIdx, 1);
          killed += 1;
          reward += 3.0;
          // Split-Bomber mechanic: splits into 2 fast runners unless disabled by EMP!
          if (e.kind === 'bomber' && !e.emp && state.enemies.length < WAVE_MAX_ENT - 1) {
            state.enemies.push({ lane: e.lane, dist: Math.min(0.95, e.dist + 0.14), hp: 16, maxHp: 16, speed: 0.125, kind: 'runner', emp: false });
            state.enemies.push({ lane: (e.lane + 1) % 3, dist: Math.min(0.95, e.dist + 0.18), hp: 16, maxHp: 16, speed: 0.125, kind: 'runner', emp: false });
          }
        }
      } else {
        reward -= 0.4; // wasted zap on empty lane
      }
    } else {
      reward -= 0.3;
    }
  } else if (act === 3) {
    // EMP Blast: AoE damage + slow + stops bomber splits
    if (state.energy >= 38 && state.enemies.length > 0) {
      state.energy -= 38;
      const keep = [];
      for (const e of state.enemies) {
        e.hp -= 16;
        e.speed *= 0.82;
        if (e.kind === 'bomber' && !e.emp) { e.emp = true; empStop += 1; }
        if (e.hp <= 0) { killed += 1; reward += 3.2; }
        else keep.push(e);
      }
      state.enemies = keep;
      reward += empStop * 2.5;
    } else {
      reward -= 0.4;
    }
  } else if (act === 4) {
    if (state.energy >= 22 && !state.shield) {
      state.energy -= 22;
      state.shield = true;
      reward += 0.7;
    } else {
      reward -= 0.3;
    }
  } else {
    // Overcharge
    state.energy = Math.min(100, state.energy + 26);
    reward += 0.35;
  }

  // Advance enemies & check base breaches
  let breached = 0;
  const survivors = [];
  for (const e of state.enemies) {
    e.dist -= e.speed;
    if (e.dist <= 0) {
      if (state.shield) {
        state.shield = false;
        reward += 1.2;
      } else {
        const dmg = e.kind === 'tank' ? 28 : (e.kind === 'bomber' ? 24 : 16);
        state.baseHp = Math.max(0, state.baseHp - dmg);
        breached += 1;
        reward -= 6.0;
      }
    } else {
      survivors.push(e);
    }
  }
  state.enemies = survivors;

  // Dynamic wave spawning
  const spawnEvery = Math.max(3, 6 - wave);
  if (state.tick % spawnEvery === 0 && state.enemies.length < WAVE_MAX_ENT) {
    state.enemies.push(spawnEnemy(state.rng, wave));
  }

  state.kills += killed;
  state.breaches += breached;
  state.empStops += empStop;
  state.tick += 1;
  if (state.baseHp <= 0 || state.tick >= state.maxTicks) state.done = true;
  return { reward, killed, breached, empStop };
}

function makeScalars(state) {
  const s = new Int8Array(WAVE_SCALAR_DIM);
  s[0] = qI8((state.baseHp / 100) * 2 - 1);
  s[1] = qI8((state.energy / 100) * 2 - 1);
  s[2] = state.shield ? 127 : -127;
  s[3] = qI8(state.surgeLane - 1);
  s[4] = qI8(state.stormLane - 1);
  s[5] = qI8((state.enemies.length / WAVE_MAX_ENT) * 2 - 1);
  s[6] = qI8((state.tick / state.maxTicks) * 2 - 1);
  const bomberCount = state.enemies.filter((e) => e.kind === 'bomber' && !e.emp).length;
  s[7] = qI8((bomberCount / 3) * 2 - 1);
  return s;
}

export function encodeWaveObs(state, archType = 'set-pool') {
  const scalar = makeScalars(state);

  // Variable-count per-enemy entity set
  const entities = new Int8Array(WAVE_MAX_ENT * WAVE_ENT_DIM);
  let count = 0;
  for (let i = 0; i < state.enemies.length && count < WAVE_MAX_ENT; i++) {
    const e = state.enemies[i];
    const base = count * WAVE_ENT_DIM;
    entities[base + 0] = qI8(e.lane - 1);
    entities[base + 1] = qI8(e.dist * 2 - 1);
    entities[base + 2] = qI8((e.hp / Math.max(1, e.maxHp)) * 2 - 1);
    entities[base + 3] = qI8((e.speed / 0.14) * 2 - 1);
    entities[base + 4] = e.kind === 'bomber' && !e.emp ? 127 : (e.kind === 'tank' ? 0 : -127);
    entities[base + 5] = qI8((laneMod(state, e.lane) - 1.0));
    count++;
  }

  // Polar 6-sector grid (3 lanes x near/far)
  const polar = new Int8Array(WAVE_SECTORS * WAVE_SECTOR_CH);
  for (let sIdx = 0; sIdx < WAVE_SECTORS; sIdx++) {
    const lane = sIdx % 3;
    const isNear = sIdx >= 3;
    let cnt = 0; let hpSum = 0; let hasBomber = 0;
    for (const e of state.enemies) {
      if (e.lane === lane && (isNear ? e.dist < 0.5 : e.dist >= 0.5)) {
        cnt++; hpSum += e.hp / 60;
        if (e.kind === 'bomber' && !e.emp) hasBomber = 1;
      }
    }
    const base = sIdx * WAVE_SECTOR_CH;
    polar[base + 0] = qI8((cnt / 3) * 2 - 1);
    polar[base + 1] = qI8(clamp(hpSum, 0, 1) * 2 - 1);
    polar[base + 2] = hasBomber ? 127 : -127;
    polar[base + 3] = qI8(laneMod(state, lane) - 1.0);
  }

  // Flattened 28-dim lane summary
  const flat = new Int8Array(WAVE_FLAT_DIM);
  flat.set(scalar, 0);
  for (let lane = 0; lane < 3; lane++) {
    const list = state.enemies.filter((e) => e.lane === lane).sort((a, b) => a.dist - b.dist);
    const closest = list[0];
    const base = 8 + lane * 6;
    flat[base + 0] = qI8((list.length / 4) * 2 - 1);
    flat[base + 1] = closest ? qI8((1 - closest.dist) * 2 - 1) : -127;
    flat[base + 2] = closest ? qI8((closest.hp / 60) * 2 - 1) : -127;
    flat[base + 3] = closest && closest.kind === 'bomber' && !closest.emp ? 127 : -127;
    flat[base + 4] = qI8(laneMod(state, lane) - 1.0);
    flat[base + 5] = closest ? qI8((closest.speed / 0.14) * 2 - 1) : -127;
  }
  flat[26] = qI8((state.kills / 18) * 2 - 1);
  flat[27] = qI8((state.breaches / 4) * 2 - 1);

  if (archType === 'flat-mlp') return { inputs: flat, extraWrites: [], entityCount: 0 };
  if (archType === 'polar-conv') return { inputs: polar, extraWrites: [{ offKey: 'scalarOff', data: scalar }], entityCount: 0 };
  return { inputs: entities, extraWrites: [{ offKey: 'scalarOff', data: scalar }], entityCount: count };
}

/** Strong static priority-triage commander baseline. */
export function staticTriageCommander(state, { noise = 0, rng = null } = {}) {
  const bombers = state.enemies.filter((e) => e.kind === 'bomber' && !e.emp);
  const imminent = state.enemies.some((e) => e.dist < 0.22);

  if (imminent && !state.shield && state.energy >= 22 && state.energy < 38) return 4;
  if (bombers.length >= 1 && state.enemies.length >= 2 && state.energy >= 38) return 3;
  if (state.energy < 20) return 5;

  let bestLane = -1;
  let bestUrg = -Infinity;
  for (let lane = 0; lane < 3; lane++) {
    const list = state.enemies.filter((e) => e.lane === lane);
    if (!list.length) continue;
    const closest = list.sort((a, b) => a.dist - b.dist)[0];
    let urg = (1.2 - closest.dist) * 2.2 + laneMod(state, lane) * 0.7;
    if (noise > 0 && rng) urg += (rng() * 2 - 1) * noise;
    if (urg > bestUrg) { bestUrg = urg; bestLane = lane; }
  }
  if (bestLane >= 0 && state.energy >= 18) return bestLane;
  if (!state.shield && state.energy >= 22) return 4;
  return 5;
}

export function buildWaveModel({ archType = 'set-pool', size = 'small', quant = 'i8', hidden = null, seed = 64 } = {}) {
  const polar = archType === 'polar-conv' ? { rays: WAVE_SECTORS, channels: WAVE_SECTOR_CH } : null;
  const entities = archType === 'set-pool' ? { maxItems: WAVE_MAX_ENT, dIn: WAVE_ENT_DIM } : null;
  const inputDim = archType === 'flat-mlp' ? WAVE_FLAT_DIM : WAVE_SCALAR_DIM;
  const spec = buildQuickModel({
    name: `wave-${archType}-${size}-${quant}`,
    archLabel: archType,
    inputDim,
    outputDim: WAVE_ACTIONS.length,
    size,
    hidden,
    quant,
    polar,
    entities,
    seed,
  });
  spec.meta.archType = archType;
  return spec;
}

export function buildWaveIsoBytePair({ targetBytes = 3500, archType = 'set-pool', depth = 2, seed = 64 } = {}) {
  const polar = archType === 'polar-conv' ? { rays: WAVE_SECTORS, channels: WAVE_SECTOR_CH } : null;
  const entities = archType === 'set-pool' ? { maxItems: WAVE_MAX_ENT, dIn: WAVE_ENT_DIM } : null;
  const inputDim = archType === 'flat-mlp' ? WAVE_FLAT_DIM : WAVE_SCALAR_DIM;
  const pair = buildByteMatchedPair({
    name: `wave-${archType}`,
    targetBytes,
    inputDim,
    outputDim: WAVE_ACTIONS.length,
    polar,
    entities,
    depth,
    seed,
  });
  pair.int8.spec.meta.archType = archType;
  pair.ternary.spec.meta.archType = archType;
  return pair;
}

export function collectWaveHumanStates({ count = 300, seed = 4101 } = {}) {
  const rng = mulberry32(seed);
  const rows = [];
  let ep = 0;
  while (rows.length < count) {
    const st = createWaveState(9100 + ep++ * 29);
    while (!st.done && rows.length < count) {
      const snap = {
        tick: st.tick, maxTicks: st.maxTicks, baseHp: st.baseHp, energy: st.energy,
        shield: st.shield, surgeLane: st.surgeLane, stormLane: st.stormLane,
        kills: st.kills, breaches: st.breaches,
        enemies: st.enemies.map((e) => ({ ...e })),
      };
      const action = staticTriageCommander(st, { noise: 0.45, rng });
      rows.push({ snap, action });
      stepWave(st, action);
    }
  }
  return rows;
}

export function bindWaveDataset(rawRows, spec) {
  const archType = spec.meta.archType ?? 'set-pool';
  return rawRows.map(({ snap, action }) => {
    const enc = encodeWaveObs(snap, archType);
    const extraWrites = enc.extraWrites.map((ew) => ({ off: spec.meta[ew.offKey], data: ew.data }));
    return { inputs: enc.inputs, extraWrites, entityCount: enc.entityCount, targetAction: action };
  });
}

export function collectWaveRollout(bot, seed, chip = undefined) {
  const rng = mulberry32(seed);
  const archType = bot.meta.archType ?? 'set-pool';
  const setPoolIdx = bot.ops.findIndex((o) => o.op === OP_SET_POOL);
  const st = createWaveState(seed);
  const steps = [];

  while (!st.done) {
    const enc = encodeWaveObs(st, archType);
    if (setPoolIdx >= 0) bot.setEntityCount(setPoolIdx, enc.entityCount);
    const extraWrites = enc.extraWrites.map((ew) => ({ off: bot.meta[ew.offKey], data: ew.data }));
    const logits = bot.run({ inputs: enc.inputs, extraWrites, chip });
    const action = softmaxSample(Float64Array.from(logits, (v) => v / 16), 0.5, rng);
    const { reward } = stepWave(st, action);
    steps.push({ inputs: enc.inputs, extraWrites, entityCount: enc.entityCount, action, reward });
  }
  return {
    steps,
    win: st.baseHp > 0 ? 1 : 0,
    metrics: {
      survivalPct: (st.tick / st.maxTicks) * 100,
      baseHpLeft: st.baseHp,
      kills: st.kills,
      breaches: st.breaches,
      empEfficiency: st.empStops,
    },
  };
}

export function evalWave({
  spec = null,
  staticBot = false,
  chip = undefined,
  dials = {},
  episodes = 8,
  seed = 9400,
  wasmModule = null,
} = {}) {
  const bot = staticBot ? null : MicroBot.load(spec, { wasmModule });
  const archType = spec?.meta?.archType ?? 'set-pool';
  const setPoolIdx = bot ? bot.ops.findIndex((o) => o.op === OP_SET_POOL) : -1;
  const rng = mulberry32(seed);
  const temp = dials.temperature ?? 0.03;

  let survSum = 0; let hpSum = 0; let killSum = 0; let brSum = 0; let empSum = 0; let fwd = 0;
  const counts = new Int32Array(WAVE_ACTIONS.length);

  for (let ep = 0; ep < episodes; ep++) {
    const st = createWaveState(seed + ep * 43);
    while (!st.done) {
      let action = 5;
      if (staticBot) {
        action = staticTriageCommander(st);
      } else {
        const enc = encodeWaveObs(st, archType);
        if (setPoolIdx >= 0) bot.setEntityCount(setPoolIdx, enc.entityCount);
        const extraWrites = enc.extraWrites.map((ew) => ({ off: bot.meta[ew.offKey], data: ew.data }));
        const logits = bot.run({ inputs: enc.inputs, extraWrites, chip });
        fwd += 1;
        const scaled = Float64Array.from(logits, (v) => v / 16);
        action = temp <= 0.05
          ? scaled.indexOf(Math.max(...scaled))
          : softmaxSample(scaled, temp, rng);
      }
      counts[action] += 1;
      stepWave(st, action);
    }
    survSum += (st.tick / st.maxTicks) * 100;
    hpSum += st.baseHp;
    killSum += st.kills;
    brSum += st.breaches;
    empSum += st.empStops;
  }

  const tot = counts.reduce((a, b) => a + b, 0) || 1;
  let ent = 0;
  for (let i = 0; i < counts.length; i++) {
    if (counts[i] > 0) { const p = counts[i] / tot; ent -= p * Math.log2(p); }
  }
  const survivalPct = survSum / episodes;
  const baseHpLeft = hpSum / episodes;
  const kills = killSum / episodes;
  const breaches = brSum / episodes;
  const empEfficiency = empSum / episodes;
  const score = survivalPct * 0.65 + baseHpLeft * 0.9 + kills * 4.5 + empEfficiency * 6.0 - breaches * 12;

  return {
    score: Number(score.toFixed(2)),
    episodes,
    forwardPasses: fwd,
    metrics: {
      score: Number(score.toFixed(2)),
      survivalPct: Number(survivalPct.toFixed(1)),
      baseHpLeft: Number(baseHpLeft.toFixed(1)),
      kills: Number(kills.toFixed(2)),
      breaches: Number(breaches.toFixed(2)),
      empEfficiency: Number(empEfficiency.toFixed(2)),
      actionEntropy: Number(ent.toFixed(3)),
    },
  };
}
