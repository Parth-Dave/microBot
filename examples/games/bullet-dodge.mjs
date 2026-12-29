// Bullet Dodge & Collect: fast, real-time dynamic 2D survival/collection arena for MicroBot.
// Dynamic mechanics:
//   - Variable 2..8 bouncing projectiles spawning mid-match + wave speed ramp every 25 ticks
//   - Expiring energy orbs spawning at dynamic coordinates (+18 score)
//   - Pulsing/shrinking boundary hazard ring (dynamic safe radius)
//   - Cooldown-gated invulnerable dash action
//
// Supports 4 model architectures on the exact same engine:
//   - 'flat-mlp'          (32-dim flattened state)
//   - 'polar-conv'        (12x4 360° lidar ring + 8 scalars)
//   - 'set-pool'          (variable 2..8 entities x 6 + 8 scalars, dynamic setEntityCount)
//   - 'hybrid-polar-set'  (BOTH 12x4 Polar Conv1D AND variable 2..8 Set Pool + 8 scalars!)
import {
  buildByteMatchedPair,
  buildQuickModel,
  MicroBot,
  mulberry32,
  OP_SET_POOL,
  softmaxSample,
} from '../../src/index.js';

export const DODGE_N_RAYS = 12;
export const DODGE_RAY_CH = 4;     // [nearestThreatDist, orbDir, wallDist, threatSpeedDot]
export const DODGE_MAX_ENT = 8;    // up to 7 projectiles + 1 orb
export const DODGE_ENT_DIM = 6;    // [dx, dy, vx, vy, kind(+1=threat,-1=orb), urgency]
export const DODGE_SCALAR_DIM = 8; // [px, py, ringR, dashReady, waveFrac, threatCount, orbDist, hpFrac]
export const DODGE_FLAT_DIM = 32;  // 8 scalars + 4 nearest threats (x4) + orb (x3) + ring/margin (5)

export const DODGE_ACTIONS = [
  { id: 0, name: 'n', dx: 0, dy: -1, dash: false },
  { id: 1, name: 'ne', dx: 0.707, dy: -0.707, dash: false },
  { id: 2, name: 'e', dx: 1, dy: 0, dash: false },
  { id: 3, name: 'se', dx: 0.707, dy: 0.707, dash: false },
  { id: 4, name: 's', dx: 0, dy: 1, dash: false },
  { id: 5, name: 'sw', dx: -0.707, dy: 0.707, dash: false },
  { id: 6, name: 'w', dx: -1, dy: 0, dash: false },
  { id: 7, name: 'nw', dx: -0.707, dy: -0.707, dash: false },
  { id: 8, name: 'dash', dx: 0, dy: 0, dash: true },
];

export const DODGE_ARCH_TYPES = ['flat-mlp', 'polar-conv', 'set-pool', 'hybrid-polar-set'];

export const DODGE_METRIC_DEFS = {
  score: { label: 'Arena Score', unit: 'pts', higherBetter: true },
  survivalPct: { label: 'Survival', unit: '%', higherBetter: true },
  orbsCollected: { label: 'Orbs Collected', unit: 'orbs', higherBetter: true },
  hitsTaken: { label: 'Hits Taken', unit: 'hits', higherBetter: false },
  nearMisses: { label: 'Near Misses', unit: 'dodges', higherBetter: true },
  dashUsed: { label: 'Dashes Used', unit: 'dashes', higherBetter: true },
  actionEntropy: { label: 'Action Variety', unit: 'bits', higherBetter: true },
};

export const DODGE_METRIC_MAP = {
  base: { score: 1.0 },
  traits: {
    aggression: { orbsCollected: 22, dashUsed: 4, nearMisses: 2 },
    caution: { survivalPct: 1.2, hitsTaken: -35, orbsCollected: 3 },
    creativity: { nearMisses: 9, actionEntropy: 18, dashUsed: 3 },
    speed: { orbsCollected: 15, dashUsed: 6 },
  },
};

const clamp = (v, lo, hi) => (v < lo ? lo : (v > hi ? hi : v));
const qI8 = (v) => clamp(Math.round(clamp(v, -1, 1) * 127), -127, 127);

function spawnProjectile(rng, wave) {
  const edge = Math.floor(rng() * 4);
  const pos = (rng() * 1.5 - 0.75);
  let x = 0; let y = 0;
  if (edge === 0) { x = pos; y = -0.92; }
  else if (edge === 1) { x = 0.92; y = pos; }
  else if (edge === 2) { x = pos; y = 0.92; }
  else { x = -0.92; y = pos; }
  const angle = Math.atan2(-y + (rng() - 0.5) * 0.6, -x + (rng() - 0.5) * 0.6);
  const spd = 0.042 + wave * 0.011 + rng() * 0.018;
  return { x, y, vx: Math.cos(angle) * spd, vy: Math.sin(angle) * spd };
}

function spawnOrb(rng, ringR) {
  const a = rng() * Math.PI * 2;
  const r = rng() * Math.max(0.25, ringR - 0.14);
  return { x: Math.cos(a) * r, y: Math.sin(a) * r, ttl: 28 };
}

export function createDodgeState(seed = 1) {
  const rng = mulberry32(seed);
  const projectiles = [spawnProjectile(rng, 0), spawnProjectile(rng, 0), spawnProjectile(rng, 0)];
  return {
    rng,
    tick: 0,
    maxTicks: 90,
    px: 0,
    py: 0,
    lastDx: 1,
    lastDy: 0,
    hp: 3,
    maxHp: 3,
    dashCd: 0,
    invuln: 0,
    ringR: 0.96,
    projectiles,
    orb: spawnOrb(rng, 0.9),
    orbsCollected: 0,
    hitsTaken: 0,
    nearMisses: 0,
    dashUsed: 0,
    done: false,
  };
}

export function stepDodge(state, actionId) {
  if (state.done) return { reward: 0, hit: false, collected: false };
  const act = DODGE_ACTIONS[clamp(actionId, 0, DODGE_ACTIONS.length - 1)];
  const wave = Math.floor(state.tick / 25);

  // Dynamic pulsing/shrinking hazard ring
  state.ringR = clamp(0.96 - (state.tick / state.maxTicks) * 0.24 + Math.sin(state.tick * 0.17) * 0.05, 0.62, 0.98);

  if (state.dashCd > 0) state.dashCd -= 1;
  if (state.invuln > 0) state.invuln -= 1;

  let moveSpd = 0.088;
  if (act.dash && state.dashCd === 0) {
    moveSpd = 0.22;
    state.dashCd = 9;
    state.invuln = 3;
    state.dashUsed += 1;
    state.px = clamp(state.px + state.lastDx * moveSpd, -0.98, 0.98);
    state.py = clamp(state.py + state.lastDy * moveSpd, -0.98, 0.98);
  } else {
    const dx = act.dash ? 0 : act.dx;
    const dy = act.dash ? 0 : act.dy;
    if (dx !== 0 || dy !== 0) { state.lastDx = dx; state.lastDy = dy; }
    state.px = clamp(state.px + dx * moveSpd, -0.98, 0.98);
    state.py = clamp(state.py + dy * moveSpd, -0.98, 0.98);
  }

  // Dynamic mid-match projectile spawning
  const targetCount = Math.min(7, 3 + wave);
  if (state.projectiles.length < targetCount && state.tick % 10 === 0) {
    state.projectiles.push(spawnProjectile(state.rng, wave));
  }

  let hit = false;
  let nearMiss = false;
  for (let i = 0; i < state.projectiles.length; i++) {
    const p = state.projectiles[i];
    p.x += p.vx;
    p.y += p.vy;
    if (p.x < -0.96 || p.x > 0.96) { p.vx = -p.vx; p.x = clamp(p.x, -0.96, 0.96); }
    if (p.y < -0.96 || p.y > 0.96) { p.vy = -p.vy; p.y = clamp(p.y, -0.96, 0.96); }
    const dist = Math.hypot(p.x - state.px, p.y - state.py);
    if (dist < 0.115 && state.invuln === 0) {
      hit = true;
      state.invuln = 6;
      state.hp = Math.max(0, state.hp - 1);
      state.hitsTaken += 1;
    } else if (dist < 0.22 && dist >= 0.115) {
      nearMiss = true;
    }
  }
  if (nearMiss) state.nearMisses += 1;

  // Dynamic shrinking ring hazard check
  const radDist = Math.hypot(state.px, state.py);
  if (radDist > state.ringR && state.invuln === 0) {
    hit = true;
    state.invuln = 7;
    state.hp = Math.max(0, state.hp - 1);
    state.hitsTaken += 1;
    // Soft push back inside
    const scale = (state.ringR - 0.08) / Math.max(0.01, radDist);
    state.px *= scale;
    state.py *= scale;
  }

  // Expiring energy orb
  let collected = false;
  state.orb.ttl -= 1;
  if (Math.hypot(state.orb.x - state.px, state.orb.y - state.py) < 0.16) {
    collected = true;
    state.orbsCollected += 1;
    state.orb = spawnOrb(state.rng, state.ringR);
  } else if (state.orb.ttl <= 0) {
    state.orb = spawnOrb(state.rng, state.ringR);
  }

  state.tick += 1;
  if (state.hp <= 0 || state.tick >= state.maxTicks) state.done = true;

  const reward = 0.25 + (collected ? 18 : 0) + (nearMiss ? 0.6 : 0) - (hit ? 22 : 0);
  return { reward, hit, collected, nearMiss };
}

function makeScalars(state) {
  const s = new Int8Array(DODGE_SCALAR_DIM);
  s[0] = qI8(state.px);
  s[1] = qI8(state.py);
  s[2] = qI8((state.ringR - 0.78) / 0.22);
  s[3] = state.dashCd === 0 ? 127 : qI8(-state.dashCd / 9);
  s[4] = qI8((state.tick / state.maxTicks) * 2 - 1);
  s[5] = qI8((state.projectiles.length / 7) * 2 - 1);
  const od = Math.hypot(state.orb.x - state.px, state.orb.y - state.py);
  s[6] = qI8((od / 1.8) * 2 - 1);
  s[7] = qI8((state.hp / state.maxHp) * 2 - 1);
  return s;
}

/** Encode observations tailored to any of the 4 Dodge architectures. */
export function encodeDodgeObs(state, archType = 'hybrid-polar-set') {
  const scalar = makeScalars(state);

  // Polar lidar ring (12 x 4)
  const polar = new Int8Array(DODGE_N_RAYS * DODGE_RAY_CH);
  const orbA = Math.atan2(state.orb.y - state.py, state.orb.x - state.px);
  for (let r = 0; r < DODGE_N_RAYS; r++) {
    const a = (r <= 6 ? r : r - 12) * (Math.PI / 6);
    const rx = Math.cos(a);
    const ry = Math.sin(a);
    let minD = 1.6;
    let appr = 0;
    for (let i = 0; i < state.projectiles.length; i++) {
      const p = state.projectiles[i];
      const dx = p.x - state.px;
      const dy = p.y - state.py;
      const d = Math.hypot(dx, dy) || 0.001;
      const ang = Math.atan2(dy, dx);
      let diff = Math.abs(ang - a);
      if (diff > Math.PI) diff = Math.PI * 2 - diff;
      if (diff < Math.PI / 4 && d < minD) {
        minD = d;
        appr = -(dx * p.vx + dy * p.vy) / (d * 0.09);
      }
    }
    let orbDiff = Math.abs(orbA - a);
    if (orbDiff > Math.PI) orbDiff = Math.PI * 2 - orbDiff;
    const orbSignal = Math.max(0, 1 - orbDiff / (Math.PI / 3));

    // Distance along ray to dynamic hazard ring
    const bDot = state.px * rx + state.py * ry;
    const cVal = state.px * state.px + state.py * state.py - state.ringR * state.ringR;
    const disc = Math.max(0, bDot * bDot - cVal);
    const wallDist = Math.max(0, -bDot + Math.sqrt(disc));

    const base = r * DODGE_RAY_CH;
    polar[base + 0] = qI8((minD / 1.4) * 2 - 1);
    polar[base + 1] = qI8(orbSignal * 2 - 1);
    polar[base + 2] = qI8((wallDist / 1.5) * 2 - 1);
    polar[base + 3] = qI8(clamp(appr, -1, 1));
  }

  // Variable-count entities (up to 7 projectiles + 1 orb)
  const entities = new Int8Array(DODGE_MAX_ENT * DODGE_ENT_DIM);
  let count = 0;
  for (let i = 0; i < state.projectiles.length && count < DODGE_MAX_ENT - 1; i++) {
    const p = state.projectiles[i];
    const dx = p.x - state.px;
    const dy = p.y - state.py;
    const d = Math.hypot(dx, dy);
    const base = count * DODGE_ENT_DIM;
    entities[base + 0] = qI8(dx / 1.4);
    entities[base + 1] = qI8(dy / 1.4);
    entities[base + 2] = qI8(p.vx / 0.1);
    entities[base + 3] = qI8(p.vy / 0.1);
    entities[base + 4] = 127; // threat
    entities[base + 5] = qI8(clamp(1 - d / 1.2, 0, 1) * 2 - 1);
    count++;
  }
  const ob = count * DODGE_ENT_DIM;
  entities[ob + 0] = qI8((state.orb.x - state.px) / 1.4);
  entities[ob + 1] = qI8((state.orb.y - state.py) / 1.4);
  entities[ob + 2] = 0;
  entities[ob + 3] = 0;
  entities[ob + 4] = -127; // orb
  entities[ob + 5] = qI8((state.orb.ttl / 28) * 2 - 1);
  count++;

  // Flattened 32-dim vector for flat-mlp baseline
  const flat = new Int8Array(DODGE_FLAT_DIM);
  flat.set(scalar, 0);
  const nearest = [...state.projectiles]
    .map((p) => ({ p, d: Math.hypot(p.x - state.px, p.y - state.py) }))
    .sort((a, b) => a.d - b.d)
    .slice(0, 4);
  for (let i = 0; i < nearest.length; i++) {
    const p = nearest[i].p;
    flat[8 + i * 4 + 0] = qI8((p.x - state.px) / 1.4);
    flat[8 + i * 4 + 1] = qI8((p.y - state.py) / 1.4);
    flat[8 + i * 4 + 2] = qI8(p.vx / 0.1);
    flat[8 + i * 4 + 3] = qI8(p.vy / 0.1);
  }
  flat[24] = qI8((state.orb.x - state.px) / 1.4);
  flat[25] = qI8((state.orb.y - state.py) / 1.4);
  flat[26] = qI8((state.orb.ttl / 28) * 2 - 1);
  flat[27] = qI8((state.ringR - Math.hypot(state.px, state.py)) / 0.5);
  flat[28] = qI8(state.invuln > 0 ? 1 : -1);

  if (archType === 'flat-mlp') return { inputs: flat, extraWrites: [], entityCount: 0 };
  if (archType === 'polar-conv') return { inputs: polar, extraWrites: [{ offKey: 'scalarOff', data: scalar }], entityCount: 0 };
  if (archType === 'set-pool') return { inputs: entities, extraWrites: [{ offKey: 'scalarOff', data: scalar }], entityCount: count };
  return {
    inputs: polar,
    extraWrites: [
      { offKey: 'entitiesOff', data: entities },
      { offKey: 'scalarOff', data: scalar },
    ],
    entityCount: count,
  };
}

/** Strong static potential-field controller baseline. */
export function staticPotentialField(state, { orbWeight = 1.15, noise = 0, rng = null } = {}) {
  let fx = 0;
  let fy = 0;
  let minThreatD = Infinity;

  for (let i = 0; i < state.projectiles.length; i++) {
    const p = state.projectiles[i];
    const dx = state.px - (p.x + p.vx * 1.4);
    const dy = state.py - (p.y + p.vy * 1.4);
    const d = Math.hypot(dx, dy) || 0.01;
    if (d < minThreatD) minThreatD = d;
    if (d < 0.62) {
      const rep = 0.09 / (d * d + 0.02);
      fx += (dx / d) * rep;
      fy += (dy / d) * rep;
    }
  }
  // Emergency dash if boxed in
  if (minThreatD < 0.19 && state.dashCd === 0 && state.invuln === 0) return 8;

  // Dynamic ring boundary repulsion
  const r = Math.hypot(state.px, state.py);
  if (r > state.ringR - 0.18 && r > 0.01) {
    const push = ((r - (state.ringR - 0.18)) / 0.18) * 1.6;
    fx -= (state.px / r) * push;
    fy -= (state.py / r) * push;
  }

  // Energy orb attraction
  const odx = state.orb.x - state.px;
  const ody = state.orb.y - state.py;
  const od = Math.hypot(odx, ody) || 0.01;
  fx += (odx / od) * orbWeight;
  fy += (ody / od) * orbWeight;

  if (noise > 0 && rng) {
    fx += (rng() * 2 - 1) * noise;
    fy += (rng() * 2 - 1) * noise;
  }

  let best = 0;
  let bestDot = -Infinity;
  for (let a = 0; a < 8; a++) {
    const dot = fx * DODGE_ACTIONS[a].dx + fy * DODGE_ACTIONS[a].dy;
    if (dot > bestDot) { bestDot = dot; best = a; }
  }
  return best;
}

export function buildDodgeModel({ archType = 'hybrid-polar-set', size = 'small', quant = 'i8', hidden = null, seed = 42 } = {}) {
  const polar = (archType === 'polar-conv' || archType === 'hybrid-polar-set')
    ? { rays: DODGE_N_RAYS, channels: DODGE_RAY_CH }
    : null;
  const entities = (archType === 'set-pool' || archType === 'hybrid-polar-set')
    ? { maxItems: DODGE_MAX_ENT, dIn: DODGE_ENT_DIM }
    : null;
  const inputDim = archType === 'flat-mlp' ? DODGE_FLAT_DIM : DODGE_SCALAR_DIM;
  const spec = buildQuickModel({
    name: `dodge-${archType}-${size}-${quant}`,
    archLabel: archType,
    inputDim,
    outputDim: DODGE_ACTIONS.length,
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

export function buildDodgeIsoBytePair({ targetBytes = 3000, archType = 'hybrid-polar-set', depth = 2, seed = 42 } = {}) {
  const polar = (archType === 'polar-conv' || archType === 'hybrid-polar-set')
    ? { rays: DODGE_N_RAYS, channels: DODGE_RAY_CH }
    : null;
  const entities = (archType === 'set-pool' || archType === 'hybrid-polar-set')
    ? { maxItems: DODGE_MAX_ENT, dIn: DODGE_ENT_DIM }
    : null;
  const inputDim = archType === 'flat-mlp' ? DODGE_FLAT_DIM : DODGE_SCALAR_DIM;
  const pair = buildByteMatchedPair({
    name: `dodge-${archType}`,
    targetBytes,
    inputDim,
    outputDim: DODGE_ACTIONS.length,
    polar,
    entities,
    depth,
    seed,
  });
  pair.int8.spec.meta.archType = archType;
  pair.ternary.spec.meta.archType = archType;
  return pair;
}

/** Collect raw human-style dodge/collect states, then bind to any model spec via `bindDodgeDataset`. */
export function collectDodgeHumanStates({ count = 320, seed = 3101 } = {}) {
  const rng = mulberry32(seed);
  const rows = [];
  let ep = 0;
  while (rows.length < count) {
    const st = createDodgeState(7100 + ep++ * 23);
    while (!st.done && rows.length < count) {
      const snap = {
        px: st.px, py: st.py, ringR: st.ringR, dashCd: st.dashCd, invuln: st.invuln,
        tick: st.tick, maxTicks: st.maxTicks, hp: st.hp, maxHp: st.maxHp,
        projectiles: st.projectiles.map((p) => ({ ...p })),
        orb: { ...st.orb },
      };
      const action = staticPotentialField(st, { orbWeight: 0.95 + rng() * 0.45, noise: 0.22, rng });
      rows.push({ snap, action });
      stepDodge(st, action);
    }
  }
  return rows;
}

export function bindDodgeDataset(rawRows, spec) {
  const archType = spec.meta.archType ?? 'hybrid-polar-set';
  return rawRows.map(({ snap, action }) => {
    const enc = encodeDodgeObs(snap, archType);
    const extraWrites = enc.extraWrites.map((ew) => ({ off: spec.meta[ew.offKey], data: ew.data }));
    return {
      inputs: enc.inputs,
      extraWrites,
      entityCount: enc.entityCount,
      targetAction: action,
    };
  });
}

export function evalDodge({
  spec = null,
  staticBot = false,
  chip = undefined,
  dials = {},
  episodes = 8,
  seed = 8100,
  wasmModule = null,
} = {}) {
  const bot = staticBot ? null : MicroBot.load(spec, { wasmModule });
  const archType = spec?.meta?.archType ?? 'hybrid-polar-set';
  const setPoolIdx = bot ? bot.ops.findIndex((o) => o.op === OP_SET_POOL) : -1;
  const rng = mulberry32(seed);
  const temp = dials.temperature ?? 0.03;

  let survSum = 0; let orbSum = 0; let hitSum = 0; let nmSum = 0; let dashSum = 0; let fwd = 0;
  const counts = new Int32Array(DODGE_ACTIONS.length);

  for (let ep = 0; ep < episodes; ep++) {
    const st = createDodgeState(seed + ep * 41);
    while (!st.done) {
      let action = 0;
      if (staticBot) {
        action = staticPotentialField(st, { orbWeight: dials.orbWeight ?? 1.15 });
      } else {
        const enc = encodeDodgeObs(st, archType);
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
      stepDodge(st, action);
    }
    survSum += (st.tick / st.maxTicks) * 100;
    orbSum += st.orbsCollected;
    hitSum += st.hitsTaken;
    nmSum += st.nearMisses;
    dashSum += st.dashUsed;
  }

  const totalActs = counts.reduce((a, b) => a + b, 0) || 1;
  let ent = 0;
  for (let i = 0; i < counts.length; i++) {
    if (counts[i] > 0) { const p = counts[i] / totalActs; ent -= p * Math.log2(p); }
  }
  const survivalPct = survSum / episodes;
  const orbsCollected = orbSum / episodes;
  const hitsTaken = hitSum / episodes;
  const nearMisses = nmSum / episodes;
  const dashUsed = dashSum / episodes;
  const score = survivalPct * 0.9 + orbsCollected * 18 + nearMisses * 0.8 - hitsTaken * 18;

  return {
    score: Number(score.toFixed(2)),
    episodes,
    forwardPasses: fwd,
    metrics: {
      score: Number(score.toFixed(2)),
      survivalPct: Number(survivalPct.toFixed(1)),
      orbsCollected: Number(orbsCollected.toFixed(2)),
      hitsTaken: Number(hitsTaken.toFixed(2)),
      nearMisses: Number(nearMisses.toFixed(2)),
      dashUsed: Number(dashUsed.toFixed(2)),
      actionEntropy: Number(ent.toFixed(3)),
    },
  };
}
