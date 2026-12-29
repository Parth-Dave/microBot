// Micro Grid-Tactics: fast 5x5 turn-based tactical duel for MicroBot.
// Tests: OP_SET_POOL (variable active entities: units/cover/hazards), 128-byte Fast-Weights,
// RL policy-gradient post-training, Self-Play League with Elo, Human BC, and text-aligned FiLM personalities.
import {
  buildQuickModel,
  MicroBot,
  mulberry32,
  OP_SET_POOL,
  softmaxSample,
} from '../../src/index.js';

export const GRID_SIZE = 5;
export const MAX_ENTITIES = 6; // opponent + up to 5 cover/hazard tiles
export const ENTITY_DIM = 5;   // [dx, dy, kind(opp=+1,cover=0,haz=-1), value, active]
export const TACTICS_SCALAR_DIM = 10; // [ax, ay, ahp, aDef, ex, ey, ehp, dist, onCover, turnFrac]
export const TACTICS_ACTIONS = [
  'move-n', 'move-s', 'move-e', 'move-w', 'strike', 'ranged', 'defend',
];

export const TACTICS_METRIC_DEFS = {
  score: { label: 'Tactical Score', unit: 'pts', higherBetter: true },
  winRate: { label: 'Win Rate', unit: '%', higherBetter: true },
  hpRemaining: { label: 'HP Left', unit: 'hp', higherBetter: true },
  damageDealt: { label: 'Damage Dealt', unit: 'dmg', higherBetter: true },
  coverUsage: { label: 'Cover Usage', unit: '%', higherBetter: true },
  mobility: { label: 'Mobility', unit: '%', higherBetter: true },
  actionEntropy: { label: 'Action Variety', unit: 'bits', higherBetter: true },
};

export const TACTICS_METRIC_MAP = {
  base: { winRate: 25, score: 0.2 },
  traits: {
    aggression: { damageDealt: 3.0, turns: -6.0, winRate: 25 },
    caution: { coverUsage: 3.5, hpRemaining: 3.0, winRate: 25 },
    creativity: { mobility: 2.8, actionEntropy: 35, winRate: 20 },
  },
};

const clamp = (v, lo, hi) => (v < lo ? lo : (v > hi ? hi : v));
const qI8 = (v) => clamp(Math.round(clamp(v, -1, 1) * 127), -127, 127);
const manhattan = (a, b) => Math.abs(a.x - b.x) + Math.abs(a.y - b.y);

function createUnit(x, y) {
  return { x, y, hp: 100, defend: false, dmg: 0, coverTurns: 0, moves: 0 };
}

export function createTacticsState(seed = 1) {
  const rng = mulberry32(seed);
  const tiles = [];
  const used = new Set(['0,0', '4,4']);
  const nCover = 1 + Math.floor(rng() * 3); // 1..3 cover tiles
  const nHaz = Math.floor(rng() * 3);       // 0..2 hazard tiles
  const place = (kind) => {
    for (let tries = 0; tries < 20; tries++) {
      const x = Math.floor(rng() * GRID_SIZE);
      const y = Math.floor(rng() * GRID_SIZE);
      const key = `${x},${y}`;
      if (used.has(key)) continue;
      used.add(key);
      tiles.push({ x, y, kind }); // 'cover' | 'hazard'
      break;
    }
  };
  for (let i = 0; i < nCover; i++) place('cover');
  for (let i = 0; i < nHaz; i++) place('hazard');

  return {
    turn: 0,
    maxTurns: 24,
    a: createUnit(0, 0),
    b: createUnit(4, 4),
    tiles,
    done: false,
    winner: null, // 'a' | 'b' | 'draw'
  };
}

function tileAt(state, x, y) {
  return state.tiles.find((t) => t.x === x && t.y === y) ?? null;
}

function isLegalAction(state, side, action) {
  const me = state[side];
  const opp = state[side === 'a' ? 'b' : 'a'];
  const d = manhattan(me, opp);
  if (action === 0) return me.y > 0 && !(opp.x === me.x && opp.y === me.y - 1);
  if (action === 1) return me.y < GRID_SIZE - 1 && !(opp.x === me.x && opp.y === me.y + 1);
  if (action === 2) return me.x < GRID_SIZE - 1 && !(opp.x === me.x + 1 && opp.y === me.y);
  if (action === 3) return me.x > 0 && !(opp.x === me.x - 1 && opp.y === me.y);
  if (action === 4) return d === 1;
  if (action === 5) return d >= 2 && d <= 3;
  return true; // defend always legal
}

export function applyTacticsAction(state, side, action) {
  const me = state[side];
  const opp = state[side === 'a' ? 'b' : 'a'];
  me.defend = false;
  let reward = 0;

  if (!isLegalAction(state, side, action)) action = 6; // fallback defend

  if (action <= 3) {
    const nx = me.x + (action === 2 ? 1 : (action === 3 ? -1 : 0));
    const ny = me.y + (action === 1 ? 1 : (action === 0 ? -1 : 0));
    me.x = clamp(nx, 0, GRID_SIZE - 1);
    me.y = clamp(ny, 0, GRID_SIZE - 1);
    me.moves += 1;
    const tile = tileAt(state, me.x, me.y);
    if (tile?.kind === 'hazard') {
      me.hp = Math.max(0, me.hp - 14);
      reward -= 0.7;
    } else if (tile?.kind === 'cover') {
      reward += 0.25;
    }
  } else if (action === 4) {
    const oppTile = tileAt(state, opp.x, opp.y);
    const mult = (opp.defend ? 0.55 : 1.0) * (oppTile?.kind === 'cover' ? 0.78 : 1.0);
    const dmg = Math.round(28 * mult);
    opp.hp = Math.max(0, opp.hp - dmg);
    me.dmg += dmg;
    reward += dmg / 20;
  } else if (action === 5) {
    const oppTile = tileAt(state, opp.x, opp.y);
    const mult = (opp.defend ? 0.6 : 1.0) * (oppTile?.kind === 'cover' ? 0.65 : 1.0);
    const dmg = Math.round(18 * mult);
    opp.hp = Math.max(0, opp.hp - dmg);
    me.dmg += dmg;
    reward += dmg / 20;
  } else {
    me.defend = true;
    reward += 0.08;
  }

  if (tileAt(state, me.x, me.y)?.kind === 'cover') me.coverTurns += 1;

  if (opp.hp <= 0 || me.hp <= 0 || state.turn >= state.maxTurns) {
    state.done = true;
    if (state.a.hp > state.b.hp) state.winner = 'a';
    else if (state.b.hp > state.a.hp) state.winner = 'b';
    else state.winner = 'draw';
  }
  return reward;
}

/** Encode variable-count entity set + 10 scalar tactical features from `side`'s perspective. */
export function encodeTacticsObs(state, side = 'a') {
  const me = state[side];
  const opp = state[side === 'a' ? 'b' : 'a'];
  const entities = new Int8Array(MAX_ENTITIES * ENTITY_DIM);
  let count = 0;

  // Entity 0: opponent
  entities[0] = qI8((opp.x - me.x) / 4);
  entities[1] = qI8((opp.y - me.y) / 4);
  entities[2] = 127; // enemy marker
  entities[3] = qI8((opp.hp / 100) * 2 - 1);
  entities[4] = opp.defend ? 127 : -127;
  count++;

  // Remaining entities: variable cover & hazard tiles
  for (let i = 0; i < state.tiles.length && count < MAX_ENTITIES; i++) {
    const t = state.tiles[i];
    const base = count * ENTITY_DIM;
    entities[base + 0] = qI8((t.x - me.x) / 4);
    entities[base + 1] = qI8((t.y - me.y) / 4);
    entities[base + 2] = t.kind === 'cover' ? 0 : -127;
    entities[base + 3] = t.kind === 'cover' ? 96 : -96;
    entities[base + 4] = 127;
    count++;
  }

  const scalar = new Int8Array(TACTICS_SCALAR_DIM);
  const myTile = tileAt(state, me.x, me.y);
  scalar[0] = qI8((me.x / 4) * 2 - 1);
  scalar[1] = qI8((me.y / 4) * 2 - 1);
  scalar[2] = qI8((me.hp / 100) * 2 - 1);
  scalar[3] = me.defend ? 127 : -127;
  scalar[4] = qI8((opp.x / 4) * 2 - 1);
  scalar[5] = qI8((opp.y / 4) * 2 - 1);
  scalar[6] = qI8((opp.hp / 100) * 2 - 1);
  scalar[7] = qI8((manhattan(me, opp) / 8) * 2 - 1);
  scalar[8] = myTile?.kind === 'cover' ? 127 : (myTile?.kind === 'hazard' ? -127 : 0);
  scalar[9] = qI8((state.turn / state.maxTurns) * 2 - 1);

  return { entities, entityCount: count, scalar };
}

/** Static Heuristic Bots for baseline comparisons & Self-Play League. */
export function staticHeuristicActor(state, side = 'a', style = 'balanced') {
  const me = state[side];
  const opp = state[side === 'a' ? 'b' : 'a'];
  let bestA = 6;
  let bestS = -Infinity;

  for (let a = 0; a < TACTICS_ACTIONS.length; a++) {
    if (!isLegalAction(state, side, a)) continue;
    let sc = 0;
    const d0 = manhattan(me, opp);
    if (a === 4) sc += style === 'rusher' ? 6.5 : 5.2;
    else if (a === 5) sc += style === 'rusher' ? 3.2 : (style === 'balanced' ? 4.4 : 3.6);
    else if (a === 6) sc += (me.hp < 45 || style === 'cautious') ? 2.1 : 0.4;
    else {
      const nx = me.x + (a === 2 ? 1 : (a === 3 ? -1 : 0));
      const ny = me.y + (a === 1 ? 1 : (a === 0 ? -1 : 0));
      const d1 = Math.abs(nx - opp.x) + Math.abs(ny - opp.y);
      const t = tileAt(state, nx, ny);
      if (t?.kind === 'hazard') sc -= 4.0;
      if (t?.kind === 'cover') sc += style === 'cautious' ? 2.5 : 1.3;
      if (style === 'rusher') sc += (d0 - d1) * 1.4;
      else if (style === 'cautious') sc += (d1 >= 2 && d1 <= 3 ? 1.5 : -0.5);
      else sc += d1 <= 3 ? (d0 - d1) * 0.7 : (d0 - d1) * 1.1;
    }
    if (sc > bestS) { bestS = sc; bestA = a; }
  }
  return bestA;
}

export const TACTICS_STATIC_OPPONENTS = [
  { name: 'static-balanced', elo: 1020, act: (st, side) => staticHeuristicActor(st, side, 'balanced') },
  { name: 'static-rusher', elo: 980, act: (st, side) => staticHeuristicActor(st, side, 'rusher') },
];

export function buildTacticsModel({ size = 'small', quant = 'i8', seed = 77 } = {}) {
  return buildQuickModel({
    name: `tactics-${size}-${quant}`,
    inputDim: TACTICS_SCALAR_DIM,
    outputDim: TACTICS_ACTIONS.length,
    size,
    quant,
    entities: { maxItems: MAX_ENTITIES, dIn: ENTITY_DIM },
    seed,
  });
}

export function bindTacticsDataset(rows, scalarOff) {
  return rows.map((row) => ({ ...row, extraWrites: [{ off: scalarOff, data: row.extraWrites[0].data }] }));
}

/** Generate demonstrations with the scripted tactical policies. */
export function collectTacticsHumanData({ count = 280, seed = 2002 } = {}) {
  const rng = mulberry32(seed);
  const data = [];
  let ep = 0;
  while (data.length < count) {
    const st = createTacticsState(3100 + ep++ * 17);
    while (!st.done && data.length < count) {
      const obs = encodeTacticsObs(st, 'a');
      const style = rng() < 0.7 ? 'balanced' : (rng() < 0.5 ? 'rusher' : 'cautious');
      const a = staticHeuristicActor(st, 'a', style);
      data.push({
        inputs: obs.entities,
        entityCount: obs.entityCount,
        extraWrites: [{ off: null, data: obs.scalar }],
        targetAction: a,
      });
      applyTacticsAction(st, 'a', a);
      if (!st.done) applyTacticsAction(st, 'b', staticHeuristicActor(st, 'b', 'balanced'));
      st.turn += 1;
    }
  }
  return data;
}

function chooseBotAction(bot, state, side, { chip, temp = 0.05, searchK = 1, rng }) {
  const setPoolIdx = bot.ops.findIndex((o) => o.op === OP_SET_POOL);
  const scalarOff = bot.meta.scalarOff;
  const obs = encodeTacticsObs(state, side);
  if (setPoolIdx >= 0) bot.setEntityCount(setPoolIdx, obs.entityCount);
  const logits = bot.run({
    inputs: obs.entities,
    extraWrites: [{ off: scalarOff, data: obs.scalar }],
    chip,
  });

  const legal = [];
  for (let a = 0; a < TACTICS_ACTIONS.length; a++) {
    if (isLegalAction(state, side, a)) legal.push(a);
  }
  if (!legal.length) return 6;

  if (searchK > 1) {
    const top = [...legal].sort((a, b) => logits[b] - logits[a]).slice(0, Math.min(searchK, legal.length));
    const scores = new Float64Array(top.length);
    for (let i = 0; i < top.length; i++) {
      const sim = {
        ...state,
        a: { ...state.a },
        b: { ...state.b },
      };
      const r = applyTacticsAction(sim, side, top[i]);
      scores[i] = r + logits[top[i]] * 0.03;
    }
    return top[softmaxSample(scores, temp, rng)];
  }

  const lScores = Float64Array.from(legal, (a) => logits[a] / 16);
  if (temp <= 0.05) {
    let best = 0;
    for (let i = 1; i < lScores.length; i++) if (lScores[i] > lScores[best]) best = i;
    return legal[best];
  }
  return legal[softmaxSample(lScores, temp, rng)];
}

/** Collect a single RL rollout episode against a static opponent. */
export function collectTacticsRollout(bot, seed, chip = undefined, opponentStyle = 'balanced') {
  const rng = mulberry32(seed);
  const st = createTacticsState(seed);
  const scalarOff = bot.meta.scalarOff;
  const steps = [];
  const counts = new Int32Array(TACTICS_ACTIONS.length);

  while (!st.done) {
    const obs = encodeTacticsObs(st, 'a');
    const a = chooseBotAction(bot, st, 'a', { chip, temp: 0.55, searchK: 1, rng });
    counts[a] += 1;
    const prevBHp = st.b.hp;
    const prevAHp = st.a.hp;
    let r = applyTacticsAction(st, 'a', a);
    if (!st.done) {
      applyTacticsAction(st, 'b', staticHeuristicActor(st, 'b', opponentStyle));
    }
    const lost = prevAHp - st.a.hp;
    const dealt = prevBHp - st.b.hp;
    r += (dealt - lost) * 0.04;
    if (st.done) {
      if (st.winner === 'a') r += 4.0;
      else if (st.winner === 'b') r -= 3.5;
    }
    steps.push({
      inputs: obs.entities,
      entityCount: obs.entityCount,
      extraWrites: [{ off: scalarOff, data: obs.scalar }],
      action: a,
      reward: r,
    });
    st.turn += 1;
  }

  const win = st.winner === 'a' ? 1 : (st.winner === 'draw' ? 0.5 : 0);
  const totalActs = counts.reduce((a, b) => a + b, 0) || 1;
  let ent = 0;
  for (let i = 0; i < counts.length; i++) {
    if (counts[i] > 0) { const p = counts[i] / totalActs; ent -= p * Math.log2(p); }
  }
  return {
    steps,
    win,
    metrics: {
      winRate: win * 100,
      hpRemaining: st.a.hp,
      damageDealt: st.a.dmg,
      coverUsage: (st.a.coverTurns / Math.max(1, st.turn)) * 100,
      mobility: (st.a.moves / Math.max(1, st.turn)) * 100,
      turns: st.turn,
      actionEntropy: Number(ent.toFixed(3)),
    },
  };
}

/** Play one full match between a MicroBot contender and either a static opponent or a snapshot spec. */
export function playTacticsMatch(contenderSpec, opponent, seed, { chip = undefined, dials = {}, wasmModule = null } = {}) {
  const rng = mulberry32(seed);
  const botA = MicroBot.load(contenderSpec, { wasmModule });
  const botB = opponent.kind === 'snapshot' ? MicroBot.load(opponent.spec, { wasmModule }) : null;
  const st = createTacticsState(seed);
  let fwd = 0;
  const counts = new Int32Array(TACTICS_ACTIONS.length);

  while (!st.done) {
    const defaultTemp = chip ? 0.25 : 0.12;
    const a = chooseBotAction(botA, st, 'a', { chip, temp: dials.temperature ?? defaultTemp, searchK: dials.searchK ?? 1, rng });
    fwd += 1;
    counts[a] += 1;
    applyTacticsAction(st, 'a', a);
    if (!st.done) {
      const bAct = botB
        ? chooseBotAction(botB, st, 'b', { temp: 0.12, searchK: 1, rng })
        : opponent.opp.act(st, 'b');
      if (botB) fwd += 1;
      applyTacticsAction(st, 'b', bAct);
    }
    st.turn += 1;
  }

  const win = st.winner === 'a' ? 1 : (st.winner === 'draw' ? 0.5 : 0);
  const totalActs = counts.reduce((a, b) => a + b, 0) || 1;
  let ent = 0;
  for (let i = 0; i < counts.length; i++) {
    if (counts[i] > 0) { const p = counts[i] / totalActs; ent -= p * Math.log2(p); }
  }
  const score = win * 100 + (st.a.hp - st.b.hp) * 0.5 + st.a.dmg * 0.25;
  return {
    win,
    score,
    forwardPasses: fwd,
    metrics: {
      winRate: win * 100,
      hpRemaining: st.a.hp,
      damageDealt: st.a.dmg,
      coverUsage: Number(((st.a.coverTurns / Math.max(1, st.turn)) * 100).toFixed(2)),
      mobility: Number(((st.a.moves / Math.max(1, st.turn)) * 100).toFixed(2)),
      turns: st.turn,
      actionEntropy: Number(ent.toFixed(3)),
      score: Number(score.toFixed(2)),
    },
  };
}

/** Evaluate a MicroBot or Static controller across multiple Grid-Tactics matches. */
export function evalTactics({
  spec = null,
  staticStyle = null,
  opponentStyle = 'balanced',
  chip = undefined,
  dials = {},
  episodes = 12,
  seed = 4200,
  wasmModule = null,
} = {}) {
  const opp = { kind: 'static', opp: { act: (st, side) => staticHeuristicActor(st, side, opponentStyle) } };
  let winSum = 0;
  let hpSum = 0;
  let dmgSum = 0;
  let covSum = 0;
  let mobSum = 0;
  let turnSum = 0;
  let entSum = 0;
  let scoreSum = 0;
  let fwd = 0;

  for (let ep = 0; ep < episodes; ep++) {
    if (staticStyle) {
      const st = createTacticsState(seed + ep * 37);
      const counts = new Int32Array(TACTICS_ACTIONS.length);
      while (!st.done) {
        const a = staticHeuristicActor(st, 'a', staticStyle);
        counts[a] += 1;
        applyTacticsAction(st, 'a', a);
        if (!st.done) applyTacticsAction(st, 'b', opp.opp.act(st, 'b'));
        st.turn += 1;
      }
      const w = st.winner === 'a' ? 1 : (st.winner === 'draw' ? 0.5 : 0);
      const tot = counts.reduce((a, b) => a + b, 0) || 1;
      let ent = 0;
      for (let i = 0; i < counts.length; i++) if (counts[i] > 0) { const p = counts[i] / tot; ent -= p * Math.log2(p); }
      winSum += w * 100;
      hpSum += st.a.hp;
      dmgSum += st.a.dmg;
      covSum += (st.a.coverTurns / Math.max(1, st.turn)) * 100;
      mobSum += (st.a.moves / Math.max(1, st.turn)) * 100;
      turnSum += st.turn;
      entSum += ent;
      scoreSum += w * 100 + (st.a.hp - st.b.hp) * 0.5 + st.a.dmg * 0.25;
    } else {
      const res = playTacticsMatch(spec, opp, seed + ep * 37, { chip, dials, wasmModule });
      winSum += res.metrics.winRate;
      hpSum += res.metrics.hpRemaining;
      dmgSum += res.metrics.damageDealt;
      covSum += res.metrics.coverUsage;
      mobSum += res.metrics.mobility;
      turnSum += res.metrics.turns;
      entSum += res.metrics.actionEntropy;
      scoreSum += res.score;
      fwd += res.forwardPasses;
    }
  }

  return {
    score: Number((scoreSum / episodes).toFixed(2)),
    episodes,
    forwardPasses: fwd,
    metrics: {
      score: Number((scoreSum / episodes).toFixed(2)),
      winRate: Number((winSum / episodes).toFixed(2)),
      hpRemaining: Number((hpSum / episodes).toFixed(2)),
      damageDealt: Number((dmgSum / episodes).toFixed(2)),
      coverUsage: Number((covSum / episodes).toFixed(2)),
      mobility: Number((mobSum / episodes).toFixed(2)),
      turns: Number((turnSum / episodes).toFixed(2)),
      actionEntropy: Number((entSum / episodes).toFixed(3)),
    },
  };
}
