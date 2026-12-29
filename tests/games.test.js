import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { MicroBot, packModel } from '../src/index.js';
import {
  buildTacticsModel,
  collectTacticsHumanData,
  createTacticsState,
  encodeTacticsObs,
  evalTactics,
} from '../examples/games/grid-tactics.mjs';
import {
  buildDodgeModel,
  collectDodgeHumanStates,
  createDodgeState,
  DODGE_ARCH_TYPES,
  encodeDodgeObs,
  evalDodge,
  stepDodge,
} from '../examples/games/bullet-dodge.mjs';
import {
  buildWaveModel,
  collectWaveHumanStates,
  createWaveState,
  encodeWaveObs,
  evalWave,
  stepWave,
  WAVE_ARCH_TYPES,
} from '../examples/games/wave-commander.mjs';
import { OP_SET_POOL } from '../src/index.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DIST = path.resolve(HERE, '../dist');
const wasmSimdBytes = fs.readFileSync(path.join(DIST, 'microbot-simd.wasm'));

test('Grid-Tactics OP_SET_POOL dynamic entities, static baseline, and 0-bit parity', () => {
  const staticRes = evalTactics({ staticStyle: 'balanced', episodes: 4, seed: 99 });
  assert.ok(Number.isFinite(staticRes.metrics.winRate));
  assert.ok(staticRes.metrics.damageDealt > 0);

  const spec = buildTacticsModel({ size: 'tiny', quant: 'ternary', seed: 19 });
  const packed = packModel(spec);
  const simd = MicroBot.load(packed, { wasmSimdBytes, forceBackend: 'wasm-simd' });
  const js = MicroBot.load(packed, { forceBackend: 'js' });
  const obs = encodeTacticsObs(createTacticsState(123), 'a');
  simd.setEntityCount(0, obs.entityCount);
  js.setEntityCount(0, obs.entityCount);
  assert.deepEqual(
    simd.run({ inputs: obs.entities, extraWrites: [{ off: spec.meta.scalarOff, data: obs.scalar }] }),
    js.run({ inputs: obs.entities, extraWrites: [{ off: spec.meta.scalarOff, data: obs.scalar }] }),
  );

  const human = collectTacticsHumanData({ count: 10, seed: 7 });
  assert.equal(human.length, 10);
});

test('Bullet Dodge supports all 4 architectures, dynamic ring/projectiles, static baseline, and 0-bit parity', () => {
  const staticRes = evalDodge({ staticBot: true, episodes: 3, seed: 8100 });
  assert.ok(staticRes.metrics.survivalPct > 20);
  assert.ok(Number.isFinite(staticRes.metrics.score));

  const st = createDodgeState(77);
  const startRing = st.ringR;
  for (let i = 0; i < 30; i++) stepDodge(st, i % 8);
  assert.ok(st.ringR !== startRing, 'dynamic hazard ring should move/shrink over time');

  for (const archType of DODGE_ARCH_TYPES) {
    const spec = buildDodgeModel({ archType, size: 'nano', quant: archType === 'hybrid-polar-set' ? 'i8' : 'ternary', seed: 11 });
    const packed = packModel(spec);
    const simd = MicroBot.load(packed, { wasmSimdBytes, forceBackend: 'wasm-simd' });
    const js = MicroBot.load(packed, { forceBackend: 'js' });
    const enc = encodeDodgeObs(st, archType);
    const setIdx = simd.ops.findIndex((o) => o.op === OP_SET_POOL);
    if (setIdx >= 0) { simd.setEntityCount(setIdx, enc.entityCount); js.setEntityCount(setIdx, enc.entityCount); }
    const ew = enc.extraWrites.map((e) => ({ off: spec.meta[e.offKey], data: e.data }));
    assert.deepEqual(simd.run({ inputs: enc.inputs, extraWrites: ew }), js.run({ inputs: enc.inputs, extraWrites: ew }));
  }

  assert.equal(collectDodgeHumanStates({ count: 8, seed: 5 }).length, 8);
});

test('Wave Commander supports all 3 architectures, dynamic lane shifts, static baseline, and 0-bit parity', () => {
  const staticRes = evalWave({ staticBot: true, episodes: 3, seed: 9400 });
  assert.ok(staticRes.metrics.kills > 0);
  assert.ok(Number.isFinite(staticRes.metrics.score));

  const st = createWaveState(55);
  const initialSurge = st.surgeLane;
  for (let i = 0; i < 10; i++) stepWave(st, 5);
  assert.notEqual(st.surgeLane, initialSurge, 'surge lane should rotate dynamically every 8 ticks');

  for (const archType of WAVE_ARCH_TYPES) {
    const spec = buildWaveModel({ archType, size: 'nano', quant: archType === 'set-pool' ? 'ternary' : 'i8', seed: 23 });
    const packed = packModel(spec);
    const simd = MicroBot.load(packed, { wasmSimdBytes, forceBackend: 'wasm-simd' });
    const js = MicroBot.load(packed, { forceBackend: 'js' });
    const enc = encodeWaveObs(st, archType);
    const setIdx = simd.ops.findIndex((o) => o.op === OP_SET_POOL);
    if (setIdx >= 0) { simd.setEntityCount(setIdx, enc.entityCount); js.setEntityCount(setIdx, enc.entityCount); }
    const ew = enc.extraWrites.map((e) => ({ off: spec.meta[e.offKey], data: e.data }));
    assert.deepEqual(simd.run({ inputs: enc.inputs, extraWrites: ew }), js.run({ inputs: enc.inputs, extraWrites: ew }));
  }

  assert.equal(collectWaveHumanStates({ count: 8, seed: 9 }).length, 8);
});
