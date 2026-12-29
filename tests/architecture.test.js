import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  applyStyleVector,
  buildQuickModel,
  compileWasm,
  createFeatureSchema,
  createModelPort,
  createPerceptionGate,
  createPipelineAgent,
  createScriptLayer,
  evaluateZeroShotStyle,
  MicroBot,
  mulberry32,
  normalizeMetricStats,
  packModel,
  promptToStyleVector,
  trainBC,
  trainStyleTranslator,
  unpackModel,
} from '../src/index.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DIST = path.resolve(HERE, '../dist');
const simdBytes = fs.readFileSync(path.join(DIST, 'microbot-simd.wasm'));
const scalarBytes = fs.readFileSync(path.join(DIST, 'microbot-scalar.wasm'));

test('PerceptionGate enforces deny-wins whitelist/blacklist, immutability, delayMs buffer, noise, and audit', () => {
  const raw = {
    self: { hp: 80, pos: { x: 10, y: 20 }, secretCooldown: 3 },
    enemies: [
      { id: 1, x: 5, hiddenPlan: 'flank' },
      { id: 2, x: 15, hiddenPlan: 'retreat' },
    ],
    rngSeed: 12345,
  };
  const snapBefore = JSON.stringify(raw);

  const gate = createPerceptionGate({
    allow: ['self.**', 'enemies[].*'],
    deny: ['self.secretCooldown', 'enemies[].hiddenPlan', 'rngSeed'],
    delayMs: 100,
    noise: { 'self.pos.x': 0.5 },
    seed: 9,
  });

  const audit = gate.audit(raw);
  assert.equal(audit.deniedPaths.includes('self.secretCooldown'), true);
  assert.equal(audit.deniedPaths.includes('enemies[0].hiddenPlan'), true);
  assert.equal(audit.deniedPaths.includes('rngSeed'), true);
  assert.equal(audit.allowedPaths.includes('self.hp'), true);
  assert.equal(audit.allowedPaths.includes('enemies[1].x'), true);

  // First snapshot buffered at t=0
  const v0 = gate.filter(raw, { timeMs: 0 });
  assert.equal(v0.self.secretCooldown, undefined);
  assert.equal(v0.rngSeed, undefined);
  assert.equal(v0.enemies[0].hiddenPlan, undefined);
  assert.equal(v0.self.hp, 80);
  assert.notEqual(v0.self.pos.x, 10); // deterministic noise applied

  // Raw state never mutated
  assert.equal(JSON.stringify(raw), snapBefore);

  // At t=50 with delayMs=100, still sees t=0 hp=80
  const raw2 = { ...raw, self: { ...raw.self, hp: 40 } };
  const v50 = gate.filter(raw2, { timeMs: 50 });
  assert.equal(v50.self.hp, 80);

  // At t=120 with delayMs=100, still sees t=0 (latest <= 20); at t=160 sees t=50 hp=40
  const raw3 = { ...raw, self: { ...raw.self, hp: 10 } };
  const v120 = gate.filter(raw3, { timeMs: 120 });
  assert.equal(v120.self.hp, 80);
  const v160 = gate.filter(raw3, { timeMs: 160 });
  assert.equal(v160.self.hp, 40);

  // mechanicFilter cannot re-expose denied keys
  const vLeakAttempt = gate.filter(raw, {
    timeMs: 300,
    mechanicFilter: (view) => ({ ...view, rngSeed: 9999 }),
  });
  assert.equal(vLeakAttempt.rngSeed, undefined);
});

test('FeatureSchema encodes scalar/polar/entities, decodes discrete/continuous, and round-trips JSON', () => {
  const schema = createFeatureSchema({
    scalar: [
      { path: 'a', min: -10, max: 10 },
      { path: 'b', min: 0, max: 1 },
    ],
    polar: {
      path: 'ring',
      rays: 4,
      channels: 2,
      fields: [{ key: 'dist', min: 0, max: 10 }, { key: 'threat', min: 0, max: 1 }],
    },
    entities: {
      path: 'units',
      maxItems: 4,
      fields: [{ key: 'hp', min: 0, max: 100 }, { key: 'x', min: -50, max: 50 }],
    },
    outputs: { type: 'continuous', names: ['steer', 'throttle'], scale: 64, ranges: [[-1, 1], [0, 1]] },
  });

  const enc = schema.encode({
    a: 5,
    b: 1,
    ring: [{ dist: 10, threat: 0 }, { dist: 0, threat: 1 }],
    units: [{ hp: 100, x: -50 }, { hp: 50, x: 50 }],
  });
  assert.equal(enc.entityCount, 2);
  assert.equal(enc.namedInputs.scalar.length, 2);
  assert.equal(enc.namedInputs.polar.length, 8);
  assert.equal(enc.namedInputs.entities.length, 8);
  assert.equal(enc.namedInputs.scalar[1], 127);

  const decoded = schema.decode([32, 96]);
  assert.equal(decoded.byName.steer, 0.5);
  assert.equal(decoded.byName.throttle, 1); // clamped to [0, 1]

  const rebuilt = createFeatureSchema.fromJSON(schema.toJSON());
  const enc2 = rebuilt.encode({ a: 5, b: 1, ring: [], units: [] });
  assert.deepEqual(Array.from(enc2.namedInputs.scalar), Array.from(enc.namedInputs.scalar));
  assert.equal(enc2.entityCount, 0);
});

test('trainBC MSE regression converges with R^2 > 0.7 and stays 0-bit exact across WASM SIMD and JS', async () => {
  const { wasmModule } = await compileWasm(simdBytes, scalarBytes);
  const rng = mulberry32(77);
  const data = [];
  for (let i = 0; i < 180; i++) {
    const x0 = rng() * 2 - 1;
    const x1 = rng() * 2 - 1;
    const y = Math.max(-1, Math.min(1, 0.7 * x0 - 0.5 * x1));
    data.push({
      inputs: new Int8Array([Math.round(x0 * 127), Math.round(x1 * 127)]),
      targetValues: [y],
    });
  }

  const baseSpec = buildQuickModel({ name: 'reg-test', inputDim: 2, outputDim: 1, size: 'nano', quant: 'i8', seed: 15 });
  const res = trainBC({
    baseSpec,
    dataset: data.slice(0, 130),
    valDataset: data.slice(130),
    lossType: 'mse',
    outputScale: 64,
    epochs: 35,
    batchSize: 16,
    lr: 0.03,
    wasmModule,
    seed: 15,
  });

  assert.ok(res.bestMetrics.loss < res.history[0].metrics.valLoss, 'expected MSE to drop');
  assert.ok(res.bestMetrics.r2 > 0.7, `expected R^2 > 0.7, got ${res.bestMetrics.r2}`);

  const packed = packModel(res.bestSpec);
  const wasmBot = MicroBot.load(packed, { wasmModule });
  const jsBot = MicroBot.load(packed, { forceBackend: 'js' });
  for (let i = 0; i < 10; i++) {
    const a = wasmBot.runNamed({ scalar: data[i].inputs });
    const b = jsBot.runNamed({ scalar: data[i].inputs });
    assert.deepEqual(Array.from(a), Array.from(b));
  }
});

test('createPipelineAgent composes prediction, action, memory, script guardrail, visibility isolation, and continuous mode', async () => {
  const { wasmModule } = await compileWasm(simdBytes, scalarBytes);

  const predSchema = createFeatureSchema({
    scalar: [{ path: 'threat', min: -1, max: 1 }],
    outputs: { type: 'continuous', names: ['risk'], scale: 64 },
  });
  const actSchema = createFeatureSchema({
    scalar: [{ path: 'threat', min: -1, max: 1 }, { path: 'hp', min: 0, max: 100 }],
    outputs: { type: 'discrete', names: ['safe', 'bold'], scale: 16 },
  });

  const predSpec = buildQuickModel({ name: 'pred', inputDim: 1, outputDim: 1, size: 'nano', seed: 1 });
  predSpec.meta.schema = predSchema.toJSON();
  const actSpec = buildQuickModel({ name: 'act', inputDim: 2, outputDim: 2, size: 'nano', seed: 2 });
  actSpec.meta.schema = actSchema.toJSON();
  const memSpec = buildQuickModel({ name: 'mem', inputDim: 4, outputDim: 2, size: 'nano', fastHead: { inDim: 4, shift: 7 }, seed: 3 });

  let sawSecretInPort = false;
  const agent = createPipelineAgent({
    perception: { allow: ['threat', 'hp'], deny: ['secret'] },
    models: {
      risk: createModelPort({ name: 'risk', model: MicroBot.load(packModel(predSpec), { wasmModule }), role: 'prediction' }),
      policy: createModelPort({ name: 'policy', model: MicroBot.load(packModel(actSpec), { wasmModule }), role: 'action' }),
      memory: createModelPort({ name: 'memory', model: MicroBot.load(packModel(memSpec), { wasmModule }), role: 'memory' }),
    },
    layers: [
      createScriptLayer({
        name: 'safety-guard',
        role: 'guardrail',
        run: (view, { decision }) => {
          if ('secret' in view) sawSecretInPort = true;
          if (view.hp < 10) return { action: { id: 'safe', idx: 0 }, guarded: true };
          return decision;
        },
      }),
    ],
    mechanics: {
      proposeActions: () => [{ id: 'safe', idx: 0 }, { id: 'bold', idx: 1 }],
      simulate: (_v, cand, _preds, prior) => prior + (cand.id === 'safe' ? 5 : 0),
    },
    dials: { searchK: 2, temperature: 0.01, seed: 42 },
  });

  const res = agent.act({ threat: 0.8, hp: 5, secret: 'forbidden' }, { timeMs: 0 });
  assert.equal(sawSecretInPort, false);
  assert.equal(res.action.id, 'safe');
  assert.equal(res.guarded, true);
  assert.ok(res.predictions.risk);
  assert.ok(res.trace.some((t) => t.name === 'mechanic:simulate'));

  // Learn + portable memory save/load
  const didLearn = agent.learn({ featI8: new Int8Array([100, 50, 0, 0]), errI8: new Int8Array([40, -40]) });
  assert.equal(didLearn, true);
  const saved = agent.saveMemory();
  assert.ok(typeof saved.memory === 'string' && saved.memory.length > 50);
  agent.reset();
  assert.equal(agent.loadMemory(saved), true);

  // Continuous mode (no proposeActions)
  const contSchema = createFeatureSchema({
    scalar: [{ path: 'x', min: -1, max: 1 }],
    outputs: { type: 'continuous', names: ['steer'], scale: 64, ranges: [[-1, 1]] },
  });
  const contSpec = buildQuickModel({ name: 'cont', inputDim: 1, outputDim: 1, size: 'nano', seed: 4 });
  contSpec.meta.schema = contSchema.toJSON();
  const contAgent = createPipelineAgent({
    models: { driver: createModelPort({ name: 'driver', model: MicroBot.load(packModel(contSpec), { wasmModule }), role: 'action' }) },
  });
  const contOut = contAgent.act({ x: 0.25 });
  assert.equal(typeof contOut.action.steer, 'number');
});

test('Learned StyleTranslator trains via hindsight & multigoal, survives .mbot round-trip, and steers zero-shot', async () => {
  const { wasmModule } = await compileWasm(simdBytes, scalarBytes);
  const metricDefs = [
    { key: 'power', label: 'Power Output', desc: 'High bold heavy energy score', keywords: ['bold', 'strong', 'power'], higherIsBetter: true },
    { key: 'guard', label: 'Guard Rating', desc: 'Safe careful shield defense', keywords: ['safe', 'shield', 'careful'], higherIsBetter: true },
  ];

  // Synthetic game: action 0 => high guard (100), low power (10); action 1 => high power (90), low guard (20)
  const rng = mulberry32(321);
  const ds = [];
  const epMetrics = [];
  for (let i = 0; i < 160; i++) {
    const x0 = rng() * 2 - 1;
    const x1 = rng() * 2 - 1;
    const targetAction = i % 2;
    const metrics = targetAction === 1 ? { power: 90, guard: 20 } : { power: 10, guard: 100 };
    epMetrics.push(metrics);
    ds.push({ inputs: new Int8Array([Math.round(x0 * 100), Math.round(x1 * 100)]), targetAction, metrics });
  }
  const norm = normalizeMetricStats(epMetrics, metricDefs);
  for (const row of ds) row.styleZ = norm.encode(row.metrics);

  const baseSpec = buildQuickModel({ name: 'style-bot', inputDim: 2, outputDim: 2, size: 'nano', quant: 'i8', seed: 19 });
  const tr = trainStyleTranslator({
    baseSpec,
    metricDefs: norm.defs,
    mode: 'hindsight',
    dataset: ds,
    epochs: 30,
    batchSize: 20,
    lr: 0.05,
    freezeBase: true,
    wasmModule,
    seed: 19,
  });

  // Persist inside .mbot v1 binary and reload
  const packed = packModel(tr.spec);
  const unpacked = unpackModel(packed);
  assert.ok(unpacked.meta.styleTranslator, 'styleTranslator must survive .mbot pack/unpack');

  // Verify useChip dynamic object updates are never stale-cached
  const live = MicroBot.load(unpacked, { wasmModule });
  const f1 = applyStyleVector(live, [1, -1]);
  const out1 = Array.from(live.runNamed({ scalar: ds[0].inputs }));
  const f2 = applyStyleVector(live, [-1, 1]);
  const out2 = Array.from(live.runNamed({ scalar: ds[0].inputs }));
  assert.notDeepEqual(Array.from(f1.gamma), Array.from(f2.gamma));
  assert.notDeepEqual(out1, out2);

  // Prompt uses ONLY the game's own metricDefs
  const pPower = promptToStyleVector('very bold strong power', norm.defs);
  const pGuard = promptToStyleVector('safe careful shield', norm.defs);
  assert.ok(pPower.byKey.power > 0.5);
  assert.ok(pGuard.byKey.guard > 0.5);

  // Zero-shot evaluation must align both axes
  const evalEp = (bot, _z, seed) => {
    const r = mulberry32(seed);
    let pSum = 0; let gSum = 0;
    for (let i = 0; i < 20; i++) {
      const inp = new Int8Array([Math.round((r() * 2 - 1) * 100), Math.round((r() * 2 - 1) * 100)]);
      const out = bot.runNamed({ scalar: inp });
      const act = out[1] >= out[0] ? 1 : 0;
      pSum += act === 1 ? 90 : 10;
      gSum += act === 0 ? 100 : 20;
    }
    return { metrics: { power: pSum / 20, guard: gSum / 20 } };
  };
  const zs = evaluateZeroShotStyle({ spec: unpacked, evaluateEpisode: evalEp, wasmModule });
  assert.equal(zs.alignedAxes, 2, `expected 2/2 axes aligned, got ${JSON.stringify(zs.axes)}`);

  // Multi-goal mode smoke test
  const mg = trainStyleTranslator({
    baseSpec,
    metricDefs: norm.defs,
    mode: 'multigoal',
    evaluateEpisode: evalEp,
    generations: 3,
    popSize: 4,
    sigma: 6,
    lr: 0.2,
    wasmModule,
    seed: 29,
  });
  assert.equal(mg.translator.mode, 'multigoal');
  assert.equal(mg.history.length, 3);
});
