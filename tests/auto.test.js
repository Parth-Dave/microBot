import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import {
  ACT_HARDTANH,
  MicroBot,
  autoTrain,
  buildQuickModel,
  checkRotationSensitivity,
  composeChips,
  createFastPredictor,
  mulberry32,
  packModel,
  recommendArchitectures,
  scoreGoals,
  selectFeatures,
  trainPersonality,
} from '../src/index.js';

const simdBytes = await readFile(new URL('../dist/microbot-simd.wasm', import.meta.url));
const scalarBytes = await readFile(new URL('../dist/microbot-scalar.wasm', import.meta.url));

test('Dual-FiLM concatenated chip: 0-bit JS == Scalar == SIMD parity & frozen-base identity', () => {
  const baseSpec = buildQuickModel({
    name: 'dual-film-test',
    inputDim: 6,
    outputDim: 4,
    hidden: [16, 16],
    dualFilm: true,
    residual: true,
    hiddenAct: ACT_HARDTANH,
    seed: 19,
  });
  assert.equal(baseSpec.meta.dualFilm, true);
  assert.equal(baseSpec.meta.filmTotalDim, 32);

  const trained = trainPersonality({
    baseSpec,
    chipName: 'bold',
    generations: 3,
    popSize: 4,
    seed: 101,
    evaluate: (spec, sd, chip) => {
      const b = MicroBot.load(spec, { forceBackend: 'js' });
      const rng = mulberry32(sd);
      const x = Int8Array.from({ length: 6 }, () => Math.round((rng() * 2 - 1) * 90));
      const o = b.runNamed({ scalar: x }, { chip, clearOutput: true });
      return { score: o[0] - o[1], metrics: { margin: o[0] - o[1] } };
    },
  });
  assert.equal(trained.chipBytes, 64);

  const bytes = packModel(trained.bestSpec);
  const bJs = MicroBot.load(bytes, { forceBackend: 'js' });
  const bSc = MicroBot.load(bytes, { wasmScalarBytes: scalarBytes, forceBackend: 'wasm-scalar' });
  const bSm = MicroBot.load(bytes, { wasmSimdBytes: simdBytes, forceBackend: 'wasm-simd' });
  const bRef = MicroBot.load(packModel(baseSpec), { forceBackend: 'js' });

  const x = Int8Array.from([40, -20, 90, -55, 12, 70]);
  const r0 = bRef.runNamed({ scalar: x }, { chip: null, clearOutput: true });
  const j0 = bJs.runNamed({ scalar: x }, { chip: null, clearOutput: true });
  assert.deepEqual(j0, r0, 'useChip(null) must stay bit-exact to frozen base');

  const jb = bJs.runNamed({ scalar: x }, { chip: 'bold', clearOutput: true });
  const sb = bSc.runNamed({ scalar: x }, { chip: 'bold', clearOutput: true });
  const mb = bSm.runNamed({ scalar: x }, { chip: 'bold', clearOutput: true });
  assert.deepEqual(jb, sb);
  assert.deepEqual(jb, mb);
});

test('Equivariant dual-stream polar model passes checkRotationSensitivity', () => {
  const spec = buildQuickModel({
    name: 'equiv-test',
    inputDim: 4,
    outputDim: 4,
    hidden: [16, 16],
    polar: { rays: 12, channels: 3, cOut: 6, equivariant: true, directionalHeads: 1 },
    residual: true,
    hiddenAct: ACT_HARDTANH,
    seed: 7,
  });
  assert.equal(spec.meta.outputDim, 16); // 4 global + 12 directional
  assert.equal(spec.meta.polar.equivariant, true);

  const bot = MicroBot.load(packModel(spec), { wasmSimdBytes: simdBytes, forceBackend: 'wasm-simd' });
  const rng = mulberry32(42);
  const samples = Array.from({ length: 20 }, () => ({
    polar: Int8Array.from({ length: 36 }, () => Math.round((rng() * 2 - 1) * 100)),
  }));
  const scalar = new Int8Array(4);
  const rot = checkRotationSensitivity(
    (ring) => bot.runNamed({ polar: ring, scalar }, { clearOutput: true }),
    samples,
    { nRays: 12, channels: 3 },
  );
  assert.equal(rot.passed, true);
  assert.equal(rot.changedRotations, 220);
});

test('createFastPredictor: orthogonal channels converge without saturating & round-trip bytes', () => {
  const fp = createFastPredictor({ channels: 2, dim: 4, wasmModule: null });
  assert.deepEqual(Array.from(fp.predict(0)), [0, 0, 0, 0]);
  for (let i = 0; i < 20; i += 1) {
    fp.observe(0, [80, -40, 20, 60]);
    fp.observe(1, [-70, 90, -10, -50]);
  }
  const p0 = fp.predict(0);
  const p1 = fp.predict(1);
  assert.ok(p0[0] > 40 && p0[1] < -15, `ch0 should track +80,-40 got ${p0}`);
  assert.ok(p1[0] < -35 && p1[1] > 45, `ch1 should track -70,+90 got ${p1}`);
  assert.ok(Math.max(...Array.from(p0, Math.abs)) < 127, 'ch0 must not saturate');

  const saved = fp.exportBytes();
  fp.reset();
  assert.deepEqual(Array.from(fp.predict(0)), [0, 0, 0, 0]);
  fp.importBytes(saved);
  fp.observe(0, [80, -40, 20, 60], { active: false });
  assert.ok(fp.predict(0)[0] > 40);
});

test('selectFeatures prunes dead constant fields and recommendArchitectures scales with I/O', async () => {
  const schema = [
    { path: 'a', min: -1, max: 1 },
    { path: 'deadConst', min: -1, max: 1 },
    { path: 'b', min: 0, max: 10 },
  ];
  const sel = selectFeatures({
    inputs: { schema },
    outputDim: 3,
    simulate: (_bot, sd, ctx) => {
      const r = mulberry32(sd);
      for (let i = 0; i < 8; i += 1) ctx.recordState({ a: r() * 2 - 1, deadConst: 0, b: r() * 10 });
      return { metrics: { score: 0 } };
    },
  });
  assert.equal(sel.prunedFields.length, 1);
  assert.equal(sel.prunedFields[0].path, 'deadConst');
  assert.equal(sel.schema.dim, 2);

  const tiny = await recommendArchitectures({ inputDim: 4, outputDim: 2 });
  const big = await recommendArchitectures({ inputDim: 40, outputDim: 24, polar: { rays: 12, channels: 5 }, hasPersonalities: true, multiStep: true });
  assert.ok(big.candidates.some((c) => c.equivariant), 'polar should include equivariant candidate');
  assert.ok(big.candidates.some((c) => c.recurrent), 'multiStep should include EMA candidate');
  assert.ok(big.candidates.find((c) => c.id === 'balanced-i8').hidden[0] > tiny.candidates.find((c) => c.id === 'balanced-i8').hidden[0]);

  const capped = await recommendArchitectures({ inputDim: 16, outputDim: 8, budget: { maxGzBytes: 1500 } });
  assert.ok(capped.candidates.length >= 1);
});

test('scoreGoals & autoTrain end-to-end (episodic ES + Dual-FiLM personalities + parity)', async () => {
  const s = scoreGoals({ win: 0.8, collisions: 2, speed: 5.5 }, [
    { metric: 'win', target: 'max', weight: 2 },
    { metric: 'collisions', target: 'min', weight: 0.5 },
    { metric: 'speed', target: 5.0, weight: 1 },
  ]);
  assert.equal(s.total, 0.1);

  const res = await autoTrain({
    name: 'unit-es-bot',
    inputs: {
      schema: [
        { path: 'dx', min: -5, max: 5 },
        { path: 'unused', min: -1, max: 1 },
      ],
    },
    outputDim: 2,
    goals: [{ metric: 'hits', target: 'max', weight: 1 }],
    budget: { studyGenerations: 1, trainGenerations: 2, popSize: 4, personalityGenerations: 2, personalityPopSize: 4, evalSeeds: [1, 2] },
    personalities: [{ name: 'fast', textPrompt: 'fast aggressive', goals: [{ metric: 'hits', target: 'max' }] }],
    simulate: (bot, sd, ctx) => {
      const r = mulberry32(sd);
      let hits = 0;
      for (let i = 0; i < 5; i += 1) {
        const dx = r() * 10 - 5;
        ctx?.recordState?.({ dx, unused: 0 });
        const out = bot.runNamed({ scalar: ctx.schema.pack({ dx, unused: 0 }) }, { chip: ctx.chip, clearOutput: true });
        if ((dx >= 0 && out[0] >= out[1]) || (dx < 0 && out[1] > out[0])) hits += 1;
      }
      return { episodeSteps: 5, metrics: { hits } };
    },
  });
  assert.equal(res.trainerUsed, 'es');
  assert.equal(res.featureReport.prunedFields.length, 1);
  assert.equal(res.parity.checked, true);
  assert.equal(res.parity.exact, true);
  assert.equal(res.baseFrozenExact, true);
  assert.equal(res.personalityReport.length, 1);
  assert.ok(res.summaryMarkdown.includes('Architecture Study'));
});

test('autoTrain auto-detects trajectory PPO mode cleanly', async () => {
  const res = await autoTrain({
    name: 'unit-ppo-bot',
    inputs: { inputDim: 3 },
    outputDim: 2,
    goals: [{ metric: 'win', target: 'max' }],
    budget: { studyUpdates: 1, trainUpdates: 2, episodesPerUpdate: 3, ppoEpochs: 1, maxGzBytes: 4000, evalSeeds: [11, 12] },
    simulate: (bot, sd, ctx) => {
      const r = mulberry32(sd);
      const steps = [];
      let wins = 0;
      for (let t = 0; t < 4; t += 1) {
        const x = Int8Array.from([Math.round((r() * 2 - 1) * 100), 10, -10]);
        const raw = bot.runNamed({ scalar: x }, { clearOutput: true });
        const action = ctx.sampleAction ? ctx.sampleAction(raw) : (raw[0] >= raw[1] ? 0 : 1);
        const good = (x[0] >= 0 && action === 0) || (x[0] < 0 && action === 1);
        const reward = good ? 1 : -1;
        if (good) wins += 1;
        steps.push({ inputs: x, action, reward });
      }
      return { steps, metrics: { win: wins / 4 } };
    },
  });
  assert.equal(res.trainerUsed, 'ppo');
  assert.equal(res.parity.exact, true);
  assert.ok(res.mbotBytes.length > 100);
});

test('composeChips: weighted, mean-centered pure style, and Dual-FiLM layer-split 0-bit parity', () => {
  const spec = buildQuickModel({
    name: 'compose-test',
    inputDim: 4,
    outputDim: 3,
    hidden: [8, 8],
    dualFilm: true,
    hiddenAct: ACT_HARDTANH,
    seed: 5,
  });
  const mk = (name, g0, g1, b0, b1) => ({
    name,
    gamma: Int8Array.from([...Array(8).fill(g0), ...Array(8).fill(g1)]),
    beta: Int8Array.from([...Array(8).fill(b0), ...Array(8).fill(b1)]),
  });
  spec.chips = [
    mk('easy', -20, -10, 5, -5),
    mk('cA', 40, 20, 10, 0),
    mk('cB', 20, 0, 0, 10),
  ];
  const bytes = packModel(spec);
  const bJs = MicroBot.load(bytes, { forceBackend: 'js' });
  const bSc = MicroBot.load(bytes, { wasmScalarBytes: scalarBytes, forceBackend: 'wasm-scalar' });
  const bSm = MicroBot.load(bytes, { wasmSimdBytes: simdBytes, forceBackend: 'wasm-simd' });

  // Mean-centered cA against [cA, cB]: mean=(30,10,5,5) -> pureCA=(+10,+10,+5,-5)
  const centered = composeChips(bJs, [
    { name: 'easy', weight: 1.0 },
    { name: 'cA', weight: 1.0, center: ['cA', 'cB'] },
  ]);
  assert.equal(centered.gamma[0], -10); // -20 + 10
  assert.equal(centered.gamma[8], 0);   // -10 + 10
  assert.equal(centered.beta[0], 10);   // 5 + 5
  assert.equal(centered.beta[8], -10);  // -5 - 5

  // Layer-split Dual-FiLM: slot 0 = easy, slot 1 = cA
  const split = composeChips(bJs, { layers: ['easy', 'cA'] });
  assert.equal(split.layers.length, 2);
  assert.equal(split.layers[0].gamma[0], -20);
  assert.equal(split.layers[1].gamma[0], 20);

  const x = Int8Array.from([30, -50, 70, 10]);
  for (const chip of [centered, split]) {
    assert.deepEqual(
      bJs.runNamed({ scalar: x }, { chip, clearOutput: true }),
      bSc.runNamed({ scalar: x }, { chip, clearOutput: true }),
    );
    assert.deepEqual(
      bJs.runNamed({ scalar: x }, { chip, clearOutput: true }),
      bSm.runNamed({ scalar: x }, { chip, clearOutput: true }),
    );
  }
});
