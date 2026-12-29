// Advanced training experiments for the three Studio quick tests.
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import {
  alignWithHumanData,
  compileWasm,
  createBotFromText,
  createRunLogger,
  estimateGraphMacs,
  evaluateDataset,
  MicroBot,
  packModel,
  trainBC,
  trainLeague,
  trainRL,
} from '../src/index.js';
import {
  buildTacticsModel,
  bindTacticsDataset,
  collectTacticsHumanData,
  collectTacticsRollout,
  encodeTacticsObs,
  evalTactics,
  createTacticsState,
  playTacticsMatch,
  TACTICS_METRIC_DEFS,
  TACTICS_METRIC_MAP,
  TACTICS_STATIC_OPPONENTS,
} from './games/grid-tactics.mjs';
import {
  bindDodgeDataset,
  buildDodgeIsoBytePair,
  buildDodgeModel,
  collectDodgeHumanStates,
  createDodgeState,
  DODGE_ARCH_TYPES,
  DODGE_METRIC_DEFS,
  DODGE_METRIC_MAP,
  encodeDodgeObs,
  evalDodge,
} from './games/bullet-dodge.mjs';
import {
  bindWaveDataset,
  buildWaveIsoBytePair,
  buildWaveModel,
  collectWaveHumanStates,
  collectWaveRollout,
  createWaveState,
  encodeWaveObs,
  evalWave,
  WAVE_ARCH_TYPES,
  WAVE_METRIC_DEFS,
  WAVE_METRIC_MAP,
} from './games/wave-commander.mjs';
import { OP_SET_POOL } from '../src/index.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DIST = path.resolve(HERE, '../dist');

function parseArgs(argv) {
  const args = { game: 'all', out: path.join(HERE, '../artifacts/microbot-runs'), quick: false, prompt: null };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--game' && argv[i + 1]) args.game = argv[++i];
    else if (a === '--out' && argv[i + 1]) args.out = path.resolve(argv[++i]);
    else if (a === '--quick') args.quick = true;
    else if (a === '--prompt' && argv[i + 1]) args.prompt = argv[++i];
  }
  return args;
}

const gzLen = (bytes) => zlib.gzipSync(bytes, { level: 9 }).length;

function benchLatency(spec, wasmModule, scalarModule, makeInputFn, iters = 160) {
  const packed = packModel(spec);
  const simdBot = MicroBot.load(spec, { wasmModule });
  const scalarBot = scalarModule ? MicroBot.load(spec, { wasmModule: scalarModule }) : null;
  const jsBot = MicroBot.load(spec, { forceBackend: 'js' });
  const inp = makeInputFn(simdBot.meta, simdBot);

  const runOne = (bot) => {
    const idx = bot.ops.findIndex((o) => o.op === OP_SET_POOL);
    if (idx >= 0 && inp.entityCount !== undefined) bot.setEntityCount(idx, inp.entityCount);
    bot.run({ inputs: inp.inputs, extraWrites: inp.extraWrites });
  };

  for (let i = 0; i < 16; i++) {
    runOne(simdBot);
    if (scalarBot) runOne(scalarBot);
    runOne(jsBot);
  }
  const t0 = performance.now();
  for (let i = 0; i < iters; i++) runOne(simdBot);
  const usSimd = ((performance.now() - t0) * 1000) / iters;

  let usScalar = null;
  if (scalarBot) {
    const ts = performance.now();
    for (let i = 0; i < iters; i++) runOne(scalarBot);
    usScalar = Number((((performance.now() - ts) * 1000) / iters).toFixed(2));
  }

  const t1 = performance.now();
  for (let i = 0; i < iters; i++) runOne(jsBot);
  const usJs = ((performance.now() - t1) * 1000) / iters;

  return {
    wireBytes: packed.length,
    gzBytes: gzLen(packed),
    arenaBytes: simdBot.stats().arenaUsedBytes,
    params: simdBot.stats().paramCount,
    macs: estimateGraphMacs(spec),
    usSimd: Number(usSimd.toFixed(2)),
    usScalar,
    usJs: Number(usJs.toFixed(2)),
  };
}

// ---------------------------------------------------------------------------
// Grid Tactics
function runTacticsSuite({ outDir, wasmModule, scalarModule, quick, customPrompt }) {
  console.log('\n[Micro Grid-Tactics] Building Set-Pool models, scripted demonstrations, RL/KL, Self-Play League Elo & Text Personalities...');
  const rawHuman = collectTacticsHumanData({ count: quick ? 140 : 280, seed: 2002 });
  const split = Math.floor(rawHuman.length * 0.78);
  const rawTrain = rawHuman.slice(0, split);
  const rawVal = rawHuman.slice(split);

  const staticBal = evalTactics({ staticStyle: 'balanced', episodes: quick ? 8 : 16, seed: 4200 });
  const staticRush = evalTactics({ staticStyle: 'rusher', episodes: quick ? 8 : 16, seed: 4200 });

  // Size x Quantization scaling benchmark
  const scalingRows = [];
  const sampleSt = createTacticsState(55);
  const sampleObs = encodeTacticsObs(sampleSt, 'a');

  for (const size of (quick ? ['tiny', 'small'] : ['tiny', 'small', 'mid'])) {
    for (const quant of ['i8', 'ternary']) {
      const spec = buildTacticsModel({ size, quant, seed: 77 });
      const trainSet = bindTacticsDataset(rawTrain, spec.meta.scalarOff);
      const valSet = bindTacticsDataset(rawVal, spec.meta.scalarOff);
      const bc = trainBC({
        baseSpec: spec,
        dataset: trainSet,
        valDataset: valSet,
        epochs: quick ? 6 : 12,
        batchSize: 24,
        lr: quant === 'ternary' ? 0.02 : 0.015,
        wasmModule,
        seed: 77,
      });
      const ev = evalTactics({ spec: bc.bestSpec, episodes: quick ? 6 : 12, seed: 4200, wasmModule });
      const lat = benchLatency(bc.bestSpec, wasmModule, scalarModule, (m) => ({
        inputs: sampleObs.entities,
        extraWrites: [{ off: m.scalarOff, data: sampleObs.scalar }],
      }));
      scalingRows.push({
        label: `${size} ${quant === 'ternary' ? '1.58b' : 'Int8'}`,
        size,
        quant,
        ...lat,
        valAcc: Number(((bc.bestMetrics.acc ?? 0) * 100).toFixed(1)),
        score: ev.metrics.score,
        winRate: ev.metrics.winRate,
      });
    }
  }

  // Main logged run: scripted demonstrations -> RL w/ KL-to-BC -> Self-Play League Elo -> 3 Text Personalities
  const baseSpec = buildTacticsModel({ size: 'small', quant: 'i8', seed: 199 });
  const trainSet = bindTacticsDataset(rawTrain, baseSpec.meta.scalarOff);
  const valSet = bindTacticsDataset(rawVal, baseSpec.meta.scalarOff);
  const initBytes = packModel(baseSpec);
  const initBot = MicroBot.load(baseSpec, { wasmModule });

  const logger = createRunLogger({
    dir: outDir,
    runId: quick ? 'tactics-quick-demo' : 'grid-tactics-full',
    meta: {
      game: 'tactics',
      gameLabel: 'Micro Grid-Tactics',
      stage: 'bc+rl+league+personalities',
      title: quick ? 'Grid-Tactics Quick Run' : 'Grid-Tactics (Set-Pool + BC + RL/KL + League Elo)',
      modelName: 'tactics-small-i8',
      arch: 'set-small-i8',
      quant: 'i8',
      size: 'small',
      params: initBot.stats().paramCount,
      wireBytes: initBytes.length,
      gzBytes: gzLen(initBytes),
      arenaBytes: initBot.stats().arenaUsedBytes,
      macsPerForward: estimateGraphMacs(baseSpec),
      backend: initBot.backend,
      metricDefs: TACTICS_METRIC_DEFS,
      config: { quick, humanSamples: rawHuman.length },
    },
  });

  // Stage 1: Behavioral Cloning on scripted tactical demos
  const bcRes = trainBC({
    baseSpec,
    dataset: trainSet,
    valDataset: valSet,
    epochs: quick ? 8 : 16,
    lr: 0.015,
    wasmModule,
    seed: 199,
    stage: 'bc-human',
    logger,
  });

  // Stage 2: RL Policy-Gradient post-training regularized with KL toward BC ref
  const rlRes = trainRL({
    baseSpec: bcRes.bestSpec,
    refSpec: bcRes.bestSpec,
    klBeta: 0.08,
    entropyCoef: 0.02,
    updates: quick ? 5 : 10,
    episodesPerUpdate: quick ? 6 : 10,
    lr: 0.008,
    wasmModule,
    seed: 9001,
    stage: 'rl-kl-post',
    logger,
    collectRollout: (bot, epSeed, chip) => collectTacticsRollout(bot, epSeed, chip, 'balanced'),
  });

  // Stage 3: Bot-vs-Bot Self-Play League with Elo tracking
  const leagueRes = trainLeague({
    baseSpec: rlRes.bestSpec,
    staticOpponents: TACTICS_STATIC_OPPONENTS,
    rounds: quick ? 4 : 8,
    matchesPerPair: quick ? 4 : 6,
    postTrain: 'es',
    postTrainOpts: { generations: 1, popSize: quick ? 4 : 6, matchesPerOpp: 2, sigma: 0.07, lr: 0.05 },
    snapshotEvery: quick ? 2 : 3,
    maxSnapshots: 3,
    wasmModule,
    seed: 2026,
    logger,
    playMatch: (spec, opp, mSeed) => playTacticsMatch(spec, opp, mSeed, { wasmModule }),
  });

  const postEval = evalTactics({ spec: leagueRes.bestSpec, episodes: quick ? 8 : 16, seed: 4200, wasmModule });
  const postBot = MicroBot.load(leagueRes.bestSpec, { wasmModule });
  const postHumanAcc = evaluateDataset(postBot, valSet).acc;

  // Stage 4: 3 Text-Aligned FiLM Personalities on frozen league base
  const prompts = [
    { name: 'rusher', prompt: 'aggressive frontline rusher, maximum damage, fast kills, bold melee attacks' },
    { name: 'fortress', prompt: 'defensive patient fortress, hug cover, maximize survival and hp remaining' },
    { name: 'flanker', prompt: 'creative mobile flanker, unpredictable movement, high variety and clever angles' },
  ];
  if (customPrompt) prompts.push({ name: 'custom', prompt: customPrompt });

  let curSpec = leagueRes.bestSpec;
  const personalities = [];
  for (let i = 0; i < prompts.length; i++) {
    const p = prompts[i];
    const pRes = createBotFromText({
      baseSpec: curSpec,
      prompt: p.prompt,
      chipName: p.name,
      metricMap: TACTICS_METRIC_MAP,
      generations: quick ? 4 : 6,
      popSize: quick ? 4 : 6,
      sigma: 22.0,
      lr: 14.0,
      seed: 600 + i * 53,
      wasmModule,
      logger,
      evaluateEpisode: (candSpec, evalSeed, cName, dials) => (
        evalTactics({ spec: candSpec, chip: cName, dials, episodes: quick ? 4 : 8, seed: evalSeed, wasmModule })
      ),
    });
    curSpec = pRes.spec;
    const pCheck = evalTactics({ spec: curSpec, chip: p.name, dials: pRes.profile.dials, episodes: quick ? 8 : 16, seed: 4200, wasmModule });
    personalities.push({
      name: p.name,
      prompt: p.prompt,
      chipBytes: pRes.chipBytes,
      traits: pRes.profile.traits,
      matchedKeywords: pRes.profile.matchedKeywords,
      dials: pRes.profile.dials,
      embeddingI8: pRes.profile.embeddingI8,
      metrics: pCheck.metrics,
    });
  }

  // Integration dial sweeps (searchK 1/2/3-sample lookahead & temperature)
  const searchKSweep = [1, 2, 3].map((searchK) => {
    const t0 = performance.now();
    const r = evalTactics({ spec: leagueRes.bestSpec, dials: { searchK, temperature: 0.15 }, episodes: quick ? 6 : 12, seed: 4200, wasmModule });
    const ms = performance.now() - t0;
    return {
      searchK,
      forwardPasses: r.forwardPasses,
      usPerDecision: Number(((ms * 1000) / Math.max(1, r.forwardPasses)).toFixed(1)),
      ...r.metrics,
    };
  });
  const tempSweep = [0.05, 0.3, 0.8].map((temperature) => {
    const r = evalTactics({ spec: leagueRes.bestSpec, dials: { temperature }, episodes: quick ? 6 : 12, seed: 4200, wasmModule });
    return { temperature, ...r.metrics };
  });

  const finalBytes = packModel(curSpec);
  logger.saveCheckpoint('tactics-small-i8-league.mbot', finalBytes);
  logger.saveCheckpoint('latest.mbot', finalBytes);

  const evalData = {
    game: 'tactics',
    gameLabel: 'Micro Grid-Tactics',
    comparison: [
      { label: 'Static Balanced', kind: 'static', wireBytes: 0, gzBytes: 0, metrics: staticBal.metrics },
      { label: 'Static Rusher', kind: 'static', wireBytes: 0, gzBytes: 0, metrics: staticRush.metrics },
      { label: 'BC+RL+League Base', kind: 'base', wireBytes: finalBytes.length, gzBytes: gzLen(finalBytes), humanAcc: Number((postHumanAcc * 100).toFixed(1)), metrics: postEval.metrics },
      ...personalities.map((p) => ({
        label: `Chip: ${p.name}`,
        kind: 'personality',
        prompt: p.prompt,
        chipBytes: p.chipBytes,
        traits: p.traits,
        embeddingI8: p.embeddingI8,
        dials: p.dials,
        metrics: p.metrics,
      })),
    ],
    scaling: scalingRows,
    league: {
      bestElo: leagueRes.bestElo,
      finalElo: leagueRes.finalElo,
      pool: leagueRes.pool,
      eloHistory: leagueRes.eloHistory,
    },
    dialSweeps: {
      searchK: searchKSweep,
      temperature: tempSweep,
    },
  };

  const summary = {
    staticWinRate: staticBal.metrics.winRate,
    leagueWinRate: postEval.metrics.winRate,
    bestElo: leagueRes.bestElo,
    humanAlignPct: Number((postHumanAcc * 100).toFixed(1)),
  };
  logger.finish({ summary, evalData, metaPatch: { wireBytes: finalBytes.length, gzBytes: gzLen(finalBytes) } });
  console.log(`  Static=${staticBal.metrics.winRate}% win | League=${postEval.metrics.winRate}% win (Elo ${leagueRes.bestElo}) | Personalities=${personalities.map((p) => `${p.name}:${p.metrics.damageDealt}dmg`).join(', ')}`);
  return { id: logger.id, summary, evalData };
}

// ---------------------------------------------------------------------------
// 3. BULLET DODGE & COLLECT (4 architectures + 6 sizes + Iso-Byte Int8 vs 1.58b)
// ---------------------------------------------------------------------------
function runDodgeSuite({ outDir, wasmModule, scalarModule, quick, customPrompt }) {
  console.log('\n[Bullet Dodge & Collect] Running 4 architectures, 6 sizes, Iso-Byte Int8 vs 1.58b & Text Personalities...');
  const rawStates = collectDodgeHumanStates({ count: quick ? 160 : 320, seed: 3101 });
  const split = Math.floor(rawStates.length * 0.78);
  const rawTrain = rawStates.slice(0, split);
  const rawVal = rawStates.slice(split);

  const staticBase = evalDodge({ staticBot: true, episodes: quick ? 4 : 8, seed: 8100 });
  const sampleSt = createDodgeState(77);

  const makeBenchInput = (archType) => (m) => {
    const enc = encodeDodgeObs(sampleSt, archType);
    return {
      inputs: enc.inputs,
      entityCount: enc.entityCount,
      extraWrites: enc.extraWrites.map((ew) => ({ off: m[ew.offKey], data: ew.data })),
    };
  };

  // A. Architecture comparison (all 4 model types at size='small', Int8)
  const archCompare = [];
  for (const archType of DODGE_ARCH_TYPES) {
    const spec = buildDodgeModel({ archType, size: 'small', quant: 'i8', seed: 42 });
    const trainSet = bindDodgeDataset(rawTrain, spec);
    const valSet = bindDodgeDataset(rawVal, spec);
    const bc = trainBC({
      baseSpec: spec, dataset: trainSet, valDataset: valSet,
      epochs: quick ? 6 : 12, batchSize: 24, lr: 0.015, wasmModule, seed: 42,
    });
    const ev = evalDodge({ spec: bc.bestSpec, episodes: quick ? 4 : 8, seed: 8100, wasmModule });
    const lat = benchLatency(bc.bestSpec, wasmModule, scalarModule, makeBenchInput(archType), 120);
    archCompare.push({
      archType,
      label: archType,
      quant: 'i8',
      ...lat,
      valAcc: Number(((bc.bestMetrics.acc ?? 0) * 100).toFixed(1)),
      quantGap: bc.bestMetrics.quantGap ?? 0,
      score: ev.metrics.score,
      survivalPct: ev.metrics.survivalPct,
      orbsCollected: ev.metrics.orbsCollected,
      hitsTaken: ev.metrics.hitsTaken,
    });
  }

  // B. True Iso-Byte (size-matched) Int8 vs 1.58-bit Ternary comparison on flat-mlp (cleanest pure dense byte matching!)
  const budgets = quick ? [1500, 3500] : [1500, 3500, 7500, 15000];
  const isoByte = [];
  for (const targetBytes of budgets) {
    const pair = buildDodgeIsoBytePair({ targetBytes, archType: 'flat-mlp', depth: 2, seed: 42 });
    const row = { targetBytes, paramMultiplier: pair.paramMultiplier, wireRatio: pair.wireRatio };
    for (const qKey of ['int8', 'ternary']) {
      const entry = pair[qKey];
      const trainSet = bindDodgeDataset(rawTrain, entry.spec);
      const valSet = bindDodgeDataset(rawVal, entry.spec);
      const bc = trainBC({
        baseSpec: entry.spec, dataset: trainSet, valDataset: valSet,
        epochs: quick ? 6 : 12, batchSize: 24,
        lr: qKey === 'ternary' ? 0.02 : 0.015,
        wasmModule, seed: 42,
      });
      const ev = evalDodge({ spec: bc.bestSpec, episodes: quick ? 4 : 8, seed: 8100, wasmModule });
      const lat = benchLatency(bc.bestSpec, wasmModule, scalarModule, makeBenchInput('flat-mlp'), 120);
      row[qKey] = {
        hidden: entry.hidden,
        wireBytes: lat.wireBytes,
        gzBytes: lat.gzBytes,
        arenaBytes: lat.arenaBytes,
        params: lat.params,
        macs: lat.macs,
        usSimd: lat.usSimd,
        usScalar: lat.usScalar,
        usJs: lat.usJs,
        valAcc: Number(((bc.bestMetrics.acc ?? 0) * 100).toFixed(1)),
        quantGap: bc.bestMetrics.quantGap ?? 0,
        sparsity: Number(((bc.bestMetrics.sparsity ?? 0) * 100).toFixed(1)),
        score: ev.metrics.score,
        survivalPct: ev.metrics.survivalPct,
        orbsCollected: ev.metrics.orbsCollected,
      };
    }
    isoByte.push(row);
  }

  // C. Full 6-size scaling ladder (nano -> xl) on hybrid-polar-set
  const scalingRows = [];
  const sizes = quick ? ['nano', 'tiny', 'small'] : ['nano', 'tiny', 'small', 'mid', 'large', 'xl'];
  for (const size of sizes) {
    for (const quant of ['i8', 'ternary']) {
      const spec = buildDodgeModel({ archType: 'hybrid-polar-set', size, quant, seed: 42 });
      const trainSet = bindDodgeDataset(rawTrain, spec);
      const valSet = bindDodgeDataset(rawVal, spec);
      const isBig = size === 'large' || size === 'xl';
      const bc = trainBC({
        baseSpec: spec, dataset: trainSet, valDataset: valSet,
        epochs: quick ? 4 : (isBig ? 5 : 8), batchSize: 32,
        lr: quant === 'ternary' ? 0.02 : 0.014,
        wasmModule, seed: 42,
      });
      const ev = evalDodge({ spec: bc.bestSpec, episodes: quick ? 3 : (isBig ? 4 : 6), seed: 8100, wasmModule });
      const lat = benchLatency(bc.bestSpec, wasmModule, scalarModule, makeBenchInput('hybrid-polar-set'), 100);
      scalingRows.push({
        label: `${size} ${quant === 'ternary' ? '1.58b' : 'Int8'}`,
        size,
        quant,
        ...lat,
        valAcc: Number(((bc.bestMetrics.acc ?? 0) * 100).toFixed(1)),
        score: ev.metrics.score,
        survivalPct: ev.metrics.survivalPct,
      });
    }
  }

  // D. Main logged run: hybrid-polar-set small Int8 -> BC + ES Alignment + 3 Text Personalities
  const baseSpec = buildDodgeModel({ archType: 'hybrid-polar-set', size: 'small', quant: 'i8', seed: 303 });
  const trainSet = bindDodgeDataset(rawTrain, baseSpec);
  const valSet = bindDodgeDataset(rawVal, baseSpec);
  const initBytes = packModel(baseSpec);
  const initBot = MicroBot.load(baseSpec, { wasmModule });

  const logger = createRunLogger({
    dir: outDir,
    runId: quick ? 'dodge-quick-demo' : 'bullet-dodge-full',
    meta: {
      game: 'dodge',
      gameLabel: 'Bullet Dodge & Collect',
      stage: 'bc+align+personalities',
      title: quick ? 'Bullet Dodge Quick Run' : 'Bullet Dodge (Hybrid Polar+Set + Iso-Byte + 4 Archs)',
      modelName: 'dodge-hybrid-small-i8',
      arch: 'hybrid-polar-set',
      quant: 'i8',
      size: 'small',
      params: initBot.stats().paramCount,
      wireBytes: initBytes.length,
      gzBytes: gzLen(initBytes),
      arenaBytes: initBot.stats().arenaUsedBytes,
      macsPerForward: estimateGraphMacs(baseSpec),
      backend: initBot.backend,
      metricDefs: DODGE_METRIC_DEFS,
      config: { quick, humanSamples: rawStates.length, archs: DODGE_ARCH_TYPES, isoBudgets: budgets },
    },
  });

  const aligned = alignWithHumanData({
    baseSpec, humanDataset: trainSet, valDataset: valSet,
    bcEpochs: quick ? 8 : 14, bcLr: 0.015,
    esGenerations: quick ? 3 : 6, esPopSize: quick ? 4 : 6, esSigma: 0.07, esLr: 0.04,
    humanWeight: 20, wasmModule, seed: 303, logger,
    evaluate: (spec, evalSeed) => evalDodge({ spec, episodes: quick ? 3 : 5, seed: evalSeed, wasmModule }),
  });
  const alignedEval = evalDodge({ spec: aligned.bestSpec, episodes: quick ? 4 : 8, seed: 8100, wasmModule });
  const alignedBot = MicroBot.load(aligned.bestSpec, { wasmModule });
  const alignedHumanAcc = evaluateDataset(alignedBot, valSet).acc;

  const prompts = [
    { name: 'ghost-survivor', prompt: 'patient defensive survivor, avoid hits, zero crashes, clean safe dodging' },
    { name: 'orb-hunter', prompt: 'aggressive greedy collector, fast speed, push orbs and score' },
    { name: 'daredevil', prompt: 'creative stylish reckless daredevil, unpredictable angles and bold close dodges' },
  ];
  if (customPrompt) prompts.push({ name: 'custom', prompt: customPrompt });

  let curSpec = aligned.bestSpec;
  const personalities = [];
  for (let i = 0; i < prompts.length; i++) {
    const p = prompts[i];
    const pRes = createBotFromText({
      baseSpec: curSpec, prompt: p.prompt, chipName: p.name, metricMap: DODGE_METRIC_MAP,
      generations: quick ? 3 : 6, popSize: quick ? 4 : 6, sigma: 10.0, lr: 7.0,
      seed: 410 + i * 67, wasmModule, logger,
      evaluateEpisode: (candSpec, evalSeed, cName, dials) => (
        evalDodge({ spec: candSpec, chip: cName, dials, episodes: quick ? 3 : 5, seed: evalSeed, wasmModule })
      ),
    });
    curSpec = pRes.spec;
    const pCheck = evalDodge({ spec: curSpec, chip: p.name, dials: pRes.profile.dials, episodes: quick ? 4 : 8, seed: 8100, wasmModule });
    personalities.push({
      name: p.name, prompt: p.prompt, chipBytes: pRes.chipBytes,
      traits: pRes.profile.traits, matchedKeywords: pRes.profile.matchedKeywords,
      dials: pRes.profile.dials, embeddingI8: pRes.profile.embeddingI8, metrics: pCheck.metrics,
    });
  }

  const finalBytes = packModel(curSpec);
  logger.saveCheckpoint('dodge-hybrid-small-i8-final.mbot', finalBytes);
  logger.saveCheckpoint('latest.mbot', finalBytes);

  const evalData = {
    game: 'dodge',
    gameLabel: 'Bullet Dodge & Collect',
    comparison: [
      { label: 'Static Potential-Field', kind: 'static', wireBytes: 0, gzBytes: 0, metrics: staticBase.metrics },
      { label: 'Hybrid Aligned (Int8)', kind: 'base', wireBytes: finalBytes.length, gzBytes: gzLen(finalBytes), humanAcc: Number((alignedHumanAcc * 100).toFixed(1)), metrics: alignedEval.metrics },
      ...personalities.map((p) => ({
        label: `Chip: ${p.name}`, kind: 'personality', prompt: p.prompt, chipBytes: p.chipBytes,
        traits: p.traits, embeddingI8: p.embeddingI8, dials: p.dials, metrics: p.metrics,
      })),
    ],
    archCompare,
    isoByte,
    scaling: scalingRows,
  };
  const summary = {
    staticScore: staticBase.metrics.score,
    alignedScore: alignedEval.metrics.score,
    humanAlignPct: Number((alignedHumanAcc * 100).toFixed(1)),
    isoBudgets: budgets.length,
    sizes: sizes.length,
  };
  logger.finish({ summary, evalData, metaPatch: { wireBytes: finalBytes.length, gzBytes: gzLen(finalBytes) } });
  console.log(`  Static=${staticBase.metrics.score} | Hybrid=${alignedEval.metrics.score} (acc=${summary.humanAlignPct}%) | IsoByte=${isoByte.map((r) => `${r.targetBytes}B:${r.int8.valAcc}%/${r.ternary.valAcc}%(${r.paramMultiplier}x)`).join(', ')}`);
  return { id: logger.id, summary, evalData };
}

// ---------------------------------------------------------------------------
// 4. DYNAMIC 3-LANE WAVE COMMANDER (3 archs + Iso-Byte + BC + RL/KL + Personalities)
// ---------------------------------------------------------------------------
function runWaveSuite({ outDir, wasmModule, scalarModule, quick, customPrompt }) {
  console.log('\n[Wave Commander] Running 3 architectures, Iso-Byte Int8 vs 1.58b, BC+RL/KL & Text Personalities...');
  const rawStates = collectWaveHumanStates({ count: quick ? 160 : 300, seed: 4101 });
  const split = Math.floor(rawStates.length * 0.78);
  const rawTrain = rawStates.slice(0, split);
  const rawVal = rawStates.slice(split);

  const staticBase = evalWave({ staticBot: true, episodes: quick ? 5 : 10, seed: 9400 });
  const sampleSt = createWaveState(88);

  const makeBenchInput = (archType) => (m) => {
    const enc = encodeWaveObs(sampleSt, archType);
    return {
      inputs: enc.inputs,
      entityCount: enc.entityCount,
      extraWrites: enc.extraWrites.map((ew) => ({ off: m[ew.offKey], data: ew.data })),
    };
  };

  // A. Architecture comparison (flat-mlp vs polar-conv vs set-pool)
  const archCompare = [];
  for (const archType of WAVE_ARCH_TYPES) {
    const spec = buildWaveModel({ archType, size: 'small', quant: 'i8', seed: 64 });
    const trainSet = bindWaveDataset(rawTrain, spec);
    const valSet = bindWaveDataset(rawVal, spec);
    const bc = trainBC({
      baseSpec: spec, dataset: trainSet, valDataset: valSet,
      epochs: quick ? 6 : 12, batchSize: 24, lr: 0.015, wasmModule, seed: 64,
    });
    const ev = evalWave({ spec: bc.bestSpec, episodes: quick ? 4 : 8, seed: 9400, wasmModule });
    const lat = benchLatency(bc.bestSpec, wasmModule, scalarModule, makeBenchInput(archType), 120);
    archCompare.push({
      archType, label: archType, quant: 'i8', ...lat,
      valAcc: Number(((bc.bestMetrics.acc ?? 0) * 100).toFixed(1)),
      quantGap: bc.bestMetrics.quantGap ?? 0,
      score: ev.metrics.score, survivalPct: ev.metrics.survivalPct, kills: ev.metrics.kills,
    });
  }

  // B. Iso-Byte Int8 vs 1.58-bit Ternary on flat-mlp (clean pure dense capacity comparison!)
  const budgets = quick ? [1500, 3500] : [1500, 3500, 9000];
  const isoByte = [];
  for (const targetBytes of budgets) {
    const pair = buildWaveIsoBytePair({ targetBytes, archType: 'flat-mlp', depth: 2, seed: 64 });
    const row = { targetBytes, paramMultiplier: pair.paramMultiplier, wireRatio: pair.wireRatio };
    for (const qKey of ['int8', 'ternary']) {
      const entry = pair[qKey];
      const trainSet = bindWaveDataset(rawTrain, entry.spec);
      const valSet = bindWaveDataset(rawVal, entry.spec);
      const bc = trainBC({
        baseSpec: entry.spec, dataset: trainSet, valDataset: valSet,
        epochs: quick ? 6 : 12, batchSize: 24,
        lr: qKey === 'ternary' ? 0.02 : 0.015,
        wasmModule, seed: 64,
      });
      const ev = evalWave({ spec: bc.bestSpec, episodes: quick ? 4 : 8, seed: 9400, wasmModule });
      const lat = benchLatency(bc.bestSpec, wasmModule, scalarModule, makeBenchInput('flat-mlp'), 120);
      row[qKey] = {
        hidden: entry.hidden, wireBytes: lat.wireBytes, gzBytes: lat.gzBytes, arenaBytes: lat.arenaBytes,
        params: lat.params, macs: lat.macs, usSimd: lat.usSimd, usScalar: lat.usScalar, usJs: lat.usJs,
        valAcc: Number(((bc.bestMetrics.acc ?? 0) * 100).toFixed(1)),
        quantGap: bc.bestMetrics.quantGap ?? 0,
        sparsity: Number(((bc.bestMetrics.sparsity ?? 0) * 100).toFixed(1)),
        score: ev.metrics.score, survivalPct: ev.metrics.survivalPct, kills: ev.metrics.kills,
      };
    }
    isoByte.push(row);
  }

  // C. Main logged run: set-pool small Int8 -> BC + RL/KL -> 3 Text Personalities
  const baseSpec = buildWaveModel({ archType: 'set-pool', size: 'small', quant: 'i8', seed: 404 });
  const trainSet = bindWaveDataset(rawTrain, baseSpec);
  const valSet = bindWaveDataset(rawVal, baseSpec);
  const initBytes = packModel(baseSpec);
  const initBot = MicroBot.load(baseSpec, { wasmModule });

  const logger = createRunLogger({
    dir: outDir,
    runId: quick ? 'waves-quick-demo' : 'wave-commander-full',
    meta: {
      game: 'waves',
      gameLabel: 'Dynamic Wave Commander',
      stage: 'bc+rl+personalities',
      title: quick ? 'Wave Commander Quick Run' : 'Wave Commander (Set-Pool + BC + RL/KL + Iso-Byte)',
      modelName: 'wave-setpool-small-i8',
      arch: 'set-pool',
      quant: 'i8',
      size: 'small',
      params: initBot.stats().paramCount,
      wireBytes: initBytes.length,
      gzBytes: gzLen(initBytes),
      arenaBytes: initBot.stats().arenaUsedBytes,
      macsPerForward: estimateGraphMacs(baseSpec),
      backend: initBot.backend,
      metricDefs: WAVE_METRIC_DEFS,
      config: { quick, humanSamples: rawStates.length, archs: WAVE_ARCH_TYPES, isoBudgets: budgets },
    },
  });

  const bcRes = trainBC({
    baseSpec, dataset: trainSet, valDataset: valSet,
    epochs: quick ? 8 : 14, lr: 0.015, wasmModule, seed: 404, stage: 'bc-human', logger,
  });
  const rlRes = trainRL({
    baseSpec: bcRes.bestSpec, refSpec: bcRes.bestSpec, klBeta: 0.08, entropyCoef: 0.02,
    updates: quick ? 4 : 8, episodesPerUpdate: quick ? 6 : 10, lr: 0.008,
    wasmModule, seed: 4040, stage: 'rl-kl-post', logger, collectRollout: collectWaveRollout,
  });
  const postEval = evalWave({ spec: rlRes.bestSpec, episodes: quick ? 5 : 10, seed: 9400, wasmModule });
  const postBot = MicroBot.load(rlRes.bestSpec, { wasmModule });
  const postHumanAcc = evaluateDataset(postBot, valSet).acc;

  const prompts = [
    { name: 'lane-nuker', prompt: 'aggressive offensive attacker, maximum kills and fast lane zaps' },
    { name: 'fortress-medic', prompt: 'defensive patient protector, maximize base hp and shield survival' },
    { name: 'eco-tactician', prompt: 'smart adaptive creative tactician, unpredictable combos and high variety' },
  ];
  if (customPrompt) prompts.push({ name: 'custom', prompt: customPrompt });

  let curSpec = rlRes.bestSpec;
  const personalities = [];
  for (let i = 0; i < prompts.length; i++) {
    const p = prompts[i];
    const pRes = createBotFromText({
      baseSpec: curSpec, prompt: p.prompt, chipName: p.name, metricMap: WAVE_METRIC_MAP,
      generations: quick ? 3 : 6, popSize: quick ? 4 : 6, sigma: 10.0, lr: 7.0,
      seed: 510 + i * 73, wasmModule, logger,
      evaluateEpisode: (candSpec, evalSeed, cName, dials) => (
        evalWave({ spec: candSpec, chip: cName, dials, episodes: quick ? 3 : 6, seed: evalSeed, wasmModule })
      ),
    });
    curSpec = pRes.spec;
    const pCheck = evalWave({ spec: curSpec, chip: p.name, dials: pRes.profile.dials, episodes: quick ? 5 : 10, seed: 9400, wasmModule });
    personalities.push({
      name: p.name, prompt: p.prompt, chipBytes: pRes.chipBytes,
      traits: pRes.profile.traits, matchedKeywords: pRes.profile.matchedKeywords,
      dials: pRes.profile.dials, embeddingI8: pRes.profile.embeddingI8, metrics: pCheck.metrics,
    });
  }

  const finalBytes = packModel(curSpec);
  logger.saveCheckpoint('wave-setpool-small-i8-final.mbot', finalBytes);
  logger.saveCheckpoint('latest.mbot', finalBytes);

  const evalData = {
    game: 'waves',
    gameLabel: 'Dynamic Wave Commander',
    comparison: [
      { label: 'Static Priority-Triage', kind: 'static', wireBytes: 0, gzBytes: 0, metrics: staticBase.metrics },
      { label: 'Set-Pool BC+RL Base', kind: 'base', wireBytes: finalBytes.length, gzBytes: gzLen(finalBytes), humanAcc: Number((postHumanAcc * 100).toFixed(1)), metrics: postEval.metrics },
      ...personalities.map((p) => ({
        label: `Chip: ${p.name}`, kind: 'personality', prompt: p.prompt, chipBytes: p.chipBytes,
        traits: p.traits, embeddingI8: p.embeddingI8, dials: p.dials, metrics: p.metrics,
      })),
    ],
    archCompare,
    isoByte,
    scaling: archCompare.map((a) => ({
      label: a.archType, size: 'small', quant: 'i8',
      wireBytes: a.wireBytes, gzBytes: a.gzBytes, arenaBytes: a.arenaBytes,
      params: a.params, usSimd: a.usSimd, usScalar: a.usScalar, usJs: a.usJs,
      valAcc: a.valAcc, score: a.score,
    })),
  };
  const summary = {
    staticScore: staticBase.metrics.score,
    alignedScore: postEval.metrics.score,
    humanAlignPct: Number((postHumanAcc * 100).toFixed(1)),
    isoBudgets: budgets.length,
  };
  logger.finish({ summary, evalData, metaPatch: { wireBytes: finalBytes.length, gzBytes: gzLen(finalBytes) } });
  console.log(`  Static=${staticBase.metrics.score} | BC+RL=${postEval.metrics.score} (acc=${summary.humanAlignPct}%) | IsoByte=${isoByte.map((r) => `${r.targetBytes}B:${r.int8.valAcc}%/${r.ternary.valAcc}%(${r.paramMultiplier}x)`).join(', ')}`);
  return { id: logger.id, summary, evalData };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (!['all', 'tactics', 'dodge', 'waves'].includes(args.game)) throw new Error('Choose all, tactics, dodge or waves');
  fs.mkdirSync(args.out, { recursive: true });
  const t0 = performance.now();

  const simdBytes = fs.readFileSync(path.join(DIST, 'microbot-simd.wasm'));
  const scalarBytes = fs.readFileSync(path.join(DIST, 'microbot-scalar.wasm'));
  const { wasmModule, backend } = await compileWasm(simdBytes, scalarBytes);
  const { wasmModule: scalarModule } = await compileWasm(null, scalarBytes, 'wasm-scalar');
  console.log(`[MicroBot Suite] backend=${backend} | quick=${args.quick} | out=${args.out}`);

  const results = {};
  if (args.game === 'all' || args.game === 'tactics') {
    results.tactics = runTacticsSuite({ outDir: args.out, wasmModule, scalarModule, quick: args.quick, customPrompt: args.prompt });
  }
  if (args.game === 'all' || args.game === 'dodge') {
    results.dodge = runDodgeSuite({ outDir: args.out, wasmModule, scalarModule, quick: args.quick, customPrompt: args.prompt });
  }
  if (args.game === 'all' || args.game === 'waves') {
    results.waves = runWaveSuite({ outDir: args.out, wasmModule, scalarModule, quick: args.quick, customPrompt: args.prompt });
  }

  console.log(`\n[Done] Completed in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
