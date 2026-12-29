// Cooperative step-by-step continuation worker for MicroBot Studio.
// Supports Pause / Resume / Stop via control.json between every single step.
// Usage: node microbot/studio/trainer-worker.mjs --runs <dir> --run-id <id> --steps <N> [--stage es|bc|rl|league|personality] [--prompt "..."]
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import {
  compileWasm,
  createBotFromText,
  createRunLogger,
  evaluateDataset,
  MicroBot,
  packModel,
  trainBC,
  trainES,
  trainLeague,
  trainRL,
  unpackModel,
  waitWhilePaused,
  writeControl,
} from '../src/index.js';
import {
  bindTacticsDataset,
  collectTacticsHumanData,
  collectTacticsRollout,
  evalTactics,
  playTacticsMatch,
  TACTICS_STATIC_OPPONENTS,
} from '../examples/games/grid-tactics.mjs';
import {
  bindDodgeDataset,
  collectDodgeHumanStates,
  DODGE_METRIC_MAP,
  evalDodge,
} from '../examples/games/bullet-dodge.mjs';
import {
  bindWaveDataset,
  collectWaveHumanStates,
  collectWaveRollout,
  evalWave,
  WAVE_METRIC_MAP,
} from '../examples/games/wave-commander.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DIST = path.resolve(HERE, '../dist');

function parseArgs(argv) {
  const args = { runs: null, runId: null, steps: 10, stage: 'es', prompt: null };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--runs' && argv[i + 1]) args.runs = path.resolve(argv[++i]);
    else if (argv[i] === '--run-id' && argv[i + 1]) args.runId = argv[++i];
    else if (argv[i] === '--steps' && argv[i + 1]) args.steps = Math.max(1, Math.min(200, Number(argv[++i]) || 10));
    else if (argv[i] === '--stage' && argv[i + 1]) args.stage = argv[++i];
    else if (argv[i] === '--prompt' && argv[i + 1]) args.prompt = argv[++i];
  }
  return args;
}

const gzLen = (bytes) => zlib.gzipSync(bytes, { level: 9 }).length;

function loadCheckpoint(runDir) {
  const cpDir = path.join(runDir, 'checkpoints');
  const latest = path.join(cpDir, 'latest.mbot');
  if (fs.existsSync(latest)) return unpackModel(fs.readFileSync(latest));
  if (fs.existsSync(cpDir)) {
    const files = fs.readdirSync(cpDir).filter((f) => f.endsWith('.mbot'));
    if (files.length) return unpackModel(fs.readFileSync(path.join(cpDir, files[0])));
  }
  throw new Error(`No .mbot checkpoint found in ${cpDir}`);
}

function makeGameHarness(game, spec, wasmModule) {
  if (game === 'tactics') {
    const ds = bindTacticsDataset(collectTacticsHumanData({ count: 140, seed: 2002 }), spec.meta.scalarOff);
    return {
      dataset: ds,
      evalFn: (s, seed, chip, dials) => evalTactics({ spec: s, chip, dials, episodes: 6, seed, wasmModule }),
      rolloutFn: (bot, seed, chip) => collectTacticsRollout(bot, seed, chip, 'balanced'),
      matchFn: (s, opp, seed) => playTacticsMatch(s, opp, seed, { wasmModule }),
      staticOpps: TACTICS_STATIC_OPPONENTS,
      metricMap: { base: { winRate: 25, score: 0.2 }, traits: { aggression: { damageDealt: 3, turns: -6 }, caution: { coverUsage: 3.5, hpRemaining: 3 } } },
    };
  }
  if (game === 'dodge') {
    const ds = bindDodgeDataset(collectDodgeHumanStates({ count: 160, seed: 3101 }), spec);
    return {
      dataset: ds,
      evalFn: (s, seed, chip, dials) => evalDodge({ spec: s, chip, dials, episodes: 4, seed, wasmModule }),
      metricMap: DODGE_METRIC_MAP,
    };
  }
  if (game === 'waves') {
    const ds = bindWaveDataset(collectWaveHumanStates({ count: 160, seed: 4101 }), spec);
    return {
      dataset: ds,
      evalFn: (s, seed, chip, dials) => evalWave({ spec: s, chip, dials, episodes: 5, seed, wasmModule }),
      rolloutFn: collectWaveRollout,
      metricMap: WAVE_METRIC_MAP,
    };
  }
  throw new Error(`Unsupported game '${game}'`);
}

function updateEvalJson(runDir, curSpec, game, harness, wasmModule) {
  const evalFile = path.join(runDir, 'eval.json');
  let evData = {};
  if (fs.existsSync(evalFile)) {
    try { evData = JSON.parse(fs.readFileSync(evalFile, 'utf8')); } catch { evData = {}; }
  }
  const latestEval = harness.evalFn(curSpec, 900, undefined, {});
  const humanAcc = harness.dataset
    ? Number((evaluateDataset(MicroBot.load(curSpec, { wasmModule }), harness.dataset.slice(0, 60)).acc * 100).toFixed(1))
    : undefined;
  const packed = packModel(curSpec);
  if (Array.isArray(evData.comparison)) {
    const baseIdx = evData.comparison.findIndex((c) => c.kind === 'base');
    if (baseIdx >= 0) {
      evData.comparison[baseIdx] = {
        ...evData.comparison[baseIdx],
        wireBytes: packed.length,
        gzBytes: gzLen(packed),
        ...(humanAcc !== undefined ? { humanAcc } : {}),
        metrics: latestEval.metrics,
      };
    }
  }
  fs.writeFileSync(evalFile, JSON.stringify(evData, null, 2) + '\n', 'utf8');
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (!args.runs || !args.runId) throw new Error('Requires --runs and --run-id');
  const runDir = path.join(args.runs, args.runId);
  const runFile = path.join(runDir, 'run.json');
  if (!fs.existsSync(runFile)) throw new Error(`Run not found: ${runDir}`);

  const runMeta = JSON.parse(fs.readFileSync(runFile, 'utf8'));
  const simdBytes = fs.readFileSync(path.join(DIST, 'microbot-simd.wasm'));
  const scalarBytes = fs.readFileSync(path.join(DIST, 'microbot-scalar.wasm'));
  const { wasmModule } = await compileWasm(simdBytes, scalarBytes);

  writeControl(runDir, 'running');
  const logger = createRunLogger({ dir: args.runs, runId: args.runId, resume: true });
  let curSpec = loadCheckpoint(runDir);
  const harness = makeGameHarness(runMeta.game, curSpec, wasmModule);
  const stepBaseSeed = Date.now() & 0xfffffff;
  let stopped = false;

  for (let s = 1; s <= args.steps; s++) {
    const ctrl = await waitWhilePaused(runDir, logger);
    if (ctrl === 'stop') {
      stopped = true;
      break;
    }

    const stepOffset = logger.getLastStep();
    const seed = stepBaseSeed + s * 997;

    if (args.stage === 'bc' && harness.dataset) {
      const res = trainBC({
        baseSpec: curSpec,
        dataset: harness.dataset,
        epochs: 1,
        batchSize: 24,
        lr: 0.01,
        wasmModule,
        seed,
        stage: 'cont-bc',
        logger,
      });
      curSpec = res.bestSpec;
    } else if (args.stage === 'rl' && harness.rolloutFn) {
      const res = trainRL({
        baseSpec: curSpec,
        refSpec: curSpec,
        klBeta: 0.06,
        updates: 1,
        episodesPerUpdate: 6,
        lr: 0.008,
        wasmModule,
        seed,
        stage: 'cont-rl',
        logger,
        collectRollout: harness.rolloutFn,
      });
      curSpec = res.bestSpec;
    } else if (args.stage === 'league' && harness.matchFn) {
      const res = trainLeague({
        baseSpec: curSpec,
        staticOpponents: harness.staticOpps,
        rounds: 1,
        matchesPerPair: 4,
        postTrain: 'es',
        postTrainOpts: { generations: 1, popSize: 4, matchesPerOpp: 2 },
        wasmModule,
        seed,
        logger,
        playMatch: harness.matchFn,
      });
      curSpec = res.bestSpec;
    } else if (args.stage === 'personality') {
      const prompt = args.prompt || 'balanced adaptive skilled player';
      const pRes = createBotFromText({
        baseSpec: curSpec,
        prompt,
        chipName: 'custom',
        metricMap: harness.metricMap,
        generations: 1,
        popSize: 4,
        sigma: 16.0,
        lr: 10.0,
        seed,
        wasmModule,
        logger,
        evaluateEpisode: (candSpec, evalSeed, cName, dials) => harness.evalFn(candSpec, evalSeed, cName, dials),
      });
      curSpec = pRes.spec;
    } else {
      const res = trainES({
        baseSpec: curSpec,
        generations: 1,
        popSize: 4,
        sigma: 0.08,
        lr: 0.05,
        seed,
        stepOffset,
        stage: 'cont-es',
        logger,
        backend: wasmModule ? 'wasm-simd' : 'js',
        evaluate: (candSpec, evalSeed) => harness.evalFn(candSpec, evalSeed, undefined, {}),
      });
      curSpec = res.bestSpec;
    }

    if (s % 2 === 0 || s === args.steps) {
      logger.saveCheckpoint('latest.mbot', packModel(curSpec));
    }
  }

  const finalBytes = packModel(curSpec);
  logger.saveCheckpoint('latest.mbot', finalBytes);
  updateEvalJson(runDir, curSpec, runMeta.game, harness, wasmModule);
  writeControl(runDir, 'running');
  logger.finish({
    status: stopped ? 'stopped' : 'completed',
    metaPatch: { wireBytes: finalBytes.length, gzBytes: gzLen(finalBytes) },
  });
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
