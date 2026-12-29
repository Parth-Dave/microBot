// Complete end-to-end example of the MicroBot Generic Game-Agent Architecture:
//   1. State Firewall (allow whitelist + deny blacklist + enforced delayMs reaction lag)
//   2. Multi-Role Internal MicroBot Pipeline (Prediction regression net + Action net +
//      128 B live Memory net + Script guardrail + Game-mechanic 2-sample lookahead)
//   3. Learned Game-Agnostic Style Translator (z -> FiLM trained from the game's OWN metrics)
//      with zero-shot style steering & 50/50 blending at runtime — zero retraining!
//
// Run: node examples/pipeline-demo.mjs
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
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

// ---------------------------------------------------------------------------
// Toy game: "Cargo Skirmish" — pick a route (safe=0, balanced=1, risky=2)
// Hidden fields (never shown to the AI!): secretTrap, rngSeed, opponentPlan
// ---------------------------------------------------------------------------
const METRIC_DEFS = [
  {
    key: 'reward',
    label: 'Cargo Reward',
    desc: 'Points earned from risky fast deliveries',
    keywords: ['greedy', 'bold', 'rich', 'points', 'risky', 'fast'],
    higherIsBetter: true,
  },
  {
    key: 'safety',
    label: 'Hull Safety',
    desc: 'Remaining hull health after hazards',
    keywords: ['safe', 'careful', 'defensive', 'shield', 'protect', 'survive'],
    higherIsBetter: true,
  },
];

function makeSampleState(rng, tMs) {
  const threat = rng() * 2 - 1;       // -1 (clear) .. +1 (heavy ambush)
  const payload = rng() * 2 - 1;      // -1 (small) .. +1 (huge cargo)
  const hull = rng();                 // 0..1
  return {
    tickMs: tMs,
    self: { hull, fuel: rng(), pos: { x: rng() * 100, y: rng() * 100 } },
    sector: { threat, payload },
    // Hidden server-only fields that MUST be blocked by the State Firewall!
    secretTrap: rng() > 0.5,
    rngSeed: Math.floor(rng() * 1e6),
    opponent: { plannedAmbush: threat > 0.3, hiddenHand: [1, 2, 3] },
  };
}

function trueRiskScore(state) {
  // Ground truth hidden hazard risk used to train the Prediction regression net
  return Math.max(-1, Math.min(1, state.sector.threat * 0.75 + (1 - state.self.hull) * 0.45 - 0.15));
}

function simulateRoute(state, actionIdx) {
  const risk = Math.max(0, trueRiskScore(state) * 0.5 + 0.5);
  const cargo = state.sector.payload * 0.5 + 0.5;
  if (actionIdx === 0) return { reward: 2 + cargo * 2, safety: 95 - risk * 10 };       // safe route
  if (actionIdx === 1) return { reward: 5 + cargo * 4, safety: 78 - risk * 28 };       // balanced route
  return { reward: 9 + cargo * 7, safety: 52 - risk * 48 };                            // risky express route
}

function buildDemoDatasets(count = 240, seed = 42) {
  const rng = mulberry32(seed);
  const predSchema = createFeatureSchema({
    scalar: [
      { path: 'sector.threat', min: -1, max: 1 },
      { path: 'sector.payload', min: -1, max: 1 },
      { path: 'self.hull', min: 0, max: 1 },
    ],
    outputs: { type: 'continuous', names: ['predictedRisk'], scale: 64, ranges: [[-1, 1]] },
  });
  const actSchema = createFeatureSchema({
    scalar: [
      { path: 'sector.threat', min: -1, max: 1 },
      { path: 'sector.payload', min: -1, max: 1 },
      { path: 'self.hull', min: 0, max: 1 },
    ],
    outputs: { type: 'discrete', names: ['safe', 'balanced', 'risky'], scale: 16 },
  });

  const predData = [];
  const actData = [];
  const styleData = [];
  const epMetrics = [];

  for (let i = 0; i < count; i++) {
    const s = makeSampleState(rng, i * 100);
    const enc = actSchema.encode(s).namedInputs.scalar;
    const risk = trueRiskScore(s);
    predData.push({ inputs: enc, targetValues: [risk] });

    // Balanced baseline player prefers safe when risk is high, balanced otherwise
    const baseAction = risk > 0.25 ? 0 : (s.sector.payload > 0.35 && risk < -0.1 ? 2 : 1);
    actData.push({ inputs: enc, targetAction: baseAction });

    // Diverse player replays with different styles (for hindsight StyleTranslator learning!)
    const stylePick = i % 3; // 0=cautious, 1=balanced, 2=greedy
    const chosen = stylePick === 0 ? 0 : (stylePick === 2 ? 2 : baseAction);
    const m = simulateRoute(s, chosen);
    epMetrics.push(m);
    styleData.push({ inputs: enc, targetAction: chosen, metrics: m });
  }

  const norm = normalizeMetricStats(epMetrics, METRIC_DEFS);
  for (const row of styleData) row.styleZ = norm.encode(row.metrics);
  return { predSchema, actSchema, predData, actData, styleData, metricStats: norm.defs };
}

async function main() {
  const simdBytes = fs.readFileSync(path.join(DIST, 'microbot-simd.wasm'));
  const scalarBytes = fs.readFileSync(path.join(DIST, 'microbot-scalar.wasm'));
  const { wasmModule, backend } = await compileWasm(simdBytes, scalarBytes);
  console.log(`\n=== MicroBot Generic Game-Agent Demo (${backend}) ===`);

  const { predSchema, actSchema, predData, actData, styleData, metricStats } = buildDemoDatasets(260, 123);

  // 1. State Firewall audit (whitelist + deny-wins blacklist)
  const gate = createPerceptionGate({
    allow: ['self.hull', 'sector.*'],
    deny: ['secretTrap', 'rngSeed', 'opponent.**', 'self.fuel'],
    delayMs: 120,
    seed: 7,
  });
  const sampleRaw = makeSampleState(mulberry32(9), 0);
  const audit = gate.audit(sampleRaw);
  console.log(`\n[1] State Firewall Audit`);
  console.log(`    Total fields: ${audit.totalLeafFields} | Visible: ${audit.visibleLeafFields} | Blocked: ${audit.deniedPaths.length}`);
  console.log(`    Allowed: ${audit.allowedPaths.join(', ')}`);
  console.log(`    Blocked: ${audit.deniedPaths.join(', ')}`);

  // 2. Train a Prediction regression net (MSE) predicting continuous hazard risk
  const predSpecBase = buildQuickModel({
    name: 'risk-predictor', inputDim: 3, outputDim: 1, size: 'nano', quant: 'i8', seed: 11,
  });
  predSpecBase.meta.schema = predSchema.toJSON();
  const predTrain = trainBC({
    baseSpec: predSpecBase,
    dataset: predData.slice(0, 190),
    valDataset: predData.slice(190),
    lossType: 'mse',
    outputScale: 64,
    epochs: 30,
    batchSize: 20,
    lr: 0.025,
    wasmModule,
    seed: 11,
  });
  const predMbot = packModel(predTrain.bestSpec);
  console.log(`\n[2] Prediction Model (MSE regression, ${predMbot.length} B raw)`);
  console.log(`    MSE: ${predTrain.bestMetrics.loss} | MAE: ${predTrain.bestMetrics.mae} | R^2: ${predTrain.bestMetrics.r2}`);

  // 3. Train an Action net + LEARNED StyleTranslator (zero hardcoded game words!)
  const actSpecBase = buildQuickModel({
    name: 'route-action', inputDim: 3, outputDim: 3, size: 'tiny', quant: 'i8', seed: 22,
  });
  actSpecBase.meta.schema = actSchema.toJSON();
  const actTrain = trainBC({
    baseSpec: actSpecBase,
    dataset: actData.slice(0, 190),
    valDataset: actData.slice(190),
    lossType: 'ce',
    epochs: 22,
    batchSize: 20,
    lr: 0.02,
    wasmModule,
    seed: 22,
  });

  const styleTrain = trainStyleTranslator({
    baseSpec: actTrain.bestSpec,
    metricDefs: metricStats,
    mode: 'hindsight',
    dataset: styleData.slice(0, 190),
    epochs: 35,
    batchSize: 24,
    lr: 0.04,
    freezeBase: true,
    wasmModule,
    seed: 33,
  });
  const actPacked = packModel(styleTrain.spec);
  const actUnpacked = unpackModel(actPacked); // prove .mbot v1 round-trip keeps styleTranslator!

  // Zero-shot style control check (no retraining!)
  const evalStyle = (bot, _z, seed) => {
    const rng = mulberry32(seed);
    let rSum = 0; let sSum = 0;
    const n = 40;
    for (let i = 0; i < n; i++) {
      const st = makeSampleState(rng, i * 100);
      const enc = actSchema.encode(st).namedInputs;
      const out = actSchema.decode(bot.runNamed(enc));
      const m = simulateRoute(st, out.argmax);
      rSum += m.reward;
      sSum += m.safety;
    }
    return { metrics: { reward: rSum / n, safety: sSum / n } };
  };
  const zeroShot = evaluateZeroShotStyle({ spec: actUnpacked, evaluateEpisode: evalStyle, wasmModule });
  console.log(`\n[3] Learned StyleTranslator (${actPacked.length} B total .mbot incl. translator + schema)`);
  console.log(`    Zero-shot axes aligned: ${zeroShot.alignedAxes}/${zeroShot.totalAxes} | avgControlGain: ${zeroShot.avgControlGain}`);
  for (const a of zeroShot.axes) {
    console.log(`    - ${a.label}: z=-1 -> ${a.valNeg} | z=+1 -> ${a.valPos} (delta ${a.delta >= 0 ? '+' : ''}${a.delta})`);
  }

  // 4. Compose everything behind ONE frozen game-facing agent.act(rawState) contract!
  const predModel = MicroBot.load(predMbot, { wasmModule });
  const actModel = MicroBot.load(actUnpacked, { wasmModule });
  const memSpec = buildQuickModel({
    name: 'habit-memory', inputDim: 4, outputDim: 3, size: 'nano', quant: 'i8', fastHead: { inDim: 4, shift: 7 }, seed: 44,
  });
  const memModel = MicroBot.load(packModel(memSpec), { wasmModule });

  const agent = createPipelineAgent({
    perception: gate,
    models: {
      risk: createModelPort({ name: 'risk', model: predModel, role: 'prediction' }),
      policy: createModelPort({ name: 'policy', model: actModel, role: 'action' }),
      memory: createModelPort({ name: 'memory', model: memModel, role: 'memory' }),
    },
    layers: [
      createScriptLayer({
        name: 'hull-emergency-guard',
        role: 'guardrail',
        run: (view, { decision }) => {
          if (view.self?.hull < 0.15 && decision.action?.id === 'risky') {
            return { action: { id: 'safe', idx: 0 }, overriddenBy: 'hull-emergency-guard' };
          }
          return null;
        },
      }),
    ],
    // Game-specific mechanics stay cleanly in this adapter — never hardcoded inside MicroBot!
    mechanics: {
      proposeActions: () => [{ id: 'safe', idx: 0 }, { id: 'balanced', idx: 1 }, { id: 'risky', idx: 2 }],
      simulate: (view, cand, preds, prior) => {
        const predRisk = preds?.risk?.byName?.predictedRisk ?? 0;
        const safetyBonus = cand.idx === 0 ? Math.max(0, predRisk) * 18 : (cand.idx === 2 ? -Math.max(0, predRisk) * 18 : 0);
        return prior + safetyBonus;
      },
      extractLearning: ({ state, chosenIdx }) => ({
        featI8: new Int8Array([100, Math.round((state.sector?.threat ?? 0) * 100), 0, 0]),
        errI8: new Int8Array([chosenIdx === 0 ? 64 : -32, chosenIdx === 1 ? 64 : -32, chosenIdx === 2 ? 64 : -32]),
      }),
    },
    dials: { searchK: 2, temperature: 0.05, reactionMs: 120, repeatPenalty: 0, seed: 5 },
  });

  // Switch live styles from plain English using the GAME'S OWN metricDefs!
  const prompts = [
    'very safe careful defensive shield',
    'bold greedy risky fast cargo points',
  ];
  console.log(`\n[4] Frozen agent.act(rawState) with Live Style Switching (0 retraining)`);
  for (const p of prompts) {
    const { byKey } = promptToStyleVector(p, metricStats);
    agent.configure({ style: p });
    const rng = mulberry32(999);
    let rSum = 0; let sSum = 0;
    const picks = [0, 0, 0];
    for (let t = 0; t < 50; t++) {
      const st = makeSampleState(rng, t * 50);
      const res = agent.act(st, { timeMs: t * 50 });
      picks[res.action.idx] += 1;
      const m = simulateRoute(st, res.action.idx);
      rSum += m.reward;
      sSum += m.safety;
      agent.learn({ state: st, chosenIdx: res.action.idx });
    }
    console.log(`    "${p}" -> z=${JSON.stringify(byKey)}`);
    console.log(`      picks(safe/bal/risky)=${picks.join('/')} | reward=${(rSum / 50).toFixed(2)} | safety=${(sSum / 50).toFixed(1)}`);
  }

  const memToken = agent.saveMemory();
  console.log(`\n[5] Portable Memory Token: memory=${memToken.memory?.length ?? 0} chars | inspection ports=${agent.inspect().ports.length}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
