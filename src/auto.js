// Search for a small policy using the game's own simulator and scoring rules.
import { checkRotationSensitivity, checkScenarioAssertions } from './checks.js';
import { buildQuickModel, estimateGraphMacs } from './graph.js';
import { ACT_HARDTANH, OP_FILM, packModel } from './pack.js';
import { MicroBot } from './runtime.js';
import { defineStateSchema } from './schema.js';
import { textToFilmInit } from './text-align.js';
import { trainES, trainPersonality } from './train-es.js';
import { trainPPO } from './train-rl.js';

const nowMs = () => (globalThis.performance?.now ? globalThis.performance.now() : Date.now());

let cachedZlib = null;
async function estimateGzBytes(bytes) {
  if (cachedZlib === null) {
    try {
      const m = await import('node:zlib');
      cachedZlib = m.gzipSync ?? false;
    } catch {
      cachedZlib = false;
    }
  }
  if (cachedZlib) return cachedZlib(bytes, { level: 9 }).length;
  // Rough browser-side gzip fallback estimate
  return Math.round(bytes.length * 0.84);
}

async function tryLoadBundledWasm() {
  try {
    const fs = await import('node:fs/promises');
    const [simdBytes, scalarBytes] = await Promise.all([
      fs.readFile(new URL('../dist/microbot-simd.wasm', import.meta.url)),
      fs.readFile(new URL('../dist/microbot-scalar.wasm', import.meta.url)),
    ]);
    return { wasmSimdBytes: simdBytes, wasmScalarBytes: scalarBytes };
  } catch {
    return null;
  }
}

function normalizeGoals(goals) {
  if (!goals) return [];
  if (Array.isArray(goals)) {
    return goals.map((g) => ({
      metric: g.metric,
      target: g.target ?? 'max',
      weight: Number.isFinite(g.weight) ? g.weight : 1,
      scale: Number.isFinite(g.scale) && g.scale > 0 ? g.scale : 1,
    }));
  }
  if (typeof goals === 'object') {
    return Object.entries(goals).map(([metric, target]) => ({
      metric,
      target,
      weight: 1,
      scale: 1,
    }));
  }
  return [];
}

/**
 * Score a simulation metrics dictionary against declarative optimization goals.
 * Supports `{ metric, target: 'max' | 'min' | number, weight, scale }` or `{ winRate: 'max' }`.
 */
export function scoreGoals(metrics = {}, goals = []) {
  const list = normalizeGoals(goals);
  let total = 0;
  const breakdown = {};
  for (const g of list) {
    const raw = Number(metrics?.[g.metric]);
    if (!Number.isFinite(raw)) {
      breakdown[g.metric] = 0;
      continue;
    }
    let term = 0;
    if (g.target === 'max') term = g.weight * (raw / g.scale);
    else if (g.target === 'min') term = -g.weight * (raw / g.scale);
    else if (typeof g.target === 'number') term = -g.weight * (Math.abs(raw - g.target) / g.scale);
    total += term;
    breakdown[g.metric] = Number(term.toFixed(4));
  }
  return { total: Number(total.toFixed(4)), breakdown };
}

function extractFieldSpecs(schemaOrFields) {
  if (!schemaOrFields) return null;
  if (Array.isArray(schemaOrFields)) return schemaOrFields;
  if (typeof schemaOrFields.toJSON === 'function') {
    const j = schemaOrFields.toJSON();
    return Array.isArray(j?.fields) ? j.fields : null;
  }
  return null;
}

function buildSchemaIfNeeded(schemaOrFields) {
  if (!schemaOrFields) return null;
  if (typeof schemaOrFields.pack === 'function') return schemaOrFields;
  if (Array.isArray(schemaOrFields)) return defineStateSchema(schemaOrFields);
  return null;
}

/**
 * Audit and prune dead/constant input features by probing `simulate` on a few seeds.
 * `simulate` may collect raw states via `ctx.recordState(rawState)`, or return `states: [...]`
 * or `steps: [{ inputs }]`.
 */
export function selectFeatures({
  inputs = {},
  outputDim = 4,
  simulate = null,
  probeSeeds = [101, 202, 303],
  minStd = 1e-3,
  maxSatPct = 98,
  wasmModule = null,
} = {}) {
  const fieldSpecs = extractFieldSpecs(inputs.schema);
  const fullSchema = buildSchemaIfNeeded(inputs.schema);
  if (!fullSchema || !fieldSpecs || !simulate) {
    return {
      schema: fullSchema,
      keptFields: fieldSpecs ?? [],
      prunedFields: [],
      stats: [],
      report: 'No declarative StateSchema provided; skipped feature pruning.',
    };
  }

  const samples = [];
  const dummySpec = buildQuickModel({
    name: 'feature-probe',
    inputDim: fullSchema.dim,
    outputDim,
    size: 'nano',
    polar: inputs.polar ?? null,
    entities: inputs.entities ?? null,
    hiddenAct: ACT_HARDTANH,
  });
  const dummyBot = MicroBot.load(dummySpec, { wasmModule });

  for (const seed of probeSeeds) {
    const recorded = [];
    const res = simulate(dummyBot, seed, {
      schema: fullSchema,
      probe: true,
      recordState: (st) => {
        if (st && typeof st === 'object') recorded.push(fullSchema.pack(st));
      },
    });
    if (recorded.length > 0) {
      samples.push(...recorded);
    } else if (Array.isArray(res?.states) && res.states.length > 0) {
      for (const st of res.states) samples.push(fullSchema.pack(st));
    } else if (Array.isArray(res?.steps) && res.steps.length > 0) {
      for (const step of res.steps) {
        if (step?.inputs && step.inputs.length >= fullSchema.dim) {
          samples.push(step.inputs.subarray(0, fullSchema.dim));
        } else if (step?.rawState) {
          samples.push(fullSchema.pack(step.rawState));
        }
      }
    }
  }

  if (samples.length < 2) {
    return {
      schema: fullSchema,
      keptFields: fieldSpecs,
      prunedFields: [],
      stats: [],
      report: `Insufficient probe samples (${samples.length}) to prune features; kept all ${fieldSpecs.length} fields.`,
    };
  }

  // Compute per-slot statistics across recorded Int8 vectors
  const dim = fullSchema.dim;
  const n = samples.length;
  const slotStats = [];
  for (let d = 0; d < dim; d += 1) {
    let sum = 0;
    let mn = Infinity;
    let mx = -Infinity;
    let sat = 0;
    for (let i = 0; i < n; i += 1) {
      const v = samples[i][d] ?? 0;
      sum += v;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
      if (Math.abs(v) >= 127) sat += 1;
    }
    const mean = sum / n;
    let varSum = 0;
    for (let i = 0; i < n; i += 1) {
      const dv = (samples[i][d] ?? 0) - mean;
      varSum += dv * dv;
    }
    const std = Math.sqrt(varSum / n) / 127;
    slotStats.push({
      name: fullSchema.names[d],
      mean: Number((mean / 127).toFixed(4)),
      std: Number(std.toFixed(4)),
      min: mn,
      max: mx,
      saturationPct: Number(((sat / n) * 100).toFixed(1)),
    });
  }

  // Map slots back to original field specs so multi-slot fields (oneHot/vector) stay atomic
  const keptFields = [];
  const prunedFields = [];
  const stats = [];
  let cursor = 0;
  for (const field of fieldSpecs) {
    const slotCount = field.type === 'oneHot'
      ? (field.values?.length ?? 1)
      : field.type === 'vector'
        ? (field.length ?? 1)
        : 1;
    const slice = slotStats.slice(cursor, cursor + slotCount);
    cursor += slotCount;
    const maxStd = Math.max(0, ...slice.map((s) => s.std));
    const maxSat = Math.max(0, ...slice.map((s) => s.saturationPct));
    const name = field.name ?? field.path;
    let status = 'kept';
    if (maxStd < minStd) status = 'pruned_constant';
    else if (maxSat >= maxSatPct) status = 'warn_saturated';
    stats.push({ name, slots: slotCount, maxStd: Number(maxStd.toFixed(4)), maxSatPct: Number(maxSat.toFixed(1)), status });
    if (status === 'pruned_constant') prunedFields.push(field);
    else keptFields.push(field);
  }

  // Safety guard: never prune everything
  if (keptFields.length === 0) {
    return {
      schema: fullSchema,
      keptFields: fieldSpecs,
      prunedFields: [],
      stats: stats.map((s) => ({ ...s, status: 'kept' })),
      report: `All ${fieldSpecs.length} fields appeared constant in probe; kept all fields as fallback.`,
    };
  }

  const prunedSchema = prunedFields.length > 0 ? defineStateSchema(keptFields) : fullSchema;
  const report = prunedFields.length > 0
    ? `Pruned ${prunedFields.length}/${fieldSpecs.length} dead field(s) (${prunedFields.map((f) => f.name ?? f.path).join(', ')}); ${prunedSchema.dim} active input dims (hash=${prunedSchema.hash}).`
    : `Kept all ${fieldSpecs.length} fields (${prunedSchema.dim} dims, hash=${prunedSchema.hash}); ${stats.filter((s) => s.status === 'warn_saturated').length} saturated warning(s).`;
  return { schema: prunedSchema, keptFields, prunedFields, stats, report };
}

/**
 * Automatically propose and size-measure a focused set of candidate MicroBot architectures
 * scaled to the game's actual I/O complexity and byte budget.
 */
export async function recommendArchitectures({
  inputDim = 8,
  outputDim = 4,
  polar = null,
  entities = null,
  hasPersonalities = false,
  multiStep = false,
  fastHead = false,
  budget = {},
  seed = 42,
} = {}) {
  const ioComplexity = inputDim
    + outputDim
    + (polar ? polar.rays * polar.channels : 0)
    + (entities ? entities.maxItems * entities.dIn : 0);

  let tier;
  if (ioComplexity <= 16) tier = { compact: [16], balanced: [24, 16], capacity: [32, 24], convOut: 4, setOut: 6 };
  else if (ioComplexity <= 48) tier = { compact: [24, 24], balanced: [32, 32], capacity: [48, 32], convOut: 6, setOut: 8 };
  else if (ioComplexity <= 110) tier = { compact: [32, 32], balanced: [48, 48], capacity: [64, 48], convOut: 8, setOut: 12 };
  else tier = { compact: [48, 48], balanced: [64, 64], capacity: [96, 64], convOut: 12, setOut: 16 };

  const polarBase = polar ? { ...polar, cOut: polar.cOut ?? tier.convOut } : null;
  const entBase = entities ? { ...entities, dOut: entities.dOut ?? tier.setOut } : null;

  const blueprints = [
    { id: 'micro-i8', hidden: [8], quant: 'i8', recurrent: false, polar: polarBase },
    { id: 'micro-ternary', hidden: [8], quant: 'ternary', recurrent: false, polar: polarBase },
    { id: 'compact-i8', hidden: tier.compact, quant: 'i8', residual: tier.compact.length >= 2, recurrent: false, polar: polarBase },
    { id: 'balanced-i8', hidden: tier.balanced, quant: 'i8', residual: tier.balanced.length >= 2, recurrent: false, polar: polarBase },
    { id: 'balanced-ternary', hidden: tier.balanced, quant: 'ternary', residual: tier.balanced.length >= 2, recurrent: false, polar: polarBase },
    ...(multiStep ? [{ id: 'balanced-ema-i8', hidden: tier.balanced, quant: 'i8', residual: true, recurrent: true, polar: polarBase }] : []),
    ...(polarBase && !polarBase.equivariant ? [{ id: 'equivariant-i8', hidden: tier.balanced, quant: 'i8', residual: true, recurrent: multiStep, polar: { ...polarBase, equivariant: true } }] : []),
    { id: 'capacity-i8', hidden: tier.capacity, quant: 'i8', residual: false, recurrent: multiStep, polar: polarBase },
  ];

  const candidates = [];
  for (let i = 0; i < blueprints.length; i += 1) {
    const bp = blueprints[i];
    const spec = buildQuickModel({
      name: `auto-${bp.id}`,
      inputDim,
      outputDim,
      hidden: bp.hidden,
      quant: bp.quant,
      polar: bp.polar,
      entities: entBase,
      recurrent: bp.recurrent,
      residual: bp.residual,
      dualFilm: hasPersonalities && bp.hidden.length >= 2,
      fastHead,
      hiddenAct: ACT_HARDTANH,
      seed: seed + i * 17,
    });
    const packed = packModel(spec);
    const gzBytes = await estimateGzBytes(packed);
    candidates.push({
      id: bp.id,
      hidden: bp.hidden,
      quant: bp.quant,
      recurrent: bp.recurrent,
      dualFilm: Boolean(spec.meta.dualFilm),
      equivariant: Boolean(bp.polar?.equivariant),
      spec,
      rawBytes: packed.length,
      gzBytes,
      macs: estimateGraphMacs(spec),
    });
  }

  const maxBytes = budget.maxBytes ?? Infinity;
  const maxGzBytes = budget.maxGzBytes ?? Infinity;
  const filtered = candidates.filter((c) => c.rawBytes <= maxBytes && c.gzBytes <= maxGzBytes);
  const warning = filtered.length ? null : 'No architecture fits the byte budget';
  return { ioComplexity, candidates: filtered, allCandidates: candidates, warning };
}

function makeWarmFilmForTotal(textPrompt, totalDim, slotDims, seed) {
  if (!textPrompt) return { initGamma: null, initBeta: null };
  const gOut = new Int8Array(totalDim);
  const bOut = new Int8Array(totalDim);
  let off = 0;
  for (let i = 0; i < slotDims.length; i += 1) {
    const { gamma, beta } = textToFilmInit(textPrompt, slotDims[i], { seed: seed + i * 31 });
    gOut.set(gamma, off);
    bOut.set(beta, off);
    off += slotDims[i];
  }
  return { initGamma: gOut, initBeta: bOut };
}

async function verifyParityAndBench(mbotBytes, spec, { wasmSimdBytes = null, wasmScalarBytes = null, seed = 777 } = {}) {
  const bJs = MicroBot.load(mbotBytes, { forceBackend: 'js' });
  let simdBytes = wasmSimdBytes;
  let scalarBytes = wasmScalarBytes;
  if (!simdBytes || !scalarBytes) {
    const loaded = await tryLoadBundledWasm();
    if (loaded) {
      simdBytes = simdBytes ?? loaded.wasmSimdBytes;
      scalarBytes = scalarBytes ?? loaded.wasmScalarBytes;
    }
  }
  const hasWasm = Boolean(simdBytes && scalarBytes && globalThis.WebAssembly?.validate(simdBytes)
    && globalThis.WebAssembly.validate(scalarBytes));
  const bSc = hasWasm ? MicroBot.load(mbotBytes, { wasmScalarBytes: scalarBytes, forceBackend: 'wasm-scalar' }) : null;
  const bSm = hasWasm ? MicroBot.load(mbotBytes, { wasmSimdBytes: simdBytes, forceBackend: 'wasm-simd' }) : null;

  const inputDim = spec.meta?.inputDim ?? spec.meta?.scalarDim ?? 8;
  const polarDim = spec.meta?.polar ? spec.meta.polar.rays * spec.meta.polar.channels : 0;
  const entities = spec.meta?.entities;
  const chipNames = (spec.chips ?? []).map((c) => c.name);
  let s = seed >>> 0;
  const nextB = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return ((s >>> 24) % 241) - 120;
  };
  bJs.resetMemory();
  bSc?.resetMemory();
  bSm?.resetMemory();

  let exact = true;
  let checkedSteps = 0;
  for (let t = 0; t < Math.max(8, chipNames.length * 2); t += 1) {
    const named = {};
    if (entities) named.entities = Int8Array.from({ length: entities.maxItems * entities.dIn }, nextB);
    if (polarDim > 0) {
      const p = new Int8Array(polarDim);
      for (let i = 0; i < polarDim; i += 1) p[i] = nextB();
      named.polar = p;
    }
    if (inputDim > 0) {
      const x = new Int8Array(inputDim);
      for (let i = 0; i < inputDim; i += 1) x[i] = nextB();
      named.scalar = x;
    }
    const chip = chipNames.length && t % 2 === 1 ? chipNames[(t >> 1) % chipNames.length] : null;
    const opts = { chip, clearOutput: true, entityCount: entities ? t % (entities.maxItems + 1) : undefined };
    const oJs = bJs.runNamed(named, opts);
    if (bSc && bSm) {
      const oSc = bSc.runNamed(named, opts);
      const oSm = bSm.runNamed(named, opts);
      for (let i = 0; i < oJs.length; i += 1) {
        if (oJs[i] !== oSc[i] || oJs[i] !== oSm[i]) exact = false;
      }
    }
    checkedSteps += 1;
  }

  // Quick latency benchmark on fastest available backend
  const benchBot = bSm ?? bSc ?? bJs;
  const benchNamed = {};
  if (entities) {
    benchNamed.entities = new Int8Array(entities.maxItems * entities.dIn);
    benchBot.runNamed(benchNamed, { entityCount: entities.maxItems });
  }
  if (polarDim > 0) benchNamed.polar = new Int8Array(polarDim);
  if (inputDim > 0) benchNamed.scalar = new Int8Array(inputDim);
  for (let i = 0; i < 60; i += 1) benchBot.runNamed(benchNamed, { clearOutput: true });
  const t0 = nowMs();
  const N = 400;
  for (let i = 0; i < N; i += 1) benchBot.runNamed(benchNamed, { clearOutput: true });
  const latencyUs = Number((((nowMs() - t0) * 1000) / N).toFixed(2));

  return { checked: hasWasm, exact: hasWasm ? exact : null, checkedSteps, backend: benchBot.backend, latencyUs };
}

/**
 * End-to-end training and validation:
 *   1. Audits & prunes dead/constant features from declarative StateSchema
 *   2. Auto-detects episodic (ES) vs trajectory (PPO) training & multi-step recurrence
 *   3. Benchmarks right-sized candidate architectures on identical seeds inside byte budget
 *   4. Trains winning model fully, verifies JS === Scalar === SIMD 0-bit parity + latency
 *   5. Trains frozen-base Dual-FiLM personalities (verifying 0-bit frozen-base identity)
 */
export async function autoTrain({
  name = 'auto-bot',
  inputs = {},
  outputDim = 4,
  goals = [{ metric: 'score', target: 'max' }],
  simulate,
  budget = {},
  personalities = [],
  checks = {},
  autoPruneFeatures = true,
  verifyParity = true,
  wasmModule = null,
  wasmSimdBytes = null,
  wasmScalarBytes = null,
  seed = 42,
  logger = null,
} = {}) {
  if (typeof simulate !== 'function') {
    throw new TypeError('autoTrain requires a `simulate(bot, seed, ctx)` function');
  }
  const tStart = nowMs();
  const evalSeeds = budget.evalSeeds ?? [1001, 1002, 1003, 1004];
  if (!Array.isArray(evalSeeds) || !evalSeeds.length) throw new TypeError('budget.evalSeeds must contain validation seeds');
  const tolerance = budget.scoreTolerance ?? 0;
  if (!Number.isFinite(tolerance) || tolerance < 0) throw new RangeError('budget.scoreTolerance must be finite and nonnegative');
  const fits = (raw, gz) => raw <= (budget.maxBytes ?? Infinity) && gz <= (budget.maxGzBytes ?? Infinity);
  goals = normalizeGoals(goals);
  const hasPersonalities = Array.isArray(personalities) && personalities.length > 0;

  // Stage 1: Feature audit & pruning
  const feat = autoPruneFeatures
    ? selectFeatures({ inputs, outputDim, simulate, wasmModule })
    : {
      schema: buildSchemaIfNeeded(inputs.schema),
      keptFields: extractFieldSpecs(inputs.schema) ?? [],
      prunedFields: [],
      stats: [],
      report: 'Feature pruning disabled.',
    };
  const activeSchema = feat.schema;
  const inputDim = activeSchema ? activeSchema.dim : (inputs.scalarDim ?? inputs.inputDim ?? 8);
  const polar = inputs.polar ?? null;
  const entities = inputs.entities ?? null;

  // Stage 2: Auto-detect trainer (PPO vs ES) & multi-step recurrence
  const probeSpec = buildQuickModel({ name: 'mode-probe', inputDim, outputDim, size: 'nano', polar, entities, hiddenAct: ACT_HARDTANH });
  const probeBot = MicroBot.load(probeSpec, { wasmModule });
  let stepCounts = [];
  let sawTrajectory = false;
  for (const ps of [101, 202]) {
    const out = simulate(probeBot, ps, { schema: activeSchema, probe: true });
    if (Array.isArray(out?.steps) && out.steps.length > 0) {
      stepCounts.push(out.steps.length);
      if (out.steps.some((st) => st.action !== undefined && st.reward !== undefined)) sawTrajectory = true;
    } else if (Number.isFinite(out?.episodeSteps)) {
      stepCounts.push(out.episodeSteps);
    }
  }
  const avgSteps = stepCounts.length ? stepCounts.reduce((a, b) => a + b, 0) / stepCounts.length : 1;
  const trainerUsed = budget.trainer ?? (sawTrajectory ? 'ppo' : 'es');
  if (!['es', 'ppo'].includes(trainerUsed)) throw new TypeError('budget.trainer must be es or ppo');
  const multiStep = budget.multiStep ?? (avgSteps >= 4);

  // Stage 3: Recommend & benchmark candidate architectures inside byte budget
  const rec = await recommendArchitectures({
    inputDim,
    outputDim,
    polar,
    entities,
    hasPersonalities,
    multiStep,
    fastHead: Boolean(inputs.fastHead),
    budget,
    seed,
  });

  if (rec.warning) throw new RangeError(rec.warning);
  const evalSpecGoals = (spec, seeds, activeGoals, chipName = undefined) => {
    const bot = MicroBot.load(spec, { wasmModule });
    const metricSums = {};
    const metricCnts = {};
    let scoreSum = 0;
    let episodes = 0;
    let fwdSum = 0;
    for (const sd of seeds) {
      if (bot.resetMemory) bot.resetMemory();
      bot.resetFast();
      const res = simulate(bot, sd, { schema: activeSchema, chip: chipName, eval: true }) ?? {};
      const m = res.metrics ?? {};
      for (const [k, v] of Object.entries(m)) {
        if (typeof v === 'number' && Number.isFinite(v)) {
          metricSums[k] = (metricSums[k] ?? 0) + v;
          metricCnts[k] = (metricCnts[k] ?? 0) + 1;
        }
      }
      const useGoals = activeGoals.length && Object.keys(m).length;
      if (useGoals) {
        for (const { metric } of activeGoals) {
          if (!Number.isFinite(m[metric])) throw new TypeError(`simulate must return a finite metrics.${metric}`);
        }
      }
      const s = useGoals ? scoreGoals(m, activeGoals).total : res.score;
      if (!Number.isFinite(s)) throw new TypeError('simulate must return goal metrics or a finite score');
      scoreSum += s;
      episodes += res.episodes ?? 1;
      fwdSum += res.forwardPasses ?? (res.steps?.length ?? 1);
    }
    const avgMetrics = {};
    for (const k of Object.keys(metricSums)) avgMetrics[k] = Number((metricSums[k] / metricCnts[k]).toFixed(4));
    return { score: scoreSum / Math.max(1, seeds.length), metrics: avgMetrics, episodes, forwardPasses: fwdSum };
  };

  const runTrainer = (spec, { gens, updates, activeGoals, chipName = undefined, stage = 'base', trainSeed = seed }) => {
    if (trainerUsed === 'ppo') {
      const actionType = budget.actionType ?? 'discrete';
      return trainPPO({
        baseSpec: spec,
        actionType,
        updates,
        episodesPerUpdate: budget.episodesPerUpdate ?? 6,
        ppoEpochs: budget.ppoEpochs ?? 2,
        lr: budget.lr ?? 0.008,
        logitScale: budget.logitScale ?? 16,
        outputScale: budget.outputScale ?? 64,
        wasmModule,
        seed: trainSeed,
        stage,
        logger,
        collectRollout: (bot, epSeed, opts) => simulate(bot, epSeed, {
          schema: activeSchema,
          chip: chipName ?? opts?.chip,
          sampleAction: opts?.sampleAction,
          std: opts?.std,
          train: true,
        }),
      });
    }
    return trainES({
      baseSpec: spec,
      generations: gens,
      popSize: budget.popSize ?? 6,
      sigma: budget.sigma ?? 0.14,
      lr: budget.lr ?? 0.08,
      seed: trainSeed,
      stage,
      logger,
      evaluate: (candSpec, sd) => evalSpecGoals(candSpec, [sd], activeGoals, chipName),
      validate: (candSpec) => evalSpecGoals(candSpec, evalSeeds, activeGoals, chipName),
    });
  };

  const studyGens = budget.studyGenerations ?? 3;
  const studyUpdates = budget.studyUpdates ?? 3;
  const architectureStudy = [];

  for (const cand of rec.candidates) {
    const res = runTrainer(cand.spec, { gens: studyGens, updates: studyUpdates, activeGoals: goals, stage: `study:${cand.id}` });
    res.bestSpec.meta = {
      ...res.bestSpec.meta, name, autoWinner: cand.id,
      ...(activeSchema ? { schemaHash: activeSchema.hash, scalarDim: activeSchema.dim } : {}),
    };
    const packed = packModel(res.bestSpec);
    const gzBytes = await estimateGzBytes(packed);
    const heldOut = evalSpecGoals(res.bestSpec, evalSeeds, goals);
    let rotPassed = null;
    if (checks.rotationSamples?.length && cand.spec.meta?.polar) {
      const cb = MicroBot.load(res.bestSpec, { wasmModule });
      const rot = checkRotationSensitivity(
        (ring) => cb.runNamed({ polar: ring, ...(inputDim > 0 ? { scalar: new Int8Array(inputDim) } : {}) }, { clearOutput: true }),
        checks.rotationSamples,
        { nRays: cand.spec.meta.polar.rays, channels: cand.spec.meta.polar.channels },
      );
      rotPassed = rot.passed;
    }
    architectureStudy.push({
      id: cand.id,
      hidden: cand.hidden,
      quant: cand.quant,
      recurrent: cand.recurrent,
      dualFilm: cand.dualFilm,
      equivariant: cand.equivariant,
      rawBytes: packed.length,
      gzBytes,
      fitsBudget: fits(packed.length, gzBytes),
      macs: cand.macs,
      heldOutScore: Number(heldOut.score.toFixed(4)),
      heldOutMetrics: heldOut.metrics,
      rotPassed,
      bestSpec: res.bestSpec,
    });
  }

  architectureStudy.sort((a, b) => (b.heldOutScore - a.heldOutScore) || (a.gzBytes - b.gzBytes));
  const eligible = architectureStudy.filter((c) => c.fitsBudget);
  if (!eligible.length) throw new RangeError('No trained model fits the byte budget including metadata');
  // Score tolerance is absolute, in the same units as scoreGoals (including negative scores).
  const winner = eligible.filter((c) => c.heldOutScore >= eligible[0].heldOutScore - tolerance)
    .sort((a, b) => a.gzBytes - b.gzBytes || a.rawBytes - b.rawBytes)[0];

  // Stage 4: Full base training on winner
  const fullGens = budget.trainGenerations ?? 12;
  const fullUpdates = budget.trainUpdates ?? 10;
  const baseRun = runTrainer(winner.bestSpec, {
    gens: fullGens, updates: fullUpdates, activeGoals: goals, stage: `train:${winner.id}`, trainSeed: seed + 1000003,
  });
  let finalSpec = baseRun.bestSpec;
  const trained = packModel(finalSpec);
  if (!fits(trained.length, await estimateGzBytes(trained))
    || evalSpecGoals(finalSpec, evalSeeds, goals).score < winner.heldOutScore - 0.00005) {
    finalSpec = winner.bestSpec;
  }

  let scenarioCheck = null;
  if (Array.isArray(checks.scenarios) && checks.scenarios.length > 0) {
    const sb = MicroBot.load(finalSpec, { wasmModule });
    scenarioCheck = checkScenarioAssertions(checks.scenarios.map((sc) => ({
      name: sc.name,
      run: () => sc.run(sb, { schema: activeSchema }),
    })));
  }

  // Stage 5: Frozen-base Dual-FiLM personalities
  const personalityReport = [];
  const filmSlots = finalSpec.ops.filter((o) => o.op === OP_FILM).map((o) => o.p0);
  const totalFilmDim = filmSlots.reduce((a, b) => a + b, 0);
  const frozenRefBytes = packModel(finalSpec);

  for (let i = 0; i < personalities.length; i += 1) {
    const p = personalities[i];
    const pGoals = normalizeGoals(p.goals ?? goals);
    const { initGamma, initBeta } = makeWarmFilmForTotal(p.textPrompt ?? null, totalFilmDim, filmSlots, seed + 500 + i * 71);
    const pRun = trainPersonality({
      baseSpec: finalSpec,
      chipName: p.name,
      dials: p.dials ?? {},
      initGamma,
      initBeta,
      textPrompt: p.textPrompt ?? null,
      generations: budget.personalityGenerations ?? 8,
      popSize: budget.personalityPopSize ?? 6,
      seed: seed + 900 + i * 97,
      logger,
      evaluate: (candSpec, sd, chipName) => evalSpecGoals(candSpec, [sd], pGoals, chipName),
    });
    finalSpec = pRun.bestSpec;
    const pEval = evalSpecGoals(finalSpec, evalSeeds, pGoals, p.name);
    personalityReport.push({
      name: p.name,
      chipBytes: totalFilmDim * 2,
      textPrompt: p.textPrompt ?? null,
      score: Number(pEval.score.toFixed(4)),
      metrics: pEval.metrics,
    });
  }

  const mbotBytes = packModel(finalSpec);
  const finalGzBytes = await estimateGzBytes(mbotBytes);
  if (!fits(mbotBytes.length, finalGzBytes)) {
    throw new RangeError(`Final model including personalities exceeds byte budget (${mbotBytes.length} raw, ${finalGzBytes} gzip)`);
  }

  // Verify frozen base bit-exactness with useChip(null)
  let baseFrozenExact = true;
  if (personalities.length > 0) {
    const rBot = MicroBot.load(frozenRefBytes, { forceBackend: 'js' });
    const fBot = MicroBot.load(mbotBytes, { forceBackend: 'js' });
    const sample = {};
    if (polar) sample.polar = new Int8Array(polar.rays * polar.channels);
    if (inputDim > 0) sample.scalar = new Int8Array(inputDim);
    const o1 = rBot.runNamed(sample, { chip: null, clearOutput: true });
    const o2 = fBot.runNamed(sample, { chip: null, clearOutput: true });
    for (let k = 0; k < o1.length; k += 1) {
      if (o1[k] !== o2[k]) { baseFrozenExact = false; break; }
    }
  }

  const parity = verifyParity
    ? await verifyParityAndBench(mbotBytes, finalSpec, { wasmSimdBytes, wasmScalarBytes, seed })
    : { checked: false, exact: null, latencyUs: null, backend: 'js' };

  const bot = MicroBot.load(mbotBytes, { wasmModule });
  const elapsedMs = Math.round(nowMs() - tStart);

  const studyRows = architectureStudy.map((c) => {
    const label = !c.fitsBudget ? ' (over budget)' : c.id === winner.id ? ' (selected)' : '';
    return `| \`${c.id}\`${label} | ${c.quant} | \`[${c.hidden.join(',')}]\` | ${c.recurrent ? 'EMA' : '—'} | ${c.dualFilm ? 'Dual' : 'Single'} | ${c.rawBytes} B (${c.gzBytes} B gz) | ${c.macs} | **${c.heldOutScore}** |`;
  });
  const persRows = personalityReport.map((p) => `| \`${p.name}\` | ${p.chipBytes} B | **${p.score}** | \`${JSON.stringify(p.metrics)}\` |`);

  const summaryMarkdown = [
    `# Microbot training report — \`${name}\``,
    '',
    `- **Winner:** \`${winner.id}\` (\`${winner.quant}\`, hidden \`[${winner.hidden.join(', ')}]\`${winner.recurrent ? ', `OP_EMA_STATE`' : ''}${winner.dualFilm ? ', Dual `OP_FILM`' : ''}${winner.equivariant ? ', Equivariant Polar' : ''})`,
    `- **Bundle:** **${mbotBytes.length.toLocaleString()} B raw (${(finalGzBytes / 1024).toFixed(2)} KB gz)** · \`${estimateGraphMacs(finalSpec).toLocaleString()} MACs\` · Trainer: **\`${trainerUsed.toUpperCase()}\`**`,
    `- JS and both Wasm kernels ${parity.checked ? (parity.exact ? 'agreed' : '**disagreed**') + ' on ' + parity.checkedSteps + ' probe steps' : 'were not compared'}.`,
    ...(parity.latencyUs != null ? [`- Probe time per forward pass was ${parity.latencyUs} µs on \`${parity.backend}\`.`] : []),
    ...(personalities.length ? [`- Frozen base output on the zero input ${baseFrozenExact ? 'matched' : '**changed**'}.`] : []),
    `- **Feature Selection:** ${feat.report}`,
    `- Selected the smallest gzip size within ${tolerance} points of the best in-budget validation score.`,
    '',
    '## Architecture Study',
    '| Candidate | Quant | Hidden | Memory | FiLM | Size | MACs | Validation score |',
    '|---|---|---|---|---|---|---:|---:|',
    ...studyRows,
    ...(personalityReport.length ? [
      '',
      '## FiLM personalities',
      '| Chip | Size | Score | Metrics |',
      '|---|---:|---:|---|',
      ...persRows,
    ] : []),
    ...(scenarioCheck ? ['', `## Scenarios: ${scenarioCheck.passed}/${scenarioCheck.total} passed`] : []),
    '',
    `*Elapsed: ${(elapsedMs / 1000).toFixed(2)}s*`,
  ].join('\n');

  return {
    name,
    mbotBytes,
    rawBytes: mbotBytes.length,
    gzBytes: finalGzBytes,
    spec: finalSpec,
    bot,
    schema: activeSchema,
    featureReport: feat,
    architectureStudy: architectureStudy.map(({ bestSpec: _bs, ...rest }) => rest),
    winner: (({ bestSpec: _bs, ...rest }) => rest)(winner),
    trainerUsed,
    trainingHistory: baseRun.history,
    personalityReport,
    baseFrozenExact,
    scenarioCheck,
    parity,
    stats: { elapsedMs, macs: estimateGraphMacs(finalSpec), ioComplexity: rec.ioComplexity, avgSteps: Number(avgSteps.toFixed(1)) },
    summaryMarkdown,
  };
}
