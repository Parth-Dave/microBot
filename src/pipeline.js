// Frozen Game <-> Agent v1 Pipeline contract.
// Games integrate ONCE against:
//   agent.act(rawState, { timeMs, legalActions })
//   agent.learn(transition)
//   agent.configure(patch)
//   agent.reset(seed)
//   agent.saveMemory() / agent.loadMemory(blob)
//   agent.inspect()
// Inside, any mix of MicroBot WASM models (action / decision / prediction / memory),
// deterministic script guardrails, state firewalling, and game-specific mechanics compose cleanly.
import { mulberry32, softmaxSample } from './agent.js';
import { createPerceptionGate } from './perception.js';

function normalizePorts(models = {}, layers = []) {
  const list = [];
  for (const [key, port] of Object.entries(models ?? {})) {
    if (!port) continue;
    list.push({ ...port, name: port.name ?? key });
  }
  for (const layer of layers ?? []) {
    if (!layer) continue;
    list.push(layer);
  }
  return list;
}

/**
 * Create a stable game-facing pipeline agent wrapping:
 *   1. Top-level PerceptionGate (whitelist/blacklist + enforced delayMs + game observeWindow)
 *   2. Internal MicroBot ModelPorts (prediction, memory, action, decision) & ScriptLayers
 *   3. Game-specific mechanics hooks (proposeActions, simulate, scoreCandidate, guardrail, extractLearning)
 */
export function createPipelineAgent({
  perception = null,
  models = {},
  layers = [],
  mechanics = {},
  dials = {},
}) {
  let gate = perception
    ? (typeof perception.filter === 'function' ? perception : createPerceptionGate(perception))
    : createPerceptionGate({ allow: ['*'], deny: [] });

  let mech = { ...mechanics };
  const cfg = {
    searchK: Math.max(1, dials.searchK ?? 1),
    temperature: dials.temperature ?? 0.35,
    repeatPenalty: dials.repeatPenalty ?? 0,
    repeatWindow: Math.max(1, dials.repeatWindow ?? 6),
    adaptRate: dials.adaptRate ?? 1,
    lrShift: dials.lrShift ?? 7,
    decayQ8: dials.decayQ8 ?? 250,
    reactionMs: dials.reactionMs,
    observationCutoff: dials.observationCutoff ?? 1.0,
    seed: dials.seed ?? 1,
  };
  if (cfg.reactionMs !== undefined) gate.configure({ delayMs: cfg.reactionMs });

  const ports = normalizePorts(models, layers);
  const predictionPorts = ports.filter((p) => p.role === 'prediction' || p.role === 'memory');
  const actionPorts = ports.filter((p) => p.role === 'action');
  const decisionPorts = ports.filter((p) => p.role === 'decision');
  const guardrailPorts = ports.filter((p) => p.role === 'guardrail');
  const memoryPorts = ports.filter((p) => p.role === 'memory' || typeof p.adapt === 'function');

  let rng = mulberry32(cfg.seed);
  const recent = [];

  function act(rawState, ctx = {}) {
    const trace = [];

    // 1. State Firewall + enforced reactionMs delay + optional game-mechanic window
    const visibleState = gate.filter(rawState, {
      timeMs: ctx.timeMs,
      observationCutoff: cfg.observationCutoff,
      reactionMs: gate.getPolicy().delayMs,
      mechanicFilter: mech.observeWindow,
    });

    // 2. Run prediction & memory ports first so downstream layers can use their forecasts
    const predictions = {};
    for (let i = 0; i < predictionPorts.length; i++) {
      const p = predictionPorts[i];
      const out = p.run(visibleState, { ...ctx, predictions });
      predictions[p.name] = out.decoded ?? out.result;
      trace.push({ name: p.name, role: p.role, backend: out.backend });
    }

    // 3. Run primary action model(s)
    let actionOut = null;
    for (let i = 0; i < actionPorts.length; i++) {
      const p = actionPorts[i];
      const out = p.run(visibleState, { ...ctx, predictions });
      if (!actionOut) actionOut = out;
      trace.push({ name: p.name, role: p.role, backend: out.backend });
    }

    // 4. Discrete candidate scoring (propose -> score -> repeatPenalty -> optional top-K lookahead)
    const candidates = Array.isArray(ctx.legalActions)
      ? ctx.legalActions
      : (typeof mech.proposeActions === 'function' ? mech.proposeActions(visibleState, predictions) : null);

    let chosenAction = null;
    let chosenScore = 0;
    let confidence = 1;
    let candReport = null;

    if (Array.isArray(candidates) && candidates.length > 0) {
      const priorScores = new Float64Array(candidates.length);
      for (let i = 0; i < candidates.length; i++) {
        const cand = candidates[i];
        let base = 0;
        if (typeof mech.scoreCandidate === 'function') {
          base = mech.scoreCandidate(actionOut, cand, i, visibleState, predictions);
        } else if (actionOut?.decoded?.values?.[i] !== undefined) {
          base = actionOut.decoded.values[i];
        } else if (actionOut?.raw?.[i] !== undefined) {
          base = actionOut.raw[i];
        }
        // Optional decision/value model bonus when no action model or combined
        for (let d = 0; d < decisionPorts.length; d++) {
          const dp = decisionPorts[d];
          const dv = dp.run(visibleState, { ...ctx, candidate: cand, candidateIdx: i, predictions });
          if (i === 0) trace.push({ name: dp.name, role: dp.role, backend: dv.backend });
          const valNum = dv.decoded?.values?.[0] ?? dv.raw?.[0] ?? 0;
          base += valNum;
        }
        const id = cand?.id ?? (typeof cand === 'string' || typeof cand === 'number' ? cand : i);
        const reps = cfg.repeatPenalty > 0 ? recent.filter((r) => r === id).length : 0;
        priorScores[i] = base - reps * cfg.repeatPenalty;
      }

      let chosenIdx = 0;
      if (cfg.searchK > 1 && typeof mech.simulate === 'function') {
        const order = Array.from({ length: candidates.length }, (_, i) => i)
          .sort((a, b) => priorScores[b] - priorScores[a])
          .slice(0, Math.min(cfg.searchK, candidates.length));
        const rollScores = new Float64Array(order.length);
        for (let j = 0; j < order.length; j++) {
          const idx = order[j];
          rollScores[j] = mech.simulate(visibleState, candidates[idx], predictions, priorScores[idx]);
        }
        const pick = softmaxSample(rollScores, cfg.temperature, rng);
        chosenIdx = order[pick];
        chosenScore = rollScores[pick];
        trace.push({ name: 'mechanic:simulate', role: 'lookahead', backend: 'game', k: order.length });
      } else {
        chosenIdx = softmaxSample(priorScores, cfg.temperature, rng);
        chosenScore = priorScores[chosenIdx];
      }

      chosenAction = candidates[chosenIdx];
      if (actionOut?.decoded?.probs?.[chosenIdx] !== undefined) {
        confidence = actionOut.decoded.probs[chosenIdx];
      }
      const chosenId = chosenAction?.id ?? (typeof chosenAction === 'string' || typeof chosenAction === 'number' ? chosenAction : chosenIdx);
      recent.push(chosenId);
      while (recent.length > cfg.repeatWindow) recent.shift();
      candReport = candidates.map((c, i) => ({ candidate: c, prior: Number(priorScores[i].toFixed(4)) }));
    } else if (actionOut) {
      // Continuous or direct named action output
      chosenAction = Object.keys(actionOut.decoded?.byName ?? {}).length
        ? { ...actionOut.decoded.byName }
        : (actionOut.decoded?.values ?? actionOut.raw);
      chosenScore = actionOut.decoded?.values?.[0] ?? 0;
    }

    // 5. Script & game-mechanic safety guardrails
    let decision = {
      action: chosenAction,
      score: chosenScore,
      confidence,
      predictions,
      candidates: candReport,
      trace,
    };
    for (let i = 0; i < guardrailPorts.length; i++) {
      const gp = guardrailPorts[i];
      const out = gp.run(visibleState, { ...ctx, decision, predictions });
      if (out.result !== undefined && out.result !== null) {
        decision = out.result.action !== undefined ? { ...decision, ...out.result } : { ...decision, action: out.result };
      }
      trace.push({ name: gp.name, role: gp.role, backend: out.backend });
    }
    if (typeof mech.guardrail === 'function') {
      const out = mech.guardrail(visibleState, decision, predictions);
      if (out !== undefined && out !== null) {
        decision = out.action !== undefined ? { ...decision, ...out } : { ...decision, action: out };
      }
      trace.push({ name: 'mechanic:guardrail', role: 'guardrail', backend: 'game' });
    }

    return decision;
  }

  function learn(transition = {}) {
    if (cfg.adaptRate <= 0 || !memoryPorts.length) return false;
    const pair = typeof mech.extractLearning === 'function'
      ? mech.extractLearning(transition)
      : (transition.featI8 && transition.errI8 ? { featI8: transition.featI8, errI8: transition.errI8 } : null);
    if (!pair) return false;

    const shift = Math.max(4, cfg.lrShift - (cfg.adaptRate >= 2 ? 1 : 0));
    let updated = false;
    for (let i = 0; i < memoryPorts.length; i++) {
      const mp = memoryPorts[i];
      if (typeof mp.adapt === 'function' && mp.adapt(pair.featI8, pair.errI8, { lrShift: shift, decayQ8: cfg.decayQ8 })) {
        updated = true;
      }
    }
    return updated;
  }

  function configure(patch = {}) {
    if (patch.dials) {
      Object.assign(cfg, patch.dials);
      if (patch.dials.reactionMs !== undefined) gate.configure({ delayMs: patch.dials.reactionMs });
    }
    if (patch.visibility) {
      gate = typeof patch.visibility.filter === 'function' ? patch.visibility : createPerceptionGate(patch.visibility);
    }
    if (patch.mechanics) {
      mech = { ...mech, ...patch.mechanics };
    }
    if (patch.style !== undefined) {
      for (let i = 0; i < ports.length; i++) {
        if (typeof ports[i].setStyle === 'function') ports[i].setStyle(patch.style);
      }
    }
  }

  function reset(seed = cfg.seed) {
    rng = mulberry32(seed);
    recent.length = 0;
    gate.reset(seed);
    for (let i = 0; i < ports.length; i++) {
      if (typeof ports[i].reset === 'function') ports[i].reset();
    }
  }

  function saveMemory() {
    const tokens = {};
    for (let i = 0; i < memoryPorts.length; i++) {
      const mp = memoryPorts[i];
      const tok = typeof mp.exportMemory === 'function' ? mp.exportMemory() : null;
      if (tok) tokens[mp.name] = tok;
    }
    return tokens;
  }

  function loadMemory(tokens = {}) {
    if (!tokens || typeof tokens !== 'object') return false;
    let loaded = false;
    for (let i = 0; i < memoryPorts.length; i++) {
      const mp = memoryPorts[i];
      if (tokens[mp.name] && typeof mp.importMemory === 'function') {
        mp.importMemory(tokens[mp.name]);
        loaded = true;
      }
    }
    return loaded;
  }

  function inspect() {
    return {
      visibility: gate.getPolicy(),
      dials: { ...cfg },
      ports: ports.map((p) => (typeof p.stats === 'function' ? p.stats() : { name: p.name, role: p.role, backend: p.backend })),
      mechanicsHooks: Object.keys(mech).filter((k) => typeof mech[k] === 'function'),
    };
  }

  return {
    act,
    learn,
    configure,
    reset,
    saveMemory,
    loadMemory,
    inspect,
    auditVisibility: (rawState) => gate.audit(rawState),
  };
}
