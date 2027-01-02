// Uniform internal ModelPort & ScriptLayer contracts for composable MicroBot agents.
// Separates WHAT a model does (action / decision / prediction / memory / guardrail)
// from HOW it runs (MicroBot WASM SIMD / Scalar / 0-bit JS / deterministic JS rule layer).
import { createFeatureSchema, createPerceptionGate } from './perception.js';
import { applyStyleVector, promptToStyleVector } from './style-space.js';

export const MODEL_ROLES = new Set(['action', 'decision', 'prediction', 'memory', 'guardrail']);

function resolveSchema(model, schemaOpt) {
  if (schemaOpt) return schemaOpt;
  if (model?.meta?.schema) return createFeatureSchema.fromJSON(model.meta.schema);
  return null;
}

/**
 * Wrap a MicroBot model instance in a uniform, role-tagged, visibility-gated ModelPort.
 */
export function createModelPort({
  name = 'model',
  model,
  role = 'action',
  schema = null,
  visibility = null,
  chip = null,
  styleVector = null,
  clearOutput = undefined,
  adaptConfig = null,
}) {
  if (!model) throw new Error(`createModelPort('${name}') requires a MicroBot model instance`);
  if (!MODEL_ROLES.has(role)) throw new Error(`Invalid ModelPort role '${role}'`);

  const featSchema = resolveSchema(model, schema);
  const gate = visibility
    ? (typeof visibility.filter === 'function' ? visibility : createPerceptionGate(visibility))
    : null;

  let activeChip = chip;
  let activeStyle = styleVector;

  function applyActiveStyle() {
    if (activeStyle !== null && activeStyle !== undefined && model.meta?.styleTranslator) {
      if (typeof activeStyle === 'string') {
        const { z } = promptToStyleVector(activeStyle, model.meta.styleTranslator.metricDefs);
        applyStyleVector(model, z);
      } else {
        applyStyleVector(model, activeStyle);
      }
      return;
    }
    if (activeChip !== undefined && typeof model.useChip === 'function') {
      model.useChip(activeChip);
    }
  }

  applyActiveStyle();

  function run(visibleState, ctx = {}) {
    const view = gate ? gate.filter(visibleState, ctx) : visibleState;
    applyActiveStyle();

    let namedInputs = ctx.namedInputs ?? null;
    let entityCount = ctx.entityCount;

    if (!namedInputs && featSchema) {
      const enc = featSchema.encode(view);
      namedInputs = enc.namedInputs;
      if (entityCount === undefined) entityCount = enc.entityCount;
    } else if (!namedInputs && view && typeof view === 'object' && view.inputs) {
      namedInputs = { [model.meta?.inputs?.polar !== undefined ? 'polar' : 'scalar']: view.inputs };
    }

    const raw = model.runNamed
      ? model.runNamed(namedInputs ?? {}, { entityCount, clearOutput })
      : model.run({ inputs: namedInputs?.scalar ?? namedInputs?.polar ?? null, clearOutput });

    const decoded = featSchema ? featSchema.decode(raw) : { raw: Array.from(raw ?? []), values: Array.from(raw ?? []), byName: {} };
    return {
      name,
      role,
      backend: model.backend ?? 'js',
      raw,
      decoded,
    };
  }

  function adapt(featOrState, errOrTarget, opts = {}) {
    if (typeof model.adaptFast !== 'function') return false;
    let featI8 = featOrState;
    let errI8 = errOrTarget;
    if (adaptConfig?.encodeFeat && !(featOrState instanceof Int8Array)) {
      featI8 = adaptConfig.encodeFeat(featOrState);
    }
    if (adaptConfig?.encodeErr && !(errOrTarget instanceof Int8Array)) {
      errI8 = adaptConfig.encodeErr(errOrTarget);
    }
    if (!(featI8 instanceof Int8Array) || !(errI8 instanceof Int8Array)) return false;
    model.adaptFast(featI8, errI8, {
      lrShift: opts.lrShift ?? adaptConfig?.lrShift ?? 7,
      decayQ8: opts.decayQ8 ?? adaptConfig?.decayQ8 ?? 250,
    });
    return true;
  }

  function setStyle(styleOrChip) {
    if (styleOrChip === null || styleOrChip === undefined) {
      activeStyle = null;
      activeChip = null;
      if (typeof model.useChip === 'function') model.useChip(null);
      return;
    }
    if (ArrayBuffer.isView(styleOrChip) || Array.isArray(styleOrChip)) {
      activeStyle = styleOrChip;
      applyActiveStyle();
      return;
    }
    if (typeof styleOrChip === 'object' && styleOrChip.prompt !== undefined) {
      activeStyle = styleOrChip.prompt;
      applyActiveStyle();
      return;
    }
    if (typeof styleOrChip === 'object' && styleOrChip.vector !== undefined) {
      activeStyle = styleOrChip.vector;
      applyActiveStyle();
      return;
    }
    if (typeof styleOrChip === 'string') {
      if (model.chips?.has?.(styleOrChip)) {
        activeStyle = null;
        activeChip = styleOrChip;
        applyActiveStyle();
      } else if (model.meta?.styleTranslator) {
        activeStyle = styleOrChip;
        applyActiveStyle();
      } else {
        activeChip = styleOrChip;
        applyActiveStyle();
      }
    }
  }

  return {
    name,
    role,
    backend: model.backend ?? 'js',
    model,
    schema: featSchema,
    gate,
    run,
    adapt,
    setStyle,
    reset: () => {
      if (gate) gate.reset();
      if (typeof model.resetFast === 'function') model.resetFast();
      model.resetMemory?.();
    },
    exportMemory: () => model.saveMemory?.() ?? model.exportMind?.() ?? null,
    importMemory: (tok) => {
      if (!tok) return;
      if (model.loadMemory) return model.loadMemory(tok);
      return model.importMind?.(tok);
    },
    stats: () => ({
      name,
      role,
      backend: model.backend ?? 'js',
      hasStyleTranslator: Boolean(model.meta?.styleTranslator),
      visibility: gate ? gate.getPolicy() : null,
      ...(typeof model.stats === 'function' ? model.stats() : {}),
    }),
  };
}

/**
 * Create a deterministic JS script/rule layer implementing the same visibility-gated contract
 * as a MicroBot ModelPort (used for safety guardrails, legal checks, physics math, or fallbacks).
 */
export function createScriptLayer({
  name = 'script',
  role = 'guardrail',
  visibility = null,
  run,
}) {
  if (typeof run !== 'function') throw new Error(`createScriptLayer('${name}') requires a run() function`);
  const gate = visibility
    ? (typeof visibility.filter === 'function' ? visibility : createPerceptionGate(visibility))
    : null;

  return {
    name,
    role,
    backend: 'script',
    gate,
    run: (visibleState, ctx = {}) => {
      const view = gate ? gate.filter(visibleState, ctx) : visibleState;
      const result = run(view, ctx);
      return {
        name,
        role,
        backend: 'script',
        result,
        decoded: result,
      };
    },
    reset: () => { if (gate) gate.reset(); },
    stats: () => ({
      name,
      role,
      backend: 'script',
      visibility: gate ? gate.getPolicy() : null,
    }),
  };
}
