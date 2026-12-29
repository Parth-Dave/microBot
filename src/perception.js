// Game-agnostic State Firewall (whitelist/blacklist + reaction delay + noise)
// and declarative FeatureSchema (named state <-> Int8/Int32 tensor packing).
// Zero dependencies, zero game-specific concepts, works in Browser, Node, and Workers.
import { mulberry32 } from './agent.js';

function clamp(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

function quantI8(v, min = -1, max = 1) {
  const span = max - min;
  if (!Number.isFinite(v)) return 0;
  const norm = span > 1e-12 ? ((v - min) / span) * 2 - 1 : 0;
  const q = Math.round(clamp(norm, -1, 1) * 127);
  return q < -127 ? -127 : (q > 127 ? 127 : q);
}

function gaussian(rng) {
  const u = Math.max(1e-7, rng());
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/**
 * Compile a dotted/wildcard path pattern into a predicate over concrete normalized paths.
 * Supported syntax:
 *   - '*'              matches any path
 *   - 'entity.hp'      exact match
 *   - 'entity.*'       direct child of entity
 *   - 'entity.**'      any depth descendant of entity
 *   - 'items[].x'      property x of every element in items array
 *   - 'items[].*'      any direct child property of every element in items array
 *   - 'items[].**'     any descendant inside every element in items array
 * Note: concrete paths normalize array indices to '[]' for pattern matching.
 */
function compilePattern(pattern) {
  const p = String(pattern ?? '').trim();
  if (p === '*' || p === '**') return () => true;
  let reStr = '^';
  for (let i = 0; i < p.length; i++) {
    const ch = p[i];
    if (ch === '*' && p[i + 1] === '*') {
      reStr += '.*';
      i += 1;
    } else if (ch === '*') {
      reStr += '[^.]+';
    } else if (ch === '[' && p[i + 1] === ']') {
      reStr += '\\[\\]';
      i += 1;
    } else if ('.+?^${}()|[]\\'.includes(ch)) {
      reStr += '\\' + ch;
    } else {
      reStr += ch;
    }
  }
  reStr += '$';
  const re = new RegExp(reStr);
  return (normalizedPath) => re.test(normalizedPath);
}

function normalizePath(p) {
  return String(p ?? '').replace(/\[\d+\]/g, '[]');
}

function isPlainObject(v) {
  if (!v || typeof v !== 'object') return false;
  const proto = Object.getPrototypeOf(v);
  return proto === Object.prototype || proto === null;
}

function readPath(obj, pathStr, defaultVal = undefined) {
  if (!obj || typeof obj !== 'object' || !pathStr) return defaultVal;
  const parts = String(pathStr).split('.');
  let cur = obj;
  for (let i = 0; i < parts.length; i++) {
    if (cur == null) return defaultVal;
    const part = parts[i];
    const m = part.match(/^([^\[]+)\[(\d+)\]$/);
    if (m) {
      cur = cur[m[1]];
      if (!Array.isArray(cur)) return defaultVal;
      cur = cur[Number(m[2])];
    } else {
      cur = cur[part];
    }
  }
  return cur === undefined ? defaultVal : cur;
}

function softmaxFloat(arr) {
  const n = arr.length;
  if (n === 0) return [];
  let mx = -Infinity;
  for (let i = 0; i < n; i++) if (arr[i] > mx) mx = arr[i];
  const exps = new Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(clamp(arr[i] - mx, -30, 0));
    exps[i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 1 / n;
  for (let i = 0; i < n; i++) exps[i] *= inv;
  return exps;
}

/**
 * Create a strict PerceptionGate (State Firewall) enforcing:
 *   - Whitelist (`allow`) and Blacklist (`deny`, always overrides `allow`)
 *   - Immutability (deep-clones sanitized view; never mutates raw game state)
 *   - Deterministic `delayMs` snapshot buffer (enforced reaction lag)
 *   - Deterministic seeded numeric noise per path
 *   - Optional game-mechanic perception hook (`mechanicFilter`) applied after firewalling
 *   - `audit(rawState)` to verify zero hidden-field leaks
 */
export function createPerceptionGate({
  allow = ['*'],
  deny = [],
  delayMs = 0,
  maxHistory = 64,
  noise = null,
  seed = 1,
  mechanicFilter = null,
} = {}) {
  const allowMatchers = (allow ?? ['*']).map(compilePattern);
  const denyMatchers = (deny ?? []).map(compilePattern);
  const noiseEntries = noise
    ? Object.entries(noise).map(([pat, std]) => ({ match: compilePattern(pat), std: Number(std) || 0 })).filter((e) => e.std > 0)
    : [];

  let cfg = {
    allow: [...(allow ?? ['*'])],
    deny: [...(deny ?? [])],
    delayMs: Math.max(0, delayMs ?? 0),
    maxHistory: Math.max(1, maxHistory ?? 64),
    noise: noise ? { ...noise } : null,
    seed,
  };
  let rng = mulberry32(seed);
  const history = [];

  function matchesAny(matchers, normPath) {
    for (let i = 0; i < matchers.length; i++) {
      if (matchers[i](normPath)) return true;
    }
    return false;
  }

  function isLeafAllowed(normPath) {
    if (matchesAny(denyMatchers, normPath)) return false;
    return matchesAny(allowMatchers, normPath);
  }

  function hasAllowedDescendant(val, concretePath, normPath) {
    if (Array.isArray(val)) {
      for (let i = 0; i < val.length; i++) {
        const cp = `${concretePath}[${i}]`;
        const np = `${normPath}[]`;
        if (hasAllowedDescendant(val[i], cp, np)) return true;
      }
      return false;
    }
    if (isPlainObject(val)) {
      for (const k of Object.keys(val)) {
        const cp = concretePath ? `${concretePath}.${k}` : k;
        const np = normPath ? `${normPath}.${k}` : k;
        if (matchesAny(denyMatchers, np)) continue;
        if (hasAllowedDescendant(val[k], cp, np)) return true;
      }
      return false;
    }
    return isLeafAllowed(normPath);
  }

  function noiseStdFor(normPath) {
    let std = 0;
    for (let i = 0; i < noiseEntries.length; i++) {
      if (noiseEntries[i].match(normPath)) std += noiseEntries[i].std;
    }
    return std;
  }

  function cloneFiltered(val, concretePath, normPath, applyNoise) {
    if (normPath && matchesAny(denyMatchers, normPath)) return undefined;

    if (Array.isArray(val)) {
      const out = [];
      for (let i = 0; i < val.length; i++) {
        const cp = `${concretePath}[${i}]`;
        const np = `${normPath}[]`;
        const child = cloneFiltered(val[i], cp, np, applyNoise);
        if (child !== undefined) out.push(child);
      }
      return out;
    }

    if (ArrayBuffer.isView(val)) {
      if (!isLeafAllowed(normPath)) return undefined;
      return val.slice ? val.slice() : new Uint8Array(val.buffer.slice(val.byteOffset, val.byteOffset + val.byteLength));
    }

    if (isPlainObject(val)) {
      const out = {};
      let count = 0;
      for (const k of Object.keys(val)) {
        const cp = concretePath ? `${concretePath}.${k}` : k;
        const np = normPath ? `${normPath}.${k}` : k;
        if (matchesAny(denyMatchers, np)) continue;
        const child = cloneFiltered(val[k], cp, np, applyNoise);
        if (child !== undefined) {
          out[k] = child;
          count += 1;
        }
      }
      if (count > 0) return out;
      return normPath && isLeafAllowed(normPath) && hasAllowedDescendant(val, concretePath, normPath) ? out : undefined;
    }

    if (!isLeafAllowed(normPath)) return undefined;
    if (applyNoise && typeof val === 'number' && Number.isFinite(val)) {
      const std = noiseStdFor(normPath);
      if (std > 0) return val + gaussian(rng) * std;
    }
    return val;
  }

  function stripDenied(val, normPath) {
    if (normPath && matchesAny(denyMatchers, normPath)) return undefined;
    if (Array.isArray(val)) {
      const out = [];
      for (let i = 0; i < val.length; i++) {
        const child = stripDenied(val[i], `${normPath}[]`);
        if (child !== undefined) out.push(child);
      }
      return out;
    }
    if (isPlainObject(val)) {
      const out = {};
      for (const k of Object.keys(val)) {
        const np = normPath ? `${normPath}.${k}` : k;
        if (matchesAny(denyMatchers, np)) continue;
        const child = stripDenied(val[k], np);
        if (child !== undefined) out[k] = child;
      }
      return out;
    }
    return val;
  }

  function sanitize(rawState, applyNoise = true) {
    if (rawState == null || typeof rawState !== 'object') return rawState;
    const filtered = cloneFiltered(rawState, '', '', applyNoise);
    return filtered ?? {};
  }

  function filter(rawState, ctx = {}) {
    const view = sanitize(rawState, true);
    const timeMs = typeof ctx.timeMs === 'number' && Number.isFinite(ctx.timeMs) ? ctx.timeMs : null;

    let selected = view;
    if (cfg.delayMs > 0 && timeMs !== null) {
      history.push({ timeMs, view });
      while (history.length > cfg.maxHistory) history.shift();
      const targetTime = timeMs - cfg.delayMs;
      let chosen = history[0];
      for (let i = history.length - 1; i >= 0; i--) {
        if (history[i].timeMs <= targetTime) {
          chosen = history[i];
          break;
        }
      }
      selected = chosen ? sanitize(chosen.view, false) : view;
    } else if (timeMs !== null) {
      history.push({ timeMs, view });
      while (history.length > cfg.maxHistory) history.shift();
    }

    const activeMechanic = ctx.mechanicFilter ?? mechanicFilter;
    if (typeof activeMechanic === 'function') {
      const next = activeMechanic(selected, ctx);
      if (next !== undefined) selected = stripDenied(next, '');
    }
    return selected;
  }

  function audit(rawState) {
    const allowedPaths = [];
    const deniedPaths = [];

    function walk(val, concretePath, normPath, ancestorDenied) {
      if (normPath && matchesAny(denyMatchers, normPath)) ancestorDenied = true;
      if (Array.isArray(val)) {
        for (let i = 0; i < val.length; i++) {
          walk(val[i], `${concretePath}[${i}]`, `${normPath}[]`, ancestorDenied);
        }
        return;
      }
      if (isPlainObject(val)) {
        const keys = Object.keys(val);
        if (keys.length === 0 && concretePath) {
          if (!ancestorDenied && isLeafAllowed(normPath)) allowedPaths.push(concretePath);
          else deniedPaths.push(concretePath);
          return;
        }
        for (const k of keys) {
          const cp = concretePath ? `${concretePath}.${k}` : k;
          const np = normPath ? `${normPath}.${k}` : k;
          walk(val[k], cp, np, ancestorDenied);
        }
        return;
      }
      if (!concretePath) return;
      if (!ancestorDenied && isLeafAllowed(normPath)) allowedPaths.push(concretePath);
      else deniedPaths.push(concretePath);
    }

    if (rawState && typeof rawState === 'object') walk(rawState, '', '', false);
    return {
      allowedPaths,
      deniedPaths,
      totalLeafFields: allowedPaths.length + deniedPaths.length,
      visibleLeafFields: allowedPaths.length,
    };
  }

  function reset(newSeed = cfg.seed) {
    history.length = 0;
    rng = mulberry32(newSeed);
  }

  function getPolicy() {
    return {
      allow: [...cfg.allow],
      deny: [...cfg.deny],
      delayMs: cfg.delayMs,
      maxHistory: cfg.maxHistory,
      noise: cfg.noise ? { ...cfg.noise } : null,
      hasMechanicFilter: typeof mechanicFilter === 'function',
    };
  }

  function configure(patch = {}) {
    if (patch.delayMs !== undefined) cfg.delayMs = Math.max(0, patch.delayMs);
    if (patch.maxHistory !== undefined) cfg.maxHistory = Math.max(1, patch.maxHistory);
  }

  return {
    filter,
    audit,
    reset,
    getPolicy,
    configure,
    isPathAllowed: (p) => isLeafAllowed(normalizePath(p)),
  };
}

/**
 * Declarative FeatureSchema mapping named game fields <-> MicroBot named Int8/Int32 tensors.
 * Embeds cleanly inside `.mbot` `spec.meta.schema` via `toJSON()` / `fromJSON()`.
 */
export function createFeatureSchema({
  scalar = [],
  polar = null,
  entities = null,
  outputs = null,
} = {}) {
  const scalarDefs = scalar.map((f) => ({
    path: f.path,
    min: f.min ?? -1,
    max: f.max ?? 1,
    defaultVal: f.defaultVal ?? 0,
    transform: typeof f.transform === 'function' ? f.transform : null,
  }));

  const polarDef = polar
    ? {
      path: polar.path ?? 'polar',
      rays: polar.rays ?? 0,
      channels: polar.channels ?? 0,
      fields: Array.isArray(polar.fields) ? polar.fields.map((f) => ({ ...f })) : null,
      encode: typeof polar.encode === 'function' ? polar.encode : null,
    }
    : null;

  const entityDef = entities
    ? {
      path: entities.path ?? 'entities',
      maxItems: entities.maxItems ?? 0,
      fields: (entities.fields ?? []).map((f) => ({
        key: f.key,
        min: f.min ?? -1,
        max: f.max ?? 1,
        defaultVal: f.defaultVal ?? 0,
      })),
    }
    : null;

  const outputDef = outputs
    ? {
      type: outputs.type ?? 'discrete',
      names: Array.isArray(outputs.names) ? [...outputs.names] : [],
      scale: outputs.scale ?? (outputs.type === 'continuous' ? 128 : 16),
      ranges: Array.isArray(outputs.ranges) ? outputs.ranges.map((r) => [r[0], r[1]]) : null,
    }
    : null;

  function encode(visibleState) {
    const namedInputs = {};
    let entityCount;

    if (scalarDefs.length > 0) {
      const buf = new Int8Array(scalarDefs.length);
      for (let i = 0; i < scalarDefs.length; i++) {
        const d = scalarDefs[i];
        const raw = readPath(visibleState, d.path, d.defaultVal);
        const val = d.transform ? d.transform(raw, visibleState) : Number(raw ?? d.defaultVal);
        buf[i] = quantI8(val, d.min, d.max);
      }
      namedInputs.scalar = buf;
    }

    if (polarDef) {
      if (polarDef.encode) {
        namedInputs.polar = polarDef.encode(visibleState);
      } else {
        const rays = polarDef.rays;
        const ch = polarDef.channels;
        const buf = new Int8Array(rays * ch);
        const arr = readPath(visibleState, polarDef.path, []);
        if (Array.isArray(arr)) {
          const nRays = Math.min(rays, arr.length);
          for (let r = 0; r < nRays; r++) {
            const item = arr[r];
            const base = r * ch;
            if (Array.isArray(item)) {
              for (let c = 0; c < Math.min(ch, item.length); c++) {
                const fd = polarDef.fields?.[c];
                buf[base + c] = quantI8(Number(item[c] ?? 0), fd?.min ?? -1, fd?.max ?? 1);
              }
            } else if (item && typeof item === 'object' && polarDef.fields) {
              for (let c = 0; c < Math.min(ch, polarDef.fields.length); c++) {
                const fd = polarDef.fields[c];
                const v = Number(item[fd.key] ?? fd.defaultVal ?? 0);
                buf[base + c] = quantI8(v, fd.min ?? -1, fd.max ?? 1);
              }
            }
          }
        }
        namedInputs.polar = buf;
      }
    }

    if (entityDef) {
      const dIn = entityDef.fields.length;
      const buf = new Int8Array(entityDef.maxItems * dIn);
      const list = readPath(visibleState, entityDef.path, []);
      const count = Array.isArray(list) ? Math.min(entityDef.maxItems, list.length) : 0;
      entityCount = count;
      for (let i = 0; i < count; i++) {
        const ent = list[i] ?? {};
        const base = i * dIn;
        for (let j = 0; j < dIn; j++) {
          const fd = entityDef.fields[j];
          const v = Number(readPath(ent, fd.key, fd.defaultVal) ?? fd.defaultVal);
          buf[base + j] = quantI8(v, fd.min, fd.max);
        }
      }
      namedInputs.entities = buf;
    }

    return { namedInputs, entityCount };
  }

  function decode(rawI32) {
    const raw = Array.from(rawI32 ?? []);
    if (!outputDef) {
      return { raw, values: raw, byName: {} };
    }

    const n = raw.length;
    const scale = outputDef.scale || 1;
    const byName = {};

    if (outputDef.type === 'continuous') {
      const values = new Array(n);
      for (let i = 0; i < n; i++) {
        const scaled = raw[i] / scale;
        const range = outputDef.ranges?.[i];
        const v = range ? clamp(scaled, range[0], range[1]) : scaled;
        values[i] = v;
        if (outputDef.names[i] !== undefined) byName[outputDef.names[i]] = v;
      }
      return { raw, values, byName };
    }

    const scaled = raw.map((v) => v / scale);
    const probs = softmaxFloat(scaled);
    let argmax = 0;
    for (let i = 1; i < scaled.length; i++) if (scaled[i] > scaled[argmax]) argmax = i;
    for (let i = 0; i < n; i++) {
      if (outputDef.names[i] !== undefined) byName[outputDef.names[i]] = probs[i];
    }
    return {
      raw,
      values: scaled,
      probs,
      argmax,
      name: outputDef.names[argmax] ?? String(argmax),
      byName,
    };
  }

  function toJSON() {
    return {
      scalar: scalarDefs.map(({ path, min, max, defaultVal }) => ({ path, min, max, defaultVal })),
      polar: polarDef
        ? { path: polarDef.path, rays: polarDef.rays, channels: polarDef.channels, fields: polarDef.fields }
        : null,
      entities: entityDef
        ? { path: entityDef.path, maxItems: entityDef.maxItems, fields: entityDef.fields }
        : null,
      outputs: outputDef
        ? { type: outputDef.type, names: outputDef.names, scale: outputDef.scale, ranges: outputDef.ranges }
        : null,
    };
  }

  return { encode, decode, toJSON, outputs: outputDef };
}

createFeatureSchema.fromJSON = (json) => createFeatureSchema(json ?? {});
