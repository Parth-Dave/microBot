// Zero-dependency declarative StateSchema for packing raw game state directly
// into fixed-length Int8 tensors for MicroBot WASM SIMD / JS inference.
// Eliminates manual slot-index drift and embeds a deterministic schema hash
// in `.mbot` metadata so mismatched encoders fail loudly instead of saturating.

function clamp(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

/** Quantize a normalized float in [-1, 1] to Int8 [-127, 127]. */
export function quantI8(v) {
  if (!Number.isFinite(v)) return 0;
  const q = Math.round(clamp(v, -1, 1) * 127);
  return q < -127 ? -127 : (q > 127 ? 127 : q);
}

/** Safe dotted-path reader supporting optional array indexing (e.g. `items[0].x`). */
export function readPath(obj, pathStr, defaultVal = undefined) {
  if (!obj || typeof obj !== 'object' || !pathStr) return defaultVal;
  const parts = String(pathStr).split('.');
  let cur = obj;
  for (let i = 0; i < parts.length; i += 1) {
    if (cur == null) return defaultVal;
    const part = parts[i];
    const m = part.match(/^([^[]+)\[(\d+)\]$/);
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

function fnv1aHex(str) {
  let hash = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i += 1) {
    hash ^= str.charCodeAt(i);
    hash = Math.imul(hash, 16777619) >>> 0;
  }
  return hash.toString(16).padStart(8, '0');
}

function normalizeValue(val, spec) {
  if (!Number.isFinite(val)) return 0;
  if (spec.center !== undefined || spec.scale !== undefined) {
    const center = spec.center ?? 0;
    const scale = spec.scale || 1;
    return clamp((val - center) / scale, -1, 1);
  }
  const min = spec.min ?? -1;
  const max = spec.max ?? 1;
  const span = max - min;
  if (Math.abs(span) <= 1e-12) return 0;
  return clamp(((val - min) / span) * 2 - 1, -1, 1);
}

function compileSlot(spec) {
  const name = spec.name ?? spec.path;
  if (!name) throw new Error('StateSchema field requires `path` or `name`');
  const type = spec.type ?? (spec.log2From !== undefined ? 'log2' : spec.divideBy !== undefined ? 'ratio' : 'number');

  if (type === 'bool') {
    const def = !!spec.defaultVal;
    const reader = typeof spec.read === 'function' ? spec.read : (state) => readPath(state, spec.path, def);
    return {
      names: [name],
      sig: `${name}:bool:${def ? 1 : 0}`,
      desc: { name, path: spec.path ?? null, type: 'bool', defaultVal: def },
      write(state, out, off) {
        out[off] = reader(state) ? 127 : -127;
        return off + 1;
      },
    };
  }

  if (type === 'oneHot') {
    const values = Array.isArray(spec.values) ? [...spec.values] : [];
    if (values.length === 0) throw new Error(`StateSchema oneHot field "${name}" requires non-empty values`);
    const reader = typeof spec.read === 'function' ? spec.read : (state) => readPath(state, spec.path, spec.defaultVal);
    return {
      names: values.map((v) => `${name}=${v}`),
      sig: `${name}:oneHot:${values.join(',')}`,
      desc: { name, path: spec.path ?? null, type: 'oneHot', values },
      write(state, out, off) {
        const cur = reader(state);
        for (let i = 0; i < values.length; i += 1) {
          out[off + i] = cur === values[i] ? 127 : -127;
        }
        return off + values.length;
      },
    };
  }

  if (type === 'vector') {
    const length = Number(spec.length ?? 0);
    if (!Number.isInteger(length) || length <= 0) {
      throw new Error(`StateSchema vector field "${name}" requires positive integer length`);
    }
    const scale = spec.scale ?? 127;
    const reader = typeof spec.read === 'function' ? spec.read : (state) => readPath(state, spec.path, null);
    return {
      names: Array.from({ length }, (_, i) => `${name}.${i}`),
      sig: `${name}:vector:${length}:${scale}`,
      desc: { name, path: spec.path ?? null, type: 'vector', length, scale },
      write(state, out, off) {
        const vec = reader(state);
        for (let i = 0; i < length; i += 1) {
          const raw = vec && i < vec.length ? Number(vec[i]) : 0;
          out[off + i] = quantI8(Number.isFinite(raw) ? raw / (scale || 1) : 0);
        }
        return off + length;
      },
    };
  }

  if (type === 'log2') {
    const log2From = Number(spec.log2From ?? 1);
    const logSpan = Number(spec.logSpan ?? 2.5);
    const def = Number(spec.defaultVal ?? log2From);
    const reader = typeof spec.read === 'function' ? spec.read : (state) => Number(readPath(state, spec.path, def));
    return {
      names: [name],
      sig: `${name}:log2:${log2From}:${logSpan}`,
      desc: { name, path: spec.path ?? null, type: 'log2', log2From, logSpan, defaultVal: def },
      write(state, out, off) {
        const val = reader(state);
        const safe = Number.isFinite(val) && val > 0 ? val : log2From;
        out[off] = quantI8(Math.log2(safe / Math.max(1e-9, log2From)) / Math.max(1e-9, logSpan));
        return off + 1;
      },
    };
  }

  if (type === 'ratio') {
    const def = Number(spec.defaultVal ?? 0);
    const hasCenter = spec.center !== undefined || spec.scale !== undefined;
    const min = spec.min ?? 0;
    const max = spec.max ?? 1;
    const sigScale = hasCenter ? `c=${spec.center ?? 0},s=${spec.scale ?? 1}` : `r=${min}..${max}`;
    const numRead = typeof spec.read === 'function' ? spec.read : (state) => Number(readPath(state, spec.path, def));
    const denRead = typeof spec.divideBy === 'function'
      ? spec.divideBy
      : (state) => Number(readPath(state, spec.divideBy, 1));
    return {
      names: [name],
      sig: `${name}:ratio:${spec.divideBy ?? 'fn'}:${sigScale}`,
      desc: {
        name,
        path: spec.path ?? null,
        divideBy: typeof spec.divideBy === 'string' ? spec.divideBy : null,
        type: 'ratio',
        ...(hasCenter ? { center: spec.center ?? 0, scale: spec.scale ?? 1 } : { min, max }),
        defaultVal: def,
      },
      write(state, out, off) {
        const num = numRead(state);
        const den = denRead(state);
        const ratio = Number.isFinite(num) && Number.isFinite(den) && Math.abs(den) > 1e-9 ? num / den : def;
        out[off] = quantI8(normalizeValue(ratio, spec));
        return off + 1;
      },
    };
  }

  // Standard numeric linear field (min/max OR center/scale)
  const def = Number(spec.defaultVal ?? (spec.center !== undefined ? spec.center : 0));
  const hasCenter = spec.center !== undefined || spec.scale !== undefined;
  const min = spec.min ?? -1;
  const max = spec.max ?? 1;
  const sigScale = hasCenter ? `c=${spec.center ?? 0},s=${spec.scale ?? 1}` : `r=${min}..${max}`;
  const reader = typeof spec.read === 'function' ? spec.read : (state) => Number(readPath(state, spec.path, def));
  return {
    names: [name],
    sig: `${name}:num:${sigScale}`,
    desc: {
      name,
      path: spec.path ?? null,
      type: 'number',
      ...(hasCenter ? { center: spec.center ?? 0, scale: spec.scale ?? 1 } : { min, max }),
      defaultVal: def,
    },
    write(state, out, off) {
      out[off] = quantI8(normalizeValue(reader(state), spec));
      return off + 1;
    },
  };
}

/**
 * Define a declarative Int8 StateSchema for packing raw game state directly into MicroBot inputs.
 * Returns `{ dim, names, hash, pack(state, out?), toJSON(), verify(meta) }`.
 */
export function defineStateSchema(fields) {
  if (!Array.isArray(fields) || fields.length === 0) {
    throw new Error('defineStateSchema expects a non-empty array of field specs');
  }
  const compiled = fields.map(compileSlot);
  const names = [];
  const sigs = [];
  const descs = [];
  for (let i = 0; i < compiled.length; i += 1) {
    names.push(...compiled[i].names);
    sigs.push(compiled[i].sig);
    descs.push(compiled[i].desc);
  }
  const dim = names.length;
  const hash = fnv1aHex(sigs.join('|'));

  function pack(state, out = new Int8Array(dim)) {
    if (!out || out.length < dim) {
      throw new Error(`StateSchema.pack target buffer too small (${out?.length ?? 0} < ${dim})`);
    }
    let off = 0;
    for (let i = 0; i < compiled.length; i += 1) {
      off = compiled[i].write(state, out, off);
    }
    return out;
  }

  function toJSON() {
    return { dim, hash, names: [...names], fields: descs.map((d) => ({ ...d })) };
  }

  function verify(meta) {
    if (!meta || typeof meta !== 'object') {
      throw new Error(`StateSchema verify failed: missing model metadata (expected hash=${hash}, dim=${dim})`);
    }
    if (meta.scalarDim !== undefined && meta.scalarDim !== dim) {
      throw new Error(`StateSchema dim mismatch: model expects ${meta.scalarDim}, schema produces ${dim}`);
    }
    if (meta.schemaHash && meta.schemaHash !== hash) {
      throw new Error(`StateSchema hash mismatch: model expects ${meta.schemaHash}, schema is ${hash}`);
    }
    return { ok: true, dim, hash };
  }

  return { dim, names, hash, pack, toJSON, verify };
}
