// Browser zero-download-by-default atomic manifest + Cache API loader.
// Ensures opted-out users download 0 bytes, and opted-in bundles commit atomically.
import { fnv1a32 } from './pack.js';

async function fetchWithTimeout(url, timeoutMs, fetchImpl) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetchImpl(url, { signal: ctrl.signal });
    if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
    return new Uint8Array(await res.arrayBuffer());
  } finally {
    clearTimeout(timer);
  }
}

// Minimal valid WASM SIMD v128 module: (module (func (result v128) (i8x16.splat (i32.const 0))))
const SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x08, 0x01, 0x06, 0x00, 0x41, 0x00, 0xfd, 0x0f, 0x0b,
]);

/** Return true if the current JS runtime supports WebAssembly SIMD v128. */
export function supportsWasmSimd() {
  const WA = globalThis.WebAssembly;
  if (!WA || typeof WA.validate !== 'function') return false;
  try {
    return WA.validate(SIMD_PROBE);
  } catch {
    return false;
  }
}

/**
 * Fetch and verify a versioned MicroBot bundle atomically into Cache API.
 * Probes WASM SIMD support and downloads ONLY the single kernel binary needed.
 * Never commits partial files to cache; falls back cleanly on offline/timeout/checksum mismatch.
 */
export async function loadMicroBotBundle({
  manifestUrl,
  cacheName = 'microbot-v1',
  timeoutMs = 8000,
  fetchImpl = globalThis.fetch,
  cachesImpl = globalThis.caches,
  preferSimd = true,
}) {
  const cache = cachesImpl ? await cachesImpl.open(cacheName) : null;
  const manifestRes = await fetchWithTimeout(manifestUrl, timeoutMs, fetchImpl);
  const manifest = JSON.parse(new TextDecoder().decode(manifestRes));
  const base = new URL(manifestUrl, globalThis.location?.href ?? 'http://localhost/');

  async function readAsset(entry) {
    const assetUrl = new URL(entry.url, base).toString();
    if (cache) {
      const hit = await cache.match(assetUrl);
      if (hit) {
        const buf = new Uint8Array(await hit.arrayBuffer());
        if (!entry.fnv1a32 || fnv1a32(buf) === entry.fnv1a32) return { url: assetUrl, bytes: buf, fromCache: true };
      }
    }
    const bytes = await fetchWithTimeout(assetUrl, timeoutMs, fetchImpl);
    if (entry.fnv1a32 && fnv1a32(bytes) !== entry.fnv1a32) {
      throw new Error(`Checksum mismatch for ${entry.url}`);
    }
    return { url: assetUrl, bytes, fromCache: false };
  }

  const assets = [];
  const modelAsset = await readAsset(manifest.model);
  assets.push({ ...modelAsset, type: 'application/octet-stream' });

  let wasmSimdBytes = null;
  let wasmScalarBytes = null;
  const useSimd = preferSimd && supportsWasmSimd() && !!manifest.wasmSimd;
  if (useSimd) {
    try {
      const a = await readAsset(manifest.wasmSimd);
      wasmSimdBytes = a.bytes;
      assets.push({ ...a, type: 'application/wasm' });
    } catch {
      if (manifest.wasmScalar) {
        const a = await readAsset(manifest.wasmScalar);
        wasmScalarBytes = a.bytes;
        assets.push({ ...a, type: 'application/wasm' });
      }
    }
  } else if (manifest.wasmScalar) {
    const a = await readAsset(manifest.wasmScalar);
    wasmScalarBytes = a.bytes;
    assets.push({ ...a, type: 'application/wasm' });
  }

  // Commit atomically ONLY after every required asset succeeded checksum verification.
  if (cache && globalThis.Response) {
    for (const a of assets) {
      if (!a.fromCache) {
        await cache.put(a.url, new globalThis.Response(a.bytes, {
          headers: {
            'Content-Type': a.type,
            'Cache-Control': 'public, max-age=31536000, immutable',
          },
        }));
      }
    }
  }

  return {
    manifest,
    modelBytes: modelAsset.bytes,
    wasmSimdBytes,
    wasmScalarBytes,
  };
}

/** Delete all cached MicroBot assets (for user opt-out / storage cleanup). */
export async function clearMicroBotCache(cacheName = 'microbot-v1', cachesImpl = globalThis.caches) {
  if (!cachesImpl) return false;
  return cachesImpl.delete(cacheName);
}
