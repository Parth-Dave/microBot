import { gzipSync } from 'node:zlib';

export const mean = (xs) => xs.reduce((s, x) => s + x, 0) / xs.length;
export const round = (x) => Number(x.toFixed(4));
export const size = (bytes) => ({ bytes: bytes.length, gzip: gzipSync(bytes, { level: 9 }).length });

// The independent unit is a whole match. Pair both policies on the same seed.
export function difference(values, reference) {
  if (values.length < 2 || values.length !== reference.length) throw new RangeError('Need paired matches');
  const deltas = values.map((x, i) => x - reference[i]);
  const delta = mean(deltas);
  const variance = deltas.reduce((sum, d) => sum + (d - delta) ** 2, 0) / (deltas.length - 1);
  const radius = 1.96 * Math.sqrt(variance / deltas.length);
  return { delta: round(delta), interval95: [round(delta - radius), round(delta + radius)] };
}
