// Offline, dependency-free experiments. No generated output goes into the shipped examples.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { compileWasm } from 'microbot';
import { keeperStudy } from './keeper.mjs';
import { beaconStudy } from './beacon.mjs';
import { dodgeStudy } from './dodge.mjs';
import { paceStudy } from './pace.mjs';

const args = process.argv.slice(2);
const studies = { keeper: keeperStudy, beacon: beaconStudy, dodge: dodgeStudy, pace: paceStudy };
const repeat = args.includes('--repeat');
const names = args.filter((arg) => arg !== '--repeat');
if (names.some((name) => !Object.hasOwn(studies, name))) {
  throw new Error('Use npm run experiments -- [keeper|beacon|dodge|pace] [--repeat]');
}
const kernel = (name) => readFileSync(new URL('../../dist/microbot-' + name + '.wasm', import.meta.url));
const { wasmModule, backend } = await compileWasm(kernel('simd'), kernel('scalar'));
const dir = new URL('../../artifacts/experiments/', import.meta.url);
mkdirSync(dir, { recursive: true });
for (const [i, [name, study]] of Object.entries(studies).entries()) {
  if (names.length && !names.includes(name)) continue;
  const firstSeed = (repeat ? 2000000 : 1000000) + 100000 * i;
  const report = study(wasmModule, firstSeed);
  const file = name + (repeat ? '-repeat' : '') + '.json';
  writeFileSync(new URL(file, dir), JSON.stringify({ backend, ...report }, null, 2) + '\n');
  console.log('artifacts/experiments/' + file, backend, report.matches, 'matches per condition from seed', firstSeed);
  if (name === 'keeper' || name === 'beacon') {
    const rates = {};
    for (const [condition, rows] of Object.entries(report.results)) {
      rates[condition] = Object.fromEntries(Object.entries(rows).map(([key, row]) =>
        [key, row.savePct ?? row.interceptPct]));
    }
    console.log(name === 'keeper' ? 'Shots saved (%)' : 'Targets intercepted (%)');
    console.table(rates);
    if (name === 'keeper') {
      console.log('Save rates around the switch at kick 25 (%)');
      console.table(['frozen', 'running', 'quickAverage', 'fast', 'slow', 'delayed'].map((mode) => {
        const values = report.timeline[mode].savePct;
        return { mode, k24: values[23], k25: values[24], k26: values[25], k27: values[26], k28: values[27] };
      }));
    }
  } else if (name === 'dodge') {
    console.table(Object.entries(report.results).map(([name, { runs, vsFlat, ...metrics }]) =>
      ({ name, ...metrics, raw: runs[0].bytes ?? 'script', vsFlat: vsFlat.delta })));
  } else {
    console.table(report.results);
    console.log('Scripted throttle cap', report.throttle);
  }
}
