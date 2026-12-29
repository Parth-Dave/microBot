// Apex Racer — Validated Environment, Strict Seen/Unseen Split & MicroBot Championship
//
// Strict Train vs. Unseen Zero-Shot Generalization:
//   SEEN (training + DAgger + PPO + FiLM + StyleTranslator):
//     monza-oval, silverstone-gp, monaco-hairpins, suzuka-esses
//   UNSEEN (HELD-OUT zero-shot evaluation only):
//     rally-cross, gauntlet-apex
//
// Two Primary Metrics:
//   1. Pure Lap Speed (Solo Time Trials, 600 ticks = 30.0s): bestLapSec, lap1TimeSec, avgLaps, wall%, gravel%
//   2. Competitive Multi-Car Racing (520 ticks = 26.0s): avgPos, win%, podium%, passes, blocks, wall%, gravel%
//
// Run: node examples/apex-championship.mjs
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import {
  ACT_HARDTANH,
  ACT_RELU,
  compileWasm,
  createPerceptionGate,
  createRunLogger,
  evaluateZeroShotStyle,
  MicroBot,
  mulberry32,
  normalizeMetricStats,
  packModel,
  trainBC,
  trainES,
  trainPersonality,
  trainPPO,
  trainStyleTranslator,
} from '../src/index.js';
import {
  APEX_DT,
  APEX_MAPS,
  APEX_RUNOFF,
  APEX_SEEN_MAPS,
  APEX_STYLE_METRIC_DEFS,
  APEX_UNSEEN_MAPS,
  bindApexDataset,
  buildApexModel,
  collectApexData,
  createApexCarState,
  encodeApexObs,
  makeApexTrack,
  proApexDriver,
  proBlockerDriver,
  runApexRace,
  stepApexCar,
} from './games/apex-racer.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DIST = path.resolve(HERE, '../dist');
const RUNS_ROOT = path.resolve(HERE, '../artifacts/microbot-runs');
const RUN_ID = 'apex-racer-championship';
const OUT_DIR = path.join(RUNS_ROOT, RUN_ID);
const gzLen = (b) => zlib.gzipSync(b, { level: 9 }).length;
const pad = (v, w) => String(v ?? '-').padEnd(w);
const padL = (v, w) => String(v ?? '-').padStart(w);
const ALL_MAPS = [...APEX_SEEN_MAPS, ...APEX_UNSEEN_MAPS];

/** Assign importance weight so rare braking, recovery, and sharp-corner frames aren't washed out by uniform MSE. */
function weightRow(row) {
  const brakeNorm = (row.targetValues[2] + 1) * 0.5;
  const surfaceZone = row.scalar[13] ?? -127;
  const nearCurv = Math.abs(row.scalar[5] ?? 0) / 127;
  let w = 1.0;
  if (brakeNorm > 0.25) w = Math.max(w, 4.0);
  if (surfaceZone >= 0) w = Math.max(w, 2.5);
  if (nearCurv > 0.35) w = Math.max(w, 1.5);
  return { ...row, weight: w };
}

/** One true DAgger round strictly on APEX_SEEN_MAPS: roll out the student bot, ask Pro driver
 *  what it SHOULD have done on every visited state, and return labeled recovery examples. */
function collectDaggerRound(spec, wasmModule, { ticksPerMap = 320, seed = 6500 } = {}) {
  const bot = MicroBot.load(packModel(spec), { wasmModule });
  const arch = spec.meta?.archType ?? 'polar-conv';
  const out = [];
  for (let mi = 0; mi < APEX_SEEN_MAPS.length; mi++) {
    if (bot.resetMemory) bot.resetMemory();
    const m = APEX_SEEN_MAPS[mi];
    const track = makeApexTrack(m, seed + mi * 23);
    const cars = [
      createApexCarState(track, { slot: 0 }),
      createApexCarState(track, { slot: 1 }),
      createApexCarState(track, { slot: 2 }),
    ];
    for (let t = 0; t < ticksPerMap; t++) {
      const ego = cars[0];
      const rivals = cars.slice(1);
      const obs = encodeApexObs(track, ego, rivals);
      const expert = proApexDriver(track, ego, rivals, { speedMargin: 1.0 });
      if (t % 2 === 0) {
        out.push(weightRow({
          polar: obs.polar,
          scalar: obs.scalar,
          entities: obs.entities,
          entityCount: obs.entityCount,
          targetValues: [expert.steer, expert.throttle * 2 - 1, expert.brake * 2 - 1, expert.nitro ? 1 : -1],
        }));
      }
      const named = arch === 'hybrid-polar-set'
        ? { polar: obs.polar, scalar: obs.scalar, entities: obs.entities }
        : { polar: obs.polar, scalar: obs.scalar };
      const raw = bot.runNamed(named, { entityCount: obs.entityCount });
      const sc = spec.meta?.outputScale ?? 64;
      const stu = {
        steer: Math.max(-1, Math.min(1, raw[0] / sc)),
        throttle: Math.max(0, Math.min(1, (raw[1] / sc + 1) * 0.5)),
        brake: Math.max(0, Math.min(1, (raw[2] / sc + 1) * 0.5)),
        nitro: raw[3] > 0 ? 1 : 0,
      };
      const mix = {
        steer: stu.steer * 0.75 + expert.steer * 0.25,
        throttle: stu.throttle * 0.75 + expert.throttle * 0.25,
        brake: stu.brake * 0.75 + expert.brake * 0.25,
        nitro: stu.nitro,
      };
      stepApexCar(track, ego, mix, rivals, APEX_DT);
      for (let i = 1; i < cars.length; i++) {
        stepApexCar(track, cars[i], proApexDriver(track, cars[i], cars.filter((_, j) => j !== i), { speedMargin: 0.8 + i * 0.1 }), cars.filter((_, j) => j !== i), APEX_DT);
      }
    }
  }
  return out;
}

function trainCont(rawSpec, trData, vaData, { wasmModule, epochs = 50, lr = 0.024, seed = 101, logger = null, stage = 'bc', saveAt = [], daggerRounds = 1, dimWeights = null } = {}) {
  const saved = {};
  const weightedTr = trData.map(weightRow);
  const res = trainBC({
    baseSpec: rawSpec,
    dataset: bindApexDataset(weightedTr, rawSpec),
    valDataset: bindApexDataset(vaData, rawSpec),
    lossType: 'mse',
    outputScale: 64,
    dimWeights,
    epochs,
    batchSize: 32,
    lr,
    lrSchedule: 'cosine',
    wasmModule,
    seed,
    logger,
    stage,
  });
  let finalSpec = res.bestSpec;
  let finalMetrics = res.bestMetrics;
  let totalMs = res.elapsedMs;
  let combined = [...weightedTr];

  for (let dRound = 1; dRound <= daggerRounds; dRound++) {
    const dagRows = collectDaggerRound(finalSpec, wasmModule, { ticksPerMap: 320, seed: seed + 6000 + dRound * 313 });
    combined = [...combined, ...dagRows];
    const resD = trainBC({
      baseSpec: finalSpec,
      dataset: bindApexDataset(combined, finalSpec),
      valDataset: bindApexDataset(vaData, finalSpec),
      lossType: 'mse',
      outputScale: 64,
      dimWeights,
      epochs: Math.max(20, Math.round(epochs * (dRound === 1 ? 0.55 : 0.4))),
      batchSize: 32,
      lr: lr * (dRound === 1 ? 0.65 : 0.45),
      lrSchedule: 'cosine',
      wasmModule,
      seed: seed + 777 * dRound,
      logger,
      stage: logger ? `${stage}-dagger-${dRound}` : stage,
    });
    finalSpec = resD.bestSpec;
    finalMetrics = resD.bestMetrics;
    totalMs += resD.elapsedMs;
  }

  for (const ep of saveAt) {
    if (ep === 0) saved[0] = rawSpec;
    else if (ep === epochs) saved[ep] = res.bestSpec;
    else {
      saved[ep] = trainBC({
        baseSpec: rawSpec,
        dataset: bindApexDataset(weightedTr, rawSpec),
        valDataset: bindApexDataset(vaData, rawSpec),
        lossType: 'mse',
        outputScale: 64,
        dimWeights,
        epochs: ep,
        batchSize: 32,
        lr,
        lrSchedule: 'cosine',
        wasmModule,
        seed,
      }).bestSpec;
    }
  }
  const packed = packModel(finalSpec);
  return {
    spec: finalSpec,
    saved,
    gzBytes: gzLen(packed),
    wireBytes: packed.length,
    r2: finalMetrics.r2,
    mae: finalMetrics.mae,
    loss: finalMetrics.loss,
    quantGap: finalMetrics.quantGap,
    trainMs: totalMs,
  };
}

function aggregateSeries(entries, races) {
  const byName = new Map();
  for (const e of entries) {
    byName.set(e.name, {
      name: e.name, kind: e.labelKind ?? e.kind, cost: e.cost ?? '-',
      races: 0, wins: 0, podiums: 0, posSum: 0, lapsSum: 0, lap1Sum: 0, lap1Cnt: 0,
      bestLapSum: 0, bestLapCnt: 0, spdSum: 0, maxSpdSum: 0, driftSum: 0, brkSum: 0,
      ovtSum: 0, blkPSum: 0, blkNSum: 0, cntSum: 0, wallSum: 0, wallPctSum: 0,
      gravelSum: 0, offSum: 0, nitroSum: 0, safeSum: 0, scoreSum: 0,
    });
  }
  for (const r of races) {
    for (const s of r.standings) {
      const a = byName.get(s.name);
      if (!a) continue;
      a.races += 1;
      if (s.finishPos === 1) a.wins += 1;
      if (s.finishPos <= 3) a.podiums += 1;
      a.posSum += s.finishPos;
      a.lapsSum += s.lapsCompleted;
      if (s.lap1TimeSec !== null) { a.lap1Sum += s.lap1TimeSec; a.lap1Cnt += 1; }
      if (s.bestLapSec !== null) { a.bestLapSum += s.bestLapSec; a.bestLapCnt += 1; }
      a.spdSum += s.avgSpeed;
      a.maxSpdSum += s.maxSpeed;
      a.driftSum += s.peakDriftDeg;
      a.brkSum += s.brakingPct;
      a.ovtSum += s.overtakesMade;
      a.blkPSum += s.blocksMade;
      a.blkNSum += s.blocksSuffered;
      a.cntSum += s.carContacts;
      a.wallSum += s.wallHits;
      a.wallPctSum += s.wallPct;
      a.gravelSum += s.gravelPct;
      a.offSum += s.offTrackPct;
      a.nitroSum += s.nitroUsedPct;
      a.safeSum += s.cleanSafety;
      a.scoreSum += s.score;
    }
  }
  return [...byName.values()]
    .map((a) => ({
      name: a.name, kind: a.kind, cost: a.cost, races: a.races,
      winPct: Number(((a.wins / a.races) * 100).toFixed(1)),
      podiumPct: Number(((a.podiums / a.races) * 100).toFixed(1)),
      avgPos: Number((a.posSum / a.races).toFixed(2)),
      avgLaps: Number((a.lapsSum / a.races).toFixed(2)),
      avgLap1Sec: a.lap1Cnt > 0 ? Number((a.lap1Sum / a.lap1Cnt).toFixed(2)) : null,
      bestLapSec: a.bestLapCnt > 0 ? Number((a.bestLapSum / a.bestLapCnt).toFixed(2)) : null,
      avgSpeed: Number((a.spdSum / a.races).toFixed(2)),
      maxSpeed: Number((a.maxSpdSum / a.races).toFixed(1)),
      peakDriftDeg: Number((a.driftSum / a.races).toFixed(1)),
      brakingPct: Number((a.brkSum / a.races).toFixed(1)),
      overtakes: Number((a.ovtSum / a.races).toFixed(2)),
      blocksMade: Number((a.blkPSum / a.races).toFixed(2)),
      blocksSuf: Number((a.blkNSum / a.races).toFixed(2)),
      collisions: Number((a.cntSum / a.races).toFixed(2)),
      wallHits: Number((a.wallSum / a.races).toFixed(2)),
      wallPct: Number((a.wallPctSum / a.races).toFixed(2)),
      gravelPct: Number((a.gravelSum / a.races).toFixed(2)),
      offTrackPct: Number((a.offSum / a.races).toFixed(2)),
      nitroUsedPct: Number((a.nitroSum / a.races).toFixed(1)),
      cleanSafety: Number((a.safeSum / a.races).toFixed(1)),
      avgScore: Number((a.scoreSum / a.races).toFixed(2)),
    }))
    .sort((a, b) => a.avgPos - b.avgPos || b.avgScore - a.avgScore);
}

function runSeries(entries, maps, racesPerMap, { ticks = 520, seedBase = 1000, wasmModule } = {}) {
  const all = [];
  const seenRaces = [];
  const unseenRaces = [];
  const byMap = {};
  for (let mi = 0; mi < maps.length; mi++) {
    const m = maps[mi];
    const isUnseen = APEX_UNSEEN_MAPS.includes(m);
    const mr = [];
    for (let g = 0; g < racesPerMap; g++) {
      const r = runApexRace({ entries, mapType: m, ticks, seed: seedBase + mi * 101 + g * 19, gridOffset: g % entries.length, wasmModule });
      all.push(r);
      mr.push(r);
      if (isUnseen) unseenRaces.push(r); else seenRaces.push(r);
    }
    byMap[m] = aggregateSeries(entries, mr);
  }
  return {
    overall: aggregateSeries(entries, all),
    seen: aggregateSeries(entries, seenRaces),
    unseen: aggregateSeries(entries, unseenRaces),
    byMap,
    totalRaces: all.length,
  };
}

function printTable(title, rows) {
  console.log(`\n  ${title}`);
  console.log(`  ${pad('Racer', 22)} ${pad('Cost', 8)} ${padL('Pos', 5)} ${padL('Win%', 6)} ${padL('Pod%', 6)} ${padL('Laps', 5)} ${padL('BestL', 6)} ${padL('Spd', 5)} ${padL('Brk%', 5)} ${padL('Wall%', 6)} ${padL('Grvl%', 6)} ${padL('Pass', 5)} ${padL('Blk+', 5)} ${padL('N2O%', 5)}`);
  for (const r of rows) {
    console.log(`  ${pad(r.name, 22)} ${pad(r.cost, 8)} ${padL(r.avgPos.toFixed(2), 5)} ${padL(r.winPct.toFixed(1), 6)} ${padL(r.podiumPct.toFixed(1), 6)} ${padL(r.avgLaps.toFixed(2), 5)} ${padL(r.bestLapSec != null ? r.bestLapSec.toFixed(1) + 's' : 'DNF', 6)} ${padL(r.avgSpeed.toFixed(1), 5)} ${padL(r.brakingPct.toFixed(1), 5)} ${padL(r.wallPct.toFixed(2), 6)} ${padL(r.gravelPct.toFixed(1), 6)} ${padL(r.overtakes.toFixed(1), 5)} ${padL(r.blocksMade.toFixed(1), 5)} ${padL(r.nitroUsedPct.toFixed(0), 5)}`);
  }
}

function summarizeTT(entries, maps, { ticks = 600, seedBase = 2222, wasmModule }) {
  const out = [];
  for (const e of entries) {
    const byMap = {};
    let lapsS = 0, l1S = 0, l1C = 0, blS = 0, blC = 0, spdS = 0, brkS = 0, whS = 0, wpS = 0, gS = 0;
    for (let mi = 0; mi < maps.length; mi++) {
      const m = maps[mi];
      const r = runApexRace({ mapType: m, ticks, seed: seedBase + mi * 31, wasmModule, entries: [e] }).standings[0];
      byMap[m] = r;
      lapsS += r.lapsCompleted;
      if (r.lap1TimeSec !== null) { l1S += r.lap1TimeSec; l1C += 1; }
      if (r.bestLapSec !== null) { blS += r.bestLapSec; blC += 1; }
      spdS += r.avgSpeed; brkS += r.brakingPct; whS += r.wallHits; wpS += r.wallPct; gS += r.gravelPct;
    }
    const k = maps.length;
    out.push({
      name: e.name,
      cost: e.cost,
      avgLaps: Number((lapsS / k).toFixed(2)),
      avgLap1Sec: l1C > 0 ? Number((l1S / l1C).toFixed(2)) : null,
      bestLapSec: blC > 0 ? Number((blS / blC).toFixed(2)) : null,
      avgSpeed: Number((spdS / k).toFixed(2)),
      brakingPct: Number((brkS / k).toFixed(1)),
      wallHits: Number((whS / k).toFixed(2)),
      wallPct: Number((wpS / k).toFixed(2)),
      gravelPct: Number((gS / k).toFixed(2)),
      byMap,
    });
  }
  return out.sort((a, b) => b.avgLaps - a.avgLaps || (a.bestLapSec ?? 99) - (b.bestLapSec ?? 99));
}

function collectStyleReplays(count = 360, seed = 808) {
  const rng = mulberry32(seed);
  const rows = [];
  const mets = [];
  const styles = ['smooth', 'fast', 'drift'];
  for (let i = 0; i < count; i++) {
    const style = styles[i % 3];
    const mapType = APEX_SEEN_MAPS[i % APEX_SEEN_MAPS.length]; // strictly seen maps
    const track = makeApexTrack(mapType, 300 + (i % 8) * 17);
    const car = createApexCarState(track, { slot: 0 });
    const warm = 20 + (i % 80);
    for (let w = 0; w < warm; w++) stepApexCar(track, car, proApexDriver(track, car, []), [], APEX_DT);
    const obs = encodeApexObs(track, car, []);
    const margin = style === 'fast' ? 1.15 : (style === 'smooth' ? 0.82 : 1.02);
    const ctrl = proApexDriver(track, car, [], { speedMargin: margin, nitroThreshold: style === 'fast' ? 0.15 : 0.65 });
    const target = {
      steer: style === 'drift' ? Math.max(-1, Math.min(1, ctrl.steer * 1.25 + (rng() < 0.25 ? (ctrl.steer >= 0 ? 0.20 : -0.20) : 0))) : ctrl.steer,
      throttle: style === 'smooth' ? Math.min(0.85, ctrl.throttle) : ctrl.throttle,
      brake: style === 'fast' ? ctrl.brake * 0.75 : ctrl.brake,
      nitro: style === 'fast' ? ctrl.nitro : 0,
    };
    const sim = { ...car };
    for (let k = 0; k < 16; k++) stepApexCar(track, sim, k < 4 ? target : proApexDriver(track, sim, [], { speedMargin: margin }), [], APEX_DT);
    const m = {
      avgSpeed: sim.speedSum / Math.max(1, sim.tick),
      cleanSafety: Math.max(0, 100 - (sim.gravelTicks / Math.max(1, sim.tick)) * 220 - (sim.wallTicks / Math.max(1, sim.tick)) * 800 - sim.wallHits * 18),
      peakDriftDeg: sim.peakDriftDeg,
    };
    mets.push(m);
    rows.push({
      polar: obs.polar, scalar: obs.scalar, entities: obs.entities, entityCount: obs.entityCount,
      targetValues: [target.steer, target.throttle * 2 - 1, target.brake * 2 - 1, target.nitro ? 1 : -1],
      metrics: m,
    });
  }
  const norm = normalizeMetricStats(mets, APEX_STYLE_METRIC_DEFS);
  for (const r of rows) r.styleZ = norm.encode(r.metrics);
  return { rows, metricStats: norm.defs };
}

function auditReplays(replays) {
  const agg = new Map();
  for (const r of replays) {
    const pts = r.track.pts;
    const hw = r.track.halfWidth;
    const wall = hw + (r.track.runoff || APEX_RUNOFF);
    for (let ci = 0; ci < r.cars.length; ci++) {
      const name = r.cars[ci].name;
      if (!agg.has(name)) agg.set(name, { frames: 0, brk: 0, grvl: 0, wall: 0, maxWallRun: 0, crashes: 0 });
      const a = agg.get(name);
      let curWall = 0;
      for (const fr of r.frames) {
        const f = fr[ci];
        a.frames += 1;
        if (f[8]) a.brk += 1;
        let bestD = Infinity;
        for (let i = 0; i < pts.length; i++) {
          const d = Math.hypot(f[0] - pts[i][0], f[1] - pts[i][1]);
          if (d < bestD) bestD = d;
        }
        if (bestD > hw + 0.6) a.grvl += 1;
        if (bestD >= wall - 0.35) {
          a.wall += 1;
          curWall += 1;
          if (curWall > a.maxWallRun) a.maxWallRun = curWall;
        } else {
          curWall = 0;
        }
      }
      a.crashes += (r.events || []).filter((e) => e.type === 'crash' && e.actor === name).length;
    }
  }
  console.log('\n[Post-Run Replay Audit] Braking %, Gravel %, Wall-Contact %, Max Consecutive Wall Frames');
  const rows = [];
  for (const [name, a] of agg) {
    const brkPct = Number(((a.brk / a.frames) * 100).toFixed(1));
    const grvlPct = Number(((a.grvl / a.frames) * 100).toFixed(1));
    const wallPct = Number(((a.wall / a.frames) * 100).toFixed(2));
    rows.push({ name, brkPct, grvlPct, wallPct, maxWallRun: a.maxWallRun, crashes: a.crashes });
    console.log(`  ${pad(name, 22)} brk=${padL(brkPct.toFixed(1) + '%', 6)}  grvl=${padL(grvlPct.toFixed(1) + '%', 6)}  wall=${padL(wallPct.toFixed(2) + '%', 6)}  maxWallRun=${padL(a.maxWallRun + 'f', 4)}  crashes=${padL(a.crashes, 2)}`);
  }
  return rows;
}

async function main() {
  const t0 = Date.now();
  const simdBytes = fs.readFileSync(path.join(DIST, 'microbot-simd.wasm'));
  const scalarBytes = fs.readFileSync(path.join(DIST, 'microbot-scalar.wasm'));
  const { wasmModule, backend } = await compileWasm(simdBytes, scalarBytes);

  console.log(`\n============================================================================================`);
  console.log(`  Apex Racer — Validated Physics & Strict Seen/Unseen Benchmark (${backend})`);
  console.log(`  SEEN (train):    ${APEX_SEEN_MAPS.join(', ')}`);
  console.log(`  UNSEEN (test):   ${APEX_UNSEEN_MAPS.join(', ')}`);
  console.log(`============================================================================================`);

  // 1. State Firewall Audit
  const gate = createPerceptionGate({
    allow: ['x', 'y', 'vFwd', 'vLat', 'omega', 'nitro', 'drafting', 'polar', 'scalar', 'entities'],
    deny: ['rngSeed', 'secretTrackFuture', 'opponentPlannedAction'],
  });
  const audit = gate.audit({ x: 1, y: 2, vFwd: 10, nitro: 0.8, rngSeed: 42, secretTrackFuture: 99, opponentPlannedAction: 1 });
  console.log(`\n[Firewall Audit] Visible=${audit.visibleLeafFields}/${audit.totalLeafFields} | Blocked=${audit.deniedPaths.join(', ')}`);

  // 2. Collect training & validation data STRICTLY from APEX_SEEN_MAPS
  const vaData = collectApexData({ count: 500, seed: 5002, seedBase: 8500, maps: APEX_SEEN_MAPS });
  const trData = collectApexData({ count: 2800, seed: 5001, seedBase: 100, maps: APEX_SEEN_MAPS });

  const logger = createRunLogger({
    dir: RUNS_ROOT,
    runId: RUN_ID,
    meta: {
      game: 'racer',
      gameLabel: 'Apex Racer (Validated Physics)',
      title: 'Apex Racer: Validated Walls/Sensors, Pad Mechanics & Seen vs. Unseen Zero-Shot',
      arch: 'hybrid-polar-set-mid-i8',
      quant: 'i8',
      size: 'mid',
      backend,
      metricDefs: {
        score: { label: 'Race Score', unit: 'pts', higherBetter: true },
        lapsCompleted: { label: 'Laps', unit: 'laps', higherBetter: true },
        bestLapSec: { label: 'Best Lap', unit: 's', higherBetter: false },
        avgSpeed: { label: 'Avg Speed', unit: 'm/s', higherBetter: true },
        wallPct: { label: 'Wall Contact', unit: '%', higherBetter: false },
        gravelPct: { label: 'Gravel', unit: '%', higherBetter: false },
      },
    },
  });

  // 3. Train 4 models from scratch strictly on APEX_SEEN_MAPS (importance-weighted BC + dimWeights + DAgger!)
  const dimWeights = [1.5, 1.0, 3.0, 1.0]; // focus gradient on steering + rare threshold braking
  console.log('\n[Phase 1] From-Scratch Training on 4 SEEN Maps (Importance-Weighted BC + dimWeights + DAgger)...');
  const nano = trainCont(
    buildApexModel({ archType: 'polar-conv', size: 'nano', quant: 'i8', continuous: true, hiddenAct: ACT_RELU, seed: 11 }),
    trData, vaData, { wasmModule, epochs: 45, lr: 0.024, seed: 11, daggerRounds: 1, dimWeights },
  );
  const small = trainCont(
    buildApexModel({ archType: 'polar-conv', size: 'small', quant: 'i8', continuous: true, hiddenAct: ACT_RELU, seed: 22 }),
    trData, vaData, { wasmModule, epochs: 50, lr: 0.024, seed: 22, daggerRounds: 1, dimWeights },
  );
  const tern = trainCont(
    buildApexModel({ archType: 'polar-conv', size: 'small', quant: 'ternary', continuous: true, hiddenAct: ACT_HARDTANH, seed: 33 }),
    trData, vaData, { wasmModule, epochs: 80, lr: 0.026, seed: 33, daggerRounds: 1, dimWeights },
  );
  const foundBC = trainCont(
    buildApexModel({
      archType: 'hybrid-polar-set',
      size: 'mid',
      quant: 'i8',
      continuous: true,
      hiddenAct: ACT_RELU,
      hidden: [64, 64],
      attention: true,
      recurrent: true,
      residual: true,
      seed: 44,
    }),
    trData, vaData, { wasmModule, epochs: 50, lr: 0.022, seed: 44, logger, stage: 'bc-foundation', saveAt: [0, 5, 15, 50], daggerRounds: 2, dimWeights },
  );

  console.log(`  nano Int8 Cont (ReLU, 45 ep):            ${nano.gzBytes} B gz | R2=${nano.r2} | MAE=${nano.mae} | gap=${nano.quantGap}`);
  console.log(`  small Int8 Cont (ReLU, 50 ep):           ${small.gzBytes} B gz | R2=${small.r2} | MAE=${small.mae} | gap=${small.quantGap}`);
  console.log(`  small 1.58b Cont (HardTanh, 80 ep):      ${tern.gzBytes} B gz | R2=${tern.r2} | MAE=${tern.mae} | gap=${tern.quantGap}`);
  console.log(`  Foundation (Attn+Mem+Res) BC+2xDag: ${foundBC.gzBytes} B gz | R2=${foundBC.r2} | MAE=${foundBC.mae} | gap=${foundBC.quantGap}`);

  // Phase 2: Continuous PPO (Critic + GAE + KL-to-BC) racing against Pro Clean & Pro Blocker on SEEN maps!
  console.log('\n[Phase 2] Continuous PPO Post-Training on Foundation (16 updates, Critic+GAE, SEEN maps only)...');
  const ppoMaps = ['monza-oval', 'silverstone-gp', 'monaco-hairpins', 'suzuka-esses'];
  const foundPPO = trainPPO({
    baseSpec: foundBC.spec,
    refSpec: foundBC.spec,
    actionType: 'continuous',
    updates: 16,
    episodesPerUpdate: 4,
    ppoEpochs: 2,
    lr: 0.0022,
    criticLr: 0.008,
    klBeta: 0.14,
    clipEps: 0.2,
    gamma: 0.96,
    gaeLambda: 0.92,
    actionStd: 0.16,
    minActionStd: 0.06,
    outputScale: 64,
    wasmModule,
    seed: 606,
    stage: 'ppo-tune',
    logger,
    collectRollout: (bot, evalSeed, { sampleAction }) => {
      const m = ppoMaps[Math.abs(evalSeed) % ppoMaps.length];
      const track = makeApexTrack(m, evalSeed);
      const cars = [
        createApexCarState(track, { slot: Math.abs(evalSeed) % 3 }),
        createApexCarState(track, { slot: (Math.abs(evalSeed) + 1) % 3 }),
        createApexCarState(track, { slot: (Math.abs(evalSeed) + 2) % 3 }),
      ];
      const steps = [];
      let score = 0;
      const ticks = 300;
      for (let t = 0; t < ticks; t++) {
        const ego = cars[0];
        const rivals = cars.slice(1);
        const obs = encodeApexObs(track, ego, rivals);
        const memState = bot.readMemory ? bot.readMemory(64, 0) : null;
        const raw = bot.runNamed({ polar: obs.polar, scalar: obs.scalar, entities: obs.entities }, { entityCount: obs.entityCount });
        const act = sampleAction(raw);
        const ctrl = {
          steer: Math.max(-1, Math.min(1, act[0])),
          throttle: Math.max(0, Math.min(1, (act[1] + 1) * 0.5)),
          brake: Math.max(0, Math.min(1, (act[2] + 1) * 0.5)),
          nitro: act[3] > 0 ? 1 : 0,
        };
        const sr = stepApexCar(track, ego, ctrl, rivals, APEX_DT);
        for (let i = 1; i < cars.length; i++) {
          const rv = cars.filter((_, j) => j !== i);
          const rc = i === 1 ? proBlockerDriver(track, cars[i], rv) : proApexDriver(track, cars[i], rv);
          stepApexCar(track, cars[i], rc, rv, APEX_DT);
        }
        // Dense aligned step reward: progress + speed, strongly penalizing gravel & walls!
        const r = sr.deltaWp * 1.6
          + (ego.vFwd / 30) * 0.08
          - (sr.inGravel ? 0.65 : 0)
          - (sr.wallHit ? 2.5 : 0)
          - (ego.wallPenaltyTicks > 0 ? 0.25 : 0);
        score += r;
        if (t % 2 === 0) {
          steps.push({
            inputs: obs.polar,
            extraWrites: [
              { off: foundBC.spec.meta.scalarOff, data: obs.scalar },
              { off: foundBC.spec.meta.entitiesOff, data: obs.entities },
            ],
            entityCount: obs.entityCount,
            memState,
            criticObs: Array.from(obs.scalar, (v) => v / 127),
            action: act,
            reward: r,
          });
        }
      }
      return { steps, score };
    },
  });
  const foundSpec = foundPPO.bestSpec;
  const foundPacked = packModel(foundSpec);
  console.log(`  Foundation PPO ready: ${gzLen(foundPacked)} B gz (PPO best=${foundPPO.bestScore.toFixed(1)})`);

  // 4. Freeze Foundation Base and train 4 +128 B FiLM chips STRICTLY on seen maps with aligned rewards!
  console.log('\n[Phase 3] Training 4 Racecraft FiLM Chips (base frozen, SEEN maps only, strict wall/gravel penalties)...');
  let chipSpec = foundSpec;
  const chipDefs = [
    { name: 'apex-smooth', prompt: 'clean smooth apex precision zero wall hits', reward: (s) => s.lapsCompleted * 260 + s.cleanSafety * 2.5 - s.gravelPct * 7.0 - s.wallPct * 18.0 - s.wallHits * 36.0 },
    { name: 'late-braker', prompt: 'aggressive fast nitro late braker top speed', reward: (s) => s.lapsCompleted * 260 + s.avgSpeed * 3.5 + s.overtakesMade * 14 + s.nitroUsedPct * 0.4 - s.gravelPct * 5.0 - s.wallPct * 14.0 - s.wallHits * 28.0 },
    { name: 'drifter', prompt: 'stylish wide drift slide angle', reward: (s) => s.lapsCompleted * 240 + s.peakDriftDeg * 1.4 + s.avgDriftDeg * 3.5 - s.gravelPct * 6.0 - s.wallPct * 16.0 - s.wallHits * 30.0 },
    { name: 'blocker', prompt: 'defensive line blocker protecting lead', reward: (s) => s.lapsCompleted * 260 + (5 - s.finishPos) * 18 + s.blocksMade * 12 - s.gravelPct * 5.5 - s.wallPct * 15.0 - s.wallHits * 28.0 },
  ];
  for (const cd of chipDefs) {
    const res = trainPersonality({
      baseSpec: chipSpec,
      chipName: cd.name,
      textPrompt: cd.prompt,
      generations: 12,
      popSize: 5,
      sigma: 12.0,
      lr: 8.0,
      seed: 950 + cd.name.length * 31,
      logger,
      backend: wasmModule ? 'wasm-simd' : 'js',
      evaluate: (cand, evalSeed, cName) => {
        let sum = 0;
        const ms = ['silverstone-gp', 'monaco-hairpins', 'suzuka-esses'];
        for (let i = 0; i < ms.length; i++) {
          const race = runApexRace({
            mapType: ms[i], ticks: 380, seed: evalSeed + i * 23, gridOffset: i % 4, wasmModule,
            entries: [
              { name: 'cand', kind: 'microbot', spec: cand, chip: cName },
              { name: 'p1', kind: 'pro-clean' },
              { name: 'p2', kind: 'pro-blocker' },
              { name: 'p3', kind: 'pro-clean', speedMargin: 0.9 },
            ],
          });
          sum += cd.reward(race.standings.find((s) => s.name === 'cand'));
        }
        return sum / ms.length;
      },
    });
    chipSpec = res.bestSpec;
    console.log(`  Chip '${cd.name}' trained (score=${res.bestScore.toFixed(1)})`);
  }

  // Learned StyleTranslator (strictly on seen maps)
  const { rows: stRows, metricStats } = collectStyleReplays(360, 808);
  const styleTr = trainStyleTranslator({
    baseSpec: foundSpec,
    metricDefs: metricStats,
    mode: 'hindsight',
    dataset: bindApexDataset(stRows, foundSpec),
    lossType: 'mse',
    outputScale: 64,
    epochs: 32,
    batchSize: 24,
    lr: 0.04,
    freezeBase: true,
    wasmModule,
    seed: 808,
  });
  const zeroShotStyle = evaluateZeroShotStyle({
    spec: styleTr.spec,
    wasmModule,
    evaluateEpisode: (bot, _z, s) => {
      const race = runApexRace({
        mapType: 'silverstone-gp', ticks: 360, seed: s, wasmModule,
        entries: [{ name: 'st', kind: 'microbot', model: bot }],
      });
      const m = race.standings[0];
      return { metrics: { avgSpeed: m.avgSpeed, cleanSafety: m.cleanSafety, peakDriftDeg: m.peakDriftDeg } };
    },
  });
  console.log(`  Learned StyleTranslator zero-shot: ${zeroShotStyle.alignedAxes}/${zeroShotStyle.totalAxes} axes aligned (avgGain=${zeroShotStyle.avgControlGain})`);

  // Pre-load reusable bots
  const nanoBot = MicroBot.load(packModel(nano.spec), { wasmModule });
  const smallBot = MicroBot.load(packModel(small.spec), { wasmModule });
  const ternBot = MicroBot.load(packModel(tern.spec), { wasmModule });
  const foundBot = MicroBot.load(packModel(chipSpec), { wasmModule });
  const makeChip = (name) => { const b = MicroBot.load(packModel(chipSpec), { wasmModule }); b.useChip(name); return b; };
  const cSmooth = makeChip('apex-smooth');
  const cLate = makeChip('late-braker');
  const cDrift = makeChip('drifter');
  const cBlock = makeChip('blocker');

  // 5. METRIC 1 — Pure Lap Speed (Solo Time Trials, 600 ticks = 30.0s, Seen vs Unseen Zero-Shot!)
  const ttEntries = [
    { name: 'Pro Clean', kind: 'pro-clean', cost: '0 B' },
    { name: 'Wall-Rider (0% brk)', kind: 'wall-rider', cost: '0 B' },
    { name: 'nano Int8', kind: 'microbot', model: nanoBot, cost: `${(nano.gzBytes / 1024).toFixed(2)} KB` },
    { name: 'small 1.58b HT', kind: 'microbot', model: ternBot, cost: `${(tern.gzBytes / 1024).toFixed(2)} KB` },
    { name: 'small Int8', kind: 'microbot', model: smallBot, cost: `${(small.gzBytes / 1024).toFixed(2)} KB` },
    { name: 'Foundation Pro', kind: 'microbot', model: foundBot, cost: `${(gzLen(foundPacked) / 1024).toFixed(2)} KB` },
    { name: 'Found: apex-smooth', kind: 'microbot', model: cSmooth, chip: 'apex-smooth', cost: '+128 B' },
    { name: 'Found: late-braker', kind: 'microbot', model: cLate, chip: 'late-braker', cost: '+128 B' },
    { name: 'Found: drifter', kind: 'microbot', model: cDrift, chip: 'drifter', cost: '+128 B' },
    { name: 'Found: blocker', kind: 'microbot', model: cBlock, chip: 'blocker', cost: '+128 B' },
  ];
  const ttSeen = summarizeTT(ttEntries, APEX_SEEN_MAPS, { ticks: 600, seedBase: 2222, wasmModule });
  const ttUnseen = summarizeTT(ttEntries, APEX_UNSEEN_MAPS, { ticks: 600, seedBase: 4444, wasmModule });
  const printTT = (title, rows) => {
    console.log(`\n[Metric 1 — Pure Lap Speed] ${title}`);
    console.log(`  ${pad('Driver', 22)} ${pad('Cost', 8)} ${padL('Laps', 5)} ${padL('BestL', 6)} ${padL('Lap1', 6)} ${padL('Spd', 5)} ${padL('Brk%', 5)} ${padL('Wall%', 6)} ${padL('Grvl%', 6)} ${padL('Hits', 5)}`);
    for (const r of rows) {
      console.log(`  ${pad(r.name, 22)} ${pad(r.cost, 8)} ${padL(r.avgLaps.toFixed(2), 5)} ${padL(r.bestLapSec != null ? r.bestLapSec.toFixed(2) + 's' : 'DNF', 6)} ${padL(r.avgLap1Sec != null ? r.avgLap1Sec.toFixed(2) + 's' : 'DNF', 6)} ${padL(r.avgSpeed.toFixed(1), 5)} ${padL(r.brakingPct.toFixed(1), 5)} ${padL(r.wallPct.toFixed(2), 6)} ${padL(r.gravelPct.toFixed(1), 6)} ${padL(r.wallHits.toFixed(1), 5)}`);
    }
  };
  printTT('SEEN MAPS (4 circuits avg, 30.0s solo)', ttSeen);
  printTT('UNSEEN ZERO-SHOT MAPS (rally-cross + gauntlet-apex, 30.0s solo)', ttUnseen);

  // 6. METRIC 2 — Competitive Multi-Car Racing (520 ticks = 26.0s)
  console.log('\n[Metric 2 — Competitive Multi-Car Racing] Champ 1: 8-Car GP (6 maps x 6 grids = 36 races)');
  const gpColors = ['#c7d4df', '#f06e6e', '#ffd166', '#58d5f7', '#6fb2ff', '#5de0a6', '#ff8c42', '#b78cff'];
  const grid1 = [
    { name: 'Pro Clean', kind: 'pro-clean', labelKind: 'script', cost: '0 B', color: gpColors[0] },
    { name: 'Pro Blocker', kind: 'pro-blocker', labelKind: 'script', cost: '0 B', color: gpColors[1] },
    { name: 'nano Int8', kind: 'microbot', model: nanoBot, labelKind: 'microbot', cost: `${(nano.gzBytes / 1024).toFixed(2)} KB`, color: gpColors[2] },
    { name: 'small 1.58b HT', kind: 'microbot', model: ternBot, labelKind: 'ternary', cost: `${(tern.gzBytes / 1024).toFixed(2)} KB`, color: gpColors[3] },
    { name: 'small Int8', kind: 'microbot', model: smallBot, labelKind: 'microbot', cost: `${(small.gzBytes / 1024).toFixed(2)} KB`, color: gpColors[4] },
    { name: 'Foundation Pro', kind: 'microbot', model: foundBot, labelKind: 'foundation', cost: `${(gzLen(foundPacked) / 1024).toFixed(2)} KB`, color: gpColors[5] },
    { name: 'Found: blocker', kind: 'microbot', model: cBlock, chip: 'blocker', labelKind: 'chip', cost: '+128 B', color: gpColors[6] },
    { name: 'Found: late-braker', kind: 'microbot', model: cLate, chip: 'late-braker', labelKind: 'chip', cost: '+128 B', color: gpColors[7] },
  ];
  const champ1 = runSeries(grid1, ALL_MAPS, 6, { ticks: 520, seedBase: 1000, wasmModule });
  printTable('CHAMP 1 OVERALL (36 races across all 6 maps)', champ1.overall);
  printTable('CHAMP 1 SEEN (24 races: monza, silverstone, monaco, suzuka)', champ1.seen);
  printTable('CHAMP 1 UNSEEN ZERO-SHOT (12 races: rally-cross, gauntlet-apex)', champ1.unseen);

  console.log('\n[Metric 2 — Competitive Multi-Car Racing] Champ 2: Personalities (6 maps x 5 grids = 30 races)');
  const pColors = ['#c7d4df', '#f06e6e', '#5de0a6', '#4fd1c5', '#ffa94d', '#e85d75', '#b78cff'];
  const grid2 = [
    { name: 'Pro Clean', kind: 'pro-clean', labelKind: 'script', cost: '0 B', color: pColors[0] },
    { name: 'Pro Blocker', kind: 'pro-blocker', labelKind: 'script', cost: '0 B', color: pColors[1] },
    { name: 'Foundation Pro', kind: 'microbot', model: foundBot, labelKind: 'foundation', cost: `${(gzLen(foundPacked) / 1024).toFixed(2)} KB`, color: pColors[2] },
    { name: 'Found: apex-smooth', kind: 'microbot', model: cSmooth, chip: 'apex-smooth', labelKind: 'chip', cost: '+128 B', color: pColors[3] },
    { name: 'Found: drifter', kind: 'microbot', model: cDrift, chip: 'drifter', labelKind: 'chip', cost: '+128 B', color: pColors[4] },
    { name: 'Found: blocker', kind: 'microbot', model: cBlock, chip: 'blocker', labelKind: 'chip', cost: '+128 B', color: pColors[5] },
    { name: 'Found: late-braker', kind: 'microbot', model: cLate, chip: 'late-braker', labelKind: 'chip', cost: '+128 B', color: pColors[6] },
  ];
  const champ2 = runSeries(grid2, ALL_MAPS, 5, { ticks: 520, seedBase: 3000, wasmModule });
  printTable('CHAMP 2 OVERALL (30 races across all 6 maps)', champ2.overall);
  printTable('CHAMP 2 SEEN (20 races)', champ2.seen);
  printTable('CHAMP 2 UNSEEN ZERO-SHOT (10 races)', champ2.unseen);

  // 7. Record 14 replays (6 GP + 6 Personality + 2 Evolution, incl. BOTH unseen maps!)
  console.log('\n[Phase 4] Recording 14 Apex Racer replays (6 GP + 6 Personality + 2 Evolution)...');
  const replays = [];
  for (let mi = 0; mi < ALL_MAPS.length; mi++) {
    const m = ALL_MAPS[mi];
    const tag = APEX_MAPS[m].unseen ? ' [UNSEEN]' : '';
    const gp = runApexRace({ entries: grid1, mapType: m, ticks: 520, seed: 1000 + mi * 101, gridOffset: mi % grid1.length, wasmModule, recordReplay: true });
    replays.push({ id: `gp-${m}`, category: 'gp', mapType: m, label: `8-Car GP · ${APEX_MAPS[m].label}${tag}`, ...gp.replay, standings: gp.standings });
    const ps = runApexRace({ entries: grid2, mapType: m, ticks: 520, seed: 3000 + mi * 101, gridOffset: mi % grid2.length, wasmModule, recordReplay: true });
    replays.push({ id: `persona-${m}`, category: 'persona', mapType: m, label: `Personalities · ${APEX_MAPS[m].label}${tag}`, ...ps.replay, standings: ps.standings });
  }

  const ep0 = MicroBot.load(packModel(foundBC.saved[0]), { wasmModule });
  const ep5 = MicroBot.load(packModel(foundBC.saved[5]), { wasmModule });
  const ep15 = MicroBot.load(packModel(foundBC.saved[15]), { wasmModule });
  const ep50 = MicroBot.load(packModel(foundBC.saved[50]), { wasmModule });
  const evoGrid = [
    { name: 'Ep 0 (Untrained)', kind: 'microbot', model: ep0, labelKind: 'evo', cost: 'random', color: '#f06e6e' },
    { name: 'Ep 5 (Early)', kind: 'microbot', model: ep5, labelKind: 'evo', cost: 'ep 5', color: '#ffa94d' },
    { name: 'Ep 15 (Mid)', kind: 'microbot', model: ep15, labelKind: 'evo', cost: 'ep 15', color: '#f4c66a' },
    { name: 'Ep 50 (BC)', kind: 'microbot', model: ep50, labelKind: 'evo', cost: 'ep 50', color: '#4fd1c5' },
    { name: 'PPO Pro (Tuned)', kind: 'microbot', model: foundBot, labelKind: 'foundation', cost: 'BC+PPO', color: '#5de0a6' },
    { name: 'Pro Clean', kind: 'pro-clean', labelKind: 'script', cost: '0 B', color: '#c7d4df' },
  ];
  for (const m of ['monaco-hairpins', 'gauntlet-apex']) {
    const tag = APEX_MAPS[m].unseen ? ' [UNSEEN]' : '';
    const ev = runApexRace({ entries: evoGrid, mapType: m, ticks: 520, seed: 7777 + m.length * 13, gridOffset: 0, wasmModule, recordReplay: true });
    replays.push({ id: `evo-${m}`, category: 'evo', mapType: m, label: `Training Over Time · ${APEX_MAPS[m].label}${tag}`, ...ev.replay, standings: ev.standings });
  }

  // 8. Post-Run Automated Replay Audit
  const replayAudit = auditReplays(replays);

  const report = {
    version: 1,
    backend,
    timestamp: new Date().toISOString(),
    seenMaps: APEX_SEEN_MAPS,
    unseenMaps: APEX_UNSEEN_MAPS,
    firewallAudit: audit,
    maps: APEX_MAPS,
    models: {
      nano: { gzBytes: nano.gzBytes, wireBytes: nano.wireBytes, r2: nano.r2, mae: nano.mae, gap: nano.quantGap },
      small: { gzBytes: small.gzBytes, wireBytes: small.wireBytes, r2: small.r2, mae: small.mae, gap: small.quantGap },
      smallTernaryHT: { gzBytes: tern.gzBytes, wireBytes: tern.wireBytes, r2: tern.r2, mae: tern.mae, gap: tern.quantGap },
      foundationBC: { gzBytes: foundBC.gzBytes, wireBytes: foundBC.wireBytes, r2: foundBC.r2, mae: foundBC.mae, gap: foundBC.quantGap },
      foundationPPO: { gzBytes: gzLen(foundPacked), wireBytes: foundPacked.length, ppoBest: foundPPO.bestScore },
    },
    zeroShotStyle,
    timeTrialsSeen: ttSeen,
    timeTrialsUnseen: ttUnseen,
    champ1,
    champ2,
    replayAudit,
    elapsedMs: Date.now() - t0,
  };

  const bundle = packModel(chipSpec);
  logger.saveCheckpoint('apex-foundation.mbot', bundle);
  logger.finish({
    metaPatch: {
      wireBytes: bundle.length, gzBytes: gzLen(bundle), params: foundBot.stats().paramCount,
      arenaBytes: foundBot.stats().arenaUsedBytes, macsPerForward: foundBot.stats().macsPerForward,
    },
    summary: { champion: champ1.overall[0].name, totalRaces: champ1.totalRaces + champ2.totalRaces, replays: replays.length, elapsedSec: Number((report.elapsedMs / 1000).toFixed(1)) },
    evalData: {
      comparison: champ1.overall.map((r) => ({
        label: r.name,
        kind: r.kind === 'script' ? 'static' : r.kind === 'chip' ? 'personality' : r.kind === 'foundation' ? 'base' : 'model',
        gzBytes: r.cost.endsWith('KB') ? Math.round(parseFloat(r.cost) * 1024) : 0,
        chipBytes: 128,
        metrics: { score: r.avgScore, lapsCompleted: r.avgLaps, bestLapSec: r.bestLapSec, avgSpeed: r.avgSpeed, wallPct: r.wallPct, gravelPct: r.gravelPct },
      })),
    },
  });

  fs.mkdirSync(OUT_DIR, { recursive: true });
  fs.writeFileSync(path.join(OUT_DIR, 'report.json'), JSON.stringify(report, null, 2) + '\n', 'utf8');
  fs.writeFileSync(path.join(OUT_DIR, 'replays.json'), JSON.stringify({ replays }), 'utf8');
  console.log(`\nDone in ${(report.elapsedMs / 1000).toFixed(1)}s! Saved report.json + ${replays.length} replays -> ${OUT_DIR}\n`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
