import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { compileWasm, MicroBot, packModel } from '../src/index.js';
import {
  APEX_DT,
  APEX_MAPS,
  APEX_N_RAYS,
  APEX_RAY_CH,
  APEX_RUNOFF,
  APEX_SEEN_MAPS,
  APEX_UNSEEN_MAPS,
  buildApexModel,
  createApexCarState,
  encodeApexObs,
  makeApexTrack,
  nearestApexInfo,
  proApexDriver,
  runApexRace,
  stepApexCar,
  wallRiderDriver,
} from '../examples/games/apex-racer.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DIST = path.resolve(HERE, '../dist');
const simdBytes = fs.readFileSync(path.join(DIST, 'microbot-simd.wasm'));

test('Apex Racer: all 6 circuits (x5 seeds) have zero overlapping walls & clean Pro laps', () => {
  assert.deepEqual([...APEX_SEEN_MAPS, ...APEX_UNSEEN_MAPS].sort(), Object.keys(APEX_MAPS).sort());
  for (const mapType of Object.keys(APEX_MAPS)) {
    for (let seed = 1; seed <= 5; seed++) {
      const track = makeApexTrack(mapType, seed);
      const wallLimit = track.halfWidth + APEX_RUNOFF;
      assert.equal(track.pts.length, 160);
      assert.ok(track.pts.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.curv)));

      // Check zero overlapping runoffs/walls across all non-adjacent segments
      let minGap = Infinity;
      for (let i = 0; i < track.nPts; i++) {
        for (let j = i + 14; j < track.nPts; j++) {
          const wrapGap = Math.min(j - i, track.nPts - (j - i));
          if (wrapGap < 14) continue;
          const d = Math.hypot(track.pts[i].x - track.pts[j].x, track.pts[i].y - track.pts[j].y);
          if (d < minGap) minGap = d;
        }
      }
      assert.ok(
        minGap >= 2 * wallLimit + 3.0,
        `${mapType} seed=${seed} wall overlap: minGap=${minGap.toFixed(2)}m < ${(2 * wallLimit + 3.0).toFixed(2)}m`,
      );
    }

    // Pro clean completes >= 1.0 lap with 0 wall hits and < 2% gravel
    const track = makeApexTrack(mapType, 7);
    const car = createApexCarState(track, { slot: 0 });
    for (let t = 0; t < 600; t++) {
      stepApexCar(track, car, proApexDriver(track, car, []), [], APEX_DT);
      assert.ok(Number.isFinite(car.x) && Number.isFinite(car.y) && Number.isFinite(car.vFwd));
    }
    const laps = car.progressSteps / track.nPts;
    const gravelPct = (car.gravelTicks / 600) * 100;
    assert.ok(laps >= 1.0, `proApexDriver must finish >= 1.0 lap on ${mapType}, got ${laps.toFixed(2)}`);
    assert.equal(car.wallHits, 0, `proApexDriver must have 0 wall hits on ${mapType}, got ${car.wallHits}`);
    assert.ok(gravelPct < 2.0, `proApexDriver gravel % too high on ${mapType}: ${gravelPct.toFixed(1)}%`);
  }
});

test('Apex Racer: all 4 coordinate & steering sign invariants hold strictly', () => {
  const track = makeApexTrack('silverstone-gp', 1);
  // 1. steer > 0 increases heading (turn LEFT)
  const c1 = createApexCarState(track, { slot: 0 });
  const h0 = c1.heading;
  stepApexCar(track, c1, { steer: 1, throttle: 0.8, brake: 0, nitro: 0 }, [], APEX_DT);
  assert.ok(c1.heading > h0, 'steer > 0 must turn LEFT (+heading)');

  // 2. signedDist > 0 is LEFT of centerline along leftNormal
  const wp = track.pts[0];
  const leftPt = { x: wp.x + wp.nx * 3, y: wp.y + wp.ny * 3 };
  assert.ok(nearestApexInfo(track, leftPt.x, leftPt.y, 0).signedDist > 2.5, 'leftNormal must produce signedDist > 0');

  // 3. proApexDriver steers RIGHT (< 0) when drifted LEFT, and LEFT (> 0) when drifted RIGHT
  const leftCar = { ...createApexCarState(track, { slot: 0 }), x: wp.x + wp.nx * 4.5, y: wp.y + wp.ny * 4.5, heading: wp.heading };
  const rightCar = { ...createApexCarState(track, { slot: 0 }), x: wp.x - wp.nx * 4.5, y: wp.y - wp.ny * 4.5, heading: wp.heading };
  assert.ok(proApexDriver(track, leftCar, []).steer < 0, 'drifted left must steer right (< 0)');
  assert.ok(proApexDriver(track, rightCar, []).steer > 0, 'drifted right must steer left (> 0)');

  // 4. Dodging a rival on LEFT (relLat > 0) steers RIGHT (< 0)
  const ego = createApexCarState(track, { slot: 0 });
  const rivalLeft = {
    x: ego.x + Math.cos(ego.heading) * 7 - Math.sin(ego.heading) * 1.2,
    y: ego.y + Math.sin(ego.heading) * 7 + Math.cos(ego.heading) * 1.2,
    vx: 0, vy: 0,
  };
  assert.ok(proApexDriver(track, ego, [rivalLeft]).steer < 0, 'rival on left must dodge right (< 0)');
});

test('Apex Racer: anti-wall-ride proof — Pro Clean crushes 0%-brake Wall-Rider', () => {
  for (const mapType of ['monaco-hairpins', 'silverstone-gp', 'suzuka-esses', 'gauntlet-apex']) {
    const track = makeApexTrack(mapType, 11);
    const pro = createApexCarState(track, { slot: 0 });
    const wr = createApexCarState(track, { slot: 0 });
    for (let t = 0; t < 600; t++) {
      stepApexCar(track, pro, proApexDriver(track, pro, []), [], APEX_DT);
      stepApexCar(track, wr, wallRiderDriver(track, wr), [], APEX_DT);
    }
    const proLaps = pro.progressSteps / track.nPts;
    const wrLaps = wr.progressSteps / track.nPts;
    const minMargin = mapType === 'silverstone-gp' ? 0.03 : 0.20;
    assert.ok(
      proLaps >= wrLaps + minMargin,
      `${mapType}: Pro (${proLaps.toFixed(2)}L) must beat Wall-Rider (${wrLaps.toFixed(2)}L) by >= ${minMargin}L`,
    );
    assert.equal(pro.wallHits, 0, `${mapType}: Pro must have 0 wall hits`);
    assert.ok(wr.wallHits >= 2 && (wr.wallTicks + wr.gravelTicks) >= 60, `${mapType}: Wall-Rider must suffer wall/gravel penalty, got hits=${wr.wallHits} wt=${wr.wallTicks} g=${wr.gravelTicks}`);
    if (pro.lap1Tick !== null && wr.lap1Tick !== null) {
      assert.ok(
        pro.lap1Tick <= wr.lap1Tick,
        `${mapType}: Pro lap1 (${pro.lap1Tick}) must be <= Wall-Rider (${wr.lap1Tick})`,
      );
    }
  }
});

test('Apex Racer: sensors are NOT blind in gravel & waypoints never jump across hairpins', () => {
  // Non-blind sensor check: car placed in gravel 0.4 m inside left barrier
  const track = makeApexTrack('silverstone-gp', 3);
  const wp = track.pts[0];
  const wallLimit = track.halfWidth + APEX_RUNOFF;
  const gCar = createApexCarState(track, { slot: 0 });
  gCar.x = wp.x + wp.nx * (wallLimit - 0.4);
  gCar.y = wp.y + wp.ny * (wallLimit - 0.4);
  gCar.heading = wp.heading;
  const obs = encodeApexObs(track, gCar, []);
  let maxDistRay = -1;
  let minDistRay = 99;
  let maxGuide = -2;
  let minGuide = 2;
  for (let r = 0; r < APEX_N_RAYS; r++) {
    const b = r * APEX_RAY_CH;
    const distM = ((obs.polar[b + 0] / 127) + 1) * 0.5 * 32;
    const guide = obs.polar[b + 2] / 127;
    if (distM > maxDistRay) maxDistRay = distM;
    if (distM < minDistRay) minDistRay = distM;
    if (guide > maxGuide) maxGuide = guide;
    if (guide < minGuide) minGuide = guide;
  }
  assert.ok(maxDistRay > 12, `gravel car must still see open track (>12m), got ${maxDistRay.toFixed(1)}m`);
  assert.ok(minDistRay <= 4, `gravel car must see nearby barrier (<=4m), got ${minDistRay.toFixed(1)}m`);
  assert.ok(maxGuide > 0.3, `gravel car must have track-center guide > 0.3, got ${maxGuide.toFixed(2)}`);
  assert.ok(minGuide < -0.3, `gravel car must have barrier guide < -0.3, got ${minGuide.toFixed(2)}`);
  assert.equal(obs.scalar[13], 127, 'surfaceZone scalar must flag gravel/wall (+1)');

  // No waypoint jumping in 4-car races on tightest circuits
  for (const mapType of ['monaco-hairpins', 'gauntlet-apex']) {
    const t = makeApexTrack(mapType, 19);
    const cars = Array.from({ length: 4 }, (_, i) => createApexCarState(t, { slot: i }));
    let maxJump = 0;
    for (let tick = 0; tick < 500; tick++) {
      const ctrls = cars.map((c, i) => proApexDriver(t, c, cars.filter((_, j) => j !== i), { speedMargin: 0.9 + (i % 2) * 0.12 }));
      for (let i = 0; i < cars.length; i++) {
        const sr = stepApexCar(t, cars[i], ctrls[i], cars.filter((_, j) => j !== i), APEX_DT);
        if (Math.abs(sr.deltaWp) > maxJump) maxJump = Math.abs(sr.deltaWp);
      }
    }
    assert.ok(maxJump <= 3, `${mapType}: max waypoint jump must be <= 3, got ${maxJump}`);
  }
});

test('Apex Racer: boost, ice, grip pads, slipstream draft, nitro & punishing non-teleporting walls', () => {
  // Boost pad adds speed + nitro
  const monza = makeApexTrack('monza-oval', 1);
  const bIdx = monza.pts.findIndex((p) => p.surface === 'boost');
  const aIdx = monza.pts.findIndex((p) => p.surface === 'asphalt');
  const onBoost = createApexCarState(monza, { slot: 0 });
  const onAsph = createApexCarState(monza, { slot: 0 });
  onBoost.x = monza.pts[bIdx].x; onBoost.y = monza.pts[bIdx].y; onBoost.heading = monza.pts[bIdx].heading; onBoost.wpIdx = bIdx; onBoost.nitro = 0.5;
  onAsph.x = monza.pts[aIdx].x; onAsph.y = monza.pts[aIdx].y; onAsph.heading = monza.pts[aIdx].heading; onAsph.wpIdx = aIdx; onAsph.nitro = 0.5;
  onBoost.vx = Math.cos(onBoost.heading) * 18; onBoost.vy = Math.sin(onBoost.heading) * 18;
  onAsph.vx = Math.cos(onAsph.heading) * 18; onAsph.vy = Math.sin(onAsph.heading) * 18;
  stepApexCar(monza, onBoost, { steer: 0, throttle: 1, brake: 0, nitro: 0 }, [], APEX_DT);
  stepApexCar(monza, onAsph, { steer: 0, throttle: 1, brake: 0, nitro: 0 }, [], APEX_DT);
  assert.ok(onBoost.vFwd > onAsph.vFwd && onBoost.nitro > onAsph.nitro, 'boost pad must add speed and refill nitro');

  // Ice pad lowers grip & aheadMu drops before arrival
  const iceTrack = makeApexTrack('suzuka-esses', 3);
  const iceStart = iceTrack.pts.findIndex((p) => p.surface === 'ice');
  const preIce = createApexCarState(iceTrack, { slot: 0 });
  const preIdx = (iceStart + iceTrack.nPts - 8) % iceTrack.nPts;
  preIce.x = iceTrack.pts[preIdx].x; preIce.y = iceTrack.pts[preIdx].y; preIce.heading = iceTrack.pts[preIdx].heading; preIce.wpIdx = preIdx;
  const preObs = encodeApexObs(iceTrack, preIce, []);
  const aheadMuDecoded = (preObs.scalar[9] / 127) * 0.50 + 0.80;
  assert.ok(aheadMuDecoded < 0.55, `aheadMu must warn of ice ahead, got ${aheadMuDecoded.toFixed(2)}`);

  const dCar = createApexCarState(iceTrack, { slot: 0 });
  dCar.x = iceTrack.pts[iceStart + 2].x; dCar.y = iceTrack.pts[iceStart + 2].y; dCar.heading = iceTrack.pts[iceStart + 2].heading; dCar.wpIdx = iceStart + 2;
  dCar.vx = Math.cos(dCar.heading) * 20; dCar.vy = Math.sin(dCar.heading) * 20;
  for (let i = 0; i < 6; i++) stepApexCar(iceTrack, dCar, { steer: 1, throttle: 0.9, brake: 0, nitro: 0 }, [], APEX_DT);
  assert.ok(Math.abs(dCar.vLat) > 0.5, `expected real drift vLat on ice, got ${dCar.vLat}`);

  // High-grip pad (mu = 1.28) provides stronger lateral cornering grip than asphalt
  const sil = makeApexTrack('silverstone-gp', 1);
  const gIdx = sil.pts.findIndex((p) => p.surface === 'grip');
  const gCar = createApexCarState(sil, { slot: 0 });
  const nCar = createApexCarState(sil, { slot: 0 });
  gCar.x = sil.pts[gIdx].x; gCar.y = sil.pts[gIdx].y; gCar.heading = sil.pts[gIdx].heading; gCar.wpIdx = gIdx;
  nCar.x = sil.pts[aIdx].x; nCar.y = sil.pts[aIdx].y; nCar.heading = sil.pts[aIdx].heading; nCar.wpIdx = aIdx;
  gCar.vx = Math.cos(gCar.heading) * 22; gCar.vy = Math.sin(gCar.heading) * 22;
  nCar.vx = Math.cos(nCar.heading) * 22; nCar.vy = Math.sin(nCar.heading) * 22;
  for (let i = 0; i < 5; i++) {
    stepApexCar(sil, gCar, { steer: 1, throttle: 1, brake: 0, nitro: 0 }, [], APEX_DT);
    stepApexCar(sil, nCar, { steer: 1, throttle: 1, brake: 0, nitro: 0 }, [], APEX_DT);
  }
  assert.ok(Math.abs(gCar.vLat) < Math.abs(nCar.vLat), 'grip pad must reduce lateral slip compared to asphalt');

  // Slipstream drafting reduces aero drag compared to clean air
  const clean = createApexCarState(monza, { slot: 0 });
  const draft = createApexCarState(monza, { slot: 0 });
  clean.vx = Math.cos(clean.heading) * 28; clean.vy = Math.sin(clean.heading) * 28;
  draft.vx = clean.vx; draft.vy = clean.vy;
  const lead = { x: draft.x + Math.cos(draft.heading) * 8, y: draft.y + Math.sin(draft.heading) * 8, vx: draft.vx, vy: draft.vy };
  stepApexCar(monza, clean, { steer: 0, throttle: 1, brake: 0, nitro: 0 }, [], APEX_DT);
  stepApexCar(monza, draft, { steer: 0, throttle: 1, brake: 0, nitro: 0 }, [lead], APEX_DT);
  assert.equal(draft.drafting, 1);
  assert.ok(draft.vFwd > clean.vFwd, 'drafting must give higher speed than clean air');

  // Punishing barrier wall reflects without teleporting & applies limp penalty
  const wCar = createApexCarState(monza, { slot: 0 });
  const wp = monza.pts[0];
  const wallEdge = monza.halfWidth + APEX_RUNOFF;
  wCar.x = wp.x + wp.nx * (wallEdge - 0.1);
  wCar.y = wp.y + wp.ny * (wallEdge - 0.1);
  wCar.vx = wp.nx * 10 + wp.tx * 16;
  wCar.vy = wp.ny * 10 + wp.ty * 16;
  const px0 = wCar.x; const py0 = wCar.y;
  const sr = stepApexCar(monza, wCar, { steer: 0, throttle: 0.5, brake: 0, nitro: 0 }, [], APEX_DT);
  assert.equal(sr.wallHit, true);
  assert.ok(wCar.wallTicks >= 1 && wCar.wallPenaltyTicks > 0, 'wall hit must log wallTicks and limp penalty');
  assert.ok(wCar.vFwd < 10.0, 'wall hit must heavily scrub tangential speed');
  assert.ok(Math.hypot(wCar.x - px0, wCar.y - py0) < 3.0, 'wall hit must not teleport car');
});

test('Apex Racer: 0-bit WASM SIMD vs JS parity and compact replay recording with grip pads', async () => {
  const { wasmModule } = await compileWasm(simdBytes, null);
  const spec = buildApexModel({ archType: 'hybrid-polar-set', size: 'nano', quant: 'i8', continuous: true, seed: 13 });
  const packed = packModel(spec);
  const simd = MicroBot.load(packed, { wasmModule, forceBackend: 'wasm-simd' });
  const js = MicroBot.load(packed, { forceBackend: 'js' });
  const track = makeApexTrack('gauntlet-apex', 5);
  const ego = createApexCarState(track, { slot: 0 });
  const rival = createApexCarState(track, { slot: 1 });
  const obs = encodeApexObs(track, ego, [rival]);
  assert.deepEqual(
    Array.from(simd.runNamed({ polar: obs.polar, scalar: obs.scalar, entities: obs.entities }, { entityCount: obs.entityCount })),
    Array.from(js.runNamed({ polar: obs.polar, scalar: obs.scalar, entities: obs.entities }, { entityCount: obs.entityCount })),
  );

  const race = runApexRace({
    mapType: 'gauntlet-apex',
    ticks: 120,
    seed: 9,
    recordReplay: true,
    wasmModule,
    entries: [
      { name: 'Pro Clean', kind: 'pro-clean' },
      { name: 'Wall-Rider', kind: 'wall-rider' },
      { name: 'NN', kind: 'microbot', spec },
    ],
  });
  assert.equal(race.standings.length, 3);
  assert.equal(race.replay.version, 1);
  assert.equal(race.replay.unseen, true);
  assert.equal(race.replay.frames.length, 60);
  assert.ok(race.replay.track.pts.some((p) => p[2] === 1), 'replay must include boost pad (1)');
  assert.ok(race.replay.track.pts.some((p) => p[2] === 2), 'replay must include ice pad (2)');
  assert.ok(race.replay.track.pts.some((p) => p[2] === 3), 'replay must include grip pad (3)');
});
