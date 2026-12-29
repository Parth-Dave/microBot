// Apex Racer — Validated Physics-First 2D Racing Engine for MicroBot.
//
// Coordinate & Steering Convention (strictly right-handed, unit-tested):
//   +X right, +Y up
//   forward    = ( cos(heading), sin(heading))
//   leftNormal = (-sin(heading), cos(heading))
//   steer > 0  => turn LEFT  (+omega)
//   steer < 0  => turn RIGHT (-omega)
//   signedDist > 0 => car is LEFT of centerline  (recover with steer < 0)
//   relLat > 0     => rival is LEFT of ego car   (dodge with steer < 0)
import {
  buildQuickModel,
  MicroBot,
  mulberry32,
} from '../../src/index.js';

export const APEX_DT = 0.05; // 20 Hz physics tick
export const APEX_RUNOFF = 3.2; // gravel runoff width beyond asphalt before barrier wall
export const APEX_N_RAYS = 12;
export const APEX_RAY_CH = 4; // [wallOrRivalDist, dangerFlag, trackCenterGuide, forwardAlign]
export const APEX_SCALAR_DIM = 14; // [vFwd, vLat, omega, signedDist, headingErr, nearCurv, midCurv, farCurv, localMu, aheadMu, aheadBoost, nitro, drafting, surfaceZone]
export const APEX_ENTITY_MAX = 4;
export const APEX_ENTITY_DIM = 6; // [relFwd, relLat, relVx, relVy, danger, active]

export const APEX_SEEN_MAPS = ['monza-oval', 'silverstone-gp', 'monaco-hairpins', 'suzuka-esses'];
export const APEX_UNSEEN_MAPS = ['rally-cross', 'gauntlet-apex'];

export const APEX_DISCRETE_ACTIONS = [
  { id: 0, name: 'hard-brake', steer: 0.0, throttle: 0.0, brake: 1.0, nitro: 0 },
  { id: 1, name: 'brake-left', steer: 0.72, throttle: 0.15, brake: 0.75, nitro: 0 },
  { id: 2, name: 'brake-right', steer: -0.72, throttle: 0.15, brake: 0.75, nitro: 0 },
  { id: 3, name: 'soft-left', steer: 0.45, throttle: 0.9, brake: 0.0, nitro: 0 },
  { id: 4, name: 'soft-right', steer: -0.45, throttle: 0.9, brake: 0.0, nitro: 0 },
  { id: 5, name: 'full-straight', steer: 0.0, throttle: 1.0, brake: 0.0, nitro: 0 },
  { id: 6, name: 'nitro-straight', steer: 0.0, throttle: 1.0, brake: 0.0, nitro: 1 },
];

export const APEX_MAPS = {
  'monza-oval': {
    label: 'Monza Speedway',
    desc: 'High-speed straights and sweeping turns with 2 straight boost pads for drafting & nitro passes',
    pads: '2x Boost',
    unseen: false,
    halfWidth: 7.4,
  },
  'silverstone-gp': {
    label: 'Silverstone GP',
    desc: 'Flowing Grand Prix corners with a high-grip apex pad in the fast chicane',
    pads: '1x Grip Apex',
    unseen: false,
    halfWidth: 6.4,
  },
  'monaco-hairpins': {
    label: 'Monaco Hairpins',
    desc: 'Wide-spaced technical street circuit with a high-grip hairpin exit pad',
    pads: '1x Grip Exit',
    unseen: false,
    halfWidth: 5.6,
  },
  'suzuka-esses': {
    label: 'Suzuka Esses',
    desc: 'Rhythmic S-curves featuring an ice drift pad and a straight boost pad',
    pads: '1x Ice + 1x Boost',
    unseen: false,
    halfWidth: 6.2,
  },
  'rally-cross': {
    label: 'Rally Cross',
    desc: 'Held-out zero-shot mixed circuit with 2 boost pads, 2 ice drift pads & 1 grip pad',
    pads: '2x Boost + 2x Ice + 1x Grip',
    unseen: true,
    halfWidth: 7.0,
  },
  'gauntlet-apex': {
    label: 'Gauntlet Apex',
    desc: 'Held-out zero-shot testbed: boost straight into hairpin trap, ice S-bend & turbo grip apex',
    pads: 'Boost Trap + Ice S + Grip Apex',
    unseen: true,
    halfWidth: 5.8,
  },
};

export const APEX_STYLE_METRIC_DEFS = [
  {
    key: 'avgSpeed',
    label: 'Raw Pace',
    desc: 'High average speed fast aggressive throttle and nitro use',
    keywords: ['fast', 'speed', 'pace', 'quick', 'aggressive', 'late', 'nitro', 'push'],
    higherIsBetter: true,
  },
  {
    key: 'cleanSafety',
    label: 'Clean Precision',
    desc: 'Safe smooth clean driving staying on asphalt with zero wall hits',
    keywords: ['safe', 'clean', 'smooth', 'precision', 'careful', 'apex', 'steady'],
    higherIsBetter: true,
  },
  {
    key: 'peakDriftDeg',
    label: 'Drift Angle',
    desc: 'Sideways drift slide loose tail-out cornering angle',
    keywords: ['drift', 'drifter', 'slide', 'slip', 'sideways', 'loose', 'stylish'],
    higherIsBetter: true,
  },
];

const clamp = (v, lo, hi) => (v < lo ? lo : (v > hi ? hi : v));
const qI8 = (v) => clamp(Math.round(clamp(v, -1, 1) * 127), -127, 127);
const wrapAngle = (a) => {
  let x = a;
  while (x > Math.PI) x -= Math.PI * 2;
  while (x < -Math.PI) x += Math.PI * 2;
  return x;
};

/** Closed Catmull-Rom spline interpolation between 4 control points. */
function catmullRom(p0, p1, p2, p3, t) {
  const t2 = t * t;
  const t3 = t2 * t;
  return [
    0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3),
    0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3),
  ];
}

function mapControlPoints(mapType, seed) {
  const rng = mulberry32(seed);
  const jitter = (amp) => (rng() * 2 - 1) * amp;

  if (mapType === 'monza-oval') {
    return [
      [68, 0], [62, 32], [30, 42], [-30, 42],
      [-62, 32], [-68, 0], [-62, -32], [-30, -42],
      [30, -42], [62, -32],
    ].map(([x, y]) => [x + jitter(1.8), y + jitter(1.5)]);
  }
  if (mapType === 'monaco-hairpins') {
    // Widened spacing so opposite hairpin legs always clear 2*(hw+runoff) + 4m across all seeds
    return [
      [88, 0], [78, 44], [32, 56], [16, 22], [-18, 22],
      [-34, 58], [-82, 52], [-92, 6], [-64, -22],
      [-86, -56], [-32, -64], [14, -36], [52, -60], [86, -34],
    ].map(([x, y]) => [x + jitter(1.2), y + jitter(1.2)]);
  }
  if (mapType === 'suzuka-esses') {
    return [
      [90, 0], [82, 46], [42, 62], [16, 26], [-14, 58],
      [-46, 30], [-76, 52], [-94, 10], [-78, -36],
      [-36, -60], [8, -34], [46, -60], [84, -36],
    ].map(([x, y]) => [x + jitter(1.4), y + jitter(1.4)]);
  }
  if (mapType === 'rally-cross') {
    return [
      [88, 0], [76, 42], [34, 62], [-20, 38], [-68, 56],
      [-92, 12], [-72, -38], [-26, -58], [22, -32],
      [62, -54], [92, -26],
    ].map(([x, y]) => [x + jitter(1.8), y + jitter(1.6)]);
  }
  if (mapType === 'gauntlet-apex') {
    // Fast boost straight -> hard braking hairpin -> flowing ice S-bend -> high-grip sweeping apex
    return [
      [96, 0], [88, 40], [42, 42], [-6, 42], [-58, 42],
      [-94, 30], [-92, -8], [-58, -14], [-34, -48],
      [2, -24], [38, -56], [84, -42],
    ].map(([x, y]) => [x + jitter(1.2), y + jitter(1.2)]);
  }
  // silverstone-gp (default flowing Grand Prix circuit)
  return [
    [76, 0], [68, 34], [34, 48], [0, 30], [-32, 48],
    [-68, 34], [-80, -2], [-60, -38], [-22, -48],
    [16, -34], [52, -48], [76, -24],
  ].map(([x, y]) => [x + jitter(1.5), y + jitter(1.5)]);
}

/** Build a smooth 160-waypoint Catmull-Rom racing circuit with arc lengths, curvatures & pad surfaces. */
export function makeApexTrack(mapType = 'silverstone-gp', seed = 1, nPts = 160) {
  const def = APEX_MAPS[mapType] ?? APEX_MAPS['silverstone-gp'];
  const ctrl = mapControlPoints(mapType, seed);
  const m = ctrl.length;

  // Dense sample -> arc-length resample for perfectly even waypoint spacing
  const dense = [];
  const samplesPerSeg = 24;
  let totalLen = 0;
  for (let i = 0; i < m; i++) {
    const p0 = ctrl[(i + m - 1) % m];
    const p1 = ctrl[i];
    const p2 = ctrl[(i + 1) % m];
    const p3 = ctrl[(i + 2) % m];
    for (let s = 0; s < samplesPerSeg; s++) {
      const pt = catmullRom(p0, p1, p2, p3, s / samplesPerSeg);
      if (dense.length > 0) {
        const prev = dense[dense.length - 1];
        totalLen += Math.hypot(pt[0] - prev.x, pt[1] - prev.y);
      }
      dense.push({ x: pt[0], y: pt[1], s: totalLen });
    }
  }
  totalLen += Math.hypot(dense[0].x - dense[dense.length - 1].x, dense[0].y - dense[dense.length - 1].y);

  const pts = [];
  let di = 0;
  for (let k = 0; k < nPts; k++) {
    const targetS = (k / nPts) * totalLen;
    while (di < dense.length - 2 && dense[di + 1].s < targetS) di++;
    const a = dense[di];
    const b = dense[(di + 1) % dense.length];
    const segS = di === dense.length - 1 ? totalLen - a.s : b.s - a.s;
    const t = segS > 1e-6 ? clamp((targetS - a.s) / segS, 0, 1) : 0;
    pts.push({
      x: a.x + (b.x - a.x) * t,
      y: a.y + (b.y - a.y) * t,
      s: targetS,
      surface: 'asphalt',
      mu: 1.0,
    });
  }

  const avgSegLen = totalLen / nPts;
  for (let i = 0; i < nPts; i++) {
    const prev = pts[(i + nPts - 1) % nPts];
    const curr = pts[i];
    const next = pts[(i + 1) % nPts];
    const tx = next.x - prev.x;
    const ty = next.y - prev.y;
    const len = Math.hypot(tx, ty) || 1;
    curr.tx = tx / len;
    curr.ty = ty / len;
    curr.nx = -curr.ty; // left normal
    curr.ny = curr.tx;
    curr.heading = Math.atan2(curr.ty, curr.tx);
  }
  // Signed curvature kappa in rad/m (positive = left bend, negative = right bend)
  for (let i = 0; i < nPts; i++) {
    const prev = pts[(i + nPts - 2) % nPts];
    const next = pts[(i + 2) % nPts];
    pts[i].curv = wrapAngle(next.heading - prev.heading) / Math.max(0.5, 4 * avgSegLen);
  }

  const paintPad = (start, len, surface, mu) => {
    for (let d = 0; d < len; d++) {
      const p = pts[(start + d + nPts) % nPts];
      p.surface = surface;
      p.mu = mu;
    }
  };

  // Assign distinct pad mechanics per map
  if (mapType === 'monza-oval') {
    paintPad(16, 6, 'boost', 1.05);
    paintPad(96, 6, 'boost', 1.05);
  } else if (mapType === 'silverstone-gp') {
    paintPad(36, 10, 'grip', 1.28);
  } else if (mapType === 'monaco-hairpins') {
    paintPad(118, 10, 'grip', 1.28);
  } else if (mapType === 'suzuka-esses') {
    paintPad(58, 14, 'ice', 0.36);
    paintPad(128, 6, 'boost', 1.05);
  } else if (mapType === 'rally-cross') {
    paintPad(16, 6, 'boost', 1.05);
    paintPad(120, 6, 'boost', 1.05);
    paintPad(44, 12, 'ice', 0.36);
    paintPad(94, 10, 'ice', 0.36);
    paintPad(70, 10, 'grip', 1.28);
  } else if (mapType === 'gauntlet-apex') {
    // Boost straight feeding into hairpin braking zone, then ice drift S-bend, then turbo grip apex
    paintPad(22, 10, 'boost', 1.05);
    paintPad(78, 14, 'ice', 0.36);
    paintPad(126, 12, 'grip', 1.28);
  }

  return { mapType, label: def.label, halfWidth: def.halfWidth, totalLen, avgSegLen, pts, nPts, seed };
}

function segDist(x, y, ax, ay, bx, by) {
  const vx = bx - ax;
  const vy = by - ay;
  const l2 = vx * vx + vy * vy;
  const t = l2 > 1e-9 ? clamp(((x - ax) * vx + (y - ay) * vy) / l2, 0, 1) : 0;
  return Math.hypot(x - (ax + t * vx), y - (ay + t * vy));
}

export function nearestApexInfo(track, x, y, hintIdx = 0) {
  const { pts, nPts } = track;
  let bestIdx = ((hintIdx % nPts) + nPts) % nPts;
  let bestD2 = Infinity;
  // Tight local window prevents snapping across nearby hairpin legs (3 * ~3.5m = >200 m/s max jump)
  for (let d = -3; d <= 3; d++) {
    const i = (hintIdx + d + nPts) % nPts;
    const dx = x - pts[i].x;
    const dy = y - pts[i].y;
    const d2 = dx * dx + dy * dy;
    if (d2 < bestD2) { bestD2 = d2; bestIdx = i; }
  }
  const fallbackDist = track.halfWidth + APEX_RUNOFF + 5.0;
  if (bestD2 > fallbackDist * fallbackDist) {
    for (let i = 0; i < nPts; i++) {
      const dx = x - pts[i].x;
      const dy = y - pts[i].y;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) { bestD2 = d2; bestIdx = i; }
    }
  }
  const wp = pts[bestIdx];
  const prev = pts[(bestIdx + nPts - 1) % nPts];
  const next = pts[(bestIdx + 1) % nPts];
  const dx = x - wp.x;
  const dy = y - wp.y;
  // +signedDist = LEFT of centerline (matches leftNormal = (-ty, tx))
  const signedDist = -wp.ty * dx + wp.tx * dy;
  const absDist = Math.min(
    segDist(x, y, prev.x, prev.y, wp.x, wp.y),
    segDist(x, y, wp.x, wp.y, next.x, next.y),
  );
  return { idx: bestIdx, wp, signedDist, dist: absDist };
}

export function createApexCarState(track, { slot = 0, name = 'car', kind = 'script', color = '#5de0a6' } = {}) {
  const row = Math.floor(slot / 2);
  const col = slot % 2;
  const wpIdx = ((track.nPts - row * 2) % track.nPts + track.nPts) % track.nPts;
  const wp = track.pts[wpIdx];
  const lane = (col === 0 ? 1 : -1) * Math.min(1.8, track.halfWidth * 0.34);
  const x = wp.x + wp.nx * lane;
  const y = wp.y + wp.ny * lane;
  return {
    name, kind, color,
    x, y,
    vx: Math.cos(wp.heading) * 6.0,
    vy: Math.sin(wp.heading) * 6.0,
    heading: wp.heading,
    omega: 0,
    vFwd: 6.0,
    vLat: 0,
    steer: 0, throttle: 0, brake: 0, usingNitro: 0,
    nitro: 1.0,
    drafting: 0,
    wpIdx,
    progressSteps: -row * 2,
    completedFullLaps: 0,
    lastLapTick: 0,
    lap1Tick: null,
    bestLapSec: null,
    offTrackTicks: 0,
    gravelTicks: 0,
    wallTicks: 0,
    wallPenaltyTicks: 0,
    wallHits: 0,
    brakingTicks: 0,
    carContacts: 0,
    overtakesMade: 0,
    blocksMade: 0,
    blocksSuffered: 0,
    speedSum: 0,
    maxSpeed: 6.0,
    driftDegSum: 0,
    peakDriftDeg: 0,
    nitroUsedTicks: 0,
    tick: 0,
    onWallCooldown: 0,
  };
}

/** Real 2D momentum, traction-circle, slipstream, nitro, pad mechanics & punishing barrier walls (20 Hz). */
export function stepApexCar(track, car, ctrl, rivals = [], dt = APEX_DT) {
  const steerCmd = clamp(Number(ctrl?.steer) || 0, -1, 1);
  const throttleCmd = clamp(Number(ctrl?.throttle) || 0, 0, 1);
  const brakeCmd = clamp(Number(ctrl?.brake) || 0, 0, 1);

  const cosH = Math.cos(car.heading);
  const sinH = Math.sin(car.heading);
  // Decompose world velocity into car frame: vFwd (+forward), vLat (+left)
  let vFwd = car.vx * cosH + car.vy * sinH;
  let vLat = -car.vx * sinH + car.vy * cosH;

  // Check surface & traction
  const info0 = nearestApexInfo(track, car.x, car.y, car.wpIdx);
  const offAsphalt = info0.dist > track.halfWidth;
  const inGravel = info0.dist > track.halfWidth + 0.6;
  let mu = info0.wp.mu ?? 1.0;
  let rollDrag = 0.26;
  let dragBase = 0.0115;
  let stripThrust = 0;

  if (car.wallPenaltyTicks > 0) car.wallPenaltyTicks -= 1;
  const limpFactor = car.wallPenaltyTicks > 0 ? 0.35 : 1.0;

  if (inGravel) {
    mu = 0.42;
    rollDrag = 2.8;
    dragBase = 0.038;
    car.gravelTicks += 1;
  } else if (offAsphalt) {
    mu = 0.88;
    rollDrag = 0.48;
  } else if (info0.wp.surface === 'boost') {
    stripThrust = 14.5 * limpFactor;
    car.nitro = clamp(car.nitro + 0.34 * dt, 0, 1);
  }

  const wantNitro = !inGravel && car.wallPenaltyTicks <= 0 && Boolean(ctrl?.nitro) && car.nitro > 0.12 && brakeCmd < 0.25 && throttleCmd > 0.4;

  // Check slipstream drafting behind any rival car
  let drafting = 0;
  for (let i = 0; i < rivals.length; i++) {
    const r = rivals[i];
    const dx = r.x - car.x;
    const dy = r.y - car.y;
    const fwd = dx * cosH + dy * sinH;
    const lat = -dx * sinH + dy * cosH;
    if (fwd > 3.2 && fwd < 16.0 && Math.abs(lat) < 2.2) {
      drafting = 1;
      break;
    }
  }
  car.drafting = drafting;
  if (drafting) car.nitro = clamp(car.nitro + 0.14 * dt, 0, 1);
  else car.nitro = clamp(car.nitro + 0.03 * dt, 0, 1);

  if (wantNitro) {
    car.nitro = Math.max(0, car.nitro - 0.36 * dt);
    car.nitroUsedTicks += 1;
  }
  if (brakeCmd > 0.25) car.brakingTicks += 1;

  // Longitudinal forces (aero drag reduced 38% while drafting; gravel severely caps speed)
  const dragCoeff = drafting && !inGravel ? dragBase * 0.62 : dragBase;
  const maxEngineThrust = inGravel ? throttleCmd * 13.0 : throttleCmd * (22.0 + (wantNitro ? 11.5 : 0));
  const thrust = maxEngineThrust * limpFactor + stripThrust;
  const braking = brakeCmd * 32.0 * mu;
  const aero = dragCoeff * vFwd * Math.abs(vFwd) + rollDrag * vFwd;
  const aLong = thrust - braking - aero;
  vFwd = Math.max(0, vFwd + aLong * dt);

  // Smooth yaw / steering rate (positive steer = turn LEFT = +omega)
  const spdFac = clamp(vFwd / 9.5, 0.25, 1.0);
  const targetOmega = steerCmd * 2.55 * spdFac * clamp(mu, 0.52, 1.05);
  car.omega = car.omega * 0.52 + targetOmega * 0.48;
  car.heading = wrapAngle(car.heading + car.omega * dt);

  // Lateral tire friction capped by traction circle (high-grip pads give real extra cornering bite!)
  const nCos = Math.cos(car.heading);
  const nSin = Math.sin(car.heading);
  const wx = vFwd * cosH - vLat * sinH;
  const wy = vFwd * sinH + vLat * cosH;
  const nvFwd = wx * nCos + wy * nSin;
  let nvLat = -wx * nSin + wy * nCos;

  const latMax = mu * 26.0 * (1.0 - brakeCmd * 0.24);
  const latAccel = clamp(-nvLat * 6.8 * mu, -latMax, latMax);
  nvLat += latAccel * dt;

  // Back to world coordinates & integrate position
  car.vx = nvFwd * nCos - nvLat * nSin;
  car.vy = nvFwd * nSin + nvLat * nCos;
  car.x += car.vx * dt;
  car.y += car.vy * dt;

  // Punishing barrier walls (NO bobsled wall-riding exploit, NO teleporting!)
  const info = nearestApexInfo(track, car.x, car.y, info0.idx);
  const wallLimit = track.halfWidth + APEX_RUNOFF;
  let wallHit = false;
  if (car.onWallCooldown > 0) car.onWallCooldown -= 1;

  if (info.dist >= wallLimit - 0.20) {
    const sign = info.signedDist >= 0 ? 1 : -1;
    // Outward normal pointing from centerline toward barrier
    const nx = info.wp.nx * sign;
    const ny = info.wp.ny * sign;

    if (info.dist > wallLimit) {
      // Strictly push just inside barrier along inward normal
      const pen = info.dist - (wallLimit - 0.05);
      car.x -= nx * pen;
      car.y -= ny * pen;
      const vOut = car.vx * nx + car.vy * ny;
      if (vOut > 0.4) {
        const vTanX = car.vx - nx * vOut;
        const vTanY = car.vy - ny * vOut;
        // Heavy crash scrub (0.25x) + gentle inward bounce so cars never stick flat to walls
        const bounce = Math.max(2.2, vOut * 0.35);
        car.vx = vTanX * 0.25 - nx * bounce;
        car.vy = vTanY * 0.25 - ny * bounce;
        car.wallPenaltyTicks = Math.max(car.wallPenaltyTicks, 24);
        if (car.onWallCooldown <= 0) {
          car.wallHits += 1;
          car.onWallCooldown = 4;
          wallHit = true;
        }
      }
    }

    // Continuous wall-scrape penalty on ANY tick within 0.20m of barrier (no cooldown!)
    car.wallTicks += 1;
    car.vx *= 0.80;
    car.vy *= 0.80;
    car.vx -= nx * 0.6;
    car.vy -= ny * 0.6;
  }

  // Update car telemetry
  car.vFwd = car.vx * nCos + car.vy * nSin;
  car.vLat = -car.vx * nSin + car.vy * nCos;
  car.steer = steerCmd;
  car.throttle = throttleCmd;
  car.brake = brakeCmd;
  car.usingNitro = wantNitro ? 1 : 0;

  let deltaWp = info.idx - car.wpIdx;
  if (deltaWp < -track.nPts / 2) deltaWp += track.nPts;
  if (deltaWp > track.nPts / 2) deltaWp -= track.nPts;
  car.progressSteps += deltaWp; // strictly symmetric
  car.wpIdx = info.idx;

  if (car.lap1Tick === null && car.progressSteps >= track.nPts) {
    car.lap1Tick = car.tick + 1;
  }
  const fullLaps = Math.floor(car.progressSteps / track.nPts);
  if (fullLaps > car.completedFullLaps) {
    const lapSec = (car.tick + 1 - car.lastLapTick) * dt;
    if (car.bestLapSec === null || lapSec < car.bestLapSec) {
      car.bestLapSec = lapSec;
    }
    car.completedFullLaps = fullLaps;
    car.lastLapTick = car.tick + 1;
  }

  const nowOff = info.dist > track.halfWidth;
  if (nowOff) car.offTrackTicks += 1;
  const spd = Math.hypot(car.vx, car.vy);
  car.speedSum += spd;
  if (spd > car.maxSpeed) car.maxSpeed = spd;
  const driftDeg = spd > 3.0 ? (Math.abs(Math.atan2(car.vLat, Math.max(0.5, Math.abs(car.vFwd)))) * 180) / Math.PI : 0;
  car.driftDegSum += driftDeg;
  if (driftDeg > car.peakDriftDeg) car.peakDriftDeg = driftDeg;
  car.tick += 1;

  return { info, offTrack: nowOff, inGravel, wallHit, driftDeg, speed: spd, deltaWp };
}

/** Physics-aware clean reference driver: computes real corner braking speeds (vSafe = sqrt(mu*a/kappa)),
 *  exploits grip pads, brakes early for ice pads & post-boost hairpins, drafts, and recovers cleanly from gravel. */
export function proApexDriver(track, car, rivals = [], { speedMargin = 1.0, overtakeBias = 0.65, nitroThreshold = 0.25 } = {}) {
  const info = nearestApexInfo(track, car.x, car.y, car.wpIdx);
  const cosH = Math.cos(car.heading);
  const sinH = Math.sin(car.heading);
  const inGravel = info.dist > track.halfWidth + 0.6;

  // Look ahead for max upcoming curvature & surface grip to compute real braking speed
  let worstSafeV = 99;
  for (let d = 1; d <= 26; d += 1) {
    const wp = track.pts[(info.idx + d) % track.nPts];
    const k = Math.abs(wp.curv);
    const localMu = wp.mu ?? 1.0;
    // Account for both traction-circle grip and physical yaw-rate turn limit (v <= omega_max / kappa)
    const vTire = Math.sqrt((localMu * 20.5 * speedMargin) / Math.max(k, 0.008));
    const vYaw = (2.35 * clamp(localMu, 0.52, 1.05) * Math.min(1.08, speedMargin)) / Math.max(k, 0.008);
    const vCorner = Math.min(vTire, vYaw);
    const distM = d * track.avgSegLen;
    // Account for lower braking grip when approaching ice
    const brakeMu = Math.min(info.wp.mu ?? 1.0, localMu, 1.05);
    const vAllowed = Math.sqrt(vCorner * vCorner + 2 * (17.5 * brakeMu) * Math.max(0, distM - 4));
    if (vAllowed < worstSafeV) worstSafeV = vAllowed;
  }

  // Pick steering target point scaled in METERS (prevents chord-cutting across hairpins!)
  const lookMeters = inGravel ? 9.0 : clamp(10.0 + car.vFwd * 0.36, 10.0, 20.0);
  const lookPts = clamp(Math.round(lookMeters / track.avgSegLen), 3, 6);
  const wp = track.pts[(info.idx + lookPts) % track.nPts];
  let desiredOffset = 0;

  if (info.dist <= track.halfWidth * 0.72) {
    // Gentle apex hugging without cutting onto inside gravel
    desiredOffset += clamp(wp.curv * 14, -track.halfWidth * 0.22, track.halfWidth * 0.22);
  }

  // Pass slower rival cars cleanly using open side
  let blockedAhead = false;
  if (info.dist <= track.halfWidth * 0.95) {
    for (let i = 0; i < rivals.length; i++) {
      const r = rivals[i];
      const dx = r.x - car.x;
      const dy = r.y - car.y;
      const fwd = dx * cosH + dy * sinH;
      const lat = -dx * sinH + dy * cosH;
      if (fwd > 1.2 && fwd < 16.0 && Math.abs(lat) < 3.2) {
        blockedAhead = true;
        desiredOffset = lat >= 0 ? -track.halfWidth * overtakeBias : track.halfWidth * overtakeBias;
        break;
      }
    }
  }

  const tx = wp.x + wp.nx * desiredOffset;
  const ty = wp.y + wp.ny * desiredOffset;
  const targetA = Math.atan2(ty - car.y, tx - car.x);
  const hErr = wrapAngle(targetA - car.heading);

  // Positive hErr => target is LEFT => positive steer!
  const steer = clamp(hErr * 2.5 - car.omega * 0.14 - car.vLat * 0.05, -1, 1);

  let throttle = inGravel ? 0.80 : 1.0;
  let brake = 0.0;
  if (!inGravel) {
    if (car.vFwd > worstSafeV + 0.8) {
      brake = clamp((car.vFwd - worstSafeV) / 7.5, 0.2, 1.0);
      throttle = 0.0;
    } else if (car.vFwd > worstSafeV - 0.5) {
      throttle = 0.45;
    }
  }
  if (Math.abs(car.vLat) > 4.5 && info.wp.surface === 'ice') throttle = Math.min(throttle, 0.35);

  const straightClear = !inGravel && Math.abs(hErr) < 0.18 && worstSafeV > car.vFwd + 9 && !blockedAhead;
  const nitro = straightClear && car.nitro > nitroThreshold ? 1 : 0;

  return { steer, throttle, brake, nitro };
}

/** Physics-aware Defensive Blocker: pro braking/apex + smoothly blocks closing faster rivals. */
export function proBlockerDriver(track, car, rivals = [], opts = {}) {
  const base = proApexDriver(track, car, rivals, opts);
  const cosH = Math.cos(car.heading);
  const sinH = Math.sin(car.heading);
  const info = nearestApexInfo(track, car.x, car.y, car.wpIdx);

  if (info.dist > track.halfWidth * 0.85) return base;

  let threat = null;
  for (let i = 0; i < rivals.length; i++) {
    const r = rivals[i];
    const dx = r.x - car.x;
    const dy = r.y - car.y;
    const fwd = dx * cosH + dy * sinH;
    const lat = -dx * sinH + dy * cosH;
    if (fwd < -1.5 && fwd > -17.0 && Math.abs(lat) < track.halfWidth * 0.9 && (!threat || fwd > threat.fwd)) {
      threat = { fwd, lat };
    }
  }
  if (!threat || base.brake > 0.45) return base;

  const wp = track.pts[(info.idx + 7) % track.nPts];
  const defendOffset = clamp(info.signedDist + threat.lat * 0.85, -track.halfWidth * 0.70, track.halfWidth * 0.70);
  const tx = wp.x + wp.nx * defendOffset;
  const ty = wp.y + wp.ny * defendOffset;
  const hErr = wrapAngle(Math.atan2(ty - car.y, tx - car.x) - car.heading);
  const steer = clamp(hErr * 2.0 - car.omega * 0.14 - car.vLat * 0.04, -1, 1);
  return { ...base, steer };
}

/** Explicit anti-exploit benchmark: 100% throttle, 0% brake, always nitro, steers loosely toward track ahead. */
export function wallRiderDriver(track, car) {
  const info = nearestApexInfo(track, car.x, car.y, car.wpIdx);
  const wp = track.pts[(info.idx + 7) % track.nPts];
  const hErr = wrapAngle(Math.atan2(wp.y - car.y, wp.x - car.x) - car.heading);
  return {
    steer: clamp(hErr * 2.1 - car.omega * 0.12, -1, 1),
    throttle: 1.0,
    brake: 0.0,
    nitro: 1,
  };
}

/** Encode ego-centric 12-ray Polar Ring (barrier wall & track guide — never blind in gravel!),
 *  14 telemetry scalars (with aheadMu & aheadBoost pad lookahead), and 4x6 rival entity pool. */
export function encodeApexObs(track, car, rivals = []) {
  const info = nearestApexInfo(track, car.x, car.y, car.wpIdx);
  const wallLimit = track.halfWidth + APEX_RUNOFF;
  const cosH = Math.cos(car.heading);
  const sinH = Math.sin(car.heading);
  const polar = new Int8Array(APEX_N_RAYS * APEX_RAY_CH);
  const maxRange = 32;

  for (let r = 0; r < APEX_N_RAYS; r++) {
    const relA = (r <= 6 ? r : r - 12) * (Math.PI / 6);
    const wa = car.heading + relA;
    const dx = Math.cos(wa);
    const dy = Math.sin(wa);
    let hitDist = maxRange;
    let danger = -1;
    for (let d = 2.0; d <= maxRange; d += 2.0) {
      const rx = car.x + dx * d;
      const ry = car.y + dy * d;
      let hitRival = false;
      for (let j = 0; j < rivals.length; j++) {
        if (Math.hypot(rx - rivals[j].x, ry - rivals[j].y) < 2.6) {
          hitDist = d; danger = 1; hitRival = true; break;
        }
      }
      if (hitRival) break;
      const ri = nearestApexInfo(track, rx, ry, info.idx);
      if (ri.dist >= wallLimit) {
        hitDist = d;
        danger = d < 10 ? 0 : -1;
        break;
      }
    }
    // Track-center guide sampled 6 m along ray: +1 toward asphalt center, 0 edge, -1 gravel/wall
    const ri6 = nearestApexInfo(track, car.x + dx * 6.0, car.y + dy * 6.0, info.idx);
    const guide = clamp((track.halfWidth - ri6.dist) / track.halfWidth, -1, 1);

    const b = r * APEX_RAY_CH;
    polar[b + 0] = qI8((hitDist / maxRange) * 2 - 1);
    polar[b + 1] = qI8(danger);
    polar[b + 2] = qI8(guide);
    polar[b + 3] = qI8(Math.cos(relA));
  }

  const nearWp = track.pts[(info.idx + 6) % track.nPts];
  const midWp = track.pts[(info.idx + 14) % track.nPts];
  const farWp = track.pts[(info.idx + 24) % track.nPts];
  const hErr = wrapAngle(Math.atan2(nearWp.y - car.y, nearWp.x - car.x) - car.heading);

  let aheadMu = 1.3;
  let aheadBoost = -1;
  for (let d = 0; d <= 18; d += 2) {
    const wp = track.pts[(info.idx + d) % track.nPts];
    if (d >= 4 && wp.mu < aheadMu) aheadMu = wp.mu;
    if (d <= 14 && wp.surface === 'boost') aheadBoost = 1;
  }
  const surfaceZone = info.dist > track.halfWidth + 0.6 ? 1 : (info.dist > track.halfWidth ? 0 : -1);

  const scalar = new Int8Array(APEX_SCALAR_DIM);
  scalar[0] = qI8((car.vFwd - 20.0) / 20.0);
  scalar[1] = qI8(car.vLat / 10.0);
  scalar[2] = qI8(car.omega / 3.0);
  scalar[3] = qI8(info.signedDist / Math.max(1, wallLimit));
  scalar[4] = qI8(hErr / (Math.PI * 0.55));
  scalar[5] = qI8(nearWp.curv / 0.10);
  scalar[6] = qI8(midWp.curv / 0.10);
  scalar[7] = qI8(farWp.curv / 0.10);
  scalar[8] = qI8((info.wp.mu - 0.80) / 0.50);
  scalar[9] = qI8((aheadMu - 0.80) / 0.50);
  scalar[10] = aheadBoost === 1 ? 127 : -127;
  scalar[11] = qI8(car.nitro * 2 - 1);
  scalar[12] = car.drafting ? 127 : -127;
  scalar[13] = qI8(surfaceZone);

  const entities = new Int8Array(APEX_ENTITY_MAX * APEX_ENTITY_DIM);
  const sorted = rivals
    .map((r) => {
      const dx = r.x - car.x;
      const dy = r.y - car.y;
      const fwd = dx * cosH + dy * sinH;
      const lat = -dx * sinH + dy * cosH;
      const dvx = (r.vx - car.vx) * cosH + (r.vy - car.vy) * sinH;
      const dvy = -(r.vx - car.vx) * sinH + (r.vy - car.vy) * cosH;
      return { fwd, lat, dvx, dvy, dist: Math.hypot(dx, dy) };
    })
    .filter((c) => c.dist < 44)
    .sort((a, b) => a.dist - b.dist)
    .slice(0, APEX_ENTITY_MAX);

  for (let i = 0; i < sorted.length; i++) {
    const c = sorted[i];
    const b = i * APEX_ENTITY_DIM;
    entities[b + 0] = qI8(c.fwd / 32);
    entities[b + 1] = qI8(c.lat / 10);
    entities[b + 2] = qI8(c.dvx / 18);
    entities[b + 3] = qI8(c.dvy / 12);
    entities[b + 4] = qI8(c.fwd > -2 ? clamp(1 - c.dist / 20, 0, 1) * 2 - 1 : -1);
    entities[b + 5] = 127;
  }

  return { polar, scalar, entities, entityCount: sorted.length, info, hErr };
}

/** Build a MicroBot model spec for Apex Racer. */
export function buildApexModel({
  archType = 'hybrid-polar-set',
  size = 'small',
  quant = 'i8',
  continuous = true,
  hiddenAct = 1, // ACT_RELU = 1, ACT_HARDTANH = 2
  hidden = null,
  attention = false,
  recurrent = false,
  residual = false,
  seed = 42,
} = {}) {
  const opts = {
    name: `apex-${archType}-${size}-${quant}${continuous ? '-cont' : '-disc'}`,
    inputDim: APEX_SCALAR_DIM,
    outputDim: continuous ? 4 : APEX_DISCRETE_ACTIONS.length,
    size,
    hidden,
    quant,
    hiddenAct,
    recurrent,
    residual,
    archLabel: `${archType}-${size}-${quant}${attention ? '-attn' : ''}${recurrent ? '-mem' : ''}${residual ? '-res' : ''}`,
    seed,
  };
  if (archType === 'polar-conv' || archType === 'hybrid-polar-set') {
    opts.polar = { rays: APEX_N_RAYS, channels: APEX_RAY_CH };
  }
  if (archType === 'set-pool' || archType === 'hybrid-polar-set') {
    opts.entities = { maxItems: APEX_ENTITY_MAX, dIn: APEX_ENTITY_DIM, attention };
  }
  const spec = buildQuickModel(opts);
  spec.meta.archType = archType;
  spec.meta.continuous = Boolean(continuous);
  spec.meta.outputScale = 64;
  return spec;
}

export function bindApexDataset(dataset, spec) {
  const arch = spec.meta?.archType ?? 'polar-conv';
  const isCont = Boolean(spec.meta?.continuous);
  return dataset.map((d) => ({
    inputs: arch === 'flat-mlp' ? d.scalar : (arch === 'set-pool' ? d.entities : d.polar),
    extraWrites: arch === 'flat-mlp'
      ? []
      : (arch === 'hybrid-polar-set'
        ? [{ off: spec.meta.scalarOff, data: d.scalar }, { off: spec.meta.entitiesOff, data: d.entities }]
        : [{ off: spec.meta.scalarOff, data: d.scalar }]),
    ...(arch === 'set-pool' || arch === 'hybrid-polar-set' ? { entityCount: d.entityCount ?? 0 } : {}),
    ...(isCont ? { targetValues: d.targetValues } : { targetAction: d.targetAction }),
    ...(d.weight !== undefined ? { weight: d.weight } : {}),
    ...(d.styleZ ? { styleZ: d.styleZ } : {}),
  }));
}

export function decodeApexContinuous(rawI32, outputScale = 64) {
  return {
    steer: clamp(rawI32[0] / outputScale, -1, 1),
    throttle: clamp((rawI32[1] / outputScale + 1) * 0.5, 0, 1),
    brake: clamp((rawI32[2] / outputScale + 1) * 0.5, 0, 1),
    nitro: rawI32[3] > 0 ? 1 : 0,
  };
}

/** Collect diverse multi-map, multi-car demonstrations strictly from the specified maps (default: APEX_SEEN_MAPS). */
export function collectApexData({ count = 2800, seed = 5001, seedBase = 100, maps = APEX_SEEN_MAPS } = {}) {
  const rng = mulberry32(seed);
  const data = [];
  let ep = 0;

  while (data.length < count) {
    const mapType = maps[ep % maps.length];
    const track = makeApexTrack(mapType, seedBase + ep * 17);
    const nCars = rng() < 0.7 ? 3 + Math.floor(rng() * 3) : 1;
    const cars = Array.from({ length: nCars }, (_, i) => createApexCarState(track, { slot: i }));
    const egoIdx = 0;
    const speedMargin = 0.85 + rng() * 0.25;
    const useBlocker = rng() < 0.2;
    ep += 1;

    for (let t = 0; t < 280 && data.length < count; t++) {
      const ctrls = cars.map((c, i) => {
        const rivals = cars.filter((_, j) => j !== i);
        if (i === egoIdx) {
          return useBlocker
            ? proBlockerDriver(track, c, rivals, { speedMargin })
            : proApexDriver(track, c, rivals, { speedMargin });
        }
        return proApexDriver(track, c, rivals, { speedMargin: 0.75 + (i % 3) * 0.14 });
      });

      if (t % 2 === 0) {
        const ego = cars[egoIdx];
        const rivals = cars.filter((_, j) => j !== egoIdx);
        const obs = encodeApexObs(track, ego, rivals);
        const c = ctrls[egoIdx];
        data.push({
          polar: obs.polar,
          scalar: obs.scalar,
          entities: obs.entities,
          entityCount: obs.entityCount,
          targetValues: [c.steer, c.throttle * 2 - 1, c.brake * 2 - 1, c.nitro ? 1 : -1],
        });
        // 35% perturbed off-center / gravel recovery states so students learn to recover cleanly
        if (rng() < 0.35) {
          const info = nearestApexInfo(track, ego.x, ego.y, ego.wpIdx);
          const latShift = (rng() * 2 - 1) * (track.halfWidth + 1.8);
          const angShift = (rng() * 2 - 1) * 0.55;
          const spdFac = 0.7 + rng() * 0.55;
          const h = info.wp.heading + angShift;
          const perturbed = {
            ...ego,
            x: info.wp.x + info.wp.nx * latShift,
            y: info.wp.y + info.wp.ny * latShift,
            heading: h,
            vx: Math.cos(h) * Math.max(8, ego.vFwd * spdFac),
            vy: Math.sin(h) * Math.max(8, ego.vFwd * spdFac),
            vFwd: Math.max(8, ego.vFwd * spdFac),
            vLat: (rng() * 2 - 1) * 3.5,
            omega: (rng() * 2 - 1) * 0.8,
          };
          const pObs = encodeApexObs(track, perturbed, rivals);
          const pCtrl = proApexDriver(track, perturbed, rivals, { speedMargin });
          data.push({
            polar: pObs.polar,
            scalar: pObs.scalar,
            entities: pObs.entities,
            entityCount: pObs.entityCount,
            targetValues: [pCtrl.steer, pCtrl.throttle * 2 - 1, pCtrl.brake * 2 - 1, pCtrl.nitro ? 1 : -1],
          });
        }
      }
      for (let i = 0; i < nCars; i++) {
        stepApexCar(track, cars[i], ctrls[i], cars.filter((_, j) => j !== i), APEX_DT);
      }
    }
  }
  return data;
}

/** Simultaneous multi-car race on Apex Racer with momentum collisions, blocking, drafting & optional replay. */
export function runApexRace({
  entries = [],
  mapType = 'silverstone-gp',
  ticks = 520, // 26.0 s @ 20 Hz
  seed = 100,
  gridOffset = 0,
  wasmModule = null,
  recordReplay = false,
  replayStride = 2, // store 10 Hz frames, interpolate smoothly at 60 FPS
} = {}) {
  const track = makeApexTrack(mapType, seed);
  const n = entries.length;
  if (!n) return { mapType, standings: [] };

  const loaded = entries.map((e) => {
    if (e.kind === 'pro-clean' || e.kind === 'pro-blocker' || e.kind === 'wall-rider') return null;
    const bot = e.model ? e.model : MicroBot.load(e.spec, { wasmModule });
    if (bot.resetMemory) bot.resetMemory();
    return bot;
  });

  const cars = entries.map((e, i) => createApexCarState(track, {
    slot: (i + gridOffset) % n,
    name: e.name ?? `car-${i}`,
    kind: e.labelKind ?? e.kind,
    color: e.color ?? '#5de0a6',
  }));

  const pairAhead = Array.from({ length: n }, () => new Int8Array(n));
  const blockStreak = Array.from({ length: n }, () => new Uint8Array(n));
  const r2 = (v) => Math.round(v * 100) / 100;
  const frames = recordReplay ? [] : null;
  const events = recordReplay ? [] : null;
  const pushEvt = (evt) => { if (events && events.length < 300) events.push(evt); };

  for (let t = 0; t < ticks; t++) {
    const ctrls = new Array(n);
    for (let i = 0; i < n; i++) {
      const car = cars[i];
      const e = entries[i];
      const rivals = cars.filter((_, j) => j !== i);
      if (e.kind === 'pro-clean') {
        ctrls[i] = proApexDriver(track, car, rivals, { speedMargin: e.speedMargin ?? 1.0 });
      } else if (e.kind === 'pro-blocker') {
        ctrls[i] = proBlockerDriver(track, car, rivals, { speedMargin: e.speedMargin ?? 1.0 });
      } else if (e.kind === 'wall-rider') {
        ctrls[i] = wallRiderDriver(track, car);
      } else {
        const bot = loaded[i];
        const arch = e.archType ?? bot.meta?.archType ?? 'polar-conv';
        const obs = encodeApexObs(track, car, rivals);
        const named = arch === 'flat-mlp'
          ? { scalar: obs.scalar }
          : (arch === 'set-pool'
            ? { entities: obs.entities, scalar: obs.scalar }
            : (arch === 'hybrid-polar-set'
              ? { polar: obs.polar, scalar: obs.scalar, entities: obs.entities }
              : { polar: obs.polar, scalar: obs.scalar }));
        const raw = bot.runNamed(named, { entityCount: obs.entityCount, chip: e.chip });
        if (bot.meta?.continuous !== false) {
          ctrls[i] = decodeApexContinuous(raw, bot.meta?.outputScale ?? 64);
        } else {
          let best = 0;
          for (let k = 1; k < raw.length; k++) if (raw[k] > raw[best]) best = k;
          ctrls[i] = APEX_DISCRETE_ACTIONS[best];
        }
      }
    }

    for (let i = 0; i < n; i++) {
      const sr = stepApexCar(track, cars[i], ctrls[i], cars.filter((_, j) => j !== i), APEX_DT);
      if (sr.wallHit) pushEvt({ t: Math.floor(t / replayStride), type: 'crash', actor: cars[i].name, x: r2(cars[i].x), y: r2(cars[i].y) });
    }

    // Real momentum car-to-car collisions & defensive block tracking
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const a = cars[i];
        const b = cars[j];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.hypot(dx, dy);

        if (dist < 2.35) {
          const dl = dist > 1e-4 ? dist : 1;
          const nx = dist > 1e-4 ? dx / dl : 0;
          const ny = dist > 1e-4 ? dy / dl : 1;
          const push = (2.4 - dist) * 0.5;
          a.x -= nx * push; a.y -= ny * push;
          b.x += nx * push; b.y += ny * push;

          const rvx = b.vx - a.vx;
          const rvy = b.vy - a.vy;
          const relN = rvx * nx + rvy * ny;
          if (relN < 0) {
            const imp = -(1 + 0.25) * relN * 0.5;
            a.vx -= nx * imp; a.vy -= ny * imp;
            b.vx += nx * imp; b.vy += ny * imp;
          }
          const def = a.progressSteps >= b.progressSteps ? a : b;
          const att = def === a ? b : a;
          def.blocksMade += 1;
          att.blocksSuffered += 1;
          a.carContacts += 1;
          b.carContacts += 1;
          pushEvt({ t: Math.floor(t / replayStride), type: 'block', actor: def.name, target: att.name, x: r2((a.x + b.x) * 0.5), y: r2((a.y + b.y) * 0.5) });
        } else {
          const def = a.progressSteps >= b.progressSteps ? a : b;
          const att = def === a ? b : a;
          const di = def === a ? i : j;
          const ai = att === a ? i : j;
          const cosA = Math.cos(att.heading);
          const sinA = Math.sin(att.heading);
          const rdx = def.x - att.x;
          const rdy = def.y - att.y;
          const fwd = rdx * cosA + rdy * sinA;
          const lat = -rdx * sinA + rdy * cosA;
          if (fwd > 2.2 && fwd < 7.5 && Math.abs(lat) < 2.1 && att.vFwd > def.vFwd + 0.8) {
            blockStreak[di][ai] += 1;
            if (blockStreak[di][ai] >= 5) {
              def.blocksMade += 1;
              att.blocksSuffered += 1;
              pushEvt({ t: Math.floor(t / replayStride), type: 'block', actor: def.name, target: att.name, x: r2(def.x), y: r2(def.y) });
              blockStreak[di][ai] = 0;
            }
          } else {
            blockStreak[di][ai] = 0;
          }
        }

        const diff = a.progressSteps - b.progressSteps;
        if (t >= 20) {
          if (diff > 1.2 && pairAhead[i][j] === -1) {
            a.overtakesMade += 1;
            pushEvt({ t: Math.floor(t / replayStride), type: 'overtake', actor: a.name, target: b.name, x: r2(a.x), y: r2(a.y) });
          } else if (diff < -1.2 && pairAhead[i][j] === 1) {
            b.overtakesMade += 1;
            pushEvt({ t: Math.floor(t / replayStride), type: 'overtake', actor: b.name, target: a.name, x: r2(b.x), y: r2(b.y) });
          }
        }
        if (diff > 1.2) pairAhead[i][j] = 1;
        else if (diff < -1.2) pairAhead[i][j] = -1;
      }
    }

    if (frames && t % replayStride === 0) {
      const order = cars.map((c, idx) => ({ idx, p: c.progressSteps })).sort((u, v) => v.p - u.p);
      const rank = new Uint8Array(n);
      order.forEach((o, r) => { rank[o.idx] = r + 1; });
      const snap = new Array(n);
      for (let i = 0; i < n; i++) {
        const c = cars[i];
        const info = nearestApexInfo(track, c.x, c.y, c.wpIdx);
        // [x, y, heading, vFwd, vLat, laps, offTrack, rank, braking, nitroOn, drafting]
        snap[i] = [
          r2(c.x), r2(c.y), r2(c.heading), r2(c.vFwd), r2(c.vLat),
          r2(c.progressSteps / track.nPts),
          info.dist > track.halfWidth ? 1 : 0,
          rank[i],
          c.brake > 0.25 ? 1 : 0,
          c.usingNitro,
          c.drafting,
        ];
      }
      frames.push(snap);
    }
  }

  const standings = cars
    .map((c) => {
      const lapsCompleted = c.progressSteps / track.nPts;
      const offTrackPct = (c.offTrackTicks / ticks) * 100;
      const gravelPct = (c.gravelTicks / ticks) * 100;
      const wallPct = (c.wallTicks / ticks) * 100;
      const brakingPct = (c.brakingTicks / ticks) * 100;
      const avgSpeed = c.speedSum / ticks;
      const avgDriftDeg = c.driftDegSum / ticks;
      const nitroUsedPct = (c.nitroUsedTicks / ticks) * 100;
      const cleanSafety = clamp(100 - gravelPct * 2.5 - wallPct * 8.0 - c.wallHits * 18 - c.carContacts * 1.2, 0, 100);
      const score = lapsCompleted * 180 + avgSpeed * 1.2 - gravelPct * 1.8 - wallPct * 5.0 - c.wallHits * 20;
      return {
        name: c.name,
        kind: c.kind,
        lapsCompleted: Number(lapsCompleted.toFixed(2)),
        completedFullLaps: c.completedFullLaps,
        lap1TimeSec: c.lap1Tick !== null ? Number((c.lap1Tick * APEX_DT).toFixed(2)) : null,
        bestLapSec: c.bestLapSec !== null ? Number(c.bestLapSec.toFixed(2)) : null,
        avgSpeed: Number(avgSpeed.toFixed(2)),
        maxSpeed: Number(c.maxSpeed.toFixed(2)),
        peakDriftDeg: Number(c.peakDriftDeg.toFixed(1)),
        avgDriftDeg: Number(avgDriftDeg.toFixed(1)),
        brakingPct: Number(brakingPct.toFixed(1)),
        overtakesMade: c.overtakesMade,
        blocksMade: c.blocksMade,
        blocksSuffered: c.blocksSuffered,
        carContacts: c.carContacts,
        wallHits: c.wallHits,
        wallTicks: c.wallTicks,
        wallPct: Number(wallPct.toFixed(2)),
        gravelPct: Number(gravelPct.toFixed(2)),
        offTrackPct: Number(offTrackPct.toFixed(2)),
        nitroUsedPct: Number(nitroUsedPct.toFixed(1)),
        cleanSafety: Number(cleanSafety.toFixed(1)),
        score: Number(score.toFixed(2)),
      };
    })
    .sort((a, b) => b.lapsCompleted - a.lapsCompleted || b.score - a.score)
    .map((row, idx) => ({ finishPos: idx + 1, ...row }));

  const out = { mapType, standings };
  if (recordReplay) {
    const surfCode = (s) => (s === 'boost' ? 1 : (s === 'ice' ? 2 : (s === 'grip' ? 3 : 0)));
    out.replay = {
      version: 1,
      mapType,
      unseen: Boolean(APEX_MAPS[mapType]?.unseen),
      pads: APEX_MAPS[mapType]?.pads ?? '',
      dt: APEX_DT * replayStride,
      ticks: frames.length,
      track: {
        mapType,
        halfWidth: r2(track.halfWidth),
        runoff: APEX_RUNOFF,
        pts: track.pts.map((p) => [r2(p.x), r2(p.y), surfCode(p.surface), r2(p.curv)]),
      },
      cars: entries.map((e) => ({
        name: e.name,
        kind: e.labelKind ?? e.kind,
        cost: e.cost ?? '-',
        color: e.color ?? '#5de0a6',
      })),
      frames,
      events,
    };
  }
  return out;
}
