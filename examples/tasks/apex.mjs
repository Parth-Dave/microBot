// Solo time trial. Neither driver uses nitro. Model outputs steering and a signed pedal.
import {
  APEX_SEEN_MAPS, APEX_UNSEEN_MAPS, createApexCarState, makeApexTrack,
  nearestApexInfo, proApexDriver, stepApexCar,
} from '../games/apex-racer.mjs';

export function observe(track, car) {
  const { idx, signedDist, wp } = nearestApexInfo(track, car.x, car.y, car.wpIdx);
  function bearing(metres) {
    const target = track.pts[(idx + Math.round(metres / track.avgSegLen)) % track.nPts];
    const delta = Math.atan2(target.y - car.y, target.x - car.x) - car.heading;
    return Math.atan2(Math.sin(delta), Math.cos(delta));
  }
  return {
    near: bearing(13), far: bearing(28), offset: signedDist / track.halfWidth,
    speed: car.vFwd, slip: car.vLat, yaw: car.omega, grip: wp.mu,
  };
}

export function controls([steering, pedal]) {
  // The simulator clamps the controls. Zero pedal logit gives 65% throttle.
  return { steer: steering / 48, throttle: 0.65 + pedal / 64, brake: Math.max(0, -pedal / 64 - 0.65) };
}

export const apex = {
  name: 'apex',
  reference: 'Apex Pro',
  observe,
  decide({ track, car }, infer) {
    const action = infer ? controls(infer(this.observe(track, car))) : proApexDriver(track, car);
    return { ...action, nitro: false };
  },
  schema: [
    { path: 'near', scale: 0.7 },
    { path: 'far', scale: 1.2 },
    { path: 'offset', scale: 1.5 },
    { path: 'speed', scale: 35 },
    { path: 'slip', scale: 6 },
    { path: 'yaw', scale: 2.5 },
    { path: 'grip', scale: 1.5 },
  ],
  outputDim: 2,
  goals: [
    { metric: 'laps', target: 'max' },
    { metric: 'offTrack', target: 'min', weight: 1.25 },
    { metric: 'hits', target: 'min', weight: 0.08 },
  ],
  budget: { scoreTolerance: 0.03, studyGenerations: 14, trainGenerations: 45, popSize: 8, lr: 0.016, sigma: 0.1 },
  trials: 40,
  pass: (bot, reference) => bot.laps >= reference.laps * 0.8 && bot.offTrack <= 0.05,
  play(seed, infer, { test = false, capture } = {}) {
    const maps = test ? APEX_UNSEEN_MAPS : APEX_SEEN_MAPS;
    const track = makeApexTrack(maps[seed % maps.length], seed);
    const car = createApexCarState(track);
    for (let i = 0; i < 600; i++) {
      capture?.({ track, car: { ...car } });
      stepApexCar(track, car, this.decide({ track, car }, infer));
    }
    return { laps: car.progressSteps / track.nPts, offTrack: car.offTrackTicks / car.tick, hits: car.wallHits };
  },
};

// Trade local grip for one derived feature, keeping the same seven input slots.
// Estimate how much faster the car could go before the next tight or slippery bend.
export const preview = {
  ...apex,
  name: 'apex-preview',
  schema: [...apex.schema.slice(0, -1), { path: 'margin', scale: 12 }],
  observe(track, car) {
    const raw = observe(track, car);
    let clearance = 40;
    for (let j = 1; j <= 12; j++) {
      const bend = track.pts[(car.wpIdx + j) % track.nPts];
      const limit = Math.sqrt(20 * bend.mu / Math.max(0.01, Math.abs(bend.curv)));
      clearance = Math.min(clearance, limit + 0.7 * (j - 1) * track.avgSegLen);
    }
    raw.margin = clearance - car.vFwd;
    return raw;
  },
};
