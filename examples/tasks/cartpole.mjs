// Local CartPole with Euler integration. See examples/README.md for the rules and references.
import { mulberry32 } from 'microbot';

export const cartpole = {
  name: 'cartpole',
  reference: 'Angle + angular velocity',
  decide({ x, v, angle, omega }, infer) {
    if (!infer) return angle + 0.15 * omega > 0;
    const logits = infer({ x, v, angle, omega });
    return logits[1] > logits[0];
  },
  schema: [
    { path: 'x', scale: 2.4 },
    { path: 'v', scale: 2 },
    { path: 'angle', scale: 0.21 },
    { path: 'omega', scale: 1.5 },
  ],
  outputDim: 2,
  goals: { steps: 'max' },
  budget: { scoreTolerance: 5, studyGenerations: 14, trainGenerations: 24, popSize: 8, lr: 0.018 },
  trials: 100,
  pass: (bot) => bot.steps >= 475,
  play(seed, infer, { capture } = {}) {
    const rng = mulberry32(seed);
    const start = () => (rng() - 0.5) * 0.1;
    let x = start(), v = start(), angle = start(), omega = start();
    let steps = 0;
    while (steps < 500 && Math.abs(x) <= 2.4 && Math.abs(angle) <= Math.PI / 15) {
      const state = { x, v, angle, omega };
      capture?.(state);
      const right = this.decide(state, infer);
      const force = right ? 10 : -10;
      // 1 kg cart, 0.1 kg pole, 0.5 m from pivot to centre of mass.
      const sin = Math.sin(angle), cos = Math.cos(angle);
      const free = (force + 0.05 * omega ** 2 * sin) / 1.1;
      const angularAccel = (9.8 * sin - free * cos) / (2 / 3 - 0.05 * cos ** 2 / 1.1);
      x += 0.02 * v;
      angle += 0.02 * omega;
      v += 0.02 * (free - 0.05 * cos * angularAccel / 1.1);
      omega += 0.02 * angularAccel;
      steps++;
    }
    return { steps, fullRuns: Number(steps === 500) };
  },
};
