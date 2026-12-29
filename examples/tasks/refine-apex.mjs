import { MicroBot, packModel, trainBC } from 'microbot';
import { preview } from './apex.mjs';
import { proApexDriver } from '../games/apex-racer.mjs';

// Label both the expert's trajectory and states the neural driver actually visits.
// All calls use the four training layouts. The grading tracks stay outside this loop.
export const tuned = { ...preview, name: 'apex-tuned' };

export function refineApex(bytes, schema, wasmModule) {
  function collect(first, student = null) {
    const rows = [];
    for (let seed = first; seed < first + 4; seed++) {
      student?.resetMemory();
      const infer = student && ((raw) => student.run({ inputs: schema.pack(raw) }));
      preview.play(seed, infer, {
        capture({ track, car }) {
          if (car.tick % 2) return;
          const { steer, throttle, brake } = proApexDriver(track, car);
          rows.push({
            inputs: schema.pack(preview.observe(track, car)),
            // Invert controls() so the same action decoder works after fine-tuning.
            targetValues: [steer * 48 / 64, throttle - brake - 0.65],
          });
        },
      });
    }
    return rows;
  }

  const dataset = collect(60000);
  const valDataset = collect(61000);
  for (let round = 0; round < 2; round++) {
    const student = MicroBot.load(bytes, { wasmModule });
    schema.verify(student.meta);
    dataset.push(...collect(62000 + round * 4, student));
    const fit = trainBC({
      baseSpec: student.spec, dataset, valDataset, lossType: 'mse', outputScale: 64,
      dimWeights: [3, 1], lr: 0.002, lrSchedule: 'cosine', epochs: 12,
      seed: 200 + round, wasmModule,
    });
    fit.bestSpec.meta.name = tuned.name;
    bytes = packModel(fit.bestSpec);
  }
  return bytes;
}
