import { cartpole } from './cartpole.mjs';
import { tictactoe } from './tictactoe.mjs';
import { apex } from './apex.mjs';

export const tasks = { cartpole, tictactoe, apex };
export const validationSeeds = Array.from({ length: 8 }, (_, i) => 50000 + i);

export function trainingOptions(task, quick = false) {
  return {
    name: task.name,
    inputs: { schema: task.schema },
    outputDim: task.outputDim,
    goals: task.goals,
    seed: 42,
    budget: {
      maxGzBytes: 1024, evalSeeds: validationSeeds, ...task.budget,
      ...(quick ? { studyGenerations: 1, trainGenerations: 2, popSize: 2 } : {}),
    },
    simulate(bot, seed, ctx) {
      let passes = 0;
      const input = new Int8Array(ctx.schema.dim);
      const metrics = task.play(seed, (state) => {
        ctx.recordState?.(state);
        passes++;
        return bot.run({ inputs: ctx.schema.pack(state, input), chip: ctx.chip });
      });
      return { metrics, episodeSteps: passes, forwardPasses: passes };
    },
  };
}
