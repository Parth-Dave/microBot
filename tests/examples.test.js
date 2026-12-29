import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { autoTrain, defineStateSchema, MicroBot } from 'microbot';
import { grade } from '../examples/grade.mjs';
import { tasks, trainingOptions } from '../examples/tasks/index.mjs';
import { preview } from '../examples/tasks/apex.mjs';
import { tuned } from '../examples/tasks/refine-apex.mjs';
import { solve } from '../examples/tasks/tictactoe.mjs';

const read = (file) => readFileSync(new URL('../examples/results/' + file, import.meta.url));
const report = JSON.parse(read('grades.json'));

test('a compact policy can win within the configured absolute validation tolerance', async () => {
  const config = {
    inputs: { inputDim: 4 }, outputDim: 2,
    goals: { cost: 'min' },
    budget: { studyGenerations: 0, trainGenerations: 0, evalSeeds: [100, 200] },
    simulate(bot, seed) {
      const cost = bot.meta.hiddenDims[0] === 8 ? 11 : 10;
      return { metrics: { cost: cost + seed } };
    },
  };
  const best = await autoTrain(config);
  assert.equal(best.winner.heldOutScore, -160);
  const compact = await autoTrain({ ...config, budget: { ...config.budget, scoreTolerance: 1 } });
  assert.equal(compact.winner.heldOutScore, -161);
  assert.ok(compact.gzBytes < best.gzBytes);
  assert.equal(compact.trainingHistory[0].score, -161);
  await assert.rejects(autoTrain({ ...config, goals: { typo: 'max' } }), /metrics.typo/);
  await assert.rejects(autoTrain({ ...config, budget: { maxGzBytes: 1 } }), /byte budget/);
  await assert.rejects(autoTrain({ ...config, budget: { scoreTolerance: -1 } }), /scoreTolerance/);
  await assert.rejects(autoTrain({
    ...config, personalities: [{ name: 'test', textPrompt: 'x'.repeat(2000) }],
    budget: { ...config.budget, personalityGenerations: 0, maxBytes: 1200 },
  }), /including personalities/);
});

test('minimax draws from an empty board, takes a win and blocks a loss', () => {
  assert.equal(solve(Array(9).fill(0), 1).value, 0);
  const board = [1, 1, 0, -1, -1, 0, 0, 0, 0];
  assert.deepEqual(solve(board, 1).moves, [2]);
  assert.deepEqual(solve([1, 1, 0, 0, -1, 0, 0, 0, 0], -1).moves, [2]);
  assert.equal(tasks.tictactoe.decide({ board, side: 1 }, () => [1]), 2);
});

test('the racing preview requires its own encoder even though the input width is unchanged', () => {
  const racer = MicroBot.load(read('apex-tuned.mbot'));
  assert.throws(() => defineStateSchema(tasks.apex.schema).verify(racer.meta), /hash mismatch/);
  defineStateSchema(preview.schema).verify(racer.meta);
});

for (const task of [...Object.values(tasks), preview, tuned]) {
  test(task.name + ' reproduces the bundled grade from the saved bytes and fields', () => {
    const saved = report.games.find((row) => row.name === task.name);
    const fields = JSON.parse(read(task.name + '.schema.json'));
    const result = grade(task, read(task.name + '.mbot'), defineStateSchema(fields));
    assert.deepEqual(result.metrics, saved.metrics);
    assert.deepEqual(result.baseline, saved.baseline);
    assert.equal(result.passed, saved.passed);
    assert.ok(result.gzBytes <= result.maxGzBytes);
    assert.ok(result.checkedPasses > result.trials);
    assert.deepEqual(result.backends, ['wasm-simd', 'js', 'wasm-scalar']);
    const config = trainingOptions(task);
    assert.ok(config.budget.evalSeeds.every((seed) => seed < result.firstSeed));
  });
}

test('auto training uses the same simulator and encoder as the game', async () => {
  const options = trainingOptions(tasks.cartpole, true);
  const result = await autoTrain(options);
  const seed = 987654;
  const expected = options.simulate(result.bot, seed, { schema: result.schema });
  const restored = MicroBot.load(result.mbotBytes);
  const actual = tasks.cartpole.play(seed, (state) => restored.run({ inputs: result.schema.pack(state) }));
  assert.deepEqual(actual, expected.metrics);
  assert.equal(actual.steps, expected.forwardPasses);
  assert.equal(result.parity.exact, true);
});
