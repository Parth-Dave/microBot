# Integrating Microbot

The game owns observations, rules and time. The model maps signed 8-bit inputs to integer scores. Your adapter decides which scores are meaningful and which actions are legal. Keep the adapter identical during training, grading and play.

[Loading](#browser-loading) · [Network sizes](#network-size-and-compute) · [Inputs and encoders](#what-to-show-the-network) · [Training](#control-training-and-size) · [Styles](#film-personality-chips) · [Memory](#recurrent-memory) · [Fast weights](#fast-weights) · [Keeper experiment](#run-the-keeper-experiment) · [Agents](#agents-and-pipelines)

## Browser loading

Copy the package's `src/` and `dist/` under a public `/microbot/` path, or bundle only the imported modules. Serve the model and its matching field definitions under `/bots/`. A browser can load the game-facing modules directly. The root entry point includes Node training and logging tools.

```js
import { compileWasm, MicroBot } from '/microbot/src/runtime.js';
import { supportsWasmSimd } from '/microbot/src/loader.js';
import { defineStateSchema } from '/microbot/src/schema.js';

async function fetchBytes(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Could not load ${path} (${response.status})`);
  return new Uint8Array(await response.arrayBuffer());
}

const variant = supportsWasmSimd() ? 'simd' : 'scalar';
const [model, fields, kernel] = await Promise.all([
  fetchBytes('/bots/cartpole.mbot'),
  fetchBytes('/bots/cartpole.schema.json'),
  fetchBytes(`/microbot/dist/microbot-${variant}.wasm`).catch(() => null),
]);
const { wasmModule } = await compileWasm(kernel);
const schema = defineStateSchema(JSON.parse(new TextDecoder().decode(fields)));
const bot = MicroBot.load(model, { wasmModule });
schema.verify(bot.meta);
const input = new Int8Array(schema.dim);
const decide = (state) => {
  const [left, right] = bot.run({ inputs: schema.pack(state, input) });
  return right > left ? 'right' : 'left';
};
```

This selects one kernel and falls back to JS if the selected kernel cannot load. To try both kernels when available, pass SIMD bytes first and scalar bytes second to `compileWasm`. Compile once and share the module. Each `MicroBot.load` creates a separate instance and arena. At the start of a new match, use `bot.resetMemory()` for recurrent state and `bot.resetFast()` for online adjustments. Use `bot.useChip(null)` to return to the base style.

For caching and integrity checks, [`loadMicroBotBundle`](../src/loader.js) accepts a manifest URL. Its model and kernel entries contain asset URLs and optional FNV-1a checksums. The returned `modelBytes`, `wasmSimdBytes` and `wasmScalarBytes` work with `loadMicroBotAsync`.

## Network size and compute

The [quick builder](../src/graph.js) creates an untrained network. Give `buildQuickModel` the number of scalar inputs in `inputDim` and the number of global scores in `outputDim`. For a model driven entirely by rays or objects, set `inputDim: 0`. A hidden layer learns combinations such as “fast **and** approaching a bend”. Try one small layer first. Add capacity when similar observations need different responses and your inputs already distinguish them.

| `size` | Hidden widths | Channels per ray (`cOut`) | Features per entity (`dOut`) |
|---|---|---:|---:|
| `nano` | 16 | 4 | 6 |
| `tiny` | 24 | 6 | 8 |
| `small` (default) | 48 → 32 | 8 | 12 |
| `mid` | 64 → 64 | 12 | 16 |
| `large` | 112 → 96 | 16 | 20 |
| `xl` | 160 → 144 | 20 | 24 |

Only enabled encoders use the last two columns. Override any of `hidden`, `polar.cOut` or `entities.dOut` independently. For example, `hidden: [8]` goes below the smallest preset. `autoTrain` tries its own widths based on input size.

- **Activation.** The quick builder uses `ACT_RELU` by default. It clips negative hidden values to zero. `hiddenAct: ACT_HARDTANH` keeps signed values, useful for left/right or closing/opening speed. Automatic candidates use this setting.
- **Residual connections.** With `hidden: [32, 32]` and `residual: true` the second layer averages its output with the first. This passes early information forward without a new weight matrix. Unequal adjacent widths skip this operation.
- **Quantization.** `quant: 'i8'` stores one byte per dense weight. `quant: 'ternary'` packs five dense weights into one byte on disk and uses two bits per weight in the kernel, plus row padding. Biases, FiLM, metadata and any polar or entity encoders still cost space.

Run `npm run demo:components` to reproduce this comparison. `buildByteMatchedPair({ inputDim: 7, outputDim: 2, targetBytes: 2048 })` searches a list of widths for the closest raw sizes. A candidate can exceed the target.

| Untrained network | Hidden widths | Parameters including FiLM | Raw file | Estimated multiply-accumulates per pass |
|---|---|---:|---:|---:|
| Int8 | 40 → 32 | 1,762 | 2,229 B | 1,656 |
| Ternary | 80 → 64 | 6,082 | 1,990 B | 5,872 |

Here the smaller file fits over three times as many parameters and asks the CPU to do more work. Use `bot.stats().macsPerForward` as a rough estimate. Measure elapsed time and score after training. In the [tic-tac-toe study](../examples/README.md#tic-tac-toe--rank-a-changing-set-of-moves), the smallest ternary candidate missed the quality threshold.

## What to show the network

| Observation | Representation | Common mistake |
|---|---|---|
| Distances, angles and cooldowns | `{ path: 'car.speed', min: 0, max: 35 }` or `{ path: 'angle', center: 0, scale: 3.14 }` | Inputs outside the range clip, making distinct speeds look identical |
| A mode or weapon type | `{ path: 'gear', type: 'oneHot', values: ['low', 'high'] }` | Encoding unrelated categories as an ordered number |
| A fixed list of measurements | `{ path: 'ranges', type: 'vector', length: 8, scale: 30 }` | Changing the slot order after training |
| Directional vision | A circular ray array with `polar` | Pooling away direction when the action must point at the target |
| A changing set of visible objects | A bounded entity array, with optional attention | Passing the maximum count when only a few rows are valid |

Use `ctx.recordState?.(raw)` in the simulator and `ctx.schema.pack(raw)` for each pass. The probe measures quantized variation on a few seeds. A constant field in that sample can still matter in play. Inspect `result.featureReport.stats` and disable pruning when necessary. Serialized field descriptions cover declarative paths. Custom `read` functions must be supplied by your game.

For example, an arena with four scalar readings, 12 rays and up to six enemies can use this graph. The sample creates an **untrained** network to demonstrate the input layout.

```js
import { buildQuickModel, MicroBot } from 'microbot';

const spec = buildQuickModel({
  inputDim: 4, outputDim: 2, hidden: [32, 32], quant: 'i8',
  polar: { rays: 12, channels: 3, equivariant: true, directionalHeads: 1 },
  entities: { maxItems: 6, dIn: 5, attention: true },
  recurrent: true, residual: true, dualFilm: true,
});
const bot = MicroBot.load(spec);
const scores = bot.runNamed({
  scalar: new Int8Array(4),
  polar: new Int8Array(12 * 3),
  entities: new Int8Array(6 * 5),
}, { entityCount: 2 });
const globalScores = scores.slice(0, 2);
const directionScores = scores.slice(2); // One score per ray
```

### Reading the hybrid network

1. **Rays.** Write the three readings for ray 0, then the three for ray 1, and so on around the bot. Use a consistent starting direction and rotation order. A shared three-ray filter wraps at the seam. `equivariant: true` adds a second circular convolution and a skip connection.
2. **Entities.** Write five features per visible enemy in the first occupied rows. Always pass the actual `entityCount`, including zero, and never exceed `maxItems`. Deep Sets applies the same transformation to every row and pools the mean and maximum of each feature. Order carries no information. If three identical enemies should be scarier than one, include their count as a scalar.
3. **Attention.** `attention: true` replaces the mean with a weighted mean and retains the maximum. A learned importance score per object can emphasize an incoming projectile. Use up to 32 visible rows for attention. Supply relative features such as time to impact if they matter, since the score sees one row at a time.
4. **Global outputs.** Mean and maximum pooling summarize the ray ring without its absolute direction. The dense network combines this summary, the entity summary and the four scalars. With the default encoder widths that gives 16 + 24 + 4 = 44 inputs to the first dense layer. The two global scores could mean “fire” and “retreat”.
5. **Directional outputs.** `directionalHeads: 1` adds 12 scores from the ray features **before pooling**. These scores see the ring alone. A game can pick a safe heading from them and use the global scores to choose whether to move. Each extra head adds another score per ray, stored together by ray. The extra convolution from `equivariant` alone does not produce direction scores.

For automatic training with an episode score, supply `inputs: { schema, polar, entities }` and call `bot.runNamed({ scalar: ctx.schema.pack(state), polar: rays, entities: rows }, { entityCount, chip: ctx.chip })` inside your simulator. The schema packs the scalar fields. Your game supplies the two Int8 arrays. Fill all active inputs on every call because the runtime reuses its buffers.

For a custom graph, [`createGraph`](../src/graph.js) exposes the individual operations and their buffer layout. For an existing dense float MLP, see the [PyTorch export script](../scripts/export_pytorch.py) and [`importFloatModel`](../src/importer.js). The importer accepts a sequence of dense layers. Recheck the quantized policy against your gameplay tests.

### Choosing a direction in Bullet Dodge

Run `npm run experiments -- dodge`. Each bot sees the same 24 bytes, with three readings for each of eight moves. The readings describe alignment with an orb, clearance from the nearest projectile and distance from the arena boundary. We trained each design on 1,080 scripted moves and averaged three initializations over 256 new starts.

| Network | Raw file | Mean reward | Hits per run | Repeat reward |
|---|---:|---:|---:|---:|
| Flat Int8 | 943 B | 335.2 | 1.65 | 326.6 |
| Flat ternary | 544 B | 296.7 | 2.08 | 290.6 |
| Circular filter with global pooling | 412 B | −50.6 | 3.00 | −50.4 |
| Circular filter with one score per direction | 297 B | **372.8** | **0.30** | **366.2** |

Rotate the input ring by one step. The pooled summary stays the same, even though the safest move has changed. The directional scores rotate with the ring. If the bot must aim or steer, preserve that information. The [experiment graph](../examples/experiments/dodge.mjs) uses `createGraph` with two circular filters and no global outputs. Use `polar.directionalHeads` in the quick builder when you also need global scores.

[Scoring and scripted baseline](../examples/experiments/README.md#3-the-bot-knows-a-gap-exists-but-loses-its-direction) · [First run](../examples/results/experiments/dodge.json) · [Repeat](../examples/results/experiments/dodge-repeat.json)

## Control training and size

Start with a seeded simulator and [the example task adapter](../examples/tasks/index.mjs). Pick metrics with clear units. The racing example maximizes laps minus 1.25 times the off-track fraction and 0.08 times wall hits.

```js
const goals = [
  { metric: 'laps', target: 'max' },
  { metric: 'offTrack', target: 'min', weight: 1.25 },
  { metric: 'hits', target: 'min', weight: 0.08 },
];
```

A numeric target penalizes absolute distance from that value. Use `scale` to divide a metric before weighting it. `scoreTolerance` uses the resulting score units. The short form `{ wins: 'max', collisions: 'min' }` uses unit weights and scales.

| Available feedback | Training path | What to tune |
|---|---|---|
| One score per episode | Return `{ metrics, episodeSteps }` for evolution strategies (ES) | `studyGenerations`, `trainGenerations`, `popSize`, `sigma`, `lr` |
| Rewards after individual actions | Return `{ steps, metrics }` for proximal policy optimization (PPO) | `studyUpdates`, `trainUpdates`, `episodesPerUpdate`, `ppoEpochs`, `actionType` |
| Recorded moves from a bot or player | Use `trainBC` with `targetAction` for classification or `targetValues` for regression | Separate validation examples, `epochs`, `dimWeights`, `outputScale` |
| Several competing strategies | Use `trainLeague` with a match callback and scripted opponents | Opponent pool, match count and starting positions |

For PPO, each step needs the packed `inputs`, the actual `action` and a `reward`. During training, use `ctx.sampleAction(logits)` to sample from the policy. During probing and evaluation choose actions with your game decoder. Copy a reused input buffer before adding it to the trajectory. Rewards drive PPO updates. The goals score the resulting policy on validation seeds. Here is a two-action simulator adapter. The game supplies `start(seed)`, a visible state and a step function that returns the reward. See [Apex Racer](../examples/apex-championship.mjs) for continuous control.

```js
function trajectory(start) {
  return (bot, seed, ctx) => {
    const game = start(seed);
    const steps = [];
    while (!game.done) {
      const state = game.visibleState();
      ctx.recordState?.(state);
      const inputs = ctx.schema.pack(state);
      const logits = bot.run({ inputs, chip: ctx.chip });
      const action = ctx.sampleAction?.(logits) ?? Number(logits[1] > logits[0]);
      const reward = game.step(action);
      steps.push({ inputs, action, reward });
    }
    return { steps, metrics: { score: game.score } };
  };
}
```

Set `budget.trainer` to `'es'` or `'ppo'` to override detection. `budget.multiStep` controls whether recurrent candidates enter the study. Use `false` when scoring independent alternatives within a single turn. Supply a compiled `wasmModule` to run simulation inference on Wasm during training.

Inspect `result.architectureStudy` for each trained candidate's score, compressed size and budget eligibility. `budget.evalSeeds` drive selection and ES checkpoints. Reserve a separate test set for the final result. Starting weights are screened for size before training, then the packed candidates and final file are measured again. If no candidate fits, or added styles push the final file over the cap, training throws. Use Node for actual gzip measurements. Outside Node the compressed-size estimate is approximate.

## FiLM personality chips

Use a chip when two bots share observations, actions and core skills but pursue different goals. A coach can aim for a lower lap count while still avoiding walls. If a new driver needs to react to traffic, the network must be able to see the other cars first.

**Feature-wise linear modulation (FiLM)** adjusts each hidden value `x` with a signed scale adjustment `gamma` and offset `beta`. The kernel computes `((x * (128 + gamma)) >> 7) + beta` and clips the result. For example, `gamma = 64` boosts a feature by 50% before clipping. Training a personality fits only these adjustments. The base weights stay fixed.

| For a network with `hidden: [32, 16]` | Where the chip acts | Parameters per chip |
|---|---|---:|
| Single FiLM (default) | Just before the final output layer | 2 × 16 = 32 B |
| `dualFilm: true` | First and last hidden layers | 2 × (32 + 16) = 96 B |

Dual FiLM needs at least two hidden layers. Use it to let a style affect early feature processing as well as the final choice. The quick builder already includes the base FiLM slots. Each saved chip adds its parameters, five bytes of framing, the UTF-8 name and JSON settings. For `coach` with empty settings that is 32 + 5 + 5 + 2 = 44 raw bytes. Measure the compressed file separately.

### Train and mix styles

- **From scratch.** Pass `personalities: [{ name: 'cautious', goals: { hazardHits: 'min', targetsHit: 'max' } }]` to `autoTrain`. Return both metrics and pass `ctx.chip` through on every inference during training and evaluation. Reward progress so standing still has a cost. The [arena demo](../examples/auto-demo.mjs) trains two styles and reports their validation metrics.
- **From an existing model.** Pass `baseSpec: bot.spec`, `chipName` and an `evaluate(spec, seed, name)` callback to `trainPersonality`. Load the candidate, select `name`, play an episode and return a score. Use the returned `bestSpec` as the base for the next chip. Save the result with `packModel`. See [the graded driving example](../examples/components.mjs).
- **From a slider.** Blend chips trained on the same base. Weights are added as supplied, then rounded and clipped. Choose weights that sum to one for interpolation. A halfway blend can produce a very different win rate from the midpoint of the two styles. Grade the blend too.

```js
import { composeChips } from 'microbot/runtime';

// Call when the slider changes. Both chips must exist on this model.
function setAggression(bot, amount) {
  const t = Math.max(0, Math.min(1, amount));
  bot.useChip(composeChips(bot, [
    { name: 'cautious', weight: 1 - t },
    { name: 'hunter', weight: t },
  ]));
}
```

On a Dual FiLM model, `bot.composeChips({ layers: ['cautious', 'hunter'] })` applies the early adjustments from one chip and the late ones from the other. Select a single style with `bot.useChip('hunter')` or restore the original with `bot.useChip(null)`. Subsequent calls keep the selected style unless they supply a new `chip`. Check `bot.chips.has(name)` when names come from a menu. Unknown names fall back to the base.

For a continuous style learned from replays, `trainStyleTranslator` learns a mapping from normalized gameplay metrics to FiLM parameters. `promptToStyleVector` uses the names, descriptions and keywords you define for those metrics by default. For example, the [cargo demo](../examples/pipeline-demo.mjs) maps “careful” to hull safety. Use `evaluateZeroShotStyle` to check whether moving each control changes the measured behavior in the intended direction.

### Setting the pace in Apex Racer

Run `npm run experiments -- pace`. We trained a coach chip to reach 80% of base lap progress on four tracks. We then tested five blends on 80 solo starts across two other tracks. Pace is the ratio of mean lap progress over 600 ticks.

| Coach weight | 0% | 25% | 50% | 75% | 100% |
|---|---:|---:|---:|---:|---:|
| Target pace | 100% | 95% | 90% | 85% | 80% |
| Measured pace | 100% | 96.1% | 91.4% | 85.6% | 78.2% |
| Repeat | 100% | 96.2% | 91.5% | 85.6% | 78.2% |

Use the base layer's actual `gamma` and `beta` as the first endpoint. They can be nonzero. A 50% blend interpolates those parameters, while the resulting speed depends on the course and the controls. Calibrate the slider in play. For a single speed limit, a 47.5% throttle cap selected on the training tracks got closer to the goal at 79.6% of base pace. No setting recorded a wall hit or off-track tick.

[Blend code](../examples/experiments/pace.mjs) · [First run](../examples/results/experiments/pace.json) · [Repeat](../examples/results/experiments/pace-repeat.json)

## Recurrent memory

Use `recurrent: true` when recent observations help interpret the current frame. For example, a moving hazard can briefly disappear behind cover. Each final hidden channel mixes its current value with its previous value using a learned gate. The default initial mix is 50/50. A 16-wide layer uses 16 bytes of history from the 256-byte recurrent region and 16 gate weights in the model.

The update runs **on every inference**. Match the decision frequency used in training. Give each independent player its own runtime and call `bot.resetMemory()` at episode boundaries. For independent board candidates, turn off recurrence with `budget.multiStep: false` in `autoTrain`. Otherwise the score for the second move can depend on which move you scored first.

### Tracking a beacon through bad readings

Run `npm run experiments -- beacon`. A defender guesses one of three lanes for 60 ticks. We used a fixed readout so only the memory rule changed. Each cell is the percentage of correct interceptions across 1,024 episodes.

| Signal | Reset every tick | Hold last sighting | EMA with 50% history | EMA with 87.5% history |
|---|---:|---:|---:|---:|
| Missing 75% of the time | 49.9% | **87.5%** | 83.1% | 83.2% |
| Present but wrong 30% of the time | 70.1% | 70.1% | 70.8% | **83.6%** |
| Accurate, target changes lanes every tick | **100%** | **100%** | **100%** | 70.6% |

When a reliable sensor goes dark, keep its last valid reading. Feeding zeros to an integer EMA eventually erases the signal. When a sensor gives frequent false readings and the target moves slowly, averaging helps. For fast, visible targets, long memory makes the defender late.

[Beacon code](../examples/experiments/beacon.mjs) · [First run](../examples/results/experiments/beacon.json) · [Repeat](../examples/results/experiments/beacon-repeat.json)

## Fast weights

Use fast weights when a later event tells you how an earlier prediction was wrong. The runtime reserves 64 signed 16-bit values (128 B) per instance. The weights start at zero and change only when you supply feedback. Neither option below rewrites the trained model file.

### Predict an opponent's habits

Use `createFastPredictor` for a forecast that another network or a script can consume. Pick up to eight contexts and up to eight predicted values per context. Here channel 0 means close range, channel 1 long range. Positive values mean rightward dodges.

```js
import { createFastPredictor } from 'microbot/fast-predictor';

const habits = createFastPredictor({ channels: 2, dim: 1 });
for (const revealed of [80, 80, 80, -80, -80, -80]) {
  const [expected] = habits.predict(0);       // Use this before the dodge
  habits.observe(0, Int8Array.of(revealed)); // Update only after seeing it
  console.log(expected, revealed, habits.predict(0)[0]);
}
console.log(habits.predict(1)[0]); // 0, no long-range observations
habits.reset();
```

The close-range estimate moves from 0 to 38, 57, 66, then 0, −40, −60 as the player changes direction. This is a synthetic sequence. To act on it, feed the prediction into a feature the policy saw during training or use it in a targeting rule. Use `predictFloat` and `Float32Array.of(1)` for normalized signals in [−1, 1]. The standalone predictor owns a separate 256 KiB arena.

### Correct a network's output scores

Use `fastHead` to add a learned correction directly to the global scores of an existing policy. Plan its dimensions when building the network. `inDim × outputDim` must fit in 64 weights. Per-ray scores are separate. This untrained example shows what one explicit correction does.

```js
import { buildQuickModel, MicroBot } from 'microbot';

const policy = MicroBot.load(buildQuickModel({
  inputDim: 3, outputDim: 2, hidden: [8], fastHead: { inDim: 2, shift: 7 },
}));
const frame = { scalar: Int8Array.of(12, -8, 25), fast: Int8Array.of(127, 0) };
console.log(policy.runNamed(frame)); // [-1, 0]
// Feedback favors the second action in the original context.
policy.adaptFast(frame.fast, Int8Array.of(-40, 40));
console.log(policy.runNamed(frame)); // [-21, 18]
policy.resetFast();
console.log(policy.runNamed(frame)); // [-1, 0]
```

Save the exact context vector used for that decision until feedback arrives. Supply one signed error per global output, for example a clipped target minus prediction. An episode score alone does not specify these errors. For `adaptFast` and `createFastPredictor`, increasing `lrShift` from 8 makes updates smaller. Increasing `decayQ8` from 250 toward 256 retains more of the old weights on each update.

### Saving and restoring model memory

When a match can pause between decisions, use `bot.saveMemory()` and `bot.loadMemory(token)`. Both work across the JavaScript and Wasm backends. This example runs from the repository root.

```js
import assert from 'node:assert/strict';
import { buildQuickModel, MicroBot, packModel } from 'microbot';

const bytes = packModel(buildQuickModel({
  inputDim: 3, hidden: [8], outputDim: 2, recurrent: true, seed: 7,
}));
const original = MicroBot.load(bytes);
original.run({ inputs: Int8Array.of(114, 96, -72) });
const token = original.saveMemory();
const resumed = MicroBot.load(bytes);
resumed.loadMemory(token);
const inputs = Int8Array.of(56, -99, 36);
assert.deepEqual(resumed.run({ inputs }), original.run({ inputs }));
```

- Save the token with the model version. Load it into the same model with the same chip and input layout. The token has no model identifier. Store game state, RNG state, recent actions, delayed observations and other game history separately.
- Recurrent tokens include EMA bytes from slot zero through the last used channel. Zero fast weights take a single marker. A model with eight EMA channels at offset zero and no fast updates saves to 16 characters. Models without recurrence keep the existing fast-weight token format.
- `bot.exportMind()` and `bot.importMind(token)` still transfer only the 128 bytes of fast weights, leaving EMA untouched. Passing a fast-only token to `loadMemory` clears EMA so an old match cannot leak into a new one.
- Pipeline `saveMemory()` and `loadMemory(tokens)` use one token per model port. Keep port names unique and stable. Both `createAgent` and `createPipelineAgent` reset recurrent history and fast weights on `reset()`. For a raw bot call `resetMemory()` and `resetFast()` yourself.
- The standalone predictor offers `exportBytes()` and `importBytes(bytes)`. These omit observation counts, so a freshly loaded predictor reports zero for a channel until its first observation.

### Run the keeper experiment

Can a bot abandon a habit that was winning the match? A scripted striker aims at a favorite corner 90% of the time and switches corners on kick 25. A 2 → 8 → 2 keeper reads the run-up lean and its reliability. The keeper sees the outcome only after committing to a dive. Each strategy faces the same 2,048 sequences of 48 shots. The repeat uses another 2,048 sequences.

```sh
npm run experiments -- keeper
npm run experiments -- keeper --repeat
```

![Save rates by kick for fast weights, a frozen keeper, a running average and slower updates. The switch on kick 25 briefly makes the frozen keeper the most successful.](keeper-switch.svg)

| Keeper | First four shots after switch | Whole match | Whole match, repeat |
|---|---:|---:|---:|
| Frozen network | **70.8%** | 69.9% | 70.1% |
| Fast weights, `lrShift: 8` | 64.1% | 82.9% | 83.0% |
| Slower updates, `lrShift: 10` | 50.4% | 79.1% | 79.4% |
| Feedback three kicks late | 43.2% | 70.7% | 70.9% |
| Running average, 25% new | 50.3% | 84.1% | 84.1% |
| Running average, 50% new | 63.1% | **84.6%** | **84.5%** |

The adaptive keeper gained about six saves per match over frozen play. Its old habit hurt on the first surprise kick. By kick 28 it saved 82.8% of shots. A simple running average of shot directions did best overall. Use it as a baseline when the only pattern you need is a left/right preference.

**Replay one match.** Run this from the package root in Node. The [keeper adapter](../examples/experiments/keeper.mjs) resets fast weights before each replay. We chose this seed to illustrate a surprise on kick 25 and a misleading run-up on kick 30. The chart above averages all 2,048 matches.

```js
import { MicroBot } from 'microbot';
import { playKeeper, shootout, trainKeeper } from './examples/experiments/keeper.mjs';

const bot = MicroBot.load(trainKeeper());
const shots = shootout('switch', 1000004);
const frozen = playKeeper(bot, shots, 'frozen');
const adaptive = playKeeper(bot, shots, 'fast');
const corner = (side) => side < 0 ? 'left' : 'right';
console.table(shots.map(({ view, shot }, i) => ({
  kick: i + 1, lean: corner(view.lean),
  frozen: corner(frozen.turns[i].dive),
  adaptive: corner(adaptive.turns[i].dive),
  shot: corner(shot),
})).slice(22, 30));
```

**Choose what the bot remembers.** With two strikers who favor opposite sides, a shared history saved 63.0% of shots. Selecting a fast input channel by striker raised that to 83.7%. Against a striker who usually alternated corners, choosing the channel by the previous shot raised saves from 52.9% to 83.4%. Against an unbiased striker the frozen keeper beat shared fast weights, 69.9% to 62.7%.

For your own adapter, keep the context and output scores from the original decision. Once the shot lands, give the actual side a target of +64 and the other side −64. Clip each target minus its original score to [−127, 127] and call `bot.adaptFast` with those errors and the saved context. The score scale is specific to this keeper. Reset at the next match. Test the feedback delay your game actually has.

The commands write `artifacts/experiments/keeper.json` and `keeper-repeat.json`. In `timeline.fast`, `savePct` measures success and `newSidePct` measures how often the keeper dives toward the second favorite corner. Array index 24 is kick 25. Use both to tell whether a higher score came with a change of strategy.

[All six tactics and comparison method](../examples/experiments/README.md#which-habit-should-the-keeper-learn) · [First run](../examples/results/experiments/keeper.json) · [Repeat](../examples/results/experiments/keeper-repeat.json)

## Agents and pipelines

| Need | Use | What your game supplies |
|---|---|---|
| Rank a fixed action set | `createAgent` | `adapter.observe` packs inputs, `propose` lists legal actions and `score` maps each to the correct output even if some are unavailable. |
| Tune difficulty | `agent.setDials` | Set `temperature: 0` to pick the highest score. Increase it for variety. Use stable action IDs with `repeatPenalty`. Apply `reactionMs` and `observationCutoff` inside `observe`. |
| Look ahead before committing | `searchK` and `adapter.simulate` | With `searchK: 3`, simulate at most three top actions on copies of the state. Time the simulations as part of the decision. |
| Limit information | `createPerceptionGate` | Allow visible fields, deny secrets, and pass increasing `timeMs` values for delayed snapshots. Use `audit` to inspect what reaches the bot. |
| Coordinate distinct models and rules | `createPipelineAgent` | Use `createModelPort` for predictors, action models and per-candidate scores. Use `createScriptLayer` for deterministic rules such as vetoing a dangerous route. |

In [the pipeline demo](../examples/pipeline-demo.mjs), a risk predictor runs before a route selector. The game simulates shortlisted routes and can override the choice. `agent.act(state, { timeMs, legalActions })` returns the action, predictions and a trace. `agent.configure({ dials: { searchK: 2 } })` changes lookahead. Use `agent.reset()` at the start of a new match.

### Checks before shipping

- `checkRotationSensitivity` detects whether **any** rotation changes the scores. For an aiming policy also rotate a known target by one ray and check that the chosen direction moves by one ray. Reset temporal state between comparisons.
- `checkDatasetBalance` reports missing combinations of two labels, such as map and starting side. Supply `splitKey`, `trainIds` and `valIds` to count overlapping IDs across splits.
- `checkScenarioAssertions` runs named tactical cases. Test an empty arena, a single legal move, a blocked shot and each chip's defining behavior. Check assertions separately from the average score.

## Further experiments

Run `npm run experiments` for all four [offline experiments](../examples/experiments/README.md) or `npm run experiments -- --repeat` to change only the evaluation seeds. The runner writes JSON under `artifacts/experiments/`. The [saved results](../examples/results/experiments/) include both runs.

Run `npm run demo:auto` for a small target-chase example with feature pruning and two style chips. Run `npm run bench -- --quick` for Grid Tactics, Bullet Dodge and Wave Commander. Those Studio experiments use scripted demonstrations and compare observation layouts and quantization. Run `npm run race:apex` for the multi-car championship, then `npm run studio` to inspect training and replays.
