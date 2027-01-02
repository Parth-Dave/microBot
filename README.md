# Microbot

**Neural network bots for games, built for microsecond decisions on the CPU.**

Give a bot one job in one environment. Show it what a player can see, define the actions it can take, and score the outcome in your game. Microbot trains small integer networks and helps you find the smallest one that plays well enough.

Run the trained model in a browser or Node.js. WebAssembly SIMD handles vector work on the CPU, with scalar WebAssembly and JavaScript fallbacks. No GPU, inference server or runtime dependencies.

**Try three trained bots on your CPU.** With Node.js 20+ you can run this straight from a clone. The models and both Wasm builds are included.

```sh
git clone https://github.com/Parth-Dave/microBot.git
cd microBot
npm run demo:cpu
```

The [demo](examples/cpu.mjs) checks every replayed score against JavaScript, then measures one network pass and a complete decision on each available backend. Run `npm run grade:models` to see how well the bots play.

[Game experiments](#what-changes-in-play) · [Run a bot](#1-run-a-bot-in-your-game-loop) · [Train one](#2-train-from-your-own-simulator) · [Choose a network](#3-choose-a-network-for-your-game) · [FiLM chips](#4-give-one-bot-several-play-styles) · [Memory and fast weights](#5-decide-what-changes-during-a-match)

## How small? How fast?

| Bot | What it learned | Model, gzip | One network pass | One decision |
|---|---|---:|---:|---:|
| [CartPole](examples/tasks/cartpole.mjs) | Balanced for all 500 steps in 100/100 starts | 374 B | 0.111 µs | 0.507 µs |
| [Tic-tac-toe](examples/tasks/tictactoe.mjs) | Drew 234/256 games against minimax | 381 B | 0.110 µs | 2.145 µs |
| [Apex Racer](examples/tasks/apex.mjs) | Reached 99.3% of scripted pace with zero wall hits in 40 solo trials | 521 B | 0.152 µs | 1.277 µs |

These are the medians of [three warm CPU runs](examples/results/cpu.json) on a Core i5-12400F, Node 22.18.0, using the SIMD build and default output copies. A decision includes building observations, packing inputs, all network calls and choosing the action. Tic-tac-toe scores **each legal square**, so a turn costs several passes. Timing excludes training, loading, physics and rendering. [Compare JavaScript, scalar Wasm and SIMD](examples/README.md#cpu-timings).

Sizes are the trained `.mbot` files alone. The shared SIMD kernel adds 5,401 B gzip, or 3,321 B for scalar Wasm. Budget separately for JavaScript, input definitions and game code. Each loaded bot uses a 256 KiB arena plus runtime overhead.

[See all grades, misses, baselines and measurement details](examples/README.md) · [Raw results](examples/results/grades.json) · [Second seed set](examples/results/repeat.json)

## What changes in play?

We ran four offline experiments and repeated each on fresh game seeds. The first runs show where a small change to the bot helped and where a simple rule worked better.

| Game | What we changed | What happened |
|---|---|---|
| [Penalty shootout](#when-the-striker-switches-corners) | Enabled fast weights on a 453 B keeper | Saves rose from **69.9% to 82.9%** when the striker switched corners. With no favorite corner, they fell to 62.7%. |
| [Beacon tracking](docs/architecture.md#recurrent-memory) | Smoothed sensor readings with recurrent memory | With 30% faulty signals, interceptions rose from **70.1% to 83.6%**. Against a visible target that changed lanes every tick, they fell from 100% to 70.6%. |
| [Bullet Dodge](docs/architecture.md#choosing-a-direction-in-bullet-dodge) | Scored each direction with a shared filter | A **297 B** network earned 372.8 points per run. A 943 B dense network earned 335.2 on the same inputs. |
| [Apex Racer](docs/architecture.md#setting-the-pace-in-apex-racer) | Blended the base driver with its coach chip | A half blend ran at **91.4%** of base pace. The full chip reached 78.2%. A throttle cap alone reached 79.6% against the 80% goal. |

Model sizes in this table are raw `.mbot` files. [See the setups, baselines and both runs](examples/experiments/README.md).

## Try it locally

From the Microbot directory with Node.js 20 or later, the Wasm binaries and trained examples are ready to use.

```sh
npm run grade:models                    # Regrade the included models
npm run grade -- --game cartpole        # Train a fresh bot and grade it
npm run grade -- --game apex            # Compare three iterations of one driver
npm run grade                           # Train and grade all three games
npm run demo:components                 # Compare sizes, train a driving style and try fast weights
npm run experiments                     # Run all four game experiments
npm run experiments -- --repeat          # Repeat them on fresh game seeds
npm run studio                          # Explore the results at http://127.0.0.1:4340
```

To use Microbot in a separate project, run `npm pack` here and install the resulting tarball with `npm install /path/to/microbot-0.2.0.tgz`. Use the root import for training in Node. Browser games can import just `microbot/runtime`, `microbot/schema` and `microbot/loader` through a bundler, or serve the ES modules directly.

## 1. Run a bot in your game loop

This example runs in Node from the package root. Load once, reuse the input buffer, and call the bot only when the game needs a decision.

```js
import { readFile } from 'node:fs/promises';
import { loadMicroBotAsync } from 'microbot/runtime';
import { defineStateSchema } from 'microbot/schema';

const model = await readFile('examples/results/cartpole.mbot');
const fields = JSON.parse(await readFile('examples/results/cartpole.schema.json', 'utf8'));
const bot = await loadMicroBotAsync(model, {
  wasmSimdBytes: await readFile('dist/microbot-simd.wasm'),
  wasmScalarBytes: await readFile('dist/microbot-scalar.wasm'),
});
const schema = defineStateSchema(fields);
schema.verify(bot.meta);
const inputs = new Int8Array(schema.dim);
const output = new Int32Array(bot.meta.outputDim);

function decide(state) {
  const [left, right] = bot.run({ inputs: schema.pack(state, inputs), output });
  return right > left ? 'right' : 'left';
}

console.log(bot.backend, decide({ x: 0, v: 0, angle: 0.04, omega: 0.1 }));
```

Passing `output` to `run` or `runNamed` reuses the same array. Read its values before the next call. Omit it to keep a separate copy for each step. On the tic-tac-toe benchmark, reuse took **1.850 µs per turn** on the SIMD backend. [See the tradeoffs](examples/README.md#cpu-timings).

For browser loading and shared compilation, see [the runtime guide](docs/architecture.md#browser-loading).

## 2. Train from your own simulator

You supply the rules, visible state, action decoder and score. This runnable example uses the [CartPole simulator](examples/tasks/cartpole.mjs). Replace `cartpole.play` with your seeded game loop. The callback must be synchronous.

```js
import { autoTrain } from 'microbot';
import { cartpole } from './examples/tasks/cartpole.mjs';

const result = await autoTrain({
  name: 'balance',
  inputs: { schema: cartpole.schema },
  outputDim: 2,
  goals: { steps: 'max' },
  budget: {
    maxGzBytes: 1024, scoreTolerance: 5,
    studyGenerations: 14, trainGenerations: 24, popSize: 8, lr: 0.018,
    evalSeeds: [50000, 50001, 50002, 50003, 50004, 50005, 50006, 50007],
  },
  simulate(bot, seed, ctx) {
    const metrics = cartpole.play(seed, (state) => {
      ctx.recordState?.(state);
      return bot.run({ inputs: ctx.schema.pack(state), chip: ctx.chip });
    });
    return { metrics, episodeSteps: metrics.steps };
  },
});
console.log(result.summaryMarkdown);
```

Save `result.mbotBytes` and `result.schema.toJSON().fields` together for declarative schemas. Probing can remove constant fields. Always pack with the returned schema. If a rare but important event is missing from the probes, set `autoPruneFeatures: false`.

**How size affects selection.** Microbot trains candidate architectures on the same seeds. With `scoreTolerance: 5`, it selects the smallest gzip model within five validation points of the best eligible score. The default tolerance is zero. Use `maxBytes` for raw size or `maxGzBytes` for compressed size. Test the final file on fresh seeds. The [grader](examples/grade.mjs) saves and reloads both files and checks every output against the other backends.

## 3. Choose a network for your game

All three graded bots use small, fully connected Int8 networks. CartPole picks between two actions (4 → 8 → 2). Tic-tac-toe scores one legal square at a time (6 → 8 → 1). Apex Racer turns two scores into continuous steering and pedal inputs (7 → 16 → 2).

**Start with the smallest observation that explains the decision.** Our racer spent 18.4% of its time off track. Replacing one input with a preview of upcoming bends cut that to 12.1%. Two rounds of [corrections from the scripted driver](examples/tasks/refine-apex.mjs) brought it to zero in the test runs. The network still had seven inputs and 16 hidden units.

| What the bot sees | Network and `buildQuickModel` options | Where it helps |
|---|---|---|
| A fixed list of numbers | Dense multilayer perceptron (MLP), `hidden: [8]` or `[16]` | React to speed, aim or cooldowns. Add equal-width layers with `residual: true` to carry earlier features forward. |
| A ring of distances or threats | Circular 1D convolution, `polar` | Recognize a gap even when it crosses the first and last rays. Add `directionalHeads: 1` inside `polar` to score each escape direction. |
| A changing number of objects | Deep Sets, `entities` | Summarize nearby enemies or pickups regardless of list order. Add `attention: true` inside `entities` to give some objects more influence. |
| Vehicle state, terrain and rivals | Hybrid, `inputDim` + `polar` + `entities` | Combine speed and grip with a ray scan and nearby cars for a braking or overtaking decision. |
| An incomplete view over time | Recurrent exponential moving average (EMA), `recurrent: true` | Carry recent observations through brief gaps. Keep this off when scoring independent moves in a turn. |

**Choose a weight format.** Start with `quant: 'i8'`. Try `'ternary'` when download size limits network width. Ternary dense weights take values −1, 0 or +1 and pack five per byte. A wider network can still cost more CPU time. Compare both on the same game seeds and time the entire decision. [See the size comparison and hybrid input recipe](docs/architecture.md#network-size-and-compute).

## 4. Give one bot several play styles

A **FiLM personality chip** changes how strongly the bot responds to learned features. Train the base driver once, then tune a scale and offset per hidden channel while keeping the driving network fixed. Use the same approach for an aggressive striker and a patient one, or an opponent that takes fewer risks.

In [the components demo](examples/components.mjs), we taught Apex Racer a `coach` style targeting 80% of its usual pace. **32 parameter bytes** plus 12 bytes of metadata grew the file from 627 to 671 B raw (521 to 569 B gzip). The coach drove at **78.1% and 78.3%** of base pace in [two sets of 40 solo trials](examples/README.md#one-driver-two-play-styles). It recorded zero wall hits and zero off-track ticks in both.

After `npm run demo:components`, try both styles on the same observation in Node.

```js
import { readFileSync } from 'node:fs';
import { MicroBot } from 'microbot/runtime';

const driver = MicroBot.load(readFileSync('artifacts/components/apex-coach.mbot'));
const inputs = Int8Array.of(0, 0, 0, 60, 0, 0, 30);
driver.useChip('coach');
console.log('Coach', driver.run({ inputs }));
driver.useChip(null);
console.log('Base', driver.run({ inputs }));
```

For more control, `dualFilm: true` lets a chip affect both the first and last hidden layers. Use `composeChips` to blend trained styles at runtime. [Train, switch and mix chips](docs/architecture.md#film-personality-chips).

## 5. Decide what changes during a match

**Resuming a match?** Save `bot.saveMemory()` and restore it on the same model with `bot.loadMemory(token)`. This transfers recurrent history and fast weights. Keep game state, random seeds and the selected style in your game save. Both agent wrappers now clear recurrent history as well as fast weights on `reset()`. [How model memory works](docs/architecture.md#saving-and-restoring-model-memory).

| Game question | Component | When it changes |
|---|---|---|
| Which opponent did the player select? | FiLM chip | Your game switches or blends styles. The chip stays selected until you change it. |
| Where was the target a moment ago? | Recurrent EMA | Every forward pass updates one byte of history per final hidden channel. Call `bot.resetMemory()` between episodes. |
| Does this player dodge left at close range? | `createFastPredictor` | Your game reveals actual outcomes with `observe` and feeds the next prediction into a rule or model. Call `predictor.reset()` for a new opponent. |
| Should the bot correct its aim in this situation? | Integrated `fastHead` | Your game supplies a signed error to `bot.adaptFast`. Later passes add a correction to output scores. Call `bot.resetFast()` to clear it. |

**Fast weights** use 128 bytes of mutable weights inside a bot's arena. A standalone predictor gets its own arena. The base model file stays unchanged. [See a prediction reverse as the player changes habits](docs/architecture.md#fast-weights).

### When the striker switches corners

A scripted striker aimed at one corner 90% of the time, then switched favorites on kick 25. The keeper saw only the run-up before diving. It learned the shot direction afterward. We replayed the same 2,048 shootouts of 48 kicks for each strategy.

![The fast-weight keeper saved 85.5% on kick 24, dropped to 28.4% when the striker switched on kick 25, and recovered to 82.8% on kick 28.](docs/keeper-switch.svg)

**The keeper changed its dives.** On kick 24, just 9.2% of adaptive keepers went toward the soon-to-be favorite corner. After seeing one shot under the new tactic, 62.8% went that way on kick 26. By kick 28, it was 85.5%.

Across the full match a scripted running average saved **84.6%**, beating fast weights at **82.9%**. Against a striker who usually alternated corners, the useful clue was the **previous shot**. Giving left and right shots separate histories lifted saves from 52.9% to 83.4%.

Run `npm run experiments -- keeper` to try it. [Wire the feedback loop](docs/architecture.md#run-the-keeper-experiment) · [Compare all six striker tactics](examples/experiments/README.md#which-habit-should-the-keeper-learn) · [Inspect every kick](examples/results/experiments/keeper.json)

## 6. Keep the rules in your game

- **One decision.** Call `bot.run` for a vector or `bot.runNamed` for several inputs. Decode continuous controls, mask illegal moves or score each legal candidate yourself.
- **One opponent.** Use `createAgent` to rank legal actions, vary how often it repeats moves or simulate its best few choices. Your adapter supplies the simulator and enforces reaction time.
- **Several roles.** Use `createPipelineAgent` to filter observations, predict danger, choose an action and apply a scripted veto. [The pipeline demo](examples/pipeline-demo.mjs) shows how a route planner balances reward against safety.

[Training options and integration recipes](docs/architecture.md) · [Examples and grading](examples/README.md) · [MIT license](LICENSE)
