# Train a game bot and grade the file you ship

Run these commands from the Microbot directory. The three games use local JavaScript implementations of their rules and reference policies. The links below point to related public code you can study or compare against. Training and grading run offline.

For comparisons of **fast weights, recurrent memory, directional networks and FiLM**, see the [game experiments](experiments/README.md). Run `npm run experiments` to reproduce them.

```sh
npm run grade -- --quick                       # Smoke test the wiring
npm run grade -- --game tictactoe              # Also accepts cartpole or apex
npm run grade -- --out artifacts/my-run        # Full study for all games
npm run grade -- --models artifacts/my-run --out artifacts/check --check
npm run grade:models -- --repeat               # Bundled models, independent seeds
```

The [runner](grade.mjs) writes a `.mbot`, a `.schema.json` and a shared `grades.json` under `artifacts/grades/` by default. Use a separate output directory to keep each experiment. The `--models` option skips training. The `--check` option fails on a missed final target. It still reports the two exploratory Apex drivers. Invalid models and disagreements between backends always stop the run.

## CPU timings

Run `npm run demo:cpu` from the repository root, or `node examples/cpu.mjs --json` for one machine-readable run. The [benchmark](cpu.mjs) replays six seeds starting at 700000. It records 3,000 CartPole steps, 95 tic-tac-toe turns (514 legal squares) and 3,600 solo driving steps. It checks both output modes against JavaScript on every recorded input before timing. These three models have no recurrent state.

| Model | Raw / gzip | JavaScript | Scalar Wasm | SIMD Wasm | SIMD with output reuse |
|---|---:|---:|---:|---:|---:|
| CartPole | 491 / 374 B | 0.523 µs | 0.542 µs | 0.507 µs | 0.468 µs |
| Tic-tac-toe | 498 / 381 B | 2.305 µs | 2.047 µs | 2.145 µs | 1.850 µs |
| Apex tuned | 627 / 521 B | 1.392 µs | 1.266 µs | 1.277 µs | 1.225 µs |

These are full decisions on a Core i5-12400F with Node 22.18.0. Each number is the median of [three separate Node processes](results/cpu.json). Each process warmed up for four batches and reported the median of nine batch averages, 4,096 calls apiece. The three timed paths rotate within each backend. Backend order is fixed. This measures steady-state throughput per call. It says little about one cold call or a slow frame on a phone.

The `pass` column in the CLI starts with a packed Int8 vector. The `decision` and `reuse` columns include observing game state, packing into an existing buffer, every network pass and decoding the action. Both use the same states. The last column also reuses an Int32 output buffer. Timing excludes training, loading, physics, drawing and the other player.

Scoring several squares per turn made output reuse useful in tic-tac-toe. The difference for driving was smaller and reversed in one run. In this example, looking up bends and computing bearings take time even when the network is tiny. Scalar Wasm was competitive with SIMD on these widths. Measure your own game before picking a backend.

## What the grades measure

Each final policy must fit in **1,024 bytes gzip** and pass the game-specific checks below. These are example acceptance criteria. Set yours before training. The numbers come from [the saved run](results/grades.json) and [a repeat on fresh seeds](results/repeat.json).

| Policy | Primary grade | Repeat | Raw / gzip | Result |
|---|---|---|---:|---|
| [CartPole](results/cartpole.mbot) | 500 steps | 500 steps | 491 / 374 B | Pass |
| [Tic-tac-toe](results/tictactoe.mbot) | 91.4% draws vs optimal, 91.0% wins vs random | 93.4%, 90.2% | 498 / 381 B | Pass |
| [Apex with local grip](results/apex.mbot) | 1.400 laps, 18.4% off track | 1.419 laps, 16.4% off | 621 / 500 B | Miss |
| [Apex with bend preview](results/apex-preview.mbot) | 1.452 laps, 12.1% off track | 1.458 laps, 11.3% off | 629 / 507 B | Miss |
| [Apex after scripted corrections](results/apex-tuned.mbot) | 1.404 laps, 0% off track | 1.402 laps, 0% off | 627 / 521 B | Pass |

### CartPole · Two actions

[The simulator](tasks/cartpole.mjs) exposes cart position, cart velocity, pole angle and angular velocity. The network chooses left or right. The reference pushes right when `angle + 0.15 * omega > 0`. The physics follow the [classic CartPole equations](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/classic_control/cartpole.py) with a local seeded generator. For a simpler coded policy, see [CartpoleRL's velocity controller](https://github.com/SimonWinder/CartpoleRL).

**Pass** at 475 mean steps over 100 starts, capped at 500 steps each. Both controllers reached the cap on every start. This test cannot distinguish stronger policies beyond that ceiling.

### Tic-tac-toe · Rank a changing set of moves

[The game](tasks/tictactoe.mjs) enumerates only empty squares. For each square it counts six patterns on the lines that pass through it. The same network produces one score per candidate. The model receives no minimax scores or opponent search results. Memory is disabled so the order in which the game evaluates cells cannot change their scores.

For each of 128 seeds, play both sides against random play and both sides against [minimax](https://github.com/Cledersonbc/tic-tac-toe-minimax/blob/master/py_version/minimax.py). The optimal opponent picks randomly among equally good moves. A win earns one point and a draw earns half. The reference uses local minimax with deterministic tie-breaking in the candidate's seat.

**Pass** at 80% draws against minimax and 90% wins against random play. The neural policy drew 234 and lost 22 against minimax. It won 233 against random play. The reference drew all 256 optimal games and won 229 against random play. Its tie-break maximizes the guaranteed outcome, which can leave opportunities against weaker opponents.

**Size tradeoff.** During selection the best validation score was 0.6875 at 992 B gzip. A 382 B network scored 0.6797, within the 0.02 tolerance. It won selection and finished at 381 B after further training. The 332 B ternary network scored 0.5117, outside that tolerance.

### Apex Racer · Continuous steering and pedals

[One racing game](games/apex-racer.mjs), [three driver configurations](tasks/apex.mjs). The scripted Apex Pro driver steers toward a point ahead and plans braking from curvature and grip. [PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics/blob/master/PathTracking/pure_pursuit/pure_pursuit.py) illustrates related lookahead steering and speed control. Our reference has a longer preview than the learned driver. Neither uses nitro or traffic for these trials.

1. Train steering and a signed pedal from seven inputs. Reward laps and penalize the fraction of ticks off track and wall impacts.
2. Replace local grip with an estimate of speed margin across the next 12 waypoints. This adds computation to the game adapter without widening the network. Train again.
3. [Fine-tune](tasks/refine-apex.mjs) the second driver with behavioral cloning. Collect 1,200 scripted examples, then add 1,200 corrections on states the learner visits in each of two rounds. Fit for 12 epochs per round with steering weighted three times as heavily as the pedal. Use a separate 1,200-row validation set. The expert is absent at inference.

**Pass** at 80% of reference lap progress or better, with at most 5% of ticks off track. Each set contains 40 solo trials of 600 ticks at 20 Hz, evenly split between Rally Cross and Gauntlet Apex. None of the training, correction or validation runs use either layout. Scripted pace was 1.414 and 1.410 laps in the two sets. The fine-tuned network recorded zero wall hits in both. These results cover solo driving. The optional `npm run race:apex` championship trains separate multi-car models for Studio replays.

## One driver, two play styles

Run `npm run demo:components` to [train a FiLM chip](components.mjs) on the bundled Apex driver. It writes `apex-coach.mbot` and `apex-coach.schema.json` under `artifacts/components/`. Load the resulting file once. Use `bot.useChip('coach')` for practice and `bot.useChip(null)` for full pace.

We kept the base network fixed and trained only 16 scale adjustments and 16 offsets. For each of four training tracks (seeds 64000–64003), the target was 80% of the base driver's progress on that track. The score penalized absolute error in laps, twice the off-track fraction and 0.1 per wall hit. Both styles used the same seven inputs and controls.

| First seed | Base laps | Coach laps | Coach / base | Coach off track | Coach wall hits |
|---|---:|---:|---:|---:|---:|
| 900000 | 1.400 | 1.094 | 78.1% | 0% | 0 |
| 910000 | 1.402 | 1.097 | 78.3% | 0% | 0 |

Each row compares 40 paired solo trials on the two held-out tracks after saving and reloading the model. Pace is the ratio of mean lap progress over 600 ticks. The example checks for 75–85% of base pace, at most 5% off track and zero wall hits. The additional style costs 44 B raw or 48 B gzip in this file.

The same command also compares [two untrained network sizes](../docs/architecture.md#network-size-and-compute) and demonstrates [fast weights](../docs/architecture.md#fast-weights) on a synthetic dodge sequence. The driver uses neither of those experimental networks nor the dodge predictor.

## Reproduce or adapt the study

- [Training options](tasks/index.mjs) use deterministic evolution strategies with seed 42. Candidate selection uses seeds 50000–50007, extended through 50031 for tic-tac-toe. Results on these seeds inform training and model choice.
- The primary grade starts at seed 700000. The first racing miss motivated a new observation and a correction pass. The repeat starts at 800000 and reuses the same files. It tests new starting conditions with a single training seed.
- The runner reloads each binary, verifies the schema, resets per-run memory, and compares every output from the selected backend with JS and scalar Wasm. The saved runs used Wasm SIMD. Check `backends` when reproducing on other systems.
- Times in the grade files are medians of nine batch averages, 4,096 calls per batch after two warm-ups, using recorded inputs and states. The [CPU demo](#cpu-timings) times the same kinds of work with a longer warm-up and an explicit comparison of all available backends.
- Model sizes use gzip level 9. The matching schema and game adapter are separate. The [Wasm kernel](../wasm/kernel.c) processes 16-element blocks in SIMD and uses a scalar tail. The smallest networks have rows shorter than a vector. Loading the SIMD build alone does not establish a speedup.

To add a game, start from [CartPole](tasks/cartpole.mjs) and register the task in [the task list](tasks/index.mjs). Implement `decide(state, infer)` for a single decision and `play(seed, infer, options)` for a full episode. With no `infer`, run your reference bot. When supplied, call `options.capture` with a stable snapshot just before each decision so the benchmark can replay the same work. Return finite named metrics, set `goals`, and define `pass(learned, reference)`. Keep the test split out of both training and model selection.
