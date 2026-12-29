# When does a game bot benefit from memory?

A keeper that remembers the opponent's favorite corner can gain six saves in a 48-kick match. The same habit hurts against a striker who alternates. These four experiments change what the bot sees, what it remembers or how it acts, then grade the result in play.

```sh
npm run experiments                         # Run all four studies
npm run experiments -- keeper               # Or beacon, dodge, pace
npm run experiments -- keeper --repeat      # Same settings, different matches
npm run experiments -- --repeat             # Repeat all four
```

The runner writes JSON under `artifacts/experiments/`. The tables below use the first run. Each section links to both saved runs. Tests use different seeds from training. Each comparison shares starting seeds across policies. The repeat changes the test seeds while keeping training fixed.

## 1. The striker switches corners

[Match code](keeper.mjs) · [Results by kick](../results/experiments/keeper.json) · [Repeat](../results/experiments/keeper-repeat.json)

[Replay a single match in Node](../../docs/architecture.md#run-the-keeper-experiment) to see the shot and both keepers’ choices around the switch.

The striker picks a favorite corner at random, aims there 90% of the time, then switches favorites on **kick 25**. The keeper gets no warning. It sees the run-up lean and whether the cue is weak (60% reliable) or strong (80%). Only after diving does it see where the shot went. Each policy faces the same 2,048 sequences of 48 shots.

We trained a 2 → 8 → 2 network on the four possible cue combinations using `trainBC` and a neutral keeper's expected scores. Its packed file is 453 B raw and 317 B gzip. All variants use this same network. The simple running averages add a scripted adjustment to its scores. Fast weights use the model's `fastHead`.

![The adaptive keeper recovers after the striker switches on kick 25. The table below gives the exact save rates for each strategy.](../../docs/keeper-switch.svg)

| Keeper | Whole match | Kick 24 | First surprise, 25 | 26 | 27 | 28 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 69.9% | 69.5% | 70.9% | 70.2% | 70.6% | 71.4% |
| **Fast weights** | **82.9%** | 85.5% | 28.4% | 67.8% | 77.6% | **82.8%** |
| Slower updates | 79.1% | 86.2% | 34.2% | 46.0% | 55.7% | 65.7% |
| Feedback three kicks late | 70.7% | 84.0% | 29.9% | 37.3% | 47.9% | 57.5% |
| Running average, 25% new | 84.1% | 89.2% | 15.7% | 46.2% | 65.3% | 74.1% |
| Running average, 50% new | 84.6% | 87.7% | 19.2% | 68.1% | 80.1% | 85.1% |

**Did the strategy change?** On kick 24, only 9.2% of adaptive keepers dived toward the soon-to-be favorite corner. By kick 26, after one result under the new tactic, 62.8% did. By kick 28 it was 85.5%. The game never passes the favorite to the model.

**Did that help?** Fast weights added 13.0 percentage points over frozen play across the match (approximate paired 95% interval +12.6 to +13.3). The repeat added 12.8 points. The frozen bot did best on the first four kicks after the surprise. Its lack of history protected it from the old habit. The 50% running average won the full match on both seed sets. For a simple left/right habit, try that baseline first.

### The feedback loop

1. Start a match with `bot.resetFast()`. Supply the cue and a context vector to `bot.runNamed({ scalar, fast })`. Choose the larger score.
2. When the shot is revealed, set the two target scores to +64 for its actual side and −64 for the other. Subtract the original scores, clip each error to [−127, 127] and call `bot.adaptFast(fast, error)`. The delayed comparison queues the original context and errors for three more kicks.
3. The next pass uses the updated weights. Normal and slower updates use `lrShift` 8 and 10 respectively. Both use `decayQ8: 250`. A context selects one of two input channels. Four signed 16-bit weights suffice for this two-output example, inside the 128 B reserved region.

### Which habit should the keeper learn?

Each column uses a fixed rule across all opponents. The **one history** bot always updates the same context. **By striker** separates two visible player identities. **By last kick** separates shots following left and right. The **selector** chooses the best performer over the last 12 completed kicks from those three and the frozen bot, breaking ties in favor of the earlier candidate starting with frozen.

| Scripted behavior | Frozen | One history | By striker | By last kick | Selector |
|---|---:|---:|---:|---:|---:|
| Keeps one favorite | 69.9% | 84.7% | 83.7% | 83.6% | 81.2% |
| Switches favorite halfway | 69.9% | 82.9% | 80.3% | 81.1% | 78.9% |
| No preferred corner | **69.9%** | 62.7% | 63.2% | 63.4% | 66.9% |
| Two strikers favor opposite corners | 69.9% | 63.0% | **83.7%** | 63.5% | 78.6% |
| Usually shoots opposite the last kick | 69.9% | 52.9% | 58.8% | **83.4%** | 78.9% |
| Changes from a favorite to alternating | 69.9% | 68.1% | 70.2% | **81.9%** | 77.2% |

**Context matters.** Two strikers cancel each other in a shared history. Splitting by player recovers 20.7 points. Against alternation, remembering the last side recovers 30.4 points. The same context split also helps a scripted 25% running average, which reached 86.7% and 86.3% respectively. With no preferred side, the run-up remains informative and past kicks add noise.

The selector gets no opponent label. It needs four candidate predictions and a record of their recent successes. We replayed the candidates separately because these scripted strikers ignore the keeper's dives. A reactive opponent would require all candidates to observe the same live match. The identical frozen scores across rows come from reusing the same cue-error draws for every opponent.

## 2. The target disappears or sends bad signals

[Beacon code](beacon.mjs) · [Results](../results/experiments/beacon.json) · [Repeat](../results/experiments/beacon-repeat.json)

A defender picks one of three lanes on each of 60 ticks. In the first two conditions the target changes lanes with probability 4% per tick. The last condition forces a change every tick. Each row averages 1,024 episodes.

| Sensor condition | Reset every tick | Remember last sighting | EMA, 50% history | EMA, 87.5% history |
|---|---:|---:|---:|---:|
| Dark 75% of the time | 49.9% | **87.5%** | 83.1% | 83.2% |
| Visible but wrong 30% of the time | 70.1% | 70.1% | 70.8% | **83.6%** |
| Always correct, target zigzags | **100%** | **100%** | **100%** | 70.6% |

These are **fixed** graphs with an identity readout. The gates isolate the effect of a recurrent exponential moving average (EMA). A dark frame sends all zeros. Ties pick the first lane. The current-frame control resets the 50% graph before each inference. The scripted last-sighting rule holds its last reading through darkness.

**Use a stored observation when a reliable signal drops out.** An integer EMA eventually decays to zero. Longer averaging helps with frequent bad readings, but adds lag when a reliable target changes quickly. The repeat showed the same tradeoff, with 83.5% on noisy readings and 70.5% on zigzags for the longer memory.

## 3. The bot knows a gap exists but loses its direction

[Bullet Dodge code](dodge.mjs) · [Results by initialization](../results/experiments/dodge.json) · [Repeat](../results/experiments/dodge-repeat.json)

Every controller sees the same 24 bytes. Each of eight movement directions has three readings for orb alignment, predicted bullet clearance and wall margin. The game computes the readings from visible positions and velocities. Dash is disabled for everyone. The scripted teacher rewards movement toward the orb and penalizes dangerous moves.

| Controller | Raw bytes | Reward ↑ | Orbs ↑ | Hits ↓ | Ticks out of 90 |
|---|---:|---:|---:|---:|---:|
| Scripted teacher | — | 365.8 | 18.55 | **0.01** | 90.0 |
| Circular convolution, global pooling | 412 | −50.6 | 0.39 | 3.00 | 28.6 |
| Flat Int8, 16 hidden units | 943 | 335.2 | 19.02 | 1.65 | 85.2 |
| Flat ternary, 16 hidden units | 544 | 296.7 | 17.49 | 2.08 | 79.2 |
| **Circular convolution, per-direction scores** | **297** | **372.8** | **19.31** | 0.30 | 89.9 |

The two circular networks start with the same six-channel filter design. Global mean and max pooling turn rotated views into the same summary, so the bot cannot tell which way to move. The directional version uses a second circular filter to score each ray directly. It gained 37.6 reward over flat Int8 on the first set and 39.6 on the repeat. The script took fewer hits. Choose the metric that matches your game.

All four networks learned from the same 1,080 scripted decisions and used 360 separate validation decisions. We ran 12 epochs for each of three initializations (42–44) and tested the reloaded files on 256 new starting seeds. Scores sum `stepDodge` rewards over the episode. Each tick earns 0.25, each collection 18, each near miss 0.6 and each hit costs 22. Different movement can change later spawns. This comparison fixes observations and training data while allowing compute and file sizes to vary.

## 4. Does half a personality chip mean half the change in speed?

[Apex Racer code](pace.mjs) · [Results](../results/experiments/pace.json) · [Repeat](../results/experiments/pace-repeat.json)

We mixed the actual base FiLM values with the [coach chip](../README.md#one-driver-two-play-styles) and measured 80 solo trials per setting. Pace is mean lap progress relative to the base on the same starts.

| Coach weight | 0% | 25% | 50% | 75% | 100% |
|---|---:|---:|---:|---:|---:|
| Target pace | 100% | 95% | 90% | 85% | 80% |
| Measured pace | 100% | 96.1% | 91.4% | 85.6% | 78.2% |
| Repeat | 100% | 96.2% | 91.5% | 85.6% | 78.2% |

We also tried 40 throttle caps on the same four training starts as the chip. A cap of 47.5% delivered 79.6% of base pace on the held-out tracks. All blends and the cap recorded zero wall hits and zero off-track ticks. If speed is the only difficulty control, the cap works well. For a FiLM slider, measure the intermediate settings before labeling them.

## How to read the results

These are offline simulations. The JSON records the first seed, sample count and backend. Each test uses consecutive seeds. The second run adds one million to the first seed. The approximate 95% intervals use the [mean paired difference and its standard error](summary.mjs) across whole matches. For Bullet Dodge we first average the three initializations on each start. Intervals describe variation across game seeds for these particular models. They exclude training variability and human opponents.
