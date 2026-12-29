import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { MicroBot, packModel } from 'microbot';
import {
  keeperStudy, keepers, kicks, playKeeper, selectKeeper, shootout, trainKeeper,
} from '../examples/experiments/keeper.mjs';
import { beaconGraph, intercept } from '../examples/experiments/beacon.mjs';
import { dodgeGraph, scan } from '../examples/experiments/dodge.mjs';
import { createDodgeState } from '../examples/games/bullet-dodge.mjs';
import { difference } from '../examples/experiments/summary.mjs';

const bytes = trainKeeper();
const tape = shootout('switch', 1000000);
const bot = MicroBot.load(bytes);

test('the same keeper sees no shot label, future kick or private tactic before diving', () => {
  assert.equal(tape[0].favorite, -tape[kicks / 2].favorite);
  const changed = tape.map((kick, i) => ({
    view: i <= 24 ? kick.view : { ...kick.view, lean: -kick.view.lean },
    shot: i < 24 ? kick.shot : -kick.shot, favorite: -kick.favorite,
  }));
  for (const mode of Object.keys(keepers)) {
    const first = playKeeper(bot, tape, mode);
    const second = playKeeper(bot, changed, mode);
    assert.deepEqual(first.turns.slice(0, 24), second.turns.slice(0, 24));
    assert.equal(first.turns[24].dive, second.turns[24].dive);
    assert.deepEqual(playKeeper(bot, tape, mode), first);
  }
  const frozen = playKeeper(bot, tape, 'frozen');
  const delayed = playKeeper(bot, tape, 'delayed');
  assert.deepEqual(delayed.turns.slice(0, 4), frozen.turns.slice(0, 4));
  assert.notDeepEqual(delayed.turns, frozen.turns);
});

test('the selector ranks past results and forgets scores outside the window', () => {
  const a = { turns: [1, 1, 1, 1].map((saved) => ({ saved, dive: -1 })) };
  const b = { turns: [0, 1, 2, 3].map((saved) => ({ saved, dive: 1 })) };
  const { turns, saved } = selectKeeper([a, b], 1);
  assert.deepEqual(turns.map((t) => t.choice), [0, 0, 1, 1]);
  assert.equal(saved, 3);
});

test('fresh matches reproduce the benefits and costs of using history', () => {
  const { results, timeline } = keeperStudy(null, 3100000, 128);
  assert.ok(results.switch.fast.vsFrozenPP.delta > 5);
  assert.ok(timeline.fast.newSidePct[23] < 30 && timeline.fast.newSidePct[27] > 65);
  assert.ok(results.unbiased.fast.vsFrozenPP.delta < 0);
  assert.ok(results.alternate.previous.savePct > results.alternate.fast.savePct + 15);
  assert.ok(results.partners.striker.savePct > results.partners.fast.savePct + 10);
  assert.ok(results.mixed.select.savePct > results.mixed.fast.savePct);
});

test('switching, contextual updates and resets agree on JS and both Wasm kernels', () => {
  const kernels = ['scalar', 'simd'].map((name) => {
    const wasmModule = new WebAssembly.Module(readFileSync(new URL('../dist/microbot-' + name + '.wasm', import.meta.url)));
    return MicroBot.load(bytes, { wasmModule });
  });
  for (const mode of Object.keys(keepers)) {
    const expected = playKeeper(bot, tape, mode);
    for (const kernel of kernels) assert.deepEqual(playKeeper(kernel, tape, mode), expected);
  }
  assert.ok(playKeeper(bot, tape, 'fast').turns.some((t, i) => t.dive !== tape[i].view.lean));
});

test('the EMA holds a visible signal through darkness and clears at the next episode', () => {
  const memory = MicroBot.load(packModel(beaconGraph(0)));
  const frames = [{ signal: 2, lane: 2 }, { signal: 3, lane: 2 }];
  assert.equal(intercept(memory, frames, 'half'), 100);
  assert.equal(intercept(memory, frames.slice(1), 'half'), 0);
  assert.equal(intercept(memory, frames, 'reset'), 50);
});

test('rotating the arena rotates directional scores while pooled scores stay unchanged', () => {
  const ring = scan(createDodgeState(17));
  const shifted = Int8Array.of(...ring.slice(-3), ...ring.slice(0, -3));
  for (const kind of ['pooled', 'directional']) {
    const model = MicroBot.load(packModel(dodgeGraph(kind, 42)));
    const out = model.run({ inputs: ring });
    assert.equal(out.length, 8);
    const rotated = model.run({ inputs: shifted });
    if (kind === 'pooled') assert.deepEqual(rotated, out);
    else {
      assert.notDeepEqual(out, rotated);
      assert.deepEqual(rotated, Int32Array.of(out.at(-1), ...out.slice(0, -1)));
    }
  }
});

test('paired intervals compare the same seeds, counting each match once', () => {
  assert.deepEqual(difference([1, 7, 9], [3, 9, 11]), { delta: -2, interval95: [-2, -2] });
  assert.throws(() => difference([1, 3, 2], [2, 1]), RangeError);
});
