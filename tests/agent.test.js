import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { createAgent } from '../src/agent.js';
import {
  ACT_LINEAR,
  FMT_I8,
  IO_OFF,
  OP_FAST_APPLY,
  packModel,
} from '../src/pack.js';
import { MicroBot } from '../src/runtime.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const wasmSimdBytes = fs.readFileSync(path.join(HERE, '../dist/microbot-simd.wasm'));

// Minimal 100% non-cricket game: "Directional Arena Duel"
// An opponent dodges/attacks on 8 polar sectors (0..7) with a hidden bias toward sector 5.
// The agent starts with ZERO knowledge (only 128-byte Fast-Weights) and learns online.
function createArenaAdapter() {
  const sectors = Array.from({ length: 8 }, (_, id) => ({ id }));
  return {
    observe() {
      const feat = Int8Array.from([127, 0, 0, 0, 0, 0, 0, 0]);
      return { inputs: feat };
    },
    propose() {
      return sectors;
    },
    score(logits, cand) {
      return logits[cand.id] ?? 0;
    },
    extractOutcome(_state, outcome) {
      const featI8 = Int8Array.from([127, 0, 0, 0, 0, 0, 0, 0]);
      const errI8 = new Int8Array(8);
      for (let i = 0; i < 8; i++) errI8[i] = i === outcome.targetSector ? 96 : -24;
      return { featI8, errI8 };
    },
  };
}

test('Generic non-cricket game: 128-byte Fast-Weights learns biased opponent within 5 turns', () => {
  const featOff = IO_OFF;
  const outOff = IO_OFF + 128;
  const bytes = packModel({
    meta: { inputOff: featOff, outputOff: outOff, outputDim: 8 },
    ops: [{
      op: OP_FAST_APPLY, actMode: ACT_LINEAR, shift: 7,
      p0: 8, p1: 8, inOff: featOff, outOff,
      weightFmt: FMT_I8,
    }],
  });

  const model = MicroBot.load(bytes, { wasmSimdBytes, forceBackend: 'wasm-simd' });
  const agent = createAgent({
    model,
    adapter: createArenaAdapter(),
    dials: { searchK: 1, temperature: 0.01, adaptRate: 2, lrShift: 6, decayQ8: 252, seed: 7 },
  });

  // Zero out output buffer before each step because OP_FAST_APPLY adds into outOff.
  const clearOut = () => model.b.i32.fill(0, outOff >> 2, (outOff >> 2) + 8);

  const biasedSector = 5;
  for (let turn = 0; turn < 5; turn++) {
    clearOut();
    agent.decide({});
    agent.observeOutcome({}, { targetSector: biasedSector });
  }

  let hits = 0;
  for (let turn = 0; turn < 10; turn++) {
    clearOut();
    const pick = agent.decide({});
    if (pick.id === biasedSector) hits++;
    agent.observeOutcome({}, { targetSector: biasedSector });
  }
  assert.equal(hits, 10, 'Agent should lock onto the opponent bias deterministically');

  // Shareable mind token transfers learned bias to a fresh instance
  const token = agent.exportMind();
  const fresh = MicroBot.load(bytes, { forceBackend: 'js' });
  fresh.importMind(token);
  const freshLogits = fresh.run({ inputs: Int8Array.from([127, 0, 0, 0, 0, 0, 0, 0]) });
  let best = 0;
  for (let i = 1; i < 8; i++) if (freshLogits[i] > freshLogits[best]) best = i;
  assert.equal(best, biasedSector);
});

test('Perception dials (reactionMs, observationCutoff) pass through to adapter.observe', () => {
  const bytes = packModel({
    meta: { inputOff: IO_OFF, outputOff: IO_OFF + 128, outputDim: 8 },
    ops: [{
      op: OP_FAST_APPLY, actMode: ACT_LINEAR, shift: 7,
      p0: 8, p1: 8, inOff: IO_OFF, outOff: IO_OFF + 128,
      weightFmt: FMT_I8,
    }],
  });
  const model = MicroBot.load(bytes, { forceBackend: 'js' });
  const seen = [];
  const agent = createAgent({
    model,
    dials: { reactionMs: 115, observationCutoff: 0.68, temperature: 0.1, seed: 3 },
    adapter: {
      observe(_state, perception) {
        seen.push(perception);
        return { inputs: new Int8Array(8) };
      },
      propose: () => [{ id: 0 }],
      score: () => 1,
    },
  });

  agent.decide({});
  assert.deepEqual(seen[0], { reactionMs: 115, observationCutoff: 0.68 });
  assert.equal(agent.getDials().reactionMs, 115);
  assert.equal(agent.getDials().observationCutoff, 0.68);

  agent.setDials({ reactionMs: 45, observationCutoff: 0.9 });
  agent.decide({});
  assert.deepEqual(seen[1], { reactionMs: 45, observationCutoff: 0.9 });
});
