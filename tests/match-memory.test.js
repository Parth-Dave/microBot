import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import {
  buildQuickModel, createAgent, createModelPort, createPipelineAgent, MicroBot, packModel,
} from '../src/index.js';

const bytes = packModel(buildQuickModel({
  name: 'tracker', inputDim: 3, hidden: [8], outputDim: 2,
  recurrent: { memOff: 4 }, fastHead: { inDim: 2 }, seed: 7,
}));
const simd = readFileSync(new URL('../dist/microbot-simd.wasm', import.meta.url));
const scalar = readFileSync(new URL('../dist/microbot-scalar.wasm', import.meta.url));
const js = () => MicroBot.load(bytes, { forceBackend: 'js' });
const features = Int8Array.of(100, -50);
const frame = { scalar: Int8Array.of(114, 96, -72), fast: features };

function play(bot) {
  bot.runNamed(frame);
  bot.adaptFast(features, Int8Array.of(64, -90));
  assert.ok(bot.readMemory().some(Boolean));
  assert.ok(bot.getFastWeights().some(Boolean));
}

function checkReset(bot) {
  assert.ok(!bot.readMemory().some(Boolean), 'previous match still in recurrent memory');
  assert.ok(!bot.getFastWeights().some(Boolean));
  assert.deepEqual(bot.runNamed(frame), js().runNamed(frame));
}

test('agent.reset starts both players with a clean history', () => {
  const model = js(), opponentModel = js();
  const agent = createAgent({ model, opponentModel, adapter: {} });
  play(model);
  play(opponentModel);
  agent.reset();
  checkReset(model);
  checkReset(opponentModel);
});

test('pipeline reset and resume include both kinds of memory on action ports', () => {
  const model = js();
  const agent = createPipelineAgent({ models: {
    tracker: createModelPort({ name: 'tracker', role: 'action', model }),
  } });
  play(model);
  const saved = JSON.parse(JSON.stringify(agent.saveMemory()));
  const next = model.runNamed(frame);
  agent.reset();
  checkReset(model);
  assert.equal(agent.loadMemory(saved), true);
  assert.deepEqual(model.runNamed(frame), next);
});

test('recurrent snapshots resume across CPU backends including nonzero offsets', () => {
  const source = MicroBot.load(bytes, { wasmSimdBytes: simd, forceBackend: 'wasm-simd' });
  play(source);
  const token = source.saveMemory();
  const expected = Array.from({ length: 16 }, () => source.runNamed(frame));
  for (const bot of [js(), MicroBot.load(bytes, { wasmScalarBytes: scalar, forceBackend: 'wasm-scalar' })]) {
    bot.loadMemory(token);
    assert.equal(bot.saveMemory(), token);
    assert.deepEqual(Array.from({ length: 16 }, () => bot.runNamed(frame)), expected);
  }
});

test('EMA-only saves omit unused fast weights and old fast-only saves clear EMA', () => {
  const bot = js();
  bot.runNamed(frame);
  const token = bot.saveMemory();
  assert.ok(token.length < 32);
  const expected = bot.readMemory();
  play(bot);
  const fast = bot.exportMind();
  bot.loadMemory(token);
  assert.deepEqual(bot.readMemory(), expected);
  assert.ok(!bot.getFastWeights().some(Boolean));
  bot.loadMemory(fast);
  assert.equal(bot.exportMind(), fast);
  assert.ok(!bot.readMemory().some(Boolean));
  const plain = MicroBot.load(buildQuickModel({ inputDim: 3, outputDim: 2 }));
  assert.equal(plain.saveMemory(), plain.exportMind());
  assert.throws(() => plain.loadMemory(token));
});

test('invalid snapshots leave both memory banks intact', () => {
  const bot = js();
  play(bot);
  const saved = bot.saveMemory();
  for (const bad of [null, '', saved.slice(0, -1), saved + '!', 'm1.AA.', 'm1..', saved + '.extra']) {
    assert.throws(() => bot.loadMemory(bad));
    assert.equal(bot.saveMemory(), saved);
  }
});
