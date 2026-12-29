import assert from 'node:assert/strict';
import test from 'node:test';
import { checkDatasetBalance, checkRotationSensitivity, checkScenarioAssertions } from '../src/checks.js';

test('checkRotationSensitivity catches pooled direction erasure and passes spatial models', () => {
  const polar = new Int8Array(12 * 6);
  polar[0] = 100; // Signal only in ray 0
  const samples = [{ polar }];

  // Pooled invariant runner -> MUST fail!
  const pooledRes = checkRotationSensitivity((p) => {
    let s = 0;
    for (let i = 0; i < p.length; i += 1) s += p[i];
    return [s];
  }, samples, { nRays: 12, channels: 6 });
  assert.equal(pooledRes.passed, false);
  assert.equal(pooledRes.changedRotations, 0);
  assert.equal(pooledRes.totalRotations, 11);

  // Direction-preserving runner -> MUST pass!
  const spatialRes = checkRotationSensitivity((p) => Array.from(p.slice(0, 12)), samples, { nRays: 12, channels: 6 });
  assert.equal(spatialRes.passed, true);
  assert.ok(spatialRes.changedRotations > 0);
});

test('checkDatasetBalance catches confounding and train/val match leakage', () => {
  // Confounded: tier=0 only chasing=0, tier=1 only chasing=1
  const bad = [
    { tier: 0, chasing: 0 },
    { tier: 1, chasing: 1 },
  ];
  const badRes = checkDatasetBalance(bad, { groupA: 'tier', groupB: 'chasing' });
  assert.equal(badRes.passed, false);
  assert.ok(badRes.missingCells.length === 2);

  // Balanced + zero leakage
  const good = [
    { tier: 0, chasing: 0 }, { tier: 0, chasing: 1 },
    { tier: 1, chasing: 0 }, { tier: 1, chasing: 1 },
  ];
  const goodRes = checkDatasetBalance(good, { groupA: 'tier', groupB: 'chasing', splitKey: 'matchId', trainIds: [1, 2], valIds: [3, 4] });
  assert.equal(goodRes.passed, true);
  assert.equal(goodRes.leakageCount, 0);

  // Missing expected tier (e.g. Pro=3 completely absent from records) -> MUST fail!
  const missingTierRes = checkDatasetBalance(good, {
    groupA: 'tier',
    groupB: 'chasing',
    expectedA: ['0', '1', '2', '3'],
    expectedB: ['0', '1'],
  });
  assert.equal(missingTierRes.passed, false);
  assert.ok(missingTierRes.missingCells.includes('3__0'));
  assert.ok(missingTierRes.missingCells.includes('3__1'));

  // Leakage detected
  const leakRes = checkDatasetBalance(good, { groupA: 'tier', groupB: 'chasing', splitKey: 'matchId', trainIds: [1, 2], valIds: [2, 3] });
  assert.equal(leakRes.passed, false);
  assert.equal(leakRes.leakageCount, 1);
});

test('checkScenarioAssertions aggregates pass/fail cleanly', () => {
  const res = checkScenarioAssertions([
    { name: 'always passes', run: () => ({ pass: true, detail: 'ok' }) },
    { name: 'detects failure', run: () => ({ pass: false, detail: 'lofted on need=1' }) },
  ]);
  assert.equal(res.allPassed, false);
  assert.equal(res.passed, 1);
  assert.equal(res.total, 2);
  assert.equal(res.failures[0].name, 'detects failure');
});
