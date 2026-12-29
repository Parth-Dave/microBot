import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { createRunLogger } from '../src/telemetry.js';
import { packModel } from '../src/pack.js';
import { buildTacticsModel } from '../examples/games/grid-tactics.mjs';
import { createStudioServer } from '../studio/server.mjs';

test('MicroBot Studio serves HTML, /api/runs, /api/runs/:id, and blocks path traversal', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'microbot-studio-'));
  const logger = createRunLogger({ dir: tmp, runId: 'demo-run', meta: { game: 'tactics', gameLabel: 'Grid Tactics' } });
  logger.logStep({ step: 1, stage: 'bc', score: 42, bestScore: 42, accepted: true, stepMs: 2.1, compute: { forwardPasses: 10, macs: 500 }, metrics: { valAcc: 0.7 } });
  logger.finish({ summary: { ok: true }, evalData: { comparison: [] } });

  const server = createStudioServer({ runsDir: tmp, host: '127.0.0.1' });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const addr = server.address();
  const base = `http://127.0.0.1:${addr.port}`;

  try {
    const html = await fetch(`${base}/`);
    assert.equal(html.status, 200);
    const page = await html.text();
    assert.match(page, /Microbot Studio/);
    assert.match(page, /npm run race:apex/);
    assert.doesNotThrow(() => new Function(page.split('<script>')[1].split('</script>')[0]));

    const list = await fetch(`${base}/api/runs`);
    assert.equal(list.status, 200);
    const listJson = await list.json();
    assert.equal(listJson.runs.length, 1);
    assert.equal(listJson.runs[0].id, 'demo-run');

    const one = await fetch(`${base}/api/runs/demo-run`);
    assert.equal(one.status, 200);
    const oneJson = await one.json();
    assert.equal(oneJson.steps.length, 1);
    assert.equal(oneJson.steps[0].score, 42);

    const bad = await fetch(`${base}/api/runs/..%2F..%2Fetc%2Fpasswd`);
    assert.equal(bad.status, 400);

    const ov = await fetch(`${base}/api/overview`);
    assert.equal(ov.status, 200);
    const ovJson = await ov.json();
    assert.equal(ovJson.games.length, 1);
    assert.equal(ovJson.sampleGrades.games.length, 5);
    assert.ok(Array.isArray(ovJson.isoByte));
    assert.ok(Array.isArray(ovJson.archCompare));

    const missing = await fetch(`${base}/api/runs/does-not-exist`);
    assert.equal(missing.status, 404);

    // Replay endpoint: 404 when absent, 400 on path traversal, 200 when present
    assert.equal((await fetch(`${base}/api/runs/demo-run/replays`)).status, 404);
    assert.equal((await fetch(`${base}/api/runs/..%2F..%2Fetc%2Fpasswd/replays`)).status, 400);
    fs.writeFileSync(path.join(tmp, 'demo-run', 'replays.json'), JSON.stringify({ replays: [{ id: 'r1', frames: [] }] }));
    const rpOk = await fetch(`${base}/api/runs/demo-run/replays`);
    assert.equal(rpOk.status, 200);
    assert.equal((await rpOk.json()).replays[0].id, 'r1');
  } finally {
    await new Promise((resolve) => server.close(resolve));
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('MicroBot Studio supports pause, resume, stop, and continue training (+2 steps)', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'microbot-cont-'));
  const spec = buildTacticsModel({ size: 'tiny', quant: 'i8', seed: 12 });
  const logger = createRunLogger({ dir: tmp, runId: 'tactics-cont', meta: { game: 'tactics', gameLabel: 'Grid Tactics' } });
  logger.logStep({ step: 1, stage: 'bc', score: 10, bestScore: 10, accepted: true, stepMs: 1.5, compute: { forwardPasses: 10, macs: 1000 }, metrics: { valAcc: 0.5 } });
  logger.saveCheckpoint('latest.mbot', packModel(spec));
  logger.finish({
    summary: { staticScore: 100 },
    evalData: { comparison: [{ label: 'Base', kind: 'base', metrics: { score: 10 } }] },
  });

  const server = createStudioServer({ runsDir: tmp, host: '127.0.0.1' });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const base = `http://127.0.0.1:${server.address().port}`;

  try {
    const pRes = await fetch(`${base}/api/runs/tactics-cont/pause`, { method: 'POST' });
    assert.equal(pRes.status, 200);
    assert.equal((await pRes.json()).state, 'paused');

    const rRes = await fetch(`${base}/api/runs/tactics-cont/resume`, { method: 'POST' });
    assert.equal(rRes.status, 200);
    assert.equal((await rRes.json()).state, 'running');

    const cRes = await fetch(`${base}/api/runs/tactics-cont/continue`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ extraSteps: 2, stage: 'es' }),
    });
    assert.equal(cRes.status, 202);

    // Wait up to 8s for the 2-step worker to finish
    let finalData = null;
    for (let i = 0; i < 40; i++) {
      await new Promise((r) => setTimeout(r, 200));
      const d = await (await fetch(`${base}/api/runs/tactics-cont`)).json();
      if (d.run.status === 'completed' && d.steps.length >= 3) { finalData = d; break; }
    }
    assert.ok(finalData, 'expected continued run to append steps and finish');
    assert.ok(finalData.steps.length >= 3);
  } finally {
    await new Promise((resolve) => server.close(resolve));
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
