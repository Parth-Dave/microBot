// Standard MicroBot verification checks to run before shipping or scaling any model:
//   1. checkRotationSensitivity : verifies spatial polar inputs actually preserve direction!
//   2. checkDatasetBalance      : catches Tier x Chasing confounding & train/val match leakage!
//   3. checkScenarioAssertions  : verifies concrete tactical behaviors (singles, wickets, RRR, gaps)!

/**
 * Rotate each polar ring sample across all (nRays - 1) circular shifts and verify outputs respond.
 * Fails loudly when `changedRotations === 0` (e.g. when global pooling erases direction).
 */
export function checkRotationSensitivity(runFn, samples, { nRays = 12, channels = 6, minChangeEps = 1e-6 } = {}) {
  const expectedLen = nRays * channels;
  let totalRotations = 0;
  let changedRotations = 0;
  let l1Sum = 0;

  for (let s = 0; s < samples.length; s += 1) {
    const sample = samples[s];
    const basePolar = sample.polar;
    if (!basePolar || basePolar.length !== expectedLen) {
      throw new Error(`Sample ${s} polar length ${basePolar?.length ?? 0} !== ${expectedLen}`);
    }
    const baseOut = Array.from(runFn(basePolar, sample));
    for (let shift = 1; shift < nRays; shift += 1) {
      const rot = new Int8Array(expectedLen);
      for (let r = 0; r < nRays; r += 1) {
        const dst = ((r + shift) % nRays) * channels;
        const src = r * channels;
        for (let c = 0; c < channels; c += 1) rot[dst + c] = basePolar[src + c];
      }
      const rotOut = Array.from(runFn(rot, sample));
      let l1 = 0;
      for (let i = 0; i < baseOut.length; i += 1) l1 += Math.abs((rotOut[i] ?? 0) - (baseOut[i] ?? 0));
      const meanL1 = l1 / Math.max(1, baseOut.length);
      totalRotations += 1;
      l1Sum += meanL1;
      if (meanL1 > minChangeEps) changedRotations += 1;
    }
  }

  const meanL1Diff = totalRotations > 0 ? l1Sum / totalRotations : 0;
  const changedPct = totalRotations > 0 ? (changedRotations / totalRotations) * 100 : 0;
  return {
    totalRotations,
    changedRotations,
    changedPct: Number(changedPct.toFixed(1)),
    meanL1Diff: Number(meanL1Diff.toFixed(4)),
    passed: totalRotations > 0 && changedRotations > 0,
  };
}

/**
 * Verify factorial balance across (groupA x groupB) cells and assert zero splitKey (match ID)
 * overlap between train and val splits.
 */
export function checkDatasetBalance(records, {
  groupA = 'tier',
  groupB = 'chasing',
  expectedA = null,
  expectedB = null,
  splitKey = null,
  trainIds = null,
  valIds = null,
  maxImbalance = 0.20,
} = {}) {
  const counts = {};
  const valsA = new Set(expectedA ? expectedA.map(String) : []);
  const valsB = new Set(expectedB ? expectedB.map(String) : []);
  for (let i = 0; i < records.length; i += 1) {
    const a = String(records[i][groupA]);
    const b = String(records[i][groupB]);
    valsA.add(a);
    valsB.add(b);
    const k = `${a}__${b}`;
    counts[k] = (counts[k] ?? 0) + 1;
  }

  const missingCells = [];
  const cellCounts = [];
  for (const a of valsA) {
    for (const b of valsB) {
      const k = `${a}__${b}`;
      const c = counts[k] ?? 0;
      if (c === 0) missingCells.push(k);
      cellCounts.push(c);
    }
  }

  const minCount = cellCounts.length ? Math.min(...cellCounts) : 0;
  const maxCount = cellCounts.length ? Math.max(...cellCounts) : 0;
  const avgCount = cellCounts.length ? cellCounts.reduce((s, x) => s + x, 0) / cellCounts.length : 0;
  const imbalance = avgCount > 0 ? (maxCount - minCount) / avgCount : 0;

  let leakageCount = 0;
  if (splitKey && trainIds && valIds) {
    const tSet = new Set(trainIds);
    for (const id of valIds) {
      if (tSet.has(id)) leakageCount += 1;
    }
  }

  const passed = missingCells.length === 0 && imbalance <= maxImbalance && leakageCount === 0;
  return {
    passed,
    total: records.length,
    cells: counts,
    missingCells,
    minCount,
    maxCount,
    imbalance: Number(imbalance.toFixed(4)),
    leakageCount,
  };
}

/**
 * Run named tactical scenario assertions (`{ name, run: () => ({ pass, detail }) | boolean }`).
 */
export function checkScenarioAssertions(cases) {
  const results = [];
  let passed = 0;
  const failures = [];
  for (let i = 0; i < cases.length; i += 1) {
    const c = cases[i];
    let ok = false;
    let detail = '';
    try {
      const res = c.run();
      if (typeof res === 'boolean') {
        ok = res;
      } else {
        ok = !!res?.pass;
        detail = res?.detail ?? '';
      }
    } catch (err) {
      ok = false;
      detail = err?.message ?? String(err);
    }
    if (ok) passed += 1;
    else failures.push({ name: c.name, detail });
    results.push({ name: c.name, pass: ok, detail });
  }
  return { passed, total: cases.length, allPassed: passed === cases.length, failures, results };
}
