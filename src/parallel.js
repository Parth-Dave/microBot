// Zero-dependency parallel worker pool for Node `worker_threads` with graceful sequential fallback.
import { Worker } from 'node:worker_threads';
import os from 'node:os';

/**
 * Create a reusable pool of Node worker threads executing `workerUrl` (an ES module URL or path).
 * Workers receive `{ id, task }` and post back `{ id, result }` or `{ id, error }`.
 */
export function createWorkerPool(workerUrl, { workers = Math.max(1, Math.min(4, (os.cpus?.()?.length ?? 2) - 1)) } = {}) {
  const size = Math.max(1, workers | 0);
  const pool = [];
  const queue = [];
  const pending = new Map();
  let nextId = 1;
  let closed = false;

  const dispatch = () => {
    while (queue.length > 0) {
      const idle = pool.find((w) => !w.busy);
      if (!idle) return;
      const job = queue.shift();
      idle.busy = true;
      idle.jobId = job.id;
      idle.worker.postMessage({ id: job.id, task: job.task });
    }
  };

  for (let i = 0; i < size; i++) {
    const worker = new Worker(workerUrl);
    const slot = { worker, busy: false, jobId: null };
    worker.on('message', (msg) => {
      const entry = pending.get(msg.id);
      if (entry) {
        pending.delete(msg.id);
        if (msg.error) entry.reject(new Error(msg.error));
        else entry.resolve(msg.result);
      }
      slot.busy = false;
      slot.jobId = null;
      dispatch();
    });
    worker.on('error', (err) => {
      if (slot.jobId !== null && pending.has(slot.jobId)) {
        const entry = pending.get(slot.jobId);
        pending.delete(slot.jobId);
        entry.reject(err);
      }
      slot.busy = false;
      slot.jobId = null;
      dispatch();
    });
    pool.push(slot);
  }

  return {
    size,
    run(task) {
      if (closed) return Promise.reject(new Error('WorkerPool is closed'));
      return new Promise((resolve, reject) => {
        const id = nextId++;
        pending.set(id, { resolve, reject });
        queue.push({ id, task });
        dispatch();
      });
    },
    async close() {
      if (closed) return;
      closed = true;
      await Promise.all(pool.map((s) => s.worker.terminate()));
    },
  };
}

/** Run `tasks` in parallel across `pool`, preserving input order. Falls back to `localFn` if `pool` is null. */
export async function parallelMap(pool, tasks, localFn = null) {
  if (!pool) {
    if (!localFn) throw new TypeError('parallelMap requires either a WorkerPool or a localFn fallback');
    const out = new Array(tasks.length);
    for (let i = 0; i < tasks.length; i++) out[i] = await localFn(tasks[i], i);
    return out;
  }
  return Promise.all(tasks.map((task) => pool.run(task)));
}
