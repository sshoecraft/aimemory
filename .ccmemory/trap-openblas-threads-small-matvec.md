---
name: trap-openblas-threads-small-matvec
description: On this 56-core box OpenBLAS defaults to 56 threads: small numpy matvecs on aimemory's read path ran 10-80x slower at p95 until capped via threadpool…
metadata:
  type: project
tags: [performance, numpy, blas, latency]
---

**Trap.** numpy matrix-vector products use OpenBLAS, which starts one thread per core (56 here). On a busy machine waking every core costs far more than the product:

- 800x768 float32 gather+matvec: 3 ms p50 / 25 ms p95 default, 0.32 ms on one thread
- 20000x768 matvec: 3 / 17 ms default, ~0.5 ms capped at 8 threads

aimemory's `context()` at 20k memories went 131/173 ms -> 47/57 ms (p50/p95) from capping alone.

**Fix in aimemory.** `vecindex.few_threads()` returns a `threadpoolctl.ThreadpoolController().limit(limits=min(8, cpu), user_api="blas")` context. The controller is built once, because scanning the loaded libraries is slow; entering a limit costs about 0.02 ms. It wraps the vector search, the per-id cosines and `Reranker.score`.

**When it matters.** Profile any per-request numpy code with `OPENBLAS_NUM_THREADS=1` vs unset before blaming the algorithm. A latency test that fails only under load is often this.

**Also.** SQLite WAL with the default `synchronous=FULL` fsyncs on every commit (about 5 ms each). `synchronous=NORMAL` is the WAL-recommended setting.
