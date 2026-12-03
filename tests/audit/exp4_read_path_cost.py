"""Request-path cost of Scorer.counts() after a new outcome, vs total history."""
import os, sys, tempfile, random, time
sys.path.insert(0, "/src/aimemory")
from aimemory import Config, MemorySystem

for n_out in (2000, 10000, 40000):
    d = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__)))
    cfg = Config(); cfg.use_extractor = False; cfg.explore = 0.0; cfg.procedures = False
    m = MemorySystem.open(os.path.join(d, "m.db"), identity="t", with_embedder=False,
                          config=cfg, background=False, rng=random.Random(0))
    ids = [m.remember(f"memory {i} about deploy topic {i % 9} widget").id for i in range(300)]
    rng = random.Random(1)
    db = m.store.db
    t0 = time.time() - n_out * 400
    reqs, inj, outs = [], [], []
    for i in range(n_out):
        ep, at = f"e{i}", t0 + i * 400
        reqs.append((f"r{i}", ep, "t", "q", "", 0, None, at))
        for rank, mid in enumerate(rng.sample(ids, 8)):
            inj.append((f"r{i}", ep, "t", mid, rank, 0.0, 0.0, None, 0, at))
        outs.append(("t", ep, None, rng.choice(["success", "failure"]), "", "", None, at + 1))
    db.executemany("INSERT INTO requests VALUES (?,?,?,?,?,?,?,?)", reqs)
    db.executemany("INSERT INTO injections VALUES (?,?,?,?,?,?,?,?,?,?)", inj)
    db.executemany("INSERT INTO outcomes (user_id, episode_id, request_id, result, evidence, "
                   "origin, event_id, at) VALUES (?,?,?,?,?,?,?,?)", outs)
    db.commit()
    s = m.scorer
    t = time.perf_counter(); s.counts(); cold = time.perf_counter() - t
    t = time.perf_counter(); s.counts(); warm = time.perf_counter() - t
    t = time.perf_counter(); m.store.labelled_injections("t"); li = time.perf_counter() - t
    # one request right after a new outcome (cache invalidated), through build_block
    m.store.record_outcome("t", "e0", "success")
    t = time.perf_counter(); m.context("deploy widget"); ctx_after = time.perf_counter() - t
    t = time.perf_counter(); m.context("deploy widget"); ctx_warm = time.perf_counter() - t
    print(f"outcomes={n_out} injections={len(inj)}: labelled_injections {li*1000:.0f} ms; "
          f"counts() cold {cold*1000:.0f} ms warm {warm*1000:.1f} ms; "
          f"context() after an outcome {ctx_after*1000:.0f} ms, next {ctx_warm*1000:.1f} ms")
    m.close()
