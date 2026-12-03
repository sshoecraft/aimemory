"""Once n >= learn_min_linear and nothing was promoted, does every outcome retrain?"""
import os, sys, tempfile, random, time
sys.path.insert(0, "/src/aimemory")
from aimemory import Config, MemorySystem

d = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__)))
cfg = Config(); cfg.use_extractor = False; cfg.explore = 0.0; cfg.procedures = False
m = MemorySystem.open(os.path.join(d, "m.db"), identity="t", with_embedder=False,
                      config=cfg, background=False, rng=random.Random(0))
ids = [m.remember(f"memory number {i} about topic {i % 5} widget").id for i in range(20)]
rng = random.Random(1)
store = m.store
now = time.time() - 100000
for i in range(40):   # 40 episodes x 8 memories = 320 units, no signal
    ep = f"e{i}"
    store.record_request(f"r{i}", ep, m.identity, "q", None, at=now + i * 10)
    store.record_injections(f"r{i}", ep, m.identity, store.by_ids(rng.sample(ids, 8)),
                            at=now + i * 10)
    store.record_outcome(m.identity, ep, rng.choice(["success", "failure"]), at=now + i * 10 + 1)
r = m.scorer.learn()
print("first learn:", r and {k: r[k] for k in r if k != "retrain"},
      "retrain:", r and r.get("retrain", {}).get("promoted"))
for k in range(5):
    ep = f"x{k}"
    blk = m.context("widget topic", episode=ep)
    t = time.perf_counter()
    m.outcome(ep, rng.choice(["success", "failure"]))
    dt = time.perf_counter() - t
    rows = store.db.execute("SELECT COUNT(*) n FROM models").fetchone()["n"]
    print(f"outcome {k}: models rows={rows} stage={m.scorer.model.stage} "
          f"since_retrain={m.scorer.since_retrain} outcome() took {dt*1000:.1f} ms")
m.close()
