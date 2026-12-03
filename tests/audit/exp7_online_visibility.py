"""Default handle (background=True): do the worker's online SGD steps ever reach
the reader's scorer?"""
import os, sys, tempfile, random
sys.path.insert(0, "/src/aimemory")
import numpy as np
from aimemory import Config, MemorySystem
from aimemory.learn import LinearModel, NeuralModel

d = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__)))
cfg = Config(); cfg.use_extractor = False; cfg.explore = 0.0; cfg.procedures = False
m = MemorySystem.open(os.path.join(d, "m.db"), identity="t", with_embedder=False,
                      config=cfg, rng=random.Random(0))          # background=True default
ids = [m.remember(f"deploy note {i} widget production").id for i in range(6)]
reader = m.scorer
seed = LinearModel(reader.n_in); seed.b[0] = 5.0   # p ~ 0.99: nothing dropped
reader.save(seed, "active", 0, 0.0, 0.0)
w_reader_before = reader.model.w.copy()
for i in range(6):
    m.context("deploy widget production", episode=f"e{i}")
    m.outcome(f"e{i}", "failure" if i % 2 else "success")
    m.drain()
row = m.store.db.execute("SELECT id, weights FROM models WHERE status='active'").fetchone()
stored, _, _ = NeuralModel.from_bytes(row["weights"])
reader.refresh()
print("injections", m.store.db.execute("SELECT COUNT(*) n FROM injections").fetchone()["n"])
print("db weights moved by online SGD:", float(np.abs(stored.w).sum()) > 0)
print("reader weights after refresh() equal pre-SGD weights:",
      bool(np.array_equal(reader.model.w, w_reader_before)))
print("max |db - reader| weight diff:", float(np.abs(stored.w - reader.model.w).max()))
m.close()
