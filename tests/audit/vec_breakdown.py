"""Where VectorRanker time goes at N=20k. Scratch only."""
import os, sys, time
import numpy as np
sys.argv = [sys.argv[0]]
spec_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_scale.py")
ns = {"__file__": spec_path}; exec(open(spec_path).read().split("short_q =")[0], ns)
from aimemory.store import Store
from aimemory import embed
n = 20000
path = os.path.join(ns["WORK"], "vb.db"); ns["build"](n, path)
s = Store(path)
sql = "SELECT m.*, v.vector, v.dim FROM vectors v JOIN memories m ON m.id = v.memory_id WHERE m.user_id = ? AND m.status = 'live'"
t = time.perf_counter(); rows = s.db.execute(sql, ["u"]).fetchall(); t1 = time.perf_counter()
mat = np.vstack([embed.unpack(r["vector"], r["dim"]) for r in rows]); t2 = time.perf_counter()
q = np.random.default_rng(0).standard_normal(768).astype(np.float32)
embed.cosine_ranking(mat, q); t3 = time.perf_counter()
print(f"N={n}: SQL fetch {1000*(t1-t):.0f} ms, unpack+vstack {1000*(t2-t1):.0f} ms, cosine+argsort {1000*(t3-t2):.0f} ms")
print(s.db.execute("EXPLAIN QUERY PLAN " + sql, ["u"]).fetchall() and [tuple(r) for r in s.db.execute("EXPLAIN QUERY PLAN " + sql, ["u"]).fetchall()])
