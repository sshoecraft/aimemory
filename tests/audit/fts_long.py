"""FTS cost vs query length at a given N. Scratch only."""
import os, sys, time
sys.argv = [sys.argv[0]]
import importlib.util
spec = importlib.util.spec_from_file_location("b", os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_scale.py"))
src = open(spec.origin).read().split("short_q =")[0]
ns = {"__file__": spec.origin}; exec(src, ns)
from aimemory.rankers import Fts5Ranker
from aimemory.store import Cue, Store, keywords
n = 10000
path = os.path.join(ns["WORK"], "fts.db"); ns["build"](n, path)
s = Store(path)
for words in (5, 50, 200, 500, 1500):
    q = " ".join(ns["rng"].choice(ns["VOCAB"], size=words, p=ns["ZIPF"]))
    t = time.perf_counter(); r = Fts5Ranker().rank(s, "u", Cue(text=q, limit=40))
    print(f"N={n} query {words:5} words ({len(set(keywords(q)))} distinct terms): {1000*(time.perf_counter()-t):8.1f} ms, {len(r)} rows")
