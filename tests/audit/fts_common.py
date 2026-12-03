"""What a keyword query costs when its words are common, and which query
shapes bound it.

    python3 tests/audit/fts_common.py [N] [store path]

Builds (or reuses) a synthetic store from bench_scale.py and times 40 short
queries of Zipf-drawn words -- the commonest words sit in most rows -- under:

  join        the shipped query: MATCH joined to memories, ORDER BY bm25
  rank-first  FTS5 ranks inside the virtual table (ORDER BY rank LIMIT k)
              and only those k rows are joined
  df<50%      the shipped query without words held by half the store or
              more (FTS5's bm25 gives such a word an IDF of ~0)
  df<10%      the same with a 10% cut

and reports p50/p95 and how far each shape's top 40 is from the shipped one.
"""
import importlib.util
import os
import pathlib
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))
SPEC = importlib.util.spec_from_file_location("bench_scale", HERE / "bench_scale.py")
bench_scale = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench_scale)

from aimemory import Store, terms  # noqa: E402
from aimemory.store import keywords  # noqa: E402

JOIN = ("SELECT m.id, bm25(memories_fts) AS score FROM memories_fts "
        "JOIN memories m ON m.id = memories_fts.rowid "
        "WHERE memories_fts MATCH ? AND m.user_id = ? AND m.status = 'live' "
        "ORDER BY score LIMIT ?")
RANK_FIRST = ("SELECT m.id, f.score FROM (SELECT rowid, rank AS score FROM memories_fts "
              "WHERE memories_fts MATCH ? ORDER BY rank LIMIT ?) f "
              "JOIN memories m ON m.id = f.rowid WHERE m.user_id = ? AND m.status = 'live' "
              "ORDER BY f.score LIMIT ?")


def timed(fn):
    start = time.perf_counter()
    out = fn()
    return 1000 * (time.perf_counter() - start), out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        tempfile.mkdtemp(prefix="aimem-fts-", dir=os.environ.get("AIMEM_AUDIT_DIR")),
        f"fts{n}.db")
    corpus = bench_scale.Corpus()
    if not os.path.exists(path):
        start = time.time()
        bench_scale.build(n, path, corpus)
        print(f"built {n} rows in {time.time() - start:.0f}s at {path}", flush=True)
    store = Store(path, embedder=bench_scale.FakeEmbedder())
    stats = terms.stats_for(store, "u")
    queries = [keywords(corpus.words(4)) for _ in range(40)]

    def shipped(words, limit=40):
        return [r[0] for r in store.db.execute(JOIN, (" OR ".join(words), "u", limit))]

    def rank_first(words, limit=40):
        return [r[0] for r in store.db.execute(RANK_FIRST, (" OR ".join(words), 10 * limit,
                                                            "u", limit))]

    def cut(fraction):
        def run(words, limit=40):
            kept = [w for w in words if stats.df.get(terms.normal(w), 0) < fraction * stats.docs]
            return shipped(kept or sorted(words, key=lambda w: stats.df.get(terms.normal(w), 0))[:1],
                           limit)
        return run

    def budget(postings):
        def run(words, limit=40):
            ranked = sorted(words, key=lambda w: stats.df.get(terms.normal(w), 0))
            kept, total = [], 0
            for word in ranked:
                df = stats.df.get(terms.normal(word), 0)
                if kept and (df >= 0.5 * stats.docs or total + df > postings):
                    break
                kept.append(word)
                total += df
            return shipped(kept, limit)
        return run

    shapes = {"join": shipped, "rank-first": rank_first, "df<50%": cut(0.5), "df<10%": cut(0.1),
              "budget 10k": budget(10000), "budget 20k": budget(20000),
              "budget 30k": budget(30000)}
    reference = {}
    for name, fn in shapes.items():
        times, overlap = [], []
        for i, words in enumerate(queries):
            ms, ids = timed(lambda: fn(words))
            times.append(ms)
            if name == "join":
                reference[i] = ids
            else:
                base = set(reference[i])
                overlap.append(len(base & set(ids)) / max(1, len(base)))
        extra = f"  top-40 overlap with join {np.mean(overlap):.1%}" if overlap else ""
        print(f"{name:<10} p50 {np.percentile(times, 50):7.1f} ms  "
              f"p95 {np.percentile(times, 95):7.1f} ms{extra}", flush=True)
    dfs = sorted((stats.df.get(terms.normal(w), 0) / stats.docs for q in queries for w in q),
                 reverse=True)
    print(f"query words' document frequency: max {dfs[0]:.0%}, median {np.median(dfs):.1%}")
    store.close()


if __name__ == "__main__":
    main()
