"""Where the keyword search spends its time: scoring, or the join.

    python3 tests/audit/fts_join.py [N]        (default 20000)

Builds a bench_scale store and times, over the same short queries:

  join      the shipped form: MATCH joined to memories, filtered by identity
            and status, ORDER BY bm25 LIMIT 40 -- every matching row is
            joined before the sort
  inner     the FTS table's own best rows by bm25 (LIMIT k), then joined and
            filtered -- only k rows are joined

and how often `inner` returns the same top 40 as `join`."""
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import bench_scale  # noqa: E402

from aimemory import Store  # noqa: E402
from aimemory.rankers import searchable  # noqa: E402
from aimemory.store import keywords  # noqa: E402

JOIN = ("SELECT m.id, bm25(memories_fts) AS b FROM memories_fts "
        "JOIN memories m ON m.id = memories_fts.rowid "
        "WHERE memories_fts MATCH ? AND m.user_id = ? AND m.status = 'live' "
        "ORDER BY b LIMIT 40")
INNER = ("SELECT m.id, f.b FROM (SELECT rowid, bm25(memories_fts) AS b FROM memories_fts "
         "WHERE memories_fts MATCH ? ORDER BY b LIMIT ?) f "
         "JOIN memories m ON m.id = f.rowid WHERE m.user_id = ? AND m.status = 'live' "
         "ORDER BY f.b LIMIT 40")


def main(n):
    work = tempfile.mkdtemp(prefix="aimem-ftsjoin-", dir=os.environ.get("AIMEM_AUDIT_DIR"))
    path = os.path.join(work, "s.db")
    corpus = bench_scale.Corpus()
    bench_scale.build(n, path, corpus)
    store = Store(path, embedder=bench_scale.FakeEmbedder())
    queries = [" OR ".join(searchable(store, "u", keywords(corpus.words(4)))) for _ in range(60)]
    for name, sql, args in (("join", JOIN, lambda q: (q, "u")),
                            ("inner k=160", INNER, lambda q: (q, 160, "u")),
                            ("inner k=400", INNER, lambda q: (q, 400, "u"))):
        times, same = [], 0
        for q in queries:
            start = time.perf_counter()
            rows = store.db.execute(sql, args(q)).fetchall()
            times.append(1000 * (time.perf_counter() - start))
            reference = store.db.execute(JOIN, (q, "u")).fetchall()
            same += [r[0] for r in rows] == [r[0] for r in reference]
        print(f"{name:<12} p50 {np.percentile(times, 50):6.1f} ms  p95 "
              f"{np.percentile(times, 95):6.1f} ms  same top 40: {same}/{len(queries)}")
    store.close()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20000)
