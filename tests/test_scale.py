"""The read path's cost must not grow with every memory in the store.

The vector ranker used to read and unpack every live vector on every request
(4.1 s at 100k memories, 250 ms at 10k), and a long message ran an FTS query
of every one of its words (7.3 s at 100k). Both are bounded now; this builds a
store with tests/audit/bench_scale.py and holds the p95 of each read under
100 ms. The store has 20,000 memories by default; `AIMEM_SCALE_N=100000`
runs the plan's 100k case (about two minutes to build).
"""

import importlib.util
import os
import pathlib

SPEC = importlib.util.spec_from_file_location(
    "bench_scale", pathlib.Path(__file__).parent / "audit" / "bench_scale.py")
bench_scale = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench_scale)

N = int(os.environ.get("AIMEM_SCALE_N", "20000"))


def test_every_read_stays_under_100_ms_at_p95(tmp_path):
    corpus = bench_scale.Corpus()
    path = str(tmp_path / "scale.db")
    bench_scale.build(N, path, corpus)
    numbers = bench_scale.measure(path, corpus, n_queries=30)
    slow = {name: value for name, value in numbers.items()
            if isinstance(value, tuple) and value[1] >= 100.0}
    assert not slow, f"p95 over 100 ms at N={N}: {slow} (all: {numbers})"
