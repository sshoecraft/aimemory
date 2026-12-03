"""Request-path cost against store size.

    python3 tests/audit/bench_scale.py [N ...]      (default 10000 100000)

Synthetic rows are inserted directly (memories, FTS through the trigger,
vectors), then the real read path is timed with a fake query embedder (the
query embedding itself, ~17 ms with bge-base on CPU, is measured apart).
Each figure is a p50 / p95 over distinct queries, after one cold call that
loads the identity's vectors into memory (reported as `cold`). `context()`
runs with the shipped configuration, learning on, so it includes the
reranker's feature rows and the request record.

Plan target (Gate 3): p95 retrieval under 100 ms at 100k memories."""
import os
import resource
import sys
import tempfile
import time
import uuid

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from aimemory import Config, MemorySystem, Store, embed  # noqa: E402
from aimemory.rankers import Fts5Ranker, VectorRanker  # noqa: E402
from aimemory.store import Cue  # noqa: E402

DIM = 768
SYL = ["ka", "lo", "mi", "ne", "ru", "ta", "shi", "po", "ve", "dan", "tor", "el", "ix",
       "ra", "zu", "ben", "cor", "fa", "gil", "hu"]


class FakeEmbedder(embed.Embedder):
    name = "fake"
    dim = DIM

    def __init__(self, seed=11):
        self.rng = np.random.default_rng(seed)

    def embed_documents(self, texts):
        return [self.rng.standard_normal(DIM).astype(np.float32) for _ in texts]

    def embed_query(self, text):
        return self.rng.standard_normal(DIM).astype(np.float32)


class Corpus:
    def __init__(self, seed=7):
        self.rng = np.random.default_rng(seed)
        vocab = sorted({"".join(self.rng.choice(SYL, size=self.rng.integers(2, 4)))
                        for _ in range(40000)})
        self.vocab = np.array(vocab)
        zipf = 1.0 / np.arange(1, len(vocab) + 1) ** 1.05
        self.zipf = zipf / zipf.sum()

    def words(self, n):
        return " ".join(self.rng.choice(self.vocab, size=n, p=self.zipf))

    def sentence(self):
        return self.words(int(self.rng.integers(10, 30)))


def build(n, path, corpus, user_id="u"):
    store = Store(path, embedder=FakeEmbedder())
    now = time.time()
    batch = 20000
    for start in range(0, n, batch):
        rows = []
        for i in range(start, min(n, start + batch)):
            text = corpus.sentence()
            rows.append((user_id, text, text.casefold(), now - (n - i), now - (n - i)))
        store.db.executemany(
            "INSERT INTO memories (user_id, text, text_key, created_at, last_seen_at, kind) "
            "VALUES (?,?,?,?,?,'utterance')", rows)
        first = store.db.execute("SELECT MAX(id) m FROM memories").fetchone()["m"] - len(rows) + 1
        vectors = corpus.rng.standard_normal((len(rows), DIM)).astype(np.float32)
        store.db.executemany(
            "INSERT INTO vectors (memory_id, model, dim, vector) VALUES (?,?,?,?)",
            [(first + j, FakeEmbedder.name, DIM, vectors[j].tobytes())
             for j in range(len(rows))])
        store.db.commit()
    store.close()


def shipped_config():
    """The shipped configuration, with the floor at 0: random query vectors
    score near 0 against random memories, and at the real floor nothing would
    reach the choose stage (features, packing, the impressions written) --
    the costliest part of a request whose query has relevant memories."""
    cfg = Config()
    cfg.use_extractor = False
    cfg.relevance_floor = 0.0
    return cfg


def percentiles(fn, queries):
    times = []
    for query in queries:
        start = time.perf_counter()
        fn(query)
        times.append(1000 * (time.perf_counter() - start))
    return float(np.percentile(times, 50)), float(np.percentile(times, 95))


def measure(path, corpus, n_queries=40):
    """{name: (p50 ms, p95 ms)} plus the cold first call, on a built store."""
    short = [corpus.words(4) for _ in range(n_queries)]
    long = [corpus.words(200) for _ in range(max(5, n_queries // 4))]
    out = {}

    store = Store(path, embedder=FakeEmbedder())
    vector_ranker, fts_ranker = VectorRanker(), Fts5Ranker()
    start = time.perf_counter()
    vector_ranker.rank(store, "u", Cue(text="warm", vector=store.embedder.embed_query(""),
                                       limit=40))
    out["cold"] = 1000 * (time.perf_counter() - start)
    out["vector rank"] = percentiles(
        lambda q: vector_ranker.rank(store, "u", Cue(text=q, vector=store.embedder.embed_query(q),
                                                     limit=40)), short)
    out["fts short"] = percentiles(lambda q: fts_ranker.rank(store, "u", Cue(text=q, limit=40)),
                                   short)
    out["fts 200-word"] = percentiles(
        lambda q: fts_ranker.rank(store, "u", Cue(text=q, limit=40)), long)
    store.close()

    memory = MemorySystem.open(path, identity="u", embedder=FakeEmbedder(),
                               config=shipped_config(), background=False)
    memory.context("warm")
    out["context()"] = percentiles(lambda q: memory.context(q), short)
    out["context(episode)"] = percentiles(
        lambda q: memory.context(q, episode="ep1", request_id=uuid.uuid4().hex), short)
    out["context(200-word)"] = percentiles(lambda q: memory.context(q), long)
    memory.close()
    return out


def profile(path, corpus, n_queries=40, top=30):
    """cProfile of context() over distinct short queries, after a warm call."""
    import cProfile
    import pstats

    memory = MemorySystem.open(path, identity="u", embedder=FakeEmbedder(),
                               config=shipped_config(), background=False)
    memory.context("warm")
    queries = [corpus.words(4) for _ in range(n_queries)]
    profiler = cProfile.Profile()
    profiler.enable()
    for query in queries:
        memory.context(query)
    profiler.disable()
    memory.close()
    pstats.Stats(profiler).sort_stats("cumulative").print_stats(top)


def main(sizes, profiling=False):
    work = tempfile.mkdtemp(prefix="aimem-scale-", dir=os.environ.get("AIMEM_AUDIT_DIR"))
    for n in sizes:
        path = os.path.join(work, f"scale{n}.db")
        corpus = Corpus()
        start = time.time()
        build(n, path, corpus)
        built = time.time() - start
        size = os.path.getsize(path)
        if profiling:
            profile(path, corpus)
            continue
        numbers = measure(path, corpus)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        cells = "  ".join(f"{name} {p50:.1f}/{p95:.1f} ms" for name, value in numbers.items()
                          if isinstance(value, tuple) for p50, p95 in [value])
        print(f"N={n:>7}  build {built:5.1f}s  db {size / 2**20:6.1f} MiB  "
              f"cold {numbers['cold']:.0f} ms  {cells}  maxrss {rss:.0f} MiB", flush=True)
        for suffix in ("", "-wal", "-shm"):
            if os.path.exists(path + suffix):
                os.remove(path + suffix)


if __name__ == "__main__":
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    sizes = [int(a) for a in sys.argv[1:] if not a.startswith("--")]
    main(sizes or [10000, 100000], profiling="--profile" in flags)
