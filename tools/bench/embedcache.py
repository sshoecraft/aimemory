"""An embedder that remembers.

Every text the bench embeds is keyed by sha1(model | kind | text) in one SQLite
file under the bench directory, so LoCoMo is embedded once (about three
minutes) and every later run reads vectors back. The real model is built only
when a text is missing (loading it costs about nine seconds).

It is a real `aimemory.embed.Embedder`: stores built with it hold the same
vectors the real model writes, and `name`/`dim` are the real model's.
"""

import hashlib
import os
import sqlite3
import threading

import numpy as np

from aimemory import embed

BATCH = 256

#: Documents embedded per call when many are missing; with `PARALLEL`
#: fastembed worker processes each loading the model once per call, a large
#: call amortizes the load.
BIG_CALL = 8192
PARALLEL = int(os.environ.get("AIMEM_BENCH_EMBED_WORKERS", "8"))


class CachingEmbedder(embed.Embedder):
    def __init__(self, path, model=embed.DEFAULT_MODEL, backend="auto"):
        self.model_name = model
        self.backend = backend
        self.inner = None
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, "
                        "dim INTEGER NOT NULL, vec BLOB NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT)")
        self.db.commit()
        row = self.db.execute("SELECT value FROM meta WHERE name=?",
                              (f"dim:{model}",)).fetchone()
        if row is None:
            self.real()
            self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)",
                            (f"dim:{model}", str(self.inner.dim)))
            self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)",
                            (f"name:{model}", self.inner.name))
            self.db.commit()
        self.dim = int(self.db.execute("SELECT value FROM meta WHERE name=?",
                                       (f"dim:{model}",)).fetchone()[0])
        self.name = self.db.execute("SELECT value FROM meta WHERE name=?",
                                    (f"name:{model}",)).fetchone()[0]
        self.hits = 0
        self.misses = 0

    def real(self):
        if self.inner is None:
            self.inner = embed.build(self.model_name, self.backend)
            if not self.inner.available:
                raise RuntimeError("no embedding backend available for the bench")
        return self.inner

    def bulk_model(self):
        """The same fastembed model for data-parallel document runs: its
        worker processes are built with these arguments, so each gets its
        share of the cores instead of every one taking all of them."""
        if getattr(self, "bulk", None) is None:
            from fastembed import TextEmbedding
            threads = max(1, (os.cpu_count() or PARALLEL) // PARALLEL)
            self.bulk = TextEmbedding(self.model_name, threads=threads,
                                      cache_dir=embed.cache_dir())
        return self.bulk

    def key(self, kind, text):
        return hashlib.sha1(f"{self.model_name}|{kind}|{text}".encode()).hexdigest()

    def lookup(self, keys):
        out = {}
        for start in range(0, len(keys), 500):
            chunk = keys[start:start + 500]
            marks = ",".join("?" for _ in chunk)
            for key, dim, blob in self.db.execute(
                    f"SELECT key, dim, vec FROM vectors WHERE key IN ({marks})", chunk):
                out[key] = np.frombuffer(blob, dtype=np.float32, count=dim)
        return out

    def many(self, kind, texts):
        texts = list(texts)
        keys = [self.key(kind, t) for t in texts]
        with self.lock:
            found = self.lookup(sorted(set(keys)))
            missing = []
            seen = set()
            for key, text in zip(keys, texts):
                if key not in found and key not in seen:
                    missing.append((key, text))
                    seen.add(key)
            self.hits += len(texts) - len(missing)
            self.misses += len(missing)
            # Shortest first: a batch is padded to its longest text, and long,
            # mixed-length turns (LongMemEval) otherwise embed mostly padding.
            missing.sort(key=lambda kt: len(kt[1]))
            step = BATCH
            bulk = None
            inner = self.real() if missing else None
            if kind == "document" and len(missing) > BIG_CALL and PARALLEL > 1 and \
                    inner.name.startswith("fastembed:"):
                bulk = self.bulk_model()
                step = BIG_CALL
            for start in range(0, len(missing), step):
                part = missing[start:start + step]
                if kind == "query":
                    vectors = [inner.embed_query(t) for _, t in part]
                elif bulk is not None:
                    vectors = list(bulk.embed([t for _, t in part], batch_size=64,
                                              parallel=PARALLEL))
                else:
                    vectors = inner.embed_documents([t for _, t in part])
                rows = []
                for (key, _), vector in zip(part, vectors):
                    vector = np.asarray(vector, dtype=np.float32)
                    found[key] = vector
                    rows.append((key, int(vector.shape[0]), vector.tobytes()))
                self.db.executemany("INSERT OR REPLACE INTO vectors VALUES (?,?,?)", rows)
                self.db.commit()
                if len(missing) > BATCH:
                    print(f"  embedded {min(start + step, len(missing))}/{len(missing)} "
                          f"{kind} texts", flush=True)
        return [found[k] for k in keys]

    def embed_documents(self, texts):
        return self.many("document", texts)

    def embed_query(self, text):
        return self.many("query", [text])[0]

    def warm(self, documents=(), queries=()):
        """Embed everything a run will need in large batches, up front."""
        if documents:
            self.many("document", documents)
        if queries:
            self.many("query", queries)


def open_cache(directory, model=embed.DEFAULT_MODEL):
    return CachingEmbedder(os.path.join(directory, "embeddings.db"), model=model)


__all__ = ["CachingEmbedder", "open_cache"]
