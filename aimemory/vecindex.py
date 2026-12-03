"""Vector search that does not read every vector on every request.

The vector ranker used to fetch and unpack every live vector of the identity
for each request: 4 s at 100k memories (tests/audit/bench_scale.py). A
memory's text never changes and its vector is written with it, so each
process keeps one identity's vectors in one float32 matrix and reads only
rows newer than the newest it holds. A search is one matrix-vector product.

What can change under a held matrix, and how each change is seen:

  a new memory        its vector has a memory id above the highest held, and
                      the next search reads it (an indexed range read)
  a memory leaves     'live' (superseded, revoked, rederived, erased, wiped)
                      and never comes back: a search returns ids, the caller
                      reads their rows with status='live', and an id that
                      comes back missing is masked out here for good. The
                      matrix is rebuilt once a quarter of it is masked.
  a vector replaced   in place (`Store.reembed`): the store's vector
                      generation changes and the matrix is read again
  another model       a row written by another embedding model (or with
                      another dimension) is left out, and said once

Scores are computed as `embed.cosine_ranking` computes them -- the raw
matrix product divided by the norms -- so the order is the one the ranker
returned before it held anything.

Memory: one float32 per dimension per memory, about 3 KB per memory at 768
dimensions (300 MB at 100k memories in one process).
"""

import os
import sys
import threading
import weakref

import numpy as np

from . import embed

#: Rows read from the database per statement when loading.
LOAD_CHUNK = 5000

#: Most BLAS threads a read-path matrix product may use. OpenBLAS starts one
#: thread per core by default; on a 56-core machine an 800x768 product took
#: 3 ms at p50 and 25 ms at p95 that way, against 0.3 ms on one thread, and
#: the full 20k-row search 17 ms at p95 against 0.6 ms on eight: waking every
#: core costs more than the product on a busy machine.
BLAS_THREADS = 8

#: The process's BLAS libraries, found once (threadpoolctl scans the loaded
#: libraries, which is slow; limiting through a found controller is not).
CONTROLLER = None
CONTROLLER_LOCK = threading.Lock()


def few_threads():
    """A context in which BLAS uses at most BLAS_THREADS threads; the
    process's own setting is restored on exit."""
    global CONTROLLER
    if CONTROLLER is None:
        with CONTROLLER_LOCK:
            if CONTROLLER is None:
                from threadpoolctl import ThreadpoolController
                CONTROLLER = ThreadpoolController()
    return CONTROLLER.limit(limits=min(BLAS_THREADS, os.cpu_count() or 1), user_api="blas")


class VectorIndex:
    """One identity's live vectors for one embedding model."""

    def __init__(self, model, dim):
        self.model = model
        self.dim = dim
        self.lock = threading.Lock()
        self.reset(None)

    def reset(self, generation):
        self.matrix = np.zeros((0, self.dim), dtype=np.float32)
        self.norms = np.zeros(0, dtype=np.float32)
        self.ids = np.zeros(0, dtype=np.int64)
        self.alive = np.zeros(0, dtype=bool)
        self.projects = np.zeros(0, dtype=np.int32)
        self.user_scope = np.zeros(0, dtype=bool)
        self.project_codes = {}
        self.count = 0
        self.dead = 0
        self.high = 0
        self.position = {}
        self.generation = generation
        self.skipped = 0

    def grow(self, extra):
        need = self.count + extra
        if need <= len(self.ids):
            return
        size = max(need, int(len(self.ids) * 1.5) + 1024)
        matrix = np.zeros((size, self.dim), dtype=np.float32)
        matrix[:self.count] = self.matrix[:self.count]
        self.matrix = matrix
        for name, dtype in (("norms", np.float32), ("ids", np.int64), ("alive", bool),
                            ("projects", np.int32), ("user_scope", bool)):
            old = getattr(self, name)
            new = np.zeros(size, dtype=dtype)
            new[:self.count] = old[:self.count]
            setattr(self, name, new)

    def project_code(self, project):
        code = self.project_codes.get(project)
        if code is None:
            code = self.project_codes[project] = len(self.project_codes)
        return code

    def take(self, rows):
        """Append rows (memory_id, model, dim, vector, project, scope)."""
        kept = [r for r in rows if r["model"] == self.model and r["dim"] == self.dim]
        self.skipped += len(rows) - len(kept)
        if rows:
            self.high = max(self.high, max(int(r["memory_id"]) for r in rows))
        if not kept:
            return
        self.grow(len(kept))
        start = self.count
        for offset, row in enumerate(kept):
            i = start + offset
            self.matrix[i] = embed.unpack(row["vector"], self.dim)
            self.ids[i] = int(row["memory_id"])
            self.alive[i] = True
            self.projects[i] = self.project_code(row["project"])
            self.user_scope[i] = row["scope"] == "user"
            self.position[int(row["memory_id"])] = i
        end = start + len(kept)
        # Row norms as embed.cosine_ranking takes them (a reduction along
        # axis 1), so scores match the ranker's old ones to the bit.
        self.norms[start:end] = np.linalg.norm(self.matrix[start:end], axis=1)
        self.count = end

    def refresh(self, db, user_id, generation):
        """Read rows newer than the newest held; start over when the store's
        vector generation moved or a quarter of the matrix is masked."""
        if generation != self.generation or \
                (self.count and self.dead > max(1000, self.count // 4)):
            self.reset(generation)
        while True:
            rows = db.execute(
                "SELECT v.memory_id, v.model, v.dim, v.vector, m.project, m.scope "
                "FROM memories m JOIN vectors v ON v.memory_id = m.id "
                "WHERE m.user_id=? AND m.status='live' AND m.id>? ORDER BY m.id LIMIT ?",
                (user_id, self.high, LOAD_CHUNK)).fetchall()
            if not rows:
                return
            self.take(rows)
            if len(rows) < LOAD_CHUNK:
                return

    def kill(self, memory_ids):
        """Mask ids whose rows are no longer live."""
        with self.lock:
            for memory_id in memory_ids:
                i = self.position.pop(int(memory_id), None)
                if i is not None and self.alive[i]:
                    self.alive[i] = False
                    self.dead += 1

    def search(self, query, limit, project=None, exclude=()):
        """(ids, cosines) of the best `limit` held rows, best first, skipping
        masked rows, ids in `exclude`, and rows outside `project` (a row of
        scope 'user' belongs to every project)."""
        with self.lock:
            return self.search_locked(query, limit, project, exclude)

    def search_locked(self, query, limit, project, exclude):
        n = self.count
        if n == 0 or limit <= 0:
            return [], []
        query = np.asarray(query, dtype=np.float32)
        denom = self.norms[:n] * np.linalg.norm(query)
        denom[denom == 0] = 1e-9
        with few_threads():
            scores = (self.matrix[:n] @ query) / denom
        mask = self.alive[:n].copy()
        if project:
            code = self.project_codes.get(project)
            allowed = self.user_scope[:n].copy()
            if code is not None:
                allowed |= self.projects[:n] == code
            mask &= allowed
        for memory_id in exclude:
            i = self.position.get(int(memory_id))
            if i is not None:
                mask[i] = False
        candidates = np.flatnonzero(mask)
        if candidates.size == 0:
            return [], []
        k = min(limit, candidates.size)
        chosen = scores[candidates]
        if k < candidates.size:
            part = np.argpartition(-chosen, k - 1)[:k]
        else:
            part = np.arange(candidates.size)
        part = part[np.argsort(-chosen[part], kind="stable")]
        rows = candidates[part]
        return [int(x) for x in self.ids[rows]], [float(x) for x in scores[rows]]

    def cosines(self, memory_ids, query):
        """{memory id: cosine with `query`} for the held ids among `memory_ids`."""
        query = np.asarray(query, dtype=np.float32)
        qnorm = float(np.linalg.norm(query)) or 1e-9
        with self.lock:
            held = [(int(m), self.position.get(int(m))) for m in memory_ids]
            held = [(m, i) for m, i in held if i is not None and self.alive[i]]
            if not held:
                return {}
            rows = np.fromiter((i for _, i in held), dtype=np.int64, count=len(held))
            norms = self.norms[rows].astype(np.float64)
            norms[norms == 0] = 1e-9
            with few_threads():
                values = (self.matrix[rows] @ query) / (norms * qnorm)
        return {m: float(v) for (m, _), v in zip(held, values)}


def in_memory(store):
    database = str(store.database or "")
    return not database or database == ":memory:" or database.startswith("file::memory:")


class Indexes:
    """Process-wide `VectorIndex` per (database file, identity, model). An
    in-memory database is private to its connection, so its indexes live
    exactly as long as its `Store` object."""

    def __init__(self):
        self.indexes = {}
        self.private = weakref.WeakKeyDictionary()
        self.lock = threading.Lock()
        self.warned = set()

    def table_for(self, store):
        if in_memory(store):
            return self.private.setdefault(store, {}), f"memory:{id(store)}"
        return self.indexes, os.path.abspath(store.database)

    def get(self, store, user_id):
        """The identity's index, brought up to date with the store, or None
        without an embedder."""
        embedder = store.embedder
        if not embedder.available:
            return None
        with self.lock:
            table, file = self.table_for(store)
            key = (file, user_id, embedder.name)
            index = table.get(key)
            if index is None or index.dim != embedder.dim:
                index = table[key] = VectorIndex(embedder.name, embedder.dim)
        with index.lock:
            index.refresh(store.db, user_id, store.vector_generation())
            if index.skipped and key not in self.warned:
                self.warned.add(key)
                print(f"[aimemory] {index.skipped} vectors of {user_id!r} in "
                      f"{store.database} were written by another embedding model than "
                      f"{embedder.name} ({embedder.dim} dimensions) and are not searched; "
                      f"re-embed them (Store.reembed) to search them again",
                      file=sys.stderr, flush=True)
        return index

    def forget(self, store, user_id=None):
        with self.lock:
            table, file = self.table_for(store)
            for key in [k for k in table
                        if k[0] == file and (user_id is None or k[1] == user_id)]:
                del table[key]


INDEX = Indexes()


def index_for(store, user_id):
    return INDEX.get(store, user_id)


def forget(store, user_id=None):
    INDEX.forget(store, user_id)


__all__ = ["VectorIndex", "index_for", "forget", "INDEX"]
