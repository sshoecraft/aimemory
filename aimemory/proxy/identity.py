"""Per-identity stores, and the threading rules that make them safe.

An identity is a name -- `aitrader` -- that selects a database file. It has to
be a FILE boundary rather than a user_id filter, because the injection record
and a few lookups by id are not tenant-filtered.

1. A `Store` belongs to the thread that opened it, and the proxy serves each
   connection on its own thread, so stores and memory handles are held
   in thread-local storage, built on first use per (thread, identity).
2. One embedder for the process (~9.4s to build), shared into every Store.
3. One write queue for the process. Its jobs name their identity and run
   against the worker thread's own handle for it.
"""

import os
import re
import threading

from .. import embed
from ..inject import Injector
from ..store import Store

BUSY_TIMEOUT_MS = 5000

SAFE_NAME = re.compile(r"[^a-z0-9._-]+")


def normalize(name):
    """Reduce an identity to something safe to use as a filename.

    Identities arrive from URLs and headers, so this is a trust boundary: the
    result must never escape the memory directory.
    """
    cleaned = SAFE_NAME.sub("-", (name or "").strip().lower()).strip("-.")
    return cleaned or "default"


class Identities:
    """Opens and caches one Store (and memory handle) per (thread, identity)."""

    def __init__(self, directory, config, profile="hybrid", with_embedder=True,
                 outcome_rules=None, extractor=None, embedder=None):
        self.directory = os.path.abspath(directory)
        self.config = config
        self.outcome_rules = outcome_rules
        self.extractor = extractor
        self.local = threading.local()
        self.writes = None

        os.makedirs(self.directory, exist_ok=True)

        if embedder is not None:
            self.embedder = embedder
        else:
            self.embedder = (embed.build(config.embed_model, config.embed_backend)
                             if with_embedder else embed.NullEmbedder())

        if profile in ("vector", "hybrid") and not self.embedder.available:
            profile = "fts"
        self.profile = profile

    def start_writes(self, thread=True):
        """The process's write queue. Jobs carry their identity."""
        from ..background import WriteQueue
        self.writes = WriteQueue(lambda: self, thread=thread, name="aimemory-proxy-write",
                                 timeout=self.config.write_timeout)
        self.writes.multi_identity = True
        return self.writes

    def path(self, identity):
        return os.path.join(self.directory, f"{normalize(identity)}.db")

    def cache(self):
        local = self.local
        if not hasattr(local, "stores"):
            local.stores, local.memories = {}, {}
        return local

    def store(self, identity):
        """The calling thread's Store for this identity, opened on first use."""
        identity = normalize(identity)
        local = self.cache()
        store = local.stores.get(identity)
        if store is None:
            store = Store(self.path(identity), embedder=self.embedder,
                          busy_timeout_ms=BUSY_TIMEOUT_MS)
            local.stores[identity] = store
        return store

    def memory(self, identity, inline=False):
        """The calling thread's MemorySystem for this identity.

        `inline=True` is the write worker's own handle: its writes run where
        they are called. Otherwise writes go to the shared queue.
        """
        from ..api import MemorySystem

        identity = normalize(identity)
        local = self.cache()
        key = (identity, inline)
        memory = local.memories.get(key)
        if memory is None:
            memory = MemorySystem(
                self.store(identity), identity=identity, profile=self.profile,
                config=self.config, outcome_rules=self.outcome_rules,
                extractor=self.extractor, background=False,
                queue_owner=None if inline or self.writes is None else self)
            local.memories[key] = memory
        return memory

    def injector(self, identity, token_budget, per_read_max):
        """A fresh Injector per request -- thin, and owns no shared state."""
        return Injector(self.store(identity), token_budget=token_budget,
                        per_read_max=per_read_max)

    def close(self):
        """Close the calling thread's stores."""
        local = self.cache()
        for store in local.stores.values():
            try:
                store.close()
            except Exception:
                pass
        local.stores.clear()
        local.memories.clear()

    close_context = close
