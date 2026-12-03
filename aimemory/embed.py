"""Pluggable CPU embedding backends.

Embeddings exist to fix one measured failure: FTS5 returns 0 candidates for
"how are we throwing away stale entries" against "the indexer uses LRU eviction
with a 300 second TTL". Porter stemming fixes morphology, not synonymy.

Two things learned from measuring bge-base on this exact case, both of which
shape the code below:

1. Query embedding is ~17ms on CPU. That fits the 100ms read budget with room
   to spare, so no GPU and no server is needed.

2. bge cosine scores occupy a narrow band. On the LRU probe the correct memory
   scored 0.5833 and a completely unrelated one scored 0.5643 -- a 0.019 gap.
   The RANKING is right; the absolute score is nearly useless as a threshold.
   Callers must fuse on rank, not on score, and must not try to reject
   irrelevant results with a naive cosine floor.

Model loading costs ~9.4s, so an Embedder is built once per process and reused.
"""

import os
import sys

import numpy as np

DEFAULT_MODEL = "BAAI/bge-base-en-v1.5"


def cache_dir():
    """Where fastembed keeps downloaded models: FASTEMBED_CACHE_PATH when set
    (fastembed's own setting), else <XDG_CACHE_HOME or ~/.cache>/aimemory/
    fastembed. fastembed's default is the system temp directory, which a
    reboot empties, and every boot then downloaded the 210 MB model again."""
    explicit = os.environ.get("FASTEMBED_CACHE_PATH")
    if explicit:
        return explicit
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "aimemory", "fastembed")


class Embedder:
    """Interface. `dim` is 0 when embedding is unavailable."""

    name = "none"
    dim = 0

    @property
    def available(self):
        return self.dim > 0

    def embed_documents(self, texts):
        raise NotImplementedError

    def embed_query(self, text):
        raise NotImplementedError


class NullEmbedder(Embedder):
    """No backend installed. Retrieval degrades to FTS5 only, which is a
    supported configuration rather than an error: consumers whose keys are
    exact run keyword/keyed retrieval deliberately."""

    name = "none"
    dim = 0

    def embed_documents(self, texts):
        return []

    def embed_query(self, text):
        return None


class FastEmbedEmbedder(Embedder):
    """ONNX runtime, no torch. Preferred: ~50MB of deps against ~200MB+."""

    def __init__(self, model=DEFAULT_MODEL):
        from fastembed import TextEmbedding

        self.name = f"fastembed:{model}"
        self.model = TextEmbedding(model, cache_dir=cache_dir())
        # fastembed distinguishes document and query encoding; bge needs the
        # query-side instruction prefix and query_embed applies it.
        self.dim = len(next(iter(self.model.embed(["dimension probe"]))))

    def embed_documents(self, texts):
        if not texts:
            return []
        return [np.asarray(v, dtype=np.float32) for v in self.model.embed(list(texts))]

    def embed_query(self, text):
        return np.asarray(next(iter(self.model.query_embed([text]))), dtype=np.float32)


class SentenceTransformerEmbedder(Embedder):
    """Fallback. Pulls torch, so only used when fastembed is unavailable."""

    def __init__(self, model=DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer

        self.name = f"sentence-transformers:{model}"
        self.model = SentenceTransformer(model, device="cpu")
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts):
        if not texts:
            return []
        vectors = self.model.encode(list(texts), normalize_embeddings=False)
        return [np.asarray(v, dtype=np.float32) for v in vectors]

    def embed_query(self, text):
        # bge query instruction, which SentenceTransformer does not add itself.
        prompt = "Represent this sentence for searching relevant passages: " + text
        return np.asarray(
            self.model.encode(prompt, normalize_embeddings=False), dtype=np.float32
        )


def build(model=DEFAULT_MODEL, backend="auto"):
    """Pick a backend. Never raises -- returns NullEmbedder if none is usable,
    and says why on stderr: without an embedder retrieval is keyword-only,
    which works, so nothing else would ever show that it happened."""
    order = ["fastembed", "sentence-transformers"] if backend == "auto" else [backend]

    failures = []
    for choice in order:
        try:
            if choice == "fastembed":
                return FastEmbedEmbedder(model)
            if choice == "sentence-transformers":
                return SentenceTransformerEmbedder(model)
            failures.append(f"{choice}: unknown backend")
        except Exception as error:
            failures.append(f"{choice}: {type(error).__name__}: {error}")

    print(f"[aimemory] no embedding backend for {model}; retrieval is keyword-only. "
          + "; ".join(failures), file=sys.stderr, flush=True)
    return NullEmbedder()


def pack(vector):
    return np.asarray(vector, dtype=np.float32).tobytes()


def unpack(blob, dim):
    return np.frombuffer(blob, dtype=np.float32, count=dim)


def cosine_ranking(matrix, query):
    """Return (indices, scores) sorted best-first.

    Scores are returned for reporting only. Do not threshold on them -- see the
    module docstring.
    """
    if matrix.size == 0:
        return np.array([], dtype=int), np.array([], dtype=np.float32)

    norms = np.linalg.norm(matrix, axis=1)
    qnorm = np.linalg.norm(query)
    denom = norms * qnorm
    denom[denom == 0] = 1e-9
    scores = (matrix @ query) / denom
    order = np.argsort(-scores)
    return order, scores[order]
