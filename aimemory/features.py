"""Reranker inputs: one row per (request, candidate memory).

Computed ONCE, in the choose stage of the read path, and stored with the
impression (`impressions.features`). Training reads only the stored rows. The
old scorer recomputed its training rows later from the database, so a row
could see counts and contradictions from after the request it described, and
its rank feature meant three different positions in three places; a feature
that exists only at serve time cannot drift from the one that was trained on.

No embedding dimensions are inputs. With a few hundred labelled requests per
identity, 768 product dimensions would be fitted to noise; the features below
are what the retrieval stage already knew, what the memory is, and what this
identity's own feedback says about it.

The rendered position of a shown memory is NOT a feature here: it is only
known after packing. Training adds it (`position_block`) to absorb the bias
toward reading some positions more than others, and serving leaves it out.

Neither is any transform of a retrieval RANK (1/(1+rank), log rank, the
vector rank, the fused RRF score). Almost every label is on a memory that was
shown, so on ranks 0..cut-1; a rank transform is fitted there and then
applied at ranks cut..cut+depth, where it was never fitted -- and what it
learns on the shown ranks is similarity order itself, which keeps the model
from bringing anything up from below the cut. Dropping the four raised
held-out block recall on LoCoMo under both simulated label sources (pooled:
click +5.9 -> +6.8, lexical +9.6 -> +10.0 at the same L2; docs/bench.md).
The cosine stays: it means the same thing above and below the cut.
"""

import math
import re
import time

import numpy as np

from . import terms

FEATURE_VERSION = 4

KINDS = ("fact", "preference", "utterance", "procedure", "decision")
ATTRIBUTIONS = ("user", "observed", "tool", "agent", "external")

NAMES = [
    "cosine", "has_cosine", "in_fts", "fts_rank_inv", "bm25_rel", "cosine_gap",
    "age_log", "seen_log", "length_log",
    "overlap_idf", "overlap_count", "query_terms_log",
    "bridge",
    "used_rate", "labelled_log", "shown_log", "unused_log", "missed_log",
    "has_digit", "has_time", "when_x_time", "howmany_x_digit",
] + [f"kind_{k}" for k in KINDS] + ["kind_other"] + [f"attr_{a}" for a in ATTRIBUTIONS] + [
    # Time: a topic is discussed in one stretch, so candidates that cluster
    # in time vouch for each other, and the best cosine in a memory's stretch
    # says whether the stretch is about the query (docs/bench.md, "Features").
    #
    # The query's cosine with the memory said just before or after it is NOT
    # a feature. On LoCoMo, where both speakers are stored, the turn before a
    # short reply is the question it answers, and those columns were learned
    # strongly; aimemory captures the user's turns only, so in use the turn
    # before is the user's own previous message. Carried to LongMemEval
    # (user turns only), reply-read models lost up to 2.8 points of block
    # recall against similarity order, and zeroing the four columns turned
    # every one of them into a gain.
    "cluster3", "cluster10", "sess_max", "sess_count",
]

N_FEATURES = len(NAMES)
INDEX = {name: i for i, name in enumerate(NAMES)}

#: Rendered positions the training-time position block distinguishes; later
#: positions share the last column.
N_POSITIONS = 8

#: Pseudo-labels pulling a memory's used rate toward the identity's own rate.
PRIOR_STRENGTH = 3.0

MONTHS = ("january|february|march|april|may|june|july|august|september|october|"
          "november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec")
WEEKDAYS = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
TIME_EXPR = re.compile(
    r"\b(?:yesterday|today|tomorrow|tonight|ago|recently|lately|earlier|later|soon|"
    r"weekend|(?:last|next|this|past|coming)\s+(?:week|month|year|weekend|night|time|"
    r"summer|winter|spring|fall|autumn|" + WEEKDAYS + r")|"
    + MONTHS + r"|" + WEEKDAYS + r"|"
    r"(?:19|20)\d\d|\d+\s*(?:days?|weeks?|months?|years?|hours?|minutes?)|"
    r"\d{1,2}[/.-]\d{1,2}(?:[/.-]\d{2,4})?|\d{1,2}:\d{2})\b", re.I)
DIGIT = re.compile(r"\d")
ASKS_WHEN = re.compile(
    r"\b(?:when|what\s+(?:time|date|day|month|year)|how\s+long|since\s+when|"
    r"which\s+(?:day|month|year|week))\b", re.I)
ASKS_COUNT = re.compile(r"\bhow\s+(?:many|much|often)\b|\bnumber\s+of\b", re.I)


class Query:
    """What the features need to know about the request: its content tokens
    with their IDF weights, and which kind of answer it asks for."""

    def __init__(self, text, termstats):
        self.text = text or ""
        self.terms = terms.content(self.text)
        self.weights = {t: termstats.idf(t) for t in self.terms} if termstats else \
            {t: 1.0 for t in self.terms}
        self.total = sum(self.weights.values())
        self.asks_when = bool(ASKS_WHEN.search(self.text))
        self.asks_count = bool(ASKS_COUNT.search(self.text))


def smoothed_used(used, labelled, prior):
    return (used + PRIOR_STRENGTH * prior) / (labelled + PRIOR_STRENGTH)


def row(memory, query, stats, prior, top_cosine, top_bm25, now):
    """One feature row. `stats` is (shown, labelled, used, missed), decayed."""
    x = np.zeros(N_FEATURES, dtype=np.float32)
    cosine = float(getattr(memory, "cosine", 0.0) or 0.0)
    fts_rank = getattr(memory, "fts_rank", None)
    bm25 = getattr(memory, "bm25", None)

    x[INDEX["cosine"]] = cosine
    x[INDEX["has_cosine"]] = 1.0 if cosine else 0.0
    x[INDEX["in_fts"]] = 1.0 if fts_rank is not None else 0.0
    x[INDEX["fts_rank_inv"]] = 1.0 / (1.0 + fts_rank) if fts_rank is not None else 0.0
    if bm25 is not None and top_bm25 > 0:
        x[INDEX["bm25_rel"]] = min(1.0, float(bm25) / top_bm25)
    x[INDEX["cosine_gap"]] = max(0.0, top_cosine - cosine) if cosine else 0.0

    when = getattr(memory, "last_seen_at", None) or getattr(memory, "created_at", None) or now
    x[INDEX["age_log"]] = math.log1p(max(0.0, (now - when) / 86400.0)) / 7.0
    x[INDEX["seen_log"]] = math.log1p(max(0, (memory.seen_count or 1) - 1)) / 3.0
    text = memory.text or ""
    x[INDEX["length_log"]] = math.log1p(len(text) / 4.0) / 6.0

    if query.terms:
        present = terms.content(text)
        hit = query.terms & present
        if query.total > 0:
            x[INDEX["overlap_idf"]] = sum(query.weights[t] for t in hit) / query.total
        x[INDEX["overlap_count"]] = min(len(hit), 5) / 5.0
    x[INDEX["query_terms_log"]] = math.log1p(len(query.terms)) / 3.0

    x[INDEX["bridge"]] = 1.0 if getattr(memory, "bridged", False) else 0.0

    shown, labelled, used, missed = stats or (0.0, 0.0, 0.0, 0.0)
    x[INDEX["used_rate"]] = smoothed_used(used, labelled, prior)
    x[INDEX["labelled_log"]] = math.log1p(labelled) / 3.0
    x[INDEX["shown_log"]] = math.log1p(shown) / 4.0
    x[INDEX["unused_log"]] = math.log1p(max(0.0, labelled - used)) / 3.0
    x[INDEX["missed_log"]] = math.log1p(missed) / 2.0

    has_digit = bool(DIGIT.search(text))
    has_time = bool(TIME_EXPR.search(text))
    x[INDEX["has_digit"]] = 1.0 if has_digit else 0.0
    x[INDEX["has_time"]] = 1.0 if has_time else 0.0
    x[INDEX["when_x_time"]] = 1.0 if (query.asks_when and has_time) else 0.0
    x[INDEX["howmany_x_digit"]] = 1.0 if (query.asks_count and has_digit) else 0.0

    kind = memory.kind if memory.kind in KINDS else None
    x[INDEX[f"kind_{kind}" if kind else "kind_other"]] = 1.0
    attribution = memory.attribution if memory.attribution in ATTRIBUTIONS else "user"
    x[INDEX[f"attr_{attribution}"]] = 1.0
    return x


#: Neighbours in time looked at on each side of a candidate.
WINDOW = 10
#: Memories said within this many seconds of each other share a stretch.
STRETCH_SECONDS = 3600.0


class Context:
    """Each candidate's neighbours in time (the identity's live memories in
    the order they were said) and the query's cosine with every one of them.
    Built once per request for the trust region: two indexed lookups per
    candidate and one vector fetch for the union of neighbours."""

    def __init__(self, before, after, cosines, times):
        self.before = before      # memory id -> [(id, at)] nearest first
        self.after = after
        self.cosines = cosines    # memory id -> cosine with the query
        self.times = times        # memory id -> created_at


def context_for(store, user_id, memories, vector, window=WINDOW):
    """A `Context` for `memories`, or None without a query vector."""
    if vector is None or not memories:
        return None
    before, after, times = {}, {}, {}
    # Row values, not "created_at < ? OR (created_at = ? AND id < ?)": the OR
    # kept SQLite from range-scanning idx_mem_time, so each lookup walked the
    # identity's whole index -- 7.5 ms against 0.03 ms at 100k memories, and
    # there are two per candidate.
    for memory in memories:
        at = memory.created_at
        times[memory.id] = at
        before[memory.id] = [(r["id"], r["created_at"]) for r in store.db.execute(
            "SELECT id, created_at FROM memories WHERE user_id=? AND status='live' "
            "AND (created_at, id) < (?, ?) ORDER BY created_at DESC, id DESC LIMIT ?",
            (user_id, at, memory.id, window)).fetchall()]
        after[memory.id] = [(r["id"], r["created_at"]) for r in store.db.execute(
            "SELECT id, created_at FROM memories WHERE user_id=? AND status='live' "
            "AND (created_at, id) > (?, ?) ORDER BY created_at ASC, id ASC LIMIT ?",
            (user_id, at, memory.id, window)).fetchall()]
    wanted = {m.id for m in memories}
    for side in (before, after):
        for rows in side.values():
            for mid, at in rows:
                wanted.add(mid)
                times.setdefault(mid, at)
    from . import vecindex
    index = vecindex.index_for(store, user_id)
    cosines = index.cosines(sorted(wanted), vector) if index is not None else {}
    return Context(before, after, cosines, times)


def context_columns(x, memory, context, candidate_ids, own_cosine):
    before = context.before.get(memory.id, [])
    after = context.after.get(memory.id, [])
    cos = context.cosines
    x[INDEX["cluster3"]] = sum(1 for mid, _ in before[:3] + after[:3]
                               if mid in candidate_ids) / 3.0
    x[INDEX["cluster10"]] = sum(1 for mid, _ in before[:10] + after[:10]
                                if mid in candidate_ids) / 10.0
    at = context.times.get(memory.id, memory.created_at)
    stretch = [cos.get(mid, 0.0) for mid, t in before + after
               if abs(t - at) <= STRETCH_SECONDS]
    x[INDEX["sess_max"]] = max(stretch + [own_cosine])
    x[INDEX["sess_count"]] = sum(
        1 for mid in candidate_ids if mid != memory.id
        and abs(context.times.get(mid, at) - at) <= STRETCH_SECONDS) / 5.0


def compute(memories, query, stats, prior, now=None, context=None):
    """Rows for `memories`, which are in similarity order (index = retrieval
    rank). `stats` maps memory id -> (shown, labelled, used, missed);
    `context` is a `Context` (None leaves the context columns at 0)."""
    now = now if now is not None else time.time()
    if not memories:
        return np.zeros((0, N_FEATURES), dtype=np.float32)
    top_cosine = max((float(getattr(m, "cosine", 0.0) or 0.0) for m in memories), default=0.0)
    top_bm25 = max((float(getattr(m, "bm25", 0.0) or 0.0) for m in memories), default=0.0)
    candidate_ids = {m.id for m in memories}
    rows = []
    for m in memories:
        x = row(m, query, stats.get(m.id), prior, top_cosine, top_bm25, now)
        if context is not None:
            context_columns(x, m, context, candidate_ids,
                            float(getattr(m, "cosine", 0.0) or 0.0))
        rows.append(x)
    return np.vstack(rows)


def position_block(positions):
    """Training-only columns: one-hot rendered position (None = not shown)."""
    out = np.zeros((len(positions), N_POSITIONS), dtype=np.float32)
    for i, pos in enumerate(positions):
        if pos is not None and pos >= 0:
            out[i, min(int(pos), N_POSITIONS - 1)] = 1.0
    return out


def pack(matrix):
    return np.asarray(matrix, dtype=np.float32).tobytes()


def unpack(blob):
    return np.frombuffer(blob, dtype=np.float32).reshape(-1, N_FEATURES) if blob else \
        np.zeros((0, N_FEATURES), dtype=np.float32)


__all__ = ["FEATURE_VERSION", "NAMES", "N_FEATURES", "N_POSITIONS", "Query", "compute",
           "position_block", "pack", "unpack", "smoothed_used"]
