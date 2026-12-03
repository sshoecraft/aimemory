"""Pluggable retrieval strategies.

Retrieval strategy is per-consumer, not global. That is a finding, not a
preference: a chat assistant's keys are prose and need semantic matching, while
an agent acting in a structured world has exact keys -- entity ids, record
numbers, a spatial radius -- and similarity search is the wrong instrument
there. A notes store for coding sessions stayed on BM25 deliberately.

So the library ships several rankers and a consumer picks. Each reads only the
Cue fields it understands and returns [] when the cue says nothing it can use.

Results are fused by RECIPROCAL RANK, never by score. Scores across these
rankers are not commensurable -- bm25 is negative-is-better, cosine sits in a
compressed band, keyed match is boolean -- but their orderings are.
"""

from .store import Memory, keywords


class Ranker:
    name = "ranker"

    def applicable(self, cue):
        raise NotImplementedError

    def rank(self, store, user_id, cue, project=None):
        raise NotImplementedError


class Fts5Ranker(Ranker):
    """Lexical. Keywords OR-joined for recall; expansion is indexed too."""

    name = "fts5"

    def applicable(self, cue):
        return bool(cue.text and keywords(cue.text))

    def rank(self, store, user_id, cue, project=None):
        import sqlite3
        import time

        terms = searchable(store, user_id, keywords(cue.text))
        if not terms:
            return []

        sql = (
            "SELECT m.*, bm25(memories_fts) AS bm25 FROM memories_fts "
            "JOIN memories m ON m.id = memories_fts.rowid "
            "WHERE memories_fts MATCH ? AND m.user_id = ? AND m.status = 'live'"
        )
        params = [" OR ".join(terms), user_id]
        if project:
            sql += " AND (m.project = ? OR m.scope = 'user')"
            params.append(project)
        sql += " ORDER BY bm25 LIMIT ?"
        params.append(cue.limit)

        try:
            rows = store.db.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []

        now = time.time()
        results = []
        for row in rows:
            memory = Memory(row)
            age_days = (now - memory.last_seen_at) / 86400.0
            recency = 1.0 / (1.0 + age_days / 30.0)
            memory.score = -row["bm25"] * memory.confidence * (0.5 + 0.5 * recency)
            # Kept apart from .score, which fusion overwrites: the reranker's
            # features read the lexical evidence itself.
            memory.bm25 = -row["bm25"]
            results.append(memory)
        results.sort(key=lambda m: m.score, reverse=True)
        for rank, memory in enumerate(results):
            memory.fts_rank = rank
        return results


class VectorRanker(Ranker):
    """Semantic. Returns its top `cue.limit` -- the cosine floor is applied
    downstream by `recall.build_block`, never here.

    The identity's vectors are held in memory per process (`vecindex`): only
    the rows a search returns are read from the database, with
    status='live', and one that is no longer live is masked out of the index
    and the search repeated."""

    name = "vector"

    def applicable(self, cue):
        return bool(cue.text)

    def rank(self, store, user_id, cue, project=None):
        from . import vecindex

        index = vecindex.index_for(store, user_id)
        if index is None or index.count == 0:
            return []
        query = cue.vector if getattr(cue, "vector", None) is not None \
            else store.embedder.embed_query(cue.text)
        if query is None:
            return []

        rows = {}
        while True:
            ids, scores = index.search(query, cue.limit, project=project)
            wanted = [memory_id for memory_id in ids if memory_id not in rows]
            fetched = live_rows(store, user_id, wanted)
            rows.update(fetched)
            gone = [memory_id for memory_id in wanted if memory_id not in fetched]
            if not gone:
                break
            index.kill(gone)

        results = []
        for memory_id, score in zip(ids, scores):
            memory = Memory(rows[memory_id])
            memory.score = score
            memory.cosine = score
            memory.vec_rank = len(results)
            results.append(memory)
        return results


def live_rows(store, user_id, memory_ids):
    """{id: row} for the ids that are still live memories of `user_id`."""
    out = {}
    ids = list(memory_ids)
    for start in range(0, len(ids), 500):
        chunk = ids[start:start + 500]
        marks = ",".join("?" for _ in chunk)
        for row in store.db.execute(
                f"SELECT * FROM memories WHERE id IN ({marks}) AND user_id=? AND status='live'",
                (*chunk, user_id)).fetchall():
            out[row["id"]] = row
    return out


class KeyedRanker(Ranker):
    """Exact subject match. No similarity anywhere.

    This is what an agent with exact keys needs: "everything known about
    host:823 and ticket:783", cued by what is in view rather than by prose.
    Ordered by confidence then recency, because a fact observed nine times
    outranks one seen once.
    """

    name = "keyed"

    def applicable(self, cue):
        return bool(cue.subjects)

    def rank(self, store, user_id, cue, project=None):
        pairs = []
        for subject in cue.subjects:
            subject_type, _, subject_key = subject.partition(":")
            if subject_type:
                pairs.append((subject_type, subject_key))
        if not pairs:
            return []

        clause = " OR ".join("(subject_type=? AND subject_key=?)" for _ in pairs)
        params = [user_id]
        for subject_type, subject_key in pairs:
            params.extend([subject_type, subject_key])

        sql = f"SELECT * FROM memories WHERE user_id=? AND status='live' AND ({clause})"
        if project:
            sql += " AND (project = ? OR scope = 'user')"
            params.append(project)
        sql += " ORDER BY confidence DESC, last_seen_at DESC LIMIT ?"
        params.append(cue.limit)

        results = []
        for row in store.db.execute(sql, params).fetchall():
            memory = Memory(row)
            memory.score = memory.confidence
            results.append(memory)
        return results


#: An FTS query ORs its terms, and its cost grows with every one: against
#: 10k memories a 1,500-word message (617 distinct terms) took 361 ms, and
#: 6.5 ms searched with its 32 rarest (tests/audit/fts_long.py). Past this
#: many distinct terms only the rarest in the identity's store are searched
#: -- a word most memories contain does not pick one out, and a word none
#: contains matches nothing.
MAX_QUERY_TERMS = 32

#: ...and it scores every memory that holds any of them. Four words drawn the
#: way words are used, two of them common, cost 165 ms at p50 and 200 ms at
#: p95 against 100k memories (tests/audit/fts_common.py). When the searched
#: words' document frequencies sum past this, the commonest are left out
#: until they fit: bm25 weighs a word by its rarity, so these are the words
#: that move a ranking least (a word in half the store or more has an IDF of
#: about 0). With the cut here the same queries cost 15-40 ms at p50 and kept
#: 81-89% of the keyword ranker's top 40. A store under this many memories
#: never reaches it.
MAX_POSTINGS = 25000


def searchable(store, user_id, words):
    """The words a keyword search runs with: all of them while that is
    cheap, else the rarest that fit `MAX_QUERY_TERMS` and `MAX_POSTINGS`
    (document frequencies from `terms.TermStats`, which the read path keeps
    anyway). The rarest word is always kept. Ties keep the message's order."""
    if len(words) <= 1:
        return words
    from . import terms as termstats

    stats = termstats.stats_for(store, user_id)
    scored = [(stats.df.get(termstats.normal(word), 0), index, word)
              for index, word in enumerate(words)]
    if len(words) <= MAX_QUERY_TERMS and sum(df for df, _, _ in scored) <= MAX_POSTINGS:
        return words
    if len(words) > MAX_QUERY_TERMS:
        scored = [s for s in scored if s[0] > 0] or scored
    kept, total = [], 0
    for df, index, word in sorted(scored):
        if kept and (len(kept) >= MAX_QUERY_TERMS or total + df > MAX_POSTINGS):
            break
        kept.append((index, word))
        total += df
    return [word for _, word in sorted(kept)]


class SpatialRanker(Ranker):
    """Memories attached to somewhere near here.

    Cue.near is (map_id, x, y, radius). map_id is matched exactly and never
    defaulted -- two maps can share a coordinate range, so a default of 0
    would match places on the wrong map silently.
    """

    name = "spatial"

    def applicable(self, cue):
        return bool(cue.near)

    def rank(self, store, user_id, cue, project=None):
        map_id, cx, cy, radius = cue.near

        sql = (
            "SELECT * FROM memories WHERE user_id=? AND status='live' "
            "AND map_id IS NOT ? AND x BETWEEN ? AND ? AND y BETWEEN ? AND ?"
        )
        # Bounding box first so the index does the work; exact radius after.
        params = [user_id, None, cx - radius, cx + radius, cy - radius, cy + radius]
        if project:
            sql += " AND (project = ? OR scope = 'user')"
            params.append(project)

        try:
            rows = store.db.execute(sql, params).fetchall()
        except Exception:
            # memories carries no position columns unless a spatial consumer
            # added them; absence is not an error.
            return []

        results = []
        for row in rows:
            if row["map_id"] != map_id:
                continue
            distance = ((row["x"] - cx) ** 2 + (row["y"] - cy) ** 2) ** 0.5
            if distance > radius:
                continue
            memory = Memory(row)
            memory.score = 1.0 - (distance / radius)
            results.append(memory)

        results.sort(key=lambda m: m.score, reverse=True)
        return results[: cue.limit]


ALL = {r.name: r for r in (Fts5Ranker(), VectorRanker(), KeyedRanker(), SpatialRanker())}

# Named bundles. A consumer picks one instead of assembling rankers by hand.
PROFILES = {
    "fts": ["fts5"],
    "vector": ["vector"],
    "hybrid": ["fts5", "vector"],
    "keyed": ["keyed"],
    "agent": ["keyed", "spatial", "fts5"],
    "all": ["fts5", "vector", "keyed", "spatial"],
}


def fuse(ranked_lists, limit, k=60):
    """Reciprocal rank fusion.

    A memory found by two rankers outranks one found by either alone. That is
    what keeps precision from collapsing when the vector side returns its usual
    full-length list.
    """
    scores = {}
    found = {}
    cosines = {}
    # Each ranker's own evidence survives fusion: the same memory arrives as a
    # separate object from each ranker, and only the first is kept.
    carried = {}
    for ranked in ranked_lists:
        for rank, memory in enumerate(ranked):
            scores[memory.id] = scores.get(memory.id, 0.0) + 1.0 / (k + rank + 1)
            found.setdefault(memory.id, memory)
            if memory.cosine:
                cosines[memory.id] = memory.cosine
            extra = carried.setdefault(memory.id, {})
            for name in ("fts_rank", "vec_rank", "bm25"):
                value = getattr(memory, name, None)
                if value is not None:
                    extra[name] = value

    merged = []
    for memory_id, score in scores.items():
        memory = found[memory_id]
        memory.score = score
        memory.rrf = score
        memory.cosine = cosines.get(memory_id, memory.cosine)
        for name, value in carried[memory_id].items():
            setattr(memory, name, value)
        merged.append(memory)

    merged.sort(key=lambda m: m.score, reverse=True)
    return merged[:limit]


def retrieve(store, user_id, cue, profile="hybrid", project=None):
    """Run every applicable ranker in a profile and fuse the results."""
    names = PROFILES.get(profile, PROFILES["hybrid"])
    lists = []
    for name in names:
        ranker = ALL.get(name)
        if ranker and ranker.applicable(cue):
            lists.append(ranker.rank(store, user_id, cue, project))
    if not lists:
        return []
    if len(lists) == 1:
        return lists[0][: cue.limit]
    fused = fuse(lists, cue.limit)
    true_cosines(store, user_id, fused, cue)
    return fused


def true_cosines(store, user_id, memories, cue):
    """Give every fused candidate its real cosine with the query.

    The vector ranker returns only its top `limit`, so a memory found by the
    keyword ranker alone arrived with cosine 0 and the relevance floor removed
    it -- `INC-48213` found exactly by FTS, then dropped as irrelevant. Its
    vector is already held (`vecindex`); a row whose vector another model
    wrote has none to compare and keeps 0."""
    from . import vecindex

    query = getattr(cue, "vector", None)
    if query is None or not store.embedder.available:
        return
    missing = [m for m in memories if not m.cosine]
    if not missing:
        return
    index = vecindex.index_for(store, user_id)
    if index is None:
        return
    cosines = index.cosines([m.id for m in missing], query)
    for memory in missing:
        if memory.id in cosines:
            memory.cosine = cosines[memory.id]
