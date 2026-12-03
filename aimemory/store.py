"""SQLite + FTS5 + vector memory store, plus the record learning is built on.

Retrieval is high-recall on the lexical side (keywords are OR-joined rather than
FTS5's default implicit AND) and fused with vector search by reciprocal rank.
The cosine floor that makes an empty block possible is applied by the caller
(`recall.build_block`), never here.

The request record lives here too, all written by code:

    requests    one row per request memory was considered for: its episode
                and its embedding
    injections  which memories went into that request, in served order
    outcomes    what happened in an episode: success or failure, verified by code
    models      the learned reranker's versions, every one kept

The per-memory learning tables (impressions, labels, counters) are
`ledger.py`'s; they are created when a store opens.
"""

import contextlib
import json
import os
import re
import sqlite3
import threading
import time

from . import embed
from . import text as textutil

#: Bumped by a migration that must run once per file (PRAGMA user_version).
SCHEMA_VERSION = 16

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       TEXT NOT NULL,
    project       TEXT NOT NULL DEFAULT '',
    scope         TEXT NOT NULL DEFAULT 'user',
    kind          TEXT NOT NULL DEFAULT 'fact',
    attribution   TEXT NOT NULL DEFAULT 'user',
    key           TEXT,
    -- Typed triple form. Free text alone gives contradiction detection nothing
    -- to compare, so anything that can change carries a subject and predicate.
    subject_type  TEXT,
    subject_key   TEXT,
    predicate     TEXT,
    object_type   TEXT,
    object_key    TEXT,
    text          TEXT NOT NULL,
    -- Alternate phrasings a CALLER supplied. aimemory never generates these:
    -- there is no model on the write path. Indexed alongside text.
    expansion     TEXT NOT NULL DEFAULT '',
    confidence    REAL NOT NULL DEFAULT 0.5,
    seen_count    INTEGER NOT NULL DEFAULT 1,
    created_at    REAL NOT NULL,
    last_seen_at  REAL NOT NULL,
    status        TEXT NOT NULL DEFAULT 'live',
    superseded_by INTEGER,
    -- Bi-temporal. created_at/superseded_at are SYSTEM time (when we learned
    -- it); valid_from/valid_to are WORLD time (when it was actually true).
    valid_from    REAL,
    valid_to      REAL,
    superseded_at REAL,
    contradictions INTEGER NOT NULL DEFAULT 0,
    -- Spatial consumers only. map_id is never defaulted to 0: overlapping
    -- coordinate spaces across maps make a default silently route wrong.
    map_id        INTEGER,
    x             REAL,
    y             REAL,
    z             REAL,
    source        TEXT NOT NULL DEFAULT '',
    -- The old counting stage's flag. Nothing sets it now and nothing reads it
    -- on the read path; kept so older files and clear_suspect() still work.
    suspect       INTEGER NOT NULL DEFAULT 0,
    suspect_cleared_at REAL,
    -- text.normalize(text): the identity a repeated statement is matched on,
    -- indexed, so a restated line is one lookup and not a scan of every row.
    text_key      TEXT
);

CREATE INDEX IF NOT EXISTS idx_mem_spatial ON memories(map_id, x, y);
CREATE INDEX IF NOT EXISTS idx_mem_text_key ON memories(user_id, text_key, status);
CREATE INDEX IF NOT EXISTS idx_mem_subject
    ON memories(user_id, subject_type, subject_key, status);

-- Layer 1. Append-only, code-written, never an LLM decision. Every user turn
-- lands here verbatim, so memories can always be re-derived from it.
CREATE TABLE IF NOT EXISTS events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id      TEXT NOT NULL,
    project      TEXT NOT NULL DEFAULT '',
    kind         TEXT NOT NULL,
    subject_type TEXT,
    subject_key  TEXT,
    data         TEXT NOT NULL DEFAULT '{}',
    map_id       INTEGER,
    x            REAL,
    y            REAL,
    z            REAL,
    observed_at  REAL NOT NULL,
    seq          INTEGER,
    source       TEXT NOT NULL DEFAULT '',
    -- When a user turn's memories were derived from it. A resend with the
    -- same (source, seq) is a replay only once this is set: a turn whose
    -- derivation failed part way is derived again instead of skipped.
    derived_at   REAL
);

CREATE INDEX IF NOT EXISTS idx_events_recent ON events(user_id, observed_at DESC);
CREATE INDEX IF NOT EXISTS idx_events_subject
    ON events(user_id, subject_type, subject_key, observed_at DESC);
CREATE INDEX IF NOT EXISTS idx_events_spatial ON events(map_id, x, y);
CREATE INDEX IF NOT EXISTS idx_events_kind ON events(user_id, kind, observed_at);
-- Idempotent ingest: replaying a source from a known offset is a no-op.
CREATE UNIQUE INDEX IF NOT EXISTS idx_events_seq
    ON events(user_id, source, seq) WHERE seq IS NOT NULL;

-- Why each assertion is believed. Confidence is FOLDED from these rows by code
-- and is never written by a model.
CREATE TABLE IF NOT EXISTS evidence (
    memory_id   INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    event_id    INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    disposition TEXT NOT NULL CHECK (disposition IN ('supports', 'contradicts')),
    PRIMARY KEY (memory_id, event_id, disposition)
);

CREATE INDEX IF NOT EXISTS idx_user_status ON memories(user_id, status);
CREATE INDEX IF NOT EXISTS idx_key ON memories(user_id, key, status);
-- The pinned pass (kind='preference') on every request: without it the query
-- walked every live row of the identity (34 ms at 20k memories).
CREATE INDEX IF NOT EXISTS idx_mem_kind ON memories(user_id, kind, status);
-- At most one live row per key is the unique index idx_mem_live_key, built by
-- Store.unique_live_keys() rather than here: an older file can hold duplicate
-- live keys, and those have to be resolved before the index can exist.

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
    USING fts5(text, expansion, content='memories', content_rowid='id',
               tokenize='porter unicode61');

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, text, expansion)
        VALUES (new.id, new.text, new.expansion);
END;

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text, expansion)
        VALUES ('delete', old.id, old.text, old.expansion);
END;

-- Only text and expansion are indexed, so only a change to them re-indexes.
-- An unconditional trigger re-indexed on every seen_count or suspect update.
CREATE TRIGGER IF NOT EXISTS memories_au_text AFTER UPDATE OF text, expansion ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text, expansion)
        VALUES ('delete', old.id, old.text, old.expansion);
    INSERT INTO memories_fts(rowid, text, expansion)
        VALUES (new.id, new.text, new.expansion);
END;

-- Vectors are computed at write time and never at read time.
CREATE TABLE IF NOT EXISTS vectors (
    memory_id INTEGER PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
    model     TEXT NOT NULL,
    dim       INTEGER NOT NULL,
    vector    BLOB NOT NULL
);

-- Named counters. vector_generation moves whenever stored vectors are
-- replaced in place (reembed), so a process holding vectors in memory
-- (vecindex.py) reads them again.
CREATE TABLE IF NOT EXISTS meta (
    name  TEXT PRIMARY KEY,
    value INTEGER NOT NULL DEFAULT 0
);

-- One row per request that memory was injected into (or considered for).
-- vec is the request's embedding.
CREATE TABLE IF NOT EXISTS requests (
    request_id TEXT PRIMARY KEY,
    episode_id TEXT NOT NULL,
    user_id    TEXT NOT NULL,
    query      TEXT NOT NULL DEFAULT '',
    model      TEXT NOT NULL DEFAULT '',
    dim        INTEGER NOT NULL DEFAULT 0,
    vec        BLOB,
    at         REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_requests_episode ON requests(user_id, episode_id, at);

CREATE TABLE IF NOT EXISTS injections (
    request_id TEXT NOT NULL,
    episode_id TEXT NOT NULL,
    user_id    TEXT NOT NULL,
    memory_id  INTEGER NOT NULL,
    rank       INTEGER NOT NULL,
    score      REAL NOT NULL DEFAULT 0,
    cosine     REAL NOT NULL DEFAULT 0,
    p_help     REAL,
    explore    INTEGER NOT NULL DEFAULT 0,
    at         REAL NOT NULL,
    PRIMARY KEY (request_id, memory_id)
);
CREATE INDEX IF NOT EXISTS idx_injections_episode ON injections(user_id, episode_id, at);
CREATE INDEX IF NOT EXISTS idx_injections_memory ON injections(user_id, memory_id);

CREATE TABLE IF NOT EXISTS outcomes (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    TEXT NOT NULL,
    episode_id TEXT NOT NULL,
    request_id TEXT,
    result     TEXT NOT NULL CHECK (result IN ('success', 'failure')),
    evidence   TEXT NOT NULL DEFAULT '',
    origin     TEXT NOT NULL DEFAULT '',
    event_id   INTEGER,
    at         REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_outcomes_episode ON outcomes(user_id, episode_id, at);

CREATE TABLE IF NOT EXISTS models (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     TEXT NOT NULL,
    stage       TEXT NOT NULL,
    version     INTEGER NOT NULL,
    weights     BLOB NOT NULL,
    n_examples  INTEGER NOT NULL,
    heldout_acc REAL,
    baseline_acc REAL,
    created_at  REAL NOT NULL,
    promoted_at REAL,
    status      TEXT NOT NULL DEFAULT 'candidate'
);
CREATE INDEX IF NOT EXISTS idx_models_user ON models(user_id, status, version);
"""

STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "for", "in", "on",
    "at", "by", "is", "are", "was", "were", "be", "been", "being", "do", "does",
    "did", "have", "has", "had", "will", "would", "can", "could", "should",
    "what", "when", "where", "which", "who", "how", "why", "that", "this",
    "these", "those", "there", "here", "you", "your", "yours", "me", "my",
    "mine", "we", "our", "it", "its", "am", "again", "about", "tell", "say",
    "said", "know", "think", "remember", "please", "just", "get", "got",
}

#: What an erased memory's words become in the event log.
ERASED = "[erased]"

#: Who a memory's content comes from. Code decides this, never a model, and a
#: label outside the set is refused rather than stored: a misspelt label
#: ("observation") used to slip through and render as if the user had said it.
ATTRIBUTIONS = ("user", "observed", "tool", "agent", "external")


class Memory:
    def __init__(self, row):
        keys = row.keys()
        self.id = row["id"]
        self.user_id = row["user_id"]
        self.project = row["project"]
        self.scope = row["scope"]
        self.kind = row["kind"]
        self.attribution = row["attribution"]
        self.key = row["key"]
        self.subject_type = row["subject_type"]
        self.subject_key = row["subject_key"]
        self.predicate = row["predicate"]
        self.object_type = row["object_type"] if "object_type" in keys else None
        self.object_key = row["object_key"] if "object_key" in keys else None
        self.text = row["text"]
        self.expansion = row["expansion"]
        self.confidence = row["confidence"]
        self.seen_count = row["seen_count"]
        self.created_at = row["created_at"]
        self.last_seen_at = row["last_seen_at"]
        self.status = row["status"]
        self.superseded_by = row["superseded_by"]
        self.valid_from = row["valid_from"]
        self.valid_to = row["valid_to"]
        self.superseded_at = row["superseded_at"]
        self.contradictions = row["contradictions"]
        self.map_id = row["map_id"]
        self.x = row["x"]
        self.y = row["y"]
        self.z = row["z"]
        self.source = row["source"]
        self.suspect = bool(row["suspect"]) if "suspect" in keys else False
        self.score = 0.0
        # Raw cosine, kept separate from .score because in hybrid mode .score
        # is an RRF rank sum and cannot be thresholded.
        self.cosine = 0.0
        # Each ranker's own evidence, kept through fusion for the reranker's
        # features: rank in the keyword list, rank in the vector list, the
        # keyword score, the fused score; and whether the identity hop added it.
        self.fts_rank = None
        self.vec_rank = None
        self.bm25 = None
        self.rrf = None
        self.bridged = False
        # Kept for the injection record's column; nothing scores it any more.
        self.p_help = None
        # Shown because exploration put it in the block.
        self.explore = False

    def __repr__(self):
        return f"<Memory {self.id} {self.kind}/{self.attribution} {self.text[:60]!r}>"


def keywords(text):
    """Search-worthy terms, each once, in order of first appearance.

    Unicode words, as the index's unicode61 tokenizer reads them -- an ASCII
    pattern cut "café" to "caf" and dropped every word in a script without
    Latin letters. Punctuation (and the underscore, which unicode61 also
    splits on) is stripped, so FTS5 MATCH never sees an operator."""
    out, seen = [], set()
    for word in re.findall(r"[^\W_]+", text.casefold()):
        if len(word) > 2 and word not in STOP_WORDS and word not in seen:
            seen.add(word)
            out.append(word)
    return out


def split_entity(value):
    """Parse "type:key" into a pair, or (None, None).

    A bare word is a type with no identity and cannot be joined on, so it is
    rejected rather than guessed at -- a wrong join is worse than no join.
    """
    if not isinstance(value, str):
        return None, None
    kind, _, ident = value.strip().lower().partition(":")
    kind, ident = kind.strip(), ident.strip()
    if not kind or not ident:
        return None, None
    return kind, ident


class Cue:
    """What a caller knows about the moment of retrieval.

    Each ranker reads the fields it understands and ignores the rest, so a chat
    caller sets `text` and never sees the others.
    """

    def __init__(self, text="", subjects=None, near=None, kinds=None,
                 at=None, limit=40, budget=0, session="", vector=None):
        self.text = text
        # The query's embedding when the caller already has it, so the vector
        # ranker does not encode the same text twice.
        self.vector = vector
        self.subjects = list(subjects or [])      # "host:823", "ticket:783"
        self.near = near                          # (map_id, x, y, radius)
        self.kinds = list(kinds or [])
        self.at = at                              # world-time point for valid_from/to
        self.limit = limit
        self.budget = budget
        self.session = session

    def __repr__(self):
        bits = []
        if self.text:
            bits.append(f"text={self.text[:40]!r}")
        if self.subjects:
            bits.append(f"subjects={self.subjects}")
        if self.near:
            bits.append(f"near={self.near}")
        return f"<Cue {' '.join(bits)}>"


def normalize_expansion(value):
    """Coerce a caller's expansion to a string (list or str accepted)."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(part) for part in value)
    if not isinstance(value, str):
        return str(value)
    return value


def fold_confidence(seen_count, contradictions):
    """Confidence is DERIVED, never asserted.

    Repeated independent observation raises belief with diminishing returns;
    each contradiction costs a fixed amount. Confidence measures how well a
    memory is attested, not whether it helps -- usefulness is scored
    separately from outcomes and never folded in here.
    """
    base = 1.0 - 0.5 ** max(1, seen_count)
    return max(0.05, min(0.99, base - 0.15 * contradictions))


def decay(age_seconds, half_life_days):
    """Weight of evidence this old. 1.0 now, 0.5 at one half-life."""
    if half_life_days <= 0:
        return 1.0
    return 0.5 ** (max(0.0, age_seconds) / (half_life_days * 86400.0))


#: How long a connection waits for a write lock before raising
#: `database is locked`. sqlite's default is ZERO.
BUSY_TIMEOUT_MS = 5000


class Store:
    def __init__(self, database, embedder=None, busy_timeout_ms=BUSY_TIMEOUT_MS):
        self.database = database
        self.embedder = embedder or embed.NullEmbedder()
        self.db = sqlite3.connect(database)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        # In WAL mode NORMAL syncs at checkpoints, not at every commit: a
        # power cut can lose the last commits, never the file, and an
        # application crash loses nothing. FULL fsynced twice per request
        # (the request record), about 10 ms of every context() call.
        self.db.execute("PRAGMA synchronous=NORMAL")
        # WAL keeps readers clear of the writer; it does NOT make two writers
        # safe. Without a busy timeout the second one raises immediately.
        self.db.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
        # Off by default per connection; without it ON DELETE CASCADE is
        # decorative and deleting a memory orphans its vector.
        self.db.execute("PRAGMA foreign_keys=ON")
        self.migrate_before_schema()
        self.db.executescript(SCHEMA)
        self.migrate()
        self.db.commit()

    # -- schema ------------------------------------------------------------

    def columns(self, table):
        return {row["name"] for row in
                self.db.execute(f"PRAGMA table_info({table})").fetchall()}

    def migrate_before_schema(self):
        """Steps that must run before SCHEMA, because SCHEMA's indexes name
        columns an older file does not have yet."""
        present = self.columns("memories")
        if not present:
            return
        for column, decl in (("object_type", "TEXT"), ("object_key", "TEXT"),
                             ("suspect", "INTEGER NOT NULL DEFAULT 0"),
                             ("suspect_cleared_at", "REAL"), ("text_key", "TEXT")):
            if column not in present:
                self.db.execute(f"ALTER TABLE memories ADD COLUMN {column} {decl}")
        # 0.15's update trigger re-indexed on every column change.
        self.db.execute("DROP TRIGGER IF EXISTS memories_au")

    def migrate(self):
        """Additive, and expressed as "is this present" so it is idempotent and
        cannot get out of step with a restored backup. The one exception is
        duplicate live keys, which the unique key index forbids: they are
        resolved by supersession, never deletion (`unique_live_keys`)."""
        self.db.execute(
            "CREATE INDEX IF NOT EXISTS idx_mem_object "
            "ON memories(user_id, object_type, object_key, status)")
        if "derived_at" not in self.columns("events"):
            with self.write_transaction():
                # Checked again under the write lock: another connection
                # opening the same file may have added it meanwhile.
                if "derived_at" not in self.columns("events"):
                    self.db.execute("ALTER TABLE events ADD COLUMN derived_at REAL")
                    # Turns logged before the column existed count as derived,
                    # as they did then (a resend of one was a replay):
                    # deriving every old turn again would count each of its
                    # lines a second time.
                    self.db.execute(
                        "UPDATE events SET derived_at=observed_at WHERE kind='user_turn'")
        self.unique_live_keys()
        # Rows written before text_key existed get theirs once.
        rows = self.db.execute("SELECT id, text FROM memories WHERE text_key IS NULL").fetchall()
        if rows:
            self.db.executemany("UPDATE memories SET text_key=? WHERE id=?",
                                [(textutil.normalize(row["text"]), row["id"]) for row in rows])
        # The reranker's time features walk each candidate's neighbours in
        # the order things were said.
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_mem_time "
                        "ON memories(user_id, status, created_at, id)")
        from . import gate, ledger, rerank
        ledger.ensure(self.db)
        gate.ensure(self.db)
        rerank.ensure_columns(self.db)
        if self.db.execute("PRAGMA user_version").fetchone()[0] < SCHEMA_VERSION:
            # The old counting stage's suspect flags were 15-20% false and
            # nothing sets them any more; a flag left behind would only mislead
            # whoever reads stats.
            self.db.execute("UPDATE memories SET suspect=0 WHERE suspect=1")
            self.db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def unique_live_keys(self):
        """Build idx_mem_live_key: at most one live row per (user, key).

        Writers that raced before add() took the write lock up front could
        leave two live rows under one key. They are resolved first -- the
        newest stays live and supersedes the rest -- so an older file opens
        instead of failing to build the index.
        """
        if self.db.execute("SELECT 1 FROM sqlite_master WHERE type='index' "
                           "AND name='idx_mem_live_key'").fetchone():
            return
        with self.write_transaction():
            now = time.time()
            # add() never matched on an empty key, so it is no key at all; left
            # in place, every empty key would count as the same one.
            self.db.execute("UPDATE memories SET key=NULL WHERE key=''")
            groups = self.db.execute(
                "SELECT user_id, key, MAX(id) AS newest FROM memories "
                "WHERE status='live' AND key IS NOT NULL "
                "GROUP BY user_id, key HAVING COUNT(*) > 1").fetchall()
            for group in groups:
                self.db.execute(
                    "UPDATE memories SET status='superseded', superseded_by=?, "
                    "superseded_at=?, valid_to=COALESCE(valid_to, ?) "
                    "WHERE user_id=? AND key=? AND status='live' AND id<>?",
                    (group["newest"], now, now, group["user_id"], group["key"],
                     group["newest"]))
            self.db.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_mem_live_key "
                "ON memories(user_id, key) WHERE status='live' AND key IS NOT NULL")

    @contextlib.contextmanager
    def write_transaction(self):
        """One transaction holding SQLite's write lock from its first statement.

        sqlite3's implicit transaction is DEFERRED: it reads without the lock
        and takes it at the first write, so two connections can both read "no
        live row for this key" and both insert one. BEGIN IMMEDIATE takes the
        lock first; a second writer waits (up to the busy timeout) and then
        reads what the first committed. Commits on success and rolls back on
        any error, so a failure leaves nothing half-written.
        """
        if self.db.in_transaction:
            # A write an earlier call on this connection left uncommitted.
            # add() has always committed it, and BEGIN cannot nest.
            self.db.commit()
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.rollback()
            raise
        self.db.commit()

    def close(self):
        from . import vecindex
        vecindex.forget(self)
        self.db.close()

    # -- layer 1: events ---------------------------------------------------

    def record_event(self, user_id, kind, subject_type=None, subject_key=None,
                     data=None, position=None, observed_at=None, seq=None,
                     source="", project="", commit=True):
        """Append an observation. Code-callable, never a model decision.

        Idempotent on (user_id, source, seq) when seq is supplied. Returns the
        event id, or the existing id if this was a replay.
        """
        map_id = x = y = z = None
        if position:
            map_id, x, y, z = (list(position) + [None] * 4)[:4]

        try:
            cursor = self.db.execute(
                "INSERT INTO events (user_id, project, kind, subject_type, subject_key, "
                "data, map_id, x, y, z, observed_at, seq, source) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (user_id, project, kind, subject_type, subject_key,
                 json.dumps(data or {}), map_id, x, y, z,
                 observed_at if observed_at is not None else time.time(), seq, source),
            )
            if commit:
                self.db.commit()
            return cursor.lastrowid
        except sqlite3.IntegrityError:
            row = self.db.execute(
                "SELECT id FROM events WHERE user_id=? AND source=? AND seq=?",
                (user_id, source, seq),
            ).fetchone()
            return row["id"] if row else None

    def event(self, event_id):
        row = self.db.execute("SELECT * FROM events WHERE id=?", (event_id,)).fetchone()
        return dict(row) if row else None

    def link_evidence(self, memory_id, event_id, disposition):
        self.db.execute(
            "INSERT OR IGNORE INTO evidence (memory_id, event_id, disposition) "
            "VALUES (?,?,?)",
            (memory_id, event_id, disposition),
        )

    def evidence_for(self, memory_id, user_id=None):
        """The events a memory rests on. With `user_id`, only that
        identity's: a caller serving one identity never reads another's log
        by guessing a memory id."""
        sql = ("SELECT e.*, ev.disposition FROM evidence ev "
               "JOIN events e ON e.id = ev.event_id "
               "JOIN memories m ON m.id = ev.memory_id WHERE ev.memory_id=?")
        params = [memory_id]
        if user_id is not None:
            sql += " AND m.user_id=? AND e.user_id=?"
            params.extend([user_id, user_id])
        rows = self.db.execute(sql + " ORDER BY e.observed_at", params).fetchall()
        return [dict(r) for r in rows]

    def recent_events(self, user_id, since=None, limit=20, kind=None):
        """Short-horizon digest, newest first."""
        sql = "SELECT * FROM events WHERE user_id=?"
        params = [user_id]
        if since is not None:
            sql += " AND observed_at >= ?"
            params.append(since)
        if kind:
            sql += " AND kind = ?"
            params.append(kind)
        sql += " ORDER BY observed_at DESC LIMIT ?"
        params.append(limit)
        return [dict(r) for r in self.db.execute(sql, params).fetchall()]

    def events_of(self, user_id, kind, since_id=0):
        """Events of one kind in id order -- what backfill replays."""
        rows = self.db.execute(
            "SELECT * FROM events WHERE user_id=? AND kind=? AND id>? ORDER BY id",
            (user_id, kind, since_id)).fetchall()
        return [dict(r) for r in rows]

    # -- layer 2: assertions -----------------------------------------------

    def write_vector(self, memory_id, text, vector=None, commit=True):
        """Store a memory's vector, embedding `text` unless `vector` is given.

        add() passes the vector it computed before its transaction began, with
        commit=False, so the row and its vector commit together or not at all.
        """
        if not self.embedder.available:
            return
        if vector is None:
            vector = self.embedder.embed_documents([text])[0]
        self.db.execute(
            "INSERT INTO vectors (memory_id, model, dim, vector) VALUES (?,?,?,?) "
            "ON CONFLICT(memory_id) DO UPDATE SET model=excluded.model, "
            "dim=excluded.dim, vector=excluded.vector",
            (memory_id, self.embedder.name, self.embedder.dim, embed.pack(vector)),
        )
        if commit:
            self.db.commit()

    def vector_generation(self):
        row = self.db.execute("SELECT value FROM meta WHERE name='vector_generation'").fetchone()
        return row[0] if row else 0

    def reembed(self, user_id=None, everything=False, batch=256, progress=None):
        """Embed live memories again with this store's embedder; returns how
        many were written.

        By default only the rows the embedder cannot search: a vector from
        another model or of another dimension (switching `embed_model`
        leaves every older row out of vector search until this runs), or none
        at all (written while no embedder was available). `everything`
        re-embeds every live row. `user_id` None covers every identity in the
        file. Each batch is embedded outside any transaction and written in
        one, and moves the vector generation so that processes holding
        vectors in memory read them again."""
        if not self.embedder.available:
            raise RuntimeError("reembed needs an embedder; none is available")
        sql = ("SELECT m.id, m.text, m.expansion FROM memories m "
               "LEFT JOIN vectors v ON v.memory_id = m.id WHERE m.status='live'")
        params = []
        if user_id is not None:
            sql += " AND m.user_id=?"
            params.append(user_id)
        if not everything:
            sql += " AND (v.memory_id IS NULL OR v.model<>? OR v.dim<>?)"
            params.extend([self.embedder.name, self.embedder.dim])
        rows = self.db.execute(sql + " ORDER BY m.id", params).fetchall()
        done = 0
        for start in range(0, len(rows), batch):
            part = rows[start:start + batch]
            documents = [f"{r['text']} {r['expansion']}".strip() for r in part]
            vectors = self.embedder.embed_documents(documents)
            with self.write_transaction():
                for row, document, vector in zip(part, documents, vectors):
                    self.write_vector(row["id"], document, vector=vector, commit=False)
                self.db.execute(
                    "INSERT INTO meta (name, value) VALUES ('vector_generation', 1) "
                    "ON CONFLICT(name) DO UPDATE SET value=value+1")
            done += len(part)
            if progress:
                progress(done, len(rows))
        return done

    def add(self, user_id, text, kind="fact", attribution="user", key=None,
            scope="user", project="", source="", expansion="",
            subject_type=None, subject_key=None, predicate=None,
            object_type=None, object_key=None,
            valid_from=None, valid_to=None, event_id=None, position=None,
            observed_at=None):
        """Insert a memory, superseding any live memory with the same key.

        Returns (id, superseded_id). Re-stating an identical key/text does not
        create a new row -- it strengthens the existing one, which is what makes
        seen_count meaningful.

        `observed_at` (epoch seconds, default now) is when the text was said
        or observed, for a caller writing it later -- a backfill, a packet
        with its own time. Writes may arrive out of time order, so time order
        is kept whatever the arrival order: a restatement never moves
        `last_seen_at` backwards and moves `created_at` back to an earlier
        observation; a keyed (or subject/predicate) value observed before the
        live one under the same key is stored as history -- superseded by the
        live row, valid until it, never shown -- rather than replacing it.

        The lookup and every write it leads to -- the row, the supersession,
        the evidence links, the vector -- are one BEGIN IMMEDIATE transaction
        (`write_transaction`). A writer on another connection cannot slip in
        between the lookup and the insert (two of them used to both miss and
        both insert), and nothing is ever half-written. The embedder runs
        outside the transaction, before a new row is written: one that fails
        raises with nothing stored. The row used to be committed first, and an
        embedder failure then left it without a vector -- cosine 0, floored out
        of every block for good.
        """
        if attribution not in ATTRIBUTIONS:
            raise ValueError(
                f"unknown attribution {attribution!r}; expected one of {ATTRIBUTIONS}")
        text = (text or "").strip()
        if not text:
            raise ValueError("a memory needs text")
        expansion = normalize_expansion(expansion)
        # An empty key never identified anything; stored, every empty key would
        # share the one live row the key index allows.
        key = key or None
        text_key = textutil.normalize(text)
        document = f"{text} {expansion}".strip()

        vector = None
        while True:
            with self.write_transaction():
                existing = None
                if key is not None:
                    # A key is the caller's own statement of identity: only a
                    # live row under the same key is the same memory. Falling
                    # back to text let a keyed write strengthen another row
                    # that held the same words -- unkeyed or under another key
                    # -- and the write's own key was lost.
                    existing = self.db.execute(
                        "SELECT id, text, seen_count, contradictions, created_at, "
                        "last_seen_at FROM memories "
                        "WHERE user_id=? AND key=? AND status='live'",
                        (user_id, key),
                    ).fetchone()
                else:
                    # The triple is tried first -- code producers set a subject
                    # and predicate and no key at all.
                    if subject_type and predicate:
                        existing = self.db.execute(
                            "SELECT id, text, seen_count, contradictions, created_at, "
                        "last_seen_at FROM memories "
                            "WHERE user_id=? AND subject_type=? AND subject_key=? "
                            "AND predicate=? AND status='live'",
                            (user_id, subject_type, subject_key, predicate),
                        ).fetchone()
                    if existing is None:
                        # Identical text, after case-folding and whitespace
                        # collapse, and nothing looser: near-duplicate merging
                        # would eventually merge a correction with the value it
                        # corrects.
                        existing = self.db.execute(
                            "SELECT id, text, seen_count, contradictions, created_at, "
                        "last_seen_at FROM memories "
                            "WHERE user_id=? AND text_key=? AND status='live'",
                            (user_id, text_key),
                        ).fetchone()

                now = float(observed_at) if observed_at is not None else time.time()
                if existing is not None and textutil.normalize(existing["text"]) == text_key:
                    # Read under the write lock, so concurrent restatements
                    # each count: none reads a seen_count another is replacing.
                    seen = existing["seen_count"] + 1
                    self.db.execute(
                        "UPDATE memories SET seen_count=?, last_seen_at=?, created_at=?, "
                        "confidence=? WHERE id=?",
                        (seen, max(existing["last_seen_at"], now),
                         min(existing["created_at"], now),
                         fold_confidence(seen, existing["contradictions"]), existing["id"]),
                    )
                    if event_id is not None:
                        self.link_evidence(existing["id"], event_id, "supports")
                    return existing["id"], None

                # A value observed before the live one under the same key is
                # an older value arriving late (a backfill), not a change: it
                # goes in as history behind the live row.
                older = existing is not None and now < existing["last_seen_at"]

                if vector is not None or not self.embedder.available:
                    superseded = existing["id"] if existing is not None and not older else None
                    if superseded is not None:
                        # Invalidate, never delete: close the old row's validity
                        # window and chain it forward (superseded_by, below).
                        # It stops being live before the new row goes in,
                        # because a key may have only one live row.
                        self.db.execute(
                            "UPDATE memories SET status='superseded', superseded_at=?, "
                            "valid_to=COALESCE(valid_to, ?), "
                            "contradictions=contradictions+1 WHERE id=?",
                            (now, now, superseded),
                        )
                    cursor = self.db.execute(
                        "INSERT INTO memories (user_id, project, scope, kind, attribution, "
                        "key, subject_type, subject_key, predicate, object_type, object_key, "
                        "text, text_key, expansion, confidence, "
                        "seen_count, created_at, last_seen_at, status, valid_from, valid_to, "
                        "map_id, x, y, z, source) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?,?,?,?,?,?,?,?,?,?)",
                        (user_id, project, scope, kind, attribution, key,
                         subject_type, subject_key, predicate, object_type, object_key,
                         text, text_key, expansion,
                         fold_confidence(1, 0), now, now,
                         # History is never live, not even for the moment
                         # between insert and update: a key may have only one
                         # live row.
                         "superseded" if older else "live",
                         valid_from if valid_from is not None else now, valid_to,
                         *((list(position) + [None] * 4)[:4] if position
                           else (None, None, None, None)),
                         source),
                    )
                    new_id = cursor.lastrowid
                    if older:
                        # Superseded by the live row from when that row's value
                        # was first observed -- or from this observation, when
                        # the live row was already being said before it.
                        until = max(existing["created_at"], now)
                        self.db.execute(
                            "UPDATE memories SET superseded_by=?, superseded_at=?, "
                            "valid_to=COALESCE(valid_to, ?) WHERE id=?",
                            (existing["id"], until, until, new_id))
                    if superseded is not None:
                        self.db.execute("UPDATE memories SET superseded_by=? WHERE id=?",
                                        (new_id, superseded))
                        if event_id is not None:
                            self.link_evidence(superseded, event_id, "contradicts")
                    if event_id is not None:
                        self.link_evidence(new_id, event_id, "supports")
                    if vector is not None:
                        self.write_vector(new_id, document, vector=vector, commit=False)
                    return new_id, superseded

            # A new row is needed and its vector is not computed yet; nothing
            # was written above. Embed outside the transaction, so a slow
            # embedder never holds the write lock and a failing one raises with
            # nothing stored, then look again: another writer may have stored
            # the same text meanwhile, which makes this a restatement. A
            # restatement never reaches the embedder at all.
            vector = self.embedder.embed_documents([document])[0]
            if vector is None:
                raise RuntimeError(f"embedder {self.embedder.name} returned no vector")

    def set_status(self, user_id, memory_id, status, only_from="live"):
        cursor = self.db.execute(
            "UPDATE memories SET status=? WHERE id=? AND user_id=? AND status=?",
            (status, memory_id, user_id, only_from))
        self.db.commit()
        return cursor.rowcount > 0

    # -- layer 3: retrieval ------------------------------------------------

    def search(self, user_id, query, limit=40, project=None, mode="hybrid"):
        """String-query convenience wrapper over recall()."""
        return self.recall(user_id, Cue(text=query, limit=limit), profile=mode,
                           project=project)

    def recall(self, user_id, cue, profile="hybrid", project=None):
        """Cue -> ranked candidates, via whichever rankers the profile names."""
        from . import rankers

        if not self.embedder.available and profile in ("vector", "hybrid"):
            profile = "fts"
        return rankers.retrieve(self, user_id, cue, profile=profile, project=project)

    def all_live(self, user_id):
        rows = self.db.execute(
            "SELECT * FROM memories WHERE user_id=? AND status='live' ORDER BY id",
            (user_id,),
        ).fetchall()
        return [Memory(r) for r in rows]

    def live_text_keys(self, user_id, keys):
        """Which of `keys` (`text.normalize` forms) a live memory of this
        identity already holds. Indexed (idx_mem_text_key)."""
        keys = sorted({k for k in keys if k})
        found = set()
        for start in range(0, len(keys), 500):
            chunk = keys[start:start + 500]
            marks = ",".join("?" for _ in chunk)
            found.update(r["text_key"] for r in self.db.execute(
                f"SELECT text_key FROM memories WHERE user_id=? AND status='live' "
                f"AND text_key IN ({marks})", (user_id, *chunk)).fetchall())
        return found

    def bridge(self, user_id, memories, limit=2, project=None):
        """Identity rows for entities the retrieved memories refer to.

        The narrowest possible second hop: only rows with predicate 'name', only
        for entities already named by the retrieved set, capped hard, never on
        an empty result. "Everything with the same subject" would return nearly
        the whole store and destroy the empty-block case.
        """
        if not memories:
            return []

        entities = []
        seen = set()
        for memory in memories:
            for kind, ident in ((memory.subject_type, memory.subject_key),
                                (memory.object_type, memory.object_key)):
                if kind and ident and (kind, ident) not in seen:
                    seen.add((kind, ident))
                    entities.append((kind, ident))
        if not entities:
            return []

        known = {memory.id for memory in memories}
        clause = " OR ".join("(subject_type=? AND subject_key=?)" for _ in entities)
        params = [user_id]
        for kind, ident in entities:
            params.extend([kind, ident])

        sql = (f"SELECT * FROM memories WHERE user_id=? AND status='live' "
               f"AND predicate='name' AND ({clause})")
        if project:
            sql += " AND (project = ? OR scope = 'user')"
            params.append(project)
        sql += " ORDER BY confidence DESC, last_seen_at DESC LIMIT ?"
        params.append(limit + len(known))

        out = []
        for row in self.db.execute(sql, params).fetchall():
            if row["id"] in known:
                continue
            out.append(Memory(row))
            if len(out) >= limit:
                break
        return out

    def pinned(self, user_id, limit=8, project=None):
        """Durable rows that belong in context regardless of the query.

        Derived from kind='preference' rather than stored as a flag.
        """
        sql = ("SELECT * FROM memories WHERE user_id=? AND status='live' "
               "AND kind='preference'")
        params = [user_id]
        if project:
            sql += " AND project=?"
            params.append(project)
        sql += " ORDER BY confidence DESC, last_seen_at DESC LIMIT ?"
        params.append(limit)
        return [Memory(r) for r in self.db.execute(sql, params).fetchall()]

    def by_ids(self, ids, user_id=None):
        """Memories by id; with `user_id`, only that identity's."""
        if not ids:
            return []
        marks = ",".join("?" for _ in ids)
        sql = f"SELECT * FROM memories WHERE id IN ({marks})"
        params = list(ids)
        if user_id is not None:
            sql += " AND user_id=?"
            params.append(user_id)
        return [Memory(r) for r in self.db.execute(sql, params).fetchall()]

    def vectors_for(self, memory_ids, user_id=None):
        """{memory_id: vector} for those that have one; with `user_id`, only
        that identity's."""
        if not memory_ids:
            return {}
        marks = ",".join("?" for _ in memory_ids)
        sql = (f"SELECT v.memory_id, v.dim, v.vector FROM vectors v "
               f"JOIN memories m ON m.id = v.memory_id WHERE v.memory_id IN ({marks})")
        params = list(memory_ids)
        if user_id is not None:
            sql += " AND m.user_id=?"
            params.append(user_id)
        rows = self.db.execute(sql, params).fetchall()
        return {r["memory_id"]: embed.unpack(r["vector"], r["dim"]) for r in rows}

    def wipe(self, user_id, events=False):
        """Delete one identity's memories and its request record, and with
        `events` its event log, outcomes, learning record and models too.
        Other identities in the file are untouched (this used to empty the
        whole file whichever identity asked). Returns how many memories went."""
        with self.write_transaction():
            ids = [r["id"] for r in self.db.execute(
                "SELECT id FROM memories WHERE user_id=?", (user_id,)).fetchall()]
            for start in range(0, len(ids), 500):
                chunk = ids[start:start + 500]
                marks = ",".join("?" for _ in chunk)
                # The FTS rows go with each memory (trigger), vectors and
                # evidence by cascade.
                self.db.execute(f"DELETE FROM memories WHERE id IN ({marks})", chunk)
            for table in ("injections", "requests", "impressions", "labels", "memory_stats",
                          "interleavings", "gate_rows"):
                self.db.execute(f"DELETE FROM {table} WHERE user_id=?", (user_id,))
            if events:
                for table in ("events", "outcomes", "learn_state", "models"):
                    self.db.execute(f"DELETE FROM {table} WHERE user_id=?", (user_id,))
        from . import terms, vecindex
        vecindex.forget(self, user_id)
        terms.INDEX.forget(self, user_id)
        return len(ids)

    def prune(self, retain_days=90.0, keep_labelled=2000, now=None):
        """Delete the request record past its use; returns {table: rows}.

        `requests` and `injections` older than `retain_days` (what each
        request was and what went into it: the per-memory counters in
        `memory_stats` already hold what learning keeps of them); labels and
        impressions by `ledger.prune`, which never touches the newest
        `keep_labelled` labelled requests. Memories, events, outcomes and the
        counters are never pruned. Run once a day from the write queue
        (`MemorySystem.prune`)."""
        from . import ledger

        now = now if now is not None else time.time()
        cutoff = now - float(retain_days) * 86400.0
        out = {"requests": ledger.delete_batched(self.db, "requests", "at < ?", (cutoff,)),
               "injections": ledger.delete_batched(self.db, "injections", "at < ?", (cutoff,))}
        out.update(ledger.prune(self.db, cutoff, keep_labelled, now))
        self.db.execute("INSERT INTO meta (name, value) VALUES ('pruned_at', ?) "
                        "ON CONFLICT(name) DO UPDATE SET value=excluded.value", (int(now),))
        self.db.commit()
        return out

    def pruned_at(self):
        row = self.db.execute("SELECT value FROM meta WHERE name='pruned_at'").fetchone()
        return row[0] if row else 0

    def erase(self, user_id, memory_id):
        """Delete one memory for good: the row, its index entry, its vector,
        its counters, and its words in the event log it came from (replaced
        by "[erased]", so neither `rederive` nor anyone reading the log gets
        them back). `revoke` retires a memory and keeps it; this is for what
        must not be kept at all. Returns True if the memory existed."""
        with self.write_transaction():
            row = self.db.execute("SELECT text FROM memories WHERE id=? AND user_id=?",
                                  (memory_id, user_id)).fetchone()
            if row is None:
                return False
            text = row["text"]
            for event in self.db.execute(
                    "SELECT e.id, e.data FROM evidence ev JOIN events e ON e.id = ev.event_id "
                    "WHERE ev.memory_id=? AND e.user_id=?", (memory_id, user_id)).fetchall():
                data = json.loads(event["data"] or "{}")
                if isinstance(data.get("text"), str) and text in data["text"]:
                    data["text"] = data["text"].replace(text, ERASED)
                    self.db.execute("UPDATE events SET data=? WHERE id=?",
                                    (json.dumps(data), event["id"]))
            self.db.execute("DELETE FROM memories WHERE id=?", (memory_id,))
            self.db.execute("DELETE FROM memory_stats WHERE memory_id=?", (memory_id,))
        return True

    # -- learning record -----------------------------------------------------

    def record_request(self, request_id, episode_id, user_id, query="", vector=None,
                       at=None):
        """Note a request memory was considered for. Idempotent on request_id."""
        dim = 0 if vector is None else int(len(vector))
        blob = None if vector is None else embed.pack(vector)
        self.db.execute(
            "INSERT OR IGNORE INTO requests (request_id, episode_id, user_id, query, "
            "model, dim, vec, at) VALUES (?,?,?,?,?,?,?,?)",
            (request_id, episode_id, user_id, textutil.redact(query or "")[:2000],
             self.embedder.name if vector is not None else "", dim, blob,
             at if at is not None else time.time()))

    def record_injections(self, request_id, episode_id, user_id, memories, at=None):
        """Which memories went into a request, in order. Commits."""
        now = at if at is not None else time.time()
        self.db.executemany(
            "INSERT OR IGNORE INTO injections (request_id, episode_id, user_id, "
            "memory_id, rank, score, cosine, p_help, explore, at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(request_id, episode_id, user_id, m.id, rank, float(m.score or 0.0),
              float(m.cosine or 0.0), m.p_help, 1 if m.explore else 0, now)
             for rank, m in enumerate(memories)])
        self.db.commit()

    def record_outcome(self, user_id, episode_id, result, evidence="", origin="",
                       request_id=None, event_id=None, at=None):
        if result not in ("success", "failure"):
            raise ValueError(f"outcome must be 'success' or 'failure', not {result!r}")
        cursor = self.db.execute(
            "INSERT INTO outcomes (user_id, episode_id, request_id, result, evidence, "
            "origin, event_id, at) VALUES (?,?,?,?,?,?,?,?)",
            (user_id, episode_id, request_id, result, textutil.redact(evidence or "")[:2000],
             origin,
             event_id, at if at is not None else time.time()))
        self.db.commit()
        return cursor.lastrowid

    def episode_of_request(self, user_id, request_id):
        row = self.db.execute(
            "SELECT episode_id FROM requests WHERE user_id=? AND request_id=?",
            (user_id, request_id)).fetchone()
        return row["episode_id"] if row else None

    def injected(self, user_id, request_id):
        """The memories injected into one request, in served order."""
        rows = self.db.execute(
            "SELECT m.* FROM injections i JOIN memories m ON m.id = i.memory_id "
            "WHERE i.user_id=? AND i.request_id=? ORDER BY i.rank",
            (user_id, request_id)).fetchall()
        return [Memory(r) for r in rows]

    def clear_suspect(self, user_id, memory_id, at=None):
        """Kept for callers of the old counting stage: clears the flag, which
        nothing sets any more."""
        cursor = self.db.execute(
            "UPDATE memories SET suspect=0, suspect_cleared_at=? WHERE id=? AND user_id=?",
            (at if at is not None else time.time(), memory_id, user_id))
        self.db.commit()
        return cursor.rowcount > 0

    def suspects(self, user_id):
        rows = self.db.execute(
            "SELECT * FROM memories WHERE user_id=? AND status='live' AND suspect=1 "
            "ORDER BY id", (user_id,)).fetchall()
        return [Memory(r) for r in rows]


class ThreadStores:
    """One `Store` per (thread, database file), opened on first use.

    sqlite3 connections belong to the thread that opened them. The embedder is
    shared rather than per-thread: building one costs ~9.4s and it holds no
    per-connection state. Keyed by ABSOLUTE path.
    """

    def __init__(self, embedder=None, busy_timeout_ms=BUSY_TIMEOUT_MS):
        self.embedder = embedder
        self.busy_timeout_ms = busy_timeout_ms
        self.local = threading.local()

    def get(self, database):
        stores = getattr(self.local, "stores", None)
        if stores is None:
            stores = self.local.stores = {}

        path = os.path.abspath(database)
        store = stores.get(path)
        if store is None:
            store = Store(path, embedder=self.embedder,
                          busy_timeout_ms=self.busy_timeout_ms)
            stores[path] = store
        return store

    def close(self):
        stores = getattr(self.local, "stores", None)
        if not stores:
            return
        for store in stores.values():
            try:
                store.close()
            except Exception:
                pass
        stores.clear()


__all__ = ["Store", "ThreadStores", "Memory", "Cue", "ATTRIBUTIONS", "fold_confidence",
           "decay", "keywords", "split_entity", "BUSY_TIMEOUT_MS"]
