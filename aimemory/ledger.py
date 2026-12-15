"""The learning record: what was shown, what was labelled, running counts.

Four tables, all written by code:

    impressions   per request, the top of similarity order the policy chose
                  from: each candidate's ranks, whether it was injected and
                  where it was rendered, the probability it had of being
                  shown, and its feature row exactly as served. Immutable.
    labels        per (request, memory), whether it was used: read off the
                  reply by `used.detect`, or given by the app (`feedback`).
    memory_stats  per memory, decayed counts of being shown, labelled, used
                  and missed. Updated by increment, never recomputed: the old
                  learner rescanned every outcome after every outcome (0.66 s
                  at 2k outcomes, 18 s at 40k).
    learn_state   per identity, totals and the retrain counter.

Training reads `labels JOIN impressions` and nothing else, so a training row
is the row that was served.
"""

import json
import time

from .store import decay

SCHEMA = """
CREATE TABLE IF NOT EXISTS impressions (
    request_id      TEXT    NOT NULL,
    user_id         TEXT    NOT NULL,
    memory_id       INTEGER NOT NULL,
    retrieval_rank  INTEGER NOT NULL,
    served_rank     INTEGER NOT NULL,
    shown_pos       INTEGER,
    injected        INTEGER NOT NULL DEFAULT 0,
    withheld        INTEGER NOT NULL DEFAULT 0,
    propensity      REAL    NOT NULL DEFAULT 1.0,
    explore         INTEGER NOT NULL DEFAULT 0,
    policy_id       INTEGER,
    feature_version INTEGER NOT NULL,
    features        BLOB,
    at              REAL    NOT NULL,
    PRIMARY KEY (request_id, memory_id)
);
CREATE INDEX IF NOT EXISTS idx_impressions_user ON impressions(user_id, at);

CREATE TABLE IF NOT EXISTS labels (
    request_id TEXT    NOT NULL,
    user_id    TEXT    NOT NULL,
    memory_id  INTEGER NOT NULL,
    source     TEXT    NOT NULL,
    value      REAL    NOT NULL,
    weight     REAL    NOT NULL DEFAULT 1.0,
    n_matched  INTEGER NOT NULL DEFAULT 0,
    coverage   REAL    NOT NULL DEFAULT 0,
    at         REAL    NOT NULL,
    PRIMARY KEY (request_id, memory_id, source)
);
CREATE INDEX IF NOT EXISTS idx_labels_user ON labels(user_id, at);
CREATE INDEX IF NOT EXISTS idx_labels_request ON labels(request_id);

CREATE TABLE IF NOT EXISTS memory_stats (
    memory_id  INTEGER PRIMARY KEY,
    user_id    TEXT NOT NULL,
    shown      REAL NOT NULL DEFAULT 0,
    labelled   REAL NOT NULL DEFAULT 0,
    used       REAL NOT NULL DEFAULT 0,
    missed     REAL NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_stats_user ON memory_stats(user_id);

CREATE TABLE IF NOT EXISTS interleavings (
    request_id      TEXT    NOT NULL,
    user_id         TEXT    NOT NULL,
    owner           TEXT    NOT NULL,
    policy_id       INTEGER NOT NULL,
    policy_used     REAL    NOT NULL DEFAULT 0,
    similarity_used REAL    NOT NULL DEFAULT 0,
    at              REAL    NOT NULL,
    PRIMARY KEY (request_id, user_id)
);
CREATE INDEX IF NOT EXISTS idx_interleavings_policy ON interleavings(policy_id);

CREATE TABLE IF NOT EXISTS learn_state (
    user_id           TEXT PRIMARY KEY,
    labelled_requests INTEGER NOT NULL DEFAULT 0,
    labelled          REAL    NOT NULL DEFAULT 0,
    used              REAL    NOT NULL DEFAULT 0,
    since_retrain     INTEGER NOT NULL DEFAULT 0,
    retrains          INTEGER NOT NULL DEFAULT 0,
    last_retrain_at   REAL,
    last_report       TEXT    NOT NULL DEFAULT ''
);
"""

#: The identity's used rate before it has any labels: a guess that keeps the
#: smoothed per-memory rate finite and is replaced by the real rate quickly.
DEFAULT_PRIOR = 0.25


def ensure(db):
    db.executescript(SCHEMA)
    present = {r[1] for r in db.execute("PRAGMA table_info(impressions)").fetchall()}
    if "team" not in present:
        # Which ranking drafted the memory on an interleaved request
        # ('policy' | 'similarity'); NULL on every other request.
        db.execute("ALTER TABLE impressions ADD COLUMN team TEXT")


def record_impressions(db, request_id, user_id, rows, at):
    """`rows`: dicts with memory_id, retrieval_rank, served_rank, shown_pos,
    injected, withheld, propensity, explore, policy_id, feature_version,
    features (bytes), and optionally team. Does not commit."""
    db.executemany(
        "INSERT OR IGNORE INTO impressions (request_id, user_id, memory_id, retrieval_rank, "
        "served_rank, shown_pos, injected, withheld, propensity, explore, policy_id, "
        "feature_version, features, at, team) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [(request_id, user_id, r["memory_id"], r["retrieval_rank"], r["served_rank"],
          r["shown_pos"], 1 if r["injected"] else 0, 1 if r["withheld"] else 0,
          float(r["propensity"]), 1 if r["explore"] else 0, r["policy_id"],
          r["feature_version"], r["features"], at, r.get("team")) for r in rows])


def score_interleaving(db, user_id, request_id, owner, at):
    """For an interleaved request, credit each ranking with the used labels
    on the memories it drafted, and keep the result (recomputed when more
    labels arrive, so a request counts once). Returns the policy id it
    compared, or None for a request that was not interleaved. Does not
    commit."""
    rows = db.execute(
        "SELECT memory_id, team, policy_id FROM impressions WHERE request_id=? AND user_id=? "
        "AND injected=1 AND team IS NOT NULL", (request_id, user_id)).fetchall()
    if not rows or rows[0]["policy_id"] is None:
        return None
    labels = {}
    for row in db.execute(
            "SELECT memory_id, value, source FROM labels WHERE request_id=? AND user_id=? "
            "AND source IN ('used', 'feedback') ORDER BY source = 'feedback'",
            (request_id, user_id)).fetchall():
        labels[row["memory_id"]] = row["value"]      # the app's word, read last, wins
    credit = {"policy": 0.0, "similarity": 0.0}
    for row in rows:
        credit[row["team"]] += float(labels.get(row["memory_id"]) or 0.0)
    db.execute(
        "INSERT INTO interleavings (request_id, user_id, owner, policy_id, policy_used, "
        "similarity_used, at) VALUES (?,?,?,?,?,?,?) ON CONFLICT(request_id, user_id) DO "
        "UPDATE SET policy_used=excluded.policy_used, similarity_used=excluded.similarity_used",
        (request_id, user_id, owner, rows[0]["policy_id"], credit["policy"],
         credit["similarity"], at))
    return rows[0]["policy_id"]


def guard_counts(db, policy_id):
    """(requests the policy's picks won, requests similarity's picks won) on
    the interleaved requests that compared this policy."""
    row = db.execute(
        "SELECT SUM(policy_used > similarity_used) AS wins, "
        "SUM(similarity_used > policy_used) AS losses FROM interleavings WHERE policy_id=?",
        (policy_id,)).fetchone()
    return int(row["wins"] or 0), int(row["losses"] or 0)


def bump(db, user_id, memory_id, at, half_life_days, shown=0.0, labelled=0.0, used=0.0,
         missed=0.0):
    """x = x * decay(dt) + v for every counter of one memory. Does not commit."""
    row = db.execute("SELECT shown, labelled, used, missed, updated_at FROM memory_stats "
                     "WHERE memory_id=?", (memory_id,)).fetchone()
    if row is None:
        db.execute("INSERT INTO memory_stats (memory_id, user_id, shown, labelled, used, "
                   "missed, updated_at) VALUES (?,?,?,?,?,?,?)",
                   (memory_id, user_id, shown, labelled, used, missed, at))
        return
    factor = decay(at - row["updated_at"], half_life_days)
    db.execute("UPDATE memory_stats SET shown=?, labelled=?, used=?, missed=?, updated_at=? "
               "WHERE memory_id=?",
               (row["shown"] * factor + shown, row["labelled"] * factor + labelled,
                row["used"] * factor + used, row["missed"] * factor + missed,
                max(at, row["updated_at"]), memory_id))


def stats_for(db, memory_ids, now, half_life_days):
    """{memory_id: (shown, labelled, used, missed)}, decayed to `now`."""
    if not memory_ids:
        return {}
    out = {}
    ids = list(memory_ids)
    for start in range(0, len(ids), 500):
        chunk = ids[start:start + 500]
        marks = ",".join("?" for _ in chunk)
        for row in db.execute(f"SELECT * FROM memory_stats WHERE memory_id IN ({marks})",
                              chunk).fetchall():
            factor = decay(now - row["updated_at"], half_life_days)
            out[row["memory_id"]] = (row["shown"] * factor, row["labelled"] * factor,
                                     row["used"] * factor, row["missed"] * factor)
    return out


def state(db, user_id):
    row = db.execute("SELECT * FROM learn_state WHERE user_id=?", (user_id,)).fetchone()
    if row is None:
        return {"user_id": user_id, "labelled_requests": 0, "labelled": 0.0, "used": 0.0,
                "since_retrain": 0, "retrains": 0, "last_retrain_at": None,
                "last_report": ""}
    return dict(row)


def prior(db, user_id):
    """The identity's used rate: what a memory with no labels is assumed to
    have, smoothed toward."""
    st = state(db, user_id)
    if st["labelled"] < 10:
        return DEFAULT_PRIOR
    return max(0.01, min(0.99, st["used"] / st["labelled"]))


def add_labels(db, user_id, request_id, labels, source, at, half_life_days, also=None):
    """Insert labels (objects with memory_id, value, weight, n_matched,
    coverage; value None = abstain, skipped) and update the counters.
    `also` names a second learn_state row to count the request in (the
    deployment's, when one reranker serves every identity in the file).
    Returns how many were stored. Does not commit."""
    stored = 0
    used_total = 0.0
    for label in labels:
        if label.value is None:
            continue
        cursor = db.execute(
            "INSERT OR IGNORE INTO labels (request_id, user_id, memory_id, source, value, "
            "weight, n_matched, coverage, at) VALUES (?,?,?,?,?,?,?,?,?)",
            (request_id, user_id, label.memory_id, source, float(label.value),
             float(label.weight), int(label.n_matched), float(label.coverage), at))
        if cursor.rowcount == 0:
            continue
        stored += 1
        value = float(label.value)
        if source == "missed":
            bump(db, user_id, label.memory_id, at, half_life_days, missed=value)
            continue
        used_total += value
        bump(db, user_id, label.memory_id, at, half_life_days, labelled=1.0, used=value)
    if stored and source != "missed":
        for key in (user_id,) if also is None or also == user_id else (user_id, also):
            db.execute(
                "INSERT INTO learn_state (user_id, labelled_requests, labelled, used, "
                "since_retrain) VALUES (?,1,?,?,1) ON CONFLICT(user_id) DO UPDATE SET "
                "labelled_requests=labelled_requests+1, labelled=labelled+excluded.labelled, "
                "used=used+excluded.used, since_retrain=since_retrain+1",
                (key, float(stored), used_total))
    return stored


def note_retrain(db, user_id, report, at):
    db.execute(
        "INSERT INTO learn_state (user_id, since_retrain, retrains, last_retrain_at, last_report) "
        "VALUES (?,0,1,?,?) ON CONFLICT(user_id) DO UPDATE SET since_retrain=0, "
        "retrains=retrains+1, last_retrain_at=excluded.last_retrain_at, "
        "last_report=excluded.last_report",
        (user_id, at, json.dumps(report, default=str)[:20000]))


def labelled_requests(db, user_id, limit, sources=("used", "feedback")):
    """The newest `limit` labelled requests, oldest first: for each, its
    impressions (with features) and the labels on them. `user_id` None reads
    every identity in the file (the deployment's reranker learns from all).

    A request is (identity, request id): an app may reuse one request id for
    two identities, and their rows must not merge into one request.

    Returns a list of dicts: user_id, request_id, at, rows (list of dicts
    with memory_id, retrieval_rank, served_rank, shown_pos, injected,
    propensity, explore, features, label (None if unlabelled), weight).
    """
    marks = ",".join("?" for _ in sources)
    who = "" if user_id is None else "user_id=? AND "
    heads = db.execute(
        f"SELECT user_id, request_id, MIN(at) AS at FROM labels WHERE {who}"
        f"source IN ({marks}) GROUP BY user_id, request_id ORDER BY at DESC LIMIT ?",
        (*(() if user_id is None else (user_id,)), *sources, int(limit))).fetchall()
    out = []
    for head in reversed(heads):
        labels = {}
        for row in db.execute(
                f"SELECT memory_id, value, weight FROM labels WHERE request_id=? AND user_id=? "
                f"AND source IN ({marks}) ORDER BY source = 'feedback'",
                (head["request_id"], head["user_id"], *sources)).fetchall():
            # Two sources on one memory (the app said so, and the reply showed
            # it): the app's word, read last, wins -- whichever was written
            # first.
            labels[row["memory_id"]] = (row["value"], row["weight"])
        rows = []
        for imp in db.execute(
                "SELECT memory_id, retrieval_rank, served_rank, shown_pos, injected, "
                "propensity, explore, feature_version, features FROM impressions "
                "WHERE request_id=? AND user_id=? ORDER BY retrieval_rank",
                (head["request_id"], head["user_id"])).fetchall():
            value, weight = labels.get(imp["memory_id"], (None, None))
            rows.append({"memory_id": imp["memory_id"], "retrieval_rank": imp["retrieval_rank"],
                         "served_rank": imp["served_rank"], "shown_pos": imp["shown_pos"],
                         "injected": bool(imp["injected"]), "propensity": imp["propensity"],
                         "explore": bool(imp["explore"]),
                         "feature_version": imp["feature_version"],
                         "features": imp["features"], "label": value, "weight": weight})
        out.append({"user_id": head["user_id"], "request_id": head["request_id"],
                    "at": head["at"], "rows": rows})
    return out


#: An impression whose request was never labelled within this many days
#: never will be (a reply is read seconds after it is written, and an app's
#: feedback comes when it knows), and nothing trains on it.
UNLABELLED_DAYS = 7.0

#: Rows deleted per transaction, so pruning never holds the write lock long.
PRUNE_BATCH = 5000


def delete_batched(db, table, where, params):
    """DELETE FROM table WHERE ..., PRUNE_BATCH rows per commit. Returns the count."""
    total = 0
    while True:
        cursor = db.execute(
            f"DELETE FROM {table} WHERE rowid IN (SELECT rowid FROM {table} WHERE {where} "
            f"LIMIT {PRUNE_BATCH})", params)
        db.commit()
        total += cursor.rowcount
        if cursor.rowcount < PRUNE_BATCH:
            return total


def prune(db, cutoff, keep_labelled, now):
    """Delete labels and impressions past their use; returns {table: rows}.

    Labels older than `cutoff` go, except the newest `keep_labelled` labelled
    requests in the file -- what a retrain reads (`learn_window`) is never
    pruned. Impressions go once their request has no label (left) and is
    older than UNLABELLED_DAYS. Interleavings stay: one small row per
    interleaved request, and the guard's evidence on the serving model."""
    row = db.execute(
        "SELECT MIN(at) AS at FROM (SELECT MIN(at) AS at FROM labels "
        "GROUP BY user_id, request_id ORDER BY at DESC LIMIT ?)", (int(keep_labelled),)).fetchone()
    labels_cutoff = min(cutoff, row["at"]) if row["at"] is not None else cutoff
    out = {"labels": delete_batched(db, "labels", "at < ?", (labels_cutoff,))}
    stale = now - UNLABELLED_DAYS * 86400.0
    users = [r["user_id"] for r in db.execute("SELECT DISTINCT user_id FROM impressions")]
    out["impressions"] = sum(delete_batched(
        db, "impressions",
        "user_id = ? AND at < ? AND NOT EXISTS (SELECT 1 FROM labels l WHERE "
        "l.request_id = impressions.request_id AND l.user_id = impressions.user_id)",
        (user, stale)) for user in users)
    # The relevance gate's rows follow the same rule: kept while labelled.
    gate_users = [r["user_id"] for r in db.execute("SELECT DISTINCT user_id FROM gate_rows")]
    out["gate_rows"] = sum(delete_batched(
        db, "gate_rows",
        "user_id = ? AND at < ? AND NOT EXISTS (SELECT 1 FROM labels l WHERE "
        "l.request_id = gate_rows.request_id AND l.user_id = gate_rows.user_id)",
        (user, stale)) for user in gate_users)
    return out


def injected_memories(db, request_id):
    """Memory ids injected into one request, from its impressions."""
    return [r["memory_id"] for r in db.execute(
        "SELECT memory_id FROM impressions WHERE request_id=? AND injected=1 "
        "ORDER BY served_rank", (request_id,)).fetchall()]


__all__ = ["ensure", "record_impressions", "bump", "stats_for", "state", "prior",
           "add_labels", "note_retrain", "labelled_requests", "injected_memories",
           "score_interleaving", "guard_counts"]
