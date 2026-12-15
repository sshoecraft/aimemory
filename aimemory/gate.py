"""The relevance gate: whether a request gets relevance memories at all.

The cosine floor (`relevance_floor`) is fixed, and a fixed floor cannot tell
a question this store bears on from one it does not: on LoCoMo 56% of
off-topic probes and 89% of questions about other conversations injected
something. The gate decides per request, from what retrieval found -- the
best cosines, how many cleared the floor, how much of the query's rare
vocabulary the best candidates hold, how much of it the store has never
seen -- the probability that anything injected will be used.

It is learned from the same labels as the reranker: a labelled request is
positive when any injected memory was used. A gate is trained per database
(as the reranker under its "database" scope) once `gate_min_labelled`
requests are labelled, and its threshold is set from labels alone, since a
deployment never sees recall: block below the score under which at most
`gate_budget` of the requests whose reply used something fall, measured on
out-of-fold scores. It is promoted only if, out of fold, it would block a
real share of the requests whose memories went unused.

A request the gate blocks gets no relevance memories (pinned rows still go
in). With probability `gate_explore` it is served anyway and logged with
that propensity: without that a blocked kind of request is never labelled
again, and the gate could never learn it was wrong.

Off by default (`Config.gate`). Fitted offline on LoCoMo (`tools/bench
gate`) it looked nearly free: at a budget of 2% of used requests, off-topic
probes injecting something fell from 56% to 15% at 0.16 points of held-out
block recall. Run end to end (`tools/criterion.sh` with AIMEM_GATE=1) it
cost 0.6-3.1 points of block recall, and a gate learned on LoCoMo carried to
LongMemEval blocked most questions there (3-35 points): its inputs are
cosines, and their scale belongs to the corpus. docs/bench.md has the
numbers.
"""

import io
import json
import math
import time

import numpy as np

from . import features, terms

KIND = "gate"

FEATURES = ["cos1", "cos_gap", "cos_mean5", "above_floor", "overlap_best", "overlap_mean",
            "unknown_frac", "unknown_any", "query_terms", "fts_share", "bias"]

#: Candidates the overlap features look at: what the block could hold.
TOP = 8

#: Folds for the out-of-fold scores the threshold and the check are set on.
FOLDS = 5

#: Cap on an explored request's inverse-propensity weight.
MAX_IPS = 10.0

#: A gate must block at least this share of unused requests out of fold to
#: be worth serving.
MIN_BLOCKED_UNUSED = 0.05


def request_features(store, identity, gathered, floor, top=TOP):
    """The gate's inputs for one request, from the pre-floor candidates
    (`gathered.raw`) and the query's terms against the store."""
    raw = gathered.raw or []
    cosines = sorted((float(m.cosine or 0.0) for m in raw), reverse=True)
    stats = terms.stats_for(store, identity)
    query = features.Query(gathered.query, stats)
    x = dict.fromkeys(FEATURES, 0.0)
    x["bias"] = 1.0
    if cosines:
        x["cos1"] = cosines[0]
        x["cos_gap"] = cosines[0] - (cosines[1] if len(cosines) > 1 else 0.0)
        x["cos_mean5"] = float(np.mean(cosines[:5]))
        x["above_floor"] = sum(1 for c in cosines if c >= floor) / 40.0
    best = sorted(raw, key=lambda m: -(m.cosine or 0.0))[:top]
    if query.terms and query.total > 0 and best:
        overlaps = [sum(query.weights[t] for t in query.terms & terms.content(m.text))
                    / query.total for m in best]
        x["overlap_best"] = max(overlaps)
        x["overlap_mean"] = float(np.mean(overlaps))
        unknown = [t for t in query.terms if stats.df.get(t, 0) == 0]
        x["unknown_frac"] = sum(query.weights[t] for t in unknown) / query.total
        x["unknown_any"] = 1.0 if unknown else 0.0
    x["query_terms"] = math.log1p(len(query.terms)) / 3.0
    if best:
        x["fts_share"] = sum(1 for m in best if m.fts_rank is not None) / len(best)
    return np.array([x[name] for name in FEATURES], dtype=np.float64)


def fit_logistic(X, y, weights=None, l2=1.0, iterations=50):
    """Weighted L2 logistic regression by Newton's method; the bias column
    (last) is not penalized. Returns (weights, mean, std)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    weights = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    mean[-1], std[-1] = 0.0, 1.0
    std[std == 0] = 1.0
    Z = (X - mean) / std
    w = np.zeros(Z.shape[1])
    penalty = np.full(Z.shape[1], l2)
    penalty[-1] = 0.0
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))
        gradient = Z.T @ (weights * (p - y)) + penalty * w
        hessian = (Z * (weights * p * (1 - p))[:, None]).T @ Z + np.diag(penalty) \
            + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(hessian, gradient)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w, mean, std


def predict(model, X):
    w, mean, std = model
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    return 1.0 / (1.0 + np.exp(-np.clip(((X - mean) / std) @ w, -30, 30)))


def label_threshold(positive_scores, positive_weights, budget):
    """Block below the score under which at most `budget` of the (weighted)
    requests whose reply used something fall."""
    scores = np.asarray(positive_scores, dtype=np.float64)
    if scores.size == 0:
        return -np.inf
    weights = np.asarray(positive_weights, dtype=np.float64)
    order = np.argsort(scores)
    cumulative = np.cumsum(weights[order]) / weights.sum()
    # The first positive whose cumulative share passes the budget is kept:
    # blocking strictly below it blocks at most `budget`.
    k = int(np.searchsorted(cumulative, budget, side="right"))
    return float(scores[order][min(k, scores.size - 1)])


class Gate:
    def __init__(self, w, mean, std, threshold, model_id=None, version=0):
        self.model = (np.asarray(w, dtype=np.float64), np.asarray(mean, dtype=np.float64),
                      np.asarray(std, dtype=np.float64))
        self.threshold = float(threshold)
        self.model_id = model_id
        self.version = version

    def p(self, x):
        from .vecindex import few_threads
        with few_threads():
            return float(predict(self.model, x)[0])

    def to_bytes(self):
        buffer = io.BytesIO()
        w, mean, std = self.model
        np.savez(buffer, w=w, mean=mean, std=std, threshold=np.array(self.threshold),
                 features=np.array(FEATURES))
        return buffer.getvalue()

    @staticmethod
    def from_bytes(blob, model_id=None, version=0):
        data = np.load(io.BytesIO(blob), allow_pickle=False)
        if [str(f) for f in data["features"]] != FEATURES:
            return None
        return Gate(data["w"], data["mean"], data["std"], float(data["threshold"]),
                    model_id, version)

    def __repr__(self):
        return f"<Gate v{self.version} id={self.model_id} threshold={self.threshold:.3f}>"


def decide(gate, x, explore, rng):
    """(blocked, p, propensity, explored) for a request with features `x`.
    Without a gate nothing is blocked."""
    if gate is None or x is None:
        return False, None, 1.0, False
    p = gate.p(x)
    if p >= gate.threshold:
        return False, p, 1.0, False
    if explore > 0 and rng.random() < explore:
        return False, p, explore, True
    return True, p, 1.0 - explore, False


# -- the record and training ----------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS gate_rows (
    request_id TEXT    NOT NULL,
    user_id    TEXT    NOT NULL,
    features   BLOB    NOT NULL,
    p          REAL,
    blocked    INTEGER NOT NULL DEFAULT 0,
    explored   INTEGER NOT NULL DEFAULT 0,
    propensity REAL    NOT NULL DEFAULT 1.0,
    gate_id    INTEGER,
    at         REAL    NOT NULL,
    PRIMARY KEY (request_id, user_id)
);
CREATE INDEX IF NOT EXISTS idx_gate_rows_at ON gate_rows(at);
"""


def ensure(db):
    db.executescript(SCHEMA)


def record(db, request_id, user_id, row, at):
    """Store one request's gate row. Does not commit."""
    db.execute(
        "INSERT OR IGNORE INTO gate_rows (request_id, user_id, features, p, blocked, explored, "
        "propensity, gate_id, at) VALUES (?,?,?,?,?,?,?,?,?)",
        (request_id, user_id, np.asarray(row["x"], dtype=np.float64).tobytes(), row["p"],
         1 if row["blocked"] else 0, 1 if row["explored"] else 0, float(row["propensity"]),
         row["gate_id"], at))


def labelled_rows(db, user_id=None, window=2000):
    """(X, y, weights) of the newest labelled, served requests: y is 1 when
    any injected memory was used (the app's feedback wins over the reply's
    reading, as everywhere)."""
    where = "" if user_id is None else "AND g.user_id = ?"
    params = () if user_id is None else (user_id,)
    # One label per memory first -- the app's feedback when it gave one,
    # otherwise the reply's -- then the request is used when any is.
    rows = db.execute(
        "SELECT g.features, g.propensity, "
        "  MAX(CASE WHEN l.value >= 0.5 THEN 1 ELSE 0 END) AS used "
        "FROM gate_rows g JOIN ("
        "  SELECT request_id, user_id, memory_id, "
        "    COALESCE(MAX(CASE WHEN source = 'feedback' THEN value END), "
        "             MAX(CASE WHEN source = 'used' THEN value END)) AS value "
        "  FROM labels WHERE source IN ('used', 'feedback') "
        "  GROUP BY request_id, user_id, memory_id"
        ") l ON l.request_id = g.request_id AND l.user_id = g.user_id "
        f"WHERE g.blocked = 0 {where} "
        "GROUP BY g.request_id, g.user_id ORDER BY MAX(g.at) DESC LIMIT ?",
        params + (window,)).fetchall()
    if not rows:
        return None, None, None
    X = np.vstack([np.frombuffer(r["features"], dtype=np.float64) for r in rows])
    if X.shape[1] != len(FEATURES):
        return None, None, None
    y = np.array([float(r["used"]) for r in rows])
    weights = np.array([min(MAX_IPS, 1.0 / max(1e-6, float(r["propensity"] or 1.0)))
                        for r in rows])
    return X[::-1], y[::-1], weights[::-1]


def out_of_fold(X, y, weights, l2, folds=FOLDS):
    """Each request's score from a model fitted on the other folds
    (contiguous in time)."""
    n = len(y)
    scores = np.full(n, np.nan)
    bounds = [round(n * k / folds) for k in range(folds + 1)]
    for k in range(folds):
        held = np.arange(bounds[k], bounds[k + 1])
        rest = np.setdiff1d(np.arange(n), held)
        if held.size == 0 or len(set(y[rest])) < 2:
            continue
        scores[held] = predict(fit_logistic(X[rest], y[rest], weights[rest], l2), X[held])
    return scores


def train(db, owner, user_id=None, window=2000, min_labelled=200, budget=0.02, l2=1.0,
          now=None):
    """Fit a gate on the newest labelled requests and promote it if, out of
    fold, its label-set threshold blocks at least MIN_BLOCKED_UNUSED of the
    unused requests. Returns a report; commits."""
    now = now if now is not None else time.time()
    X, y, weights = labelled_rows(db, user_id, window)
    report = {"kind": KIND, "promoted": False,
              "labelled_requests": 0 if y is None else int(len(y))}
    if y is None or len(y) < min_labelled:
        report["reason"] = f"{report['labelled_requests']} labelled requests, {min_labelled} needed"
        return report
    if y.min() == y.max():
        report["reason"] = "every labelled request has the same outcome"
        return report
    scores = out_of_fold(X, y, weights, l2)
    known = ~np.isnan(scores)
    positive = known & (y > 0)
    negative = known & (y == 0)
    threshold = label_threshold(scores[positive], weights[positive], budget)
    blocked_used = float(weights[positive & (scores < threshold)].sum()
                         / max(1e-9, weights[positive].sum()))
    blocked_unused = float(weights[negative & (scores < threshold)].sum()
                           / max(1e-9, weights[negative].sum()))
    report.update({"threshold": round(threshold, 4), "blocked_used": round(blocked_used, 4),
                   "blocked_unused": round(blocked_unused, 4)})
    if blocked_unused < MIN_BLOCKED_UNUSED:
        report["reason"] = (f"out of fold it would block {blocked_unused:.1%} of unused "
                            f"requests, {MIN_BLOCKED_UNUSED:.0%} needed")
        return report
    # The served model is fitted on everything; its threshold is the same
    # label quantile over its own scores, so the budget holds in-sample too
    # and the out-of-fold numbers above are what it is judged by.
    model = fit_logistic(X, y, weights, l2)
    fitted = predict(model, X)
    threshold = label_threshold(fitted[y > 0], weights[y > 0], budget)
    gate = Gate(*model, threshold)
    save(db, owner, gate, len(y), report, now)
    report.update({"promoted": True, "model_id": gate.model_id, "served_threshold":
                   round(threshold, 4)})
    return report


def save(db, owner, gate, n_examples, metrics, now):
    version = (db.execute("SELECT MAX(version) AS v FROM models WHERE user_id=? AND kind=?",
                          (owner, KIND)).fetchone()["v"] or 0) + 1
    db.execute("UPDATE models SET status='retired' WHERE user_id=? AND kind=? "
               "AND status='active'", (owner, KIND))
    cursor = db.execute(
        "INSERT INTO models (user_id, stage, version, weights, n_examples, heldout_acc, "
        "baseline_acc, created_at, promoted_at, status, kind, feature_version, metrics) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (owner, KIND, version, gate.to_bytes(), n_examples, None, None, now, now, "active",
         KIND, 0, json.dumps(metrics, default=str)))
    db.commit()
    gate.model_id = cursor.lastrowid
    gate.version = version


def active_row(db, owner):
    return db.execute(
        "SELECT * FROM models WHERE user_id=? AND kind=? AND status='active' "
        "ORDER BY version DESC LIMIT 1", (owner, KIND)).fetchone()


def load_active(db, owner):
    row = active_row(db, owner)
    if row is None or not row["weights"]:
        return None
    return Gate.from_bytes(row["weights"], model_id=row["id"], version=row["version"])


__all__ = ["Gate", "FEATURES", "request_features", "fit_logistic", "predict", "decide",
           "train", "load_active", "active_row", "label_threshold", "KIND"]
