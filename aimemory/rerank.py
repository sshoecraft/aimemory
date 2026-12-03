"""The learned reranker: which candidates make the cut.

The block is rendered oldest-first, so the model never sees rank order inside
it. What a reranker can change is WHICH memories make the cut at
`per_read_max` (or the token budget): it reorders only the top
`per_read_max + rerank_depth` of similarity order (the trust region -- damage
is bounded, and every policy picks among candidates that were logged with
their features, which keeps offline checks valid). Pinned rows stay outside.

Model: a linear score over `features.NAMES`, trained PAIRWISE -- for each
labelled request, every (used memory, unused memory) pair among its
impressions. A pair compares two memories shown for the same request, so
whatever the request itself contributes (a hard task, a vague question)
cancels; the old learner credited whole episodes and learned task difficulty.
Training adds the rendered position as one-hot columns so a bias toward
reading some positions absorbs into them, and serving drops them. A memory
shown only because exploration put it there is weighted by the inverse of its
probability of being shown (capped at 10).

A candidate model is promoted only against SIMILARITY ORDER, on held-out
labelled requests (`cross_check`): it must order held-out (used, unused) pairs
correctly where similarity order gets them wrong clearly more often than the
reverse (`learn.sign_test`, one trial per request), and must not be worse than
the model it replaces. Weights are never updated in place; each promotion is
a new `models` row.

There is no cut-set comparison (used labels over each policy's top cut). A
label exists only for what was shown, which is similarity's top cut plus an
explored memory now and then, so a candidate that brings anything up from
below the cut scores it as unused: the comparison could be won only through
the rare explored memory, and it rejected models with clear held-out wins (21
requests fixed against 7 broken) on 0 wins against 10 losses.
"""

import io
import json
import threading
import time

import numpy as np

from . import features, ledger
from .learn import sign_test

KIND = "reranker"

#: The owner of a model learned from every identity in the database (the
#: "database" rerank scope), in `models` and `learn_state`. Not a valid
#: identity name for a person: identities are app-chosen keys, and no app
#: path writes memories under it.
SHARED = "*"

#: Cap on an inverse-propensity weight, so one explored memory cannot carry a
#: whole retrain.
MAX_IPS = 10.0

#: Decided interleaved requests (one ranking's picks used more than the
#: other's) the ongoing guard needs before it may roll a model back: checked
#: after every label, a two-sigma test on a handful of requests would roll
#: back good models on early noise.
GUARD_MIN_REQUESTS = 20


def owner(scope, identity):
    """Whose model serves `identity` under a rerank scope."""
    return SHARED if scope == "database" else identity

#: Promotions made in this process, per (database, identity). PRAGMA
#: data_version tells a reader about commits from OTHER connections only; a
#: promotion on a connection in this process must be announced here.
GENERATIONS = {}
GENERATION_LOCK = threading.Lock()


def generation(database, user_id):
    return GENERATIONS.get((database, user_id), 0)


def bump_generation(database, user_id):
    with GENERATION_LOCK:
        GENERATIONS[(database, user_id)] = GENERATIONS.get((database, user_id), 0) + 1


class Reranker:
    """A promoted model: standardization plus weights over the features."""

    def __init__(self, mean, std, theta, model_id=None, version=0):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self.theta = np.asarray(theta, dtype=np.float64)
        self.model_id = model_id
        self.version = version

    def score(self, X):
        """Serve-time score: feature columns only, position columns dropped."""
        n = features.N_FEATURES
        X = np.asarray(X, dtype=np.float64)
        if len(X) == 0:
            return np.zeros(0)
        from .vecindex import few_threads
        with few_threads():
            return ((X - self.mean[:n]) / self.std[:n]) @ self.theta[:n]

    def order(self, X):
        """Indices best-first. Ties keep similarity order (stable sort)."""
        return list(np.argsort(-self.score(X), kind="stable"))

    def to_bytes(self):
        buffer = io.BytesIO()
        np.savez(buffer, mean=self.mean, std=self.std, theta=self.theta,
                 feature_version=np.array(features.FEATURE_VERSION),
                 n_features=np.array(features.N_FEATURES))
        return buffer.getvalue()

    @staticmethod
    def from_bytes(blob, model_id=None, version=0):
        data = np.load(io.BytesIO(blob), allow_pickle=False)
        if int(data["feature_version"]) != features.FEATURE_VERSION or \
                int(data["n_features"]) != features.N_FEATURES:
            return None
        return Reranker(data["mean"], data["std"], data["theta"], model_id, version)

    def __repr__(self):
        return f"<Reranker v{self.version} id={self.model_id}>"


# -- training rows ----------------------------------------------------------------

def request_arrays(request):
    """(X, labels, weights, positions, ranks, propensities, injected) for the
    rows of one labelled request whose feature layout is current."""
    rows = [r for r in request["rows"] if r["feature_version"] == features.FEATURE_VERSION
            and r["features"]]
    if not rows:
        return None
    X = np.vstack([features.unpack(r["features"]) for r in rows]).astype(np.float64)
    labels = [r["label"] for r in rows]
    weights = [1.0 if r["weight"] is None else float(r["weight"]) for r in rows]
    positions = [r["shown_pos"] if r["injected"] else None for r in rows]
    ranks = [r["retrieval_rank"] for r in rows]
    props = [max(1e-6, float(r["propensity"] or 1.0)) for r in rows]
    injected = [bool(r["injected"]) for r in rows]
    return X, labels, weights, positions, ranks, props, injected


def pairs_of(arrays):
    """(i, j, weight) for every used i and unused j, each request summing to 1."""
    X, labels, weights, positions, ranks, props, injected = arrays
    used = [i for i, v in enumerate(labels) if v is not None and v >= 0.5]
    unused = [j for j, v in enumerate(labels) if v is not None and v < 0.5]
    out = []
    for i in used:
        for j in unused:
            w = weights[i] * weights[j]
            w *= min(MAX_IPS, 1.0 / props[i]) * min(MAX_IPS, 1.0 / props[j])
            out.append((i, j, w))
    total = sum(w for _, _, w in out)
    if total <= 0:
        return []
    return [(i, j, w / total) for i, j, w in out]


def scaling(requests):
    """Mean and std of every feature over the impressions of these requests."""
    blocks = [a[0] for a in (request_arrays(r) for r in requests) if a is not None]
    if not blocks:
        return np.zeros(features.N_FEATURES), np.ones(features.N_FEATURES)
    X = np.vstack(blocks)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean, std


def design(requests, mean, std):
    """Pair differences over [standardized features | position one-hot]."""
    diffs, weights = [], []
    for request in requests:
        arrays = request_arrays(request)
        if arrays is None:
            continue
        pairs = pairs_of(arrays)
        if not pairs:
            continue
        X, positions = arrays[0], arrays[3]
        Z = np.hstack([(X - mean) / std, features.position_block(positions)])
        for i, j, w in pairs:
            diffs.append(Z[i] - Z[j])
            weights.append(w)
    if not diffs:
        return None, None
    return np.vstack(diffs), np.asarray(weights)


def fit_pairwise(D, w, l2=1.0, iterations=30):
    """Weighted logistic loss on pair differences, no intercept, L2; Newton.

    `w` sums to the number of requests, so `l2` is a prior worth that many
    requests' evidence whatever the data size."""
    d = D.shape[1]
    theta = np.zeros(d)
    for _ in range(iterations):
        z = D @ theta
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        grad = -(D.T @ (w * (1.0 - p))) + l2 * theta
        hess = (D * (w * p * (1.0 - p))[:, None]).T @ D + l2 * np.eye(d)
        step = np.linalg.solve(hess, grad)
        theta -= step
        if float(np.abs(step).max()) < 1e-7:
            break
    return theta


def fit(requests, l2=1.0):
    """A Reranker fitted on `requests`, or None when they hold no pair."""
    mean, std = scaling(requests)
    D, w = design(requests, mean, std)
    if D is None:
        return None
    theta = fit_pairwise(D, w, l2=l2)
    return Reranker(mean, std, theta)


# -- the promotion check -----------------------------------------------------------

def check(candidate, requests, incumbent=None):
    """Held-out comparison of `candidate` with similarity order (and with the
    model in use, when there is one). Returns a dict of counts.

    The unit is the REQUEST: per request, the fraction of its (used, unused)
    pairs each policy orders correctly; a request is "fixed" when the
    candidate gets more of them right than similarity order, "broken" when
    fewer. Counting pairs instead treats the six pairs that share one used
    memory as six independent trials, and random labels then passed the sign
    test (measured: a model fitted to coin flips was promoted)."""
    fixed = broken = 0
    inc_fixed = inc_broken = 0
    n_requests = n_pairs = 0
    for request in requests:
        arrays = request_arrays(request)
        if arrays is None:
            continue
        X, labels, weights, positions, ranks, props, injected = arrays
        pairs = pairs_of(arrays)
        if not pairs:
            continue
        scores = candidate.score(X)
        n_requests += 1
        n_pairs += len(pairs)
        cand = sum(w for i, j, w in pairs if scores[i] > scores[j])
        sim = sum(w for i, j, w in pairs if ranks[i] < ranks[j])
        if cand > sim + 1e-9:
            fixed += 1
        elif sim > cand + 1e-9:
            broken += 1
        if incumbent is not None:
            inc_scores = incumbent.score(X)
            inc = sum(w for i, j, w in pairs if inc_scores[i] > inc_scores[j])
            if cand > inc + 1e-9:
                inc_fixed += 1
            elif inc > cand + 1e-9:
                inc_broken += 1
    return {"requests": n_requests, "pairs": n_pairs, "fixed": fixed, "broken": broken,
            "vs_incumbent_fixed": inc_fixed, "vs_incumbent_broken": inc_broken}


def has_pair(request):
    labels = [r["label"] for r in request["rows"] if r["label"] is not None]
    return any(v >= 0.5 for v in labels) and any(v < 0.5 for v in labels)


def cross_check(requests, l2=1.0, incumbent=None, folds=5):
    """`check` summed over contiguous folds in time: each request is held
    out exactly once, scored by a model fitted on the others.

    A fixed newest-20% holdout leaves too few requests that hold any
    (used, unused) pair when labels are sparse -- one or two at a 1% used
    rate -- and the request-level sign test can then never pass however
    real the signal is."""
    total = {"requests": 0, "pairs": 0, "fixed": 0, "broken": 0, "vs_incumbent_fixed": 0,
             "vs_incumbent_broken": 0, "folds": 0}
    n = len(requests)
    folds = max(2, min(folds, sum(1 for r in requests if has_pair(r))))
    bounds = [round(n * k / folds) for k in range(folds + 1)]
    for k in range(folds):
        held = requests[bounds[k]:bounds[k + 1]]
        train_part = requests[:bounds[k]] + requests[bounds[k + 1]:]
        if not held or not any(has_pair(r) for r in held):
            continue
        model = fit(train_part, l2=l2)
        if model is None:
            continue
        numbers = check(model, held, incumbent=incumbent)
        total["folds"] += 1
        for key, value in numbers.items():
            total[key] += value
    return total


def promotable(numbers, min_labelled, n_labelled):
    """The promotion rule, from `check`'s numbers. Returns (bool, reason)."""
    if n_labelled < min_labelled:
        return False, f"{n_labelled} labelled requests, {min_labelled} needed"
    if not sign_test(numbers["fixed"], numbers["broken"]):
        return False, (f"held-out requests: fixed {numbers['fixed']}, broken "
                       f"{numbers['broken']}, not clear of chance")
    if sign_test(numbers["vs_incumbent_broken"], numbers["vs_incumbent_fixed"]):
        return False, "worse than the model in use"
    return True, "promoted"


# -- persistence -------------------------------------------------------------------

def ensure_columns(db):
    """`models` gained a kind, the feature layout and the check's numbers."""
    present = {r["name"] for r in db.execute("PRAGMA table_info(models)").fetchall()}
    for column, decl in (("kind", "TEXT NOT NULL DEFAULT 'scorer'"),
                         ("feature_version", "INTEGER NOT NULL DEFAULT 0"),
                         ("metrics", "TEXT NOT NULL DEFAULT ''")):
        if column not in present:
            db.execute(f"ALTER TABLE models ADD COLUMN {column} {decl}")


def active_row(db, user_id):
    return db.execute(
        "SELECT * FROM models WHERE user_id=? AND kind=? AND status='active' "
        "ORDER BY version DESC LIMIT 1", (user_id, KIND)).fetchone()


def load_active(db, user_id):
    row = active_row(db, user_id)
    if row is None or not row["weights"]:
        return None
    return Reranker.from_bytes(row["weights"], model_id=row["id"], version=row["version"])


def save(db, user_id, model, status, n_examples, metrics, now):
    version = (db.execute("SELECT MAX(version) AS v FROM models WHERE user_id=?",
                          (user_id,)).fetchone()["v"] or 0) + 1
    if status == "active":
        db.execute("UPDATE models SET status='retired' WHERE user_id=? AND kind=? "
                   "AND status='active'", (user_id, KIND))
    weights = model.to_bytes() if status == "active" else b""
    cursor = db.execute(
        "INSERT INTO models (user_id, stage, version, weights, n_examples, heldout_acc, "
        "baseline_acc, created_at, promoted_at, status, kind, feature_version, metrics) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (user_id, KIND, version, weights, n_examples, None, None, now,
         now if status == "active" else None, status, KIND, features.FEATURE_VERSION,
         json.dumps(metrics, default=str)))
    model.model_id = cursor.lastrowid
    model.version = version
    return cursor.lastrowid


def rollback(db, user_id, now=None):
    """Retire the reranker in use; the previous one (or similarity order)
    serves. Returns the stage now in use."""
    now = now if now is not None else time.time()
    current = active_row(db, user_id)
    if current is None:
        return "similarity"
    db.execute("UPDATE models SET status='rolled_back' WHERE id=?", (current["id"],))
    previous = db.execute(
        "SELECT id FROM models WHERE user_id=? AND kind=? AND status='retired' AND version<? "
        "ORDER BY version DESC LIMIT 1", (user_id, KIND, current["version"])).fetchone()
    if previous is not None:
        db.execute("UPDATE models SET status='active', promoted_at=? WHERE id=?",
                   (now, previous["id"]))
    db.commit()
    return "reranker" if previous is not None else "similarity"


# -- one retrain -------------------------------------------------------------------

def train(db, user_id, window=2000, min_labelled=40, l2=1.0, folds=5, now=None,
          incumbent=None):
    """Cross-check a model on the newest `window` labelled requests
    (`cross_check`), and promote one fitted on all of them if the check
    passes. `user_id` SHARED learns from every identity in the file and
    keeps the model under SHARED. Returns a report; commits."""
    now = now if now is not None else time.time()
    requests = ledger.labelled_requests(db, None if user_id == SHARED else user_id, window)
    n = len(requests)
    report = {"labelled_requests": n, "promoted": False}
    if n < max(5, min_labelled):
        report["reason"] = f"{n} labelled requests, {max(5, min_labelled)} needed"
        ledger.note_retrain(db, user_id, report, now)
        db.commit()
        return report
    final = fit(requests, l2=l2)
    if final is None:
        report["reason"] = "no (used, unused) pair in the labelled requests"
        ledger.note_retrain(db, user_id, report, now)
        db.commit()
        return report
    numbers = cross_check(requests, l2=l2, incumbent=incumbent, folds=folds)
    report["check"] = numbers
    ok, reason = promotable(numbers, min_labelled, n)
    report["reason"] = reason
    if ok:
        save(db, user_id, final, "active", n, {"check": numbers, "l2": l2}, now)
        report["promoted"] = True
        report["model_id"] = final.model_id
        report["weights"] = {name: round(float(v), 4)
                             for name, v in zip(features.NAMES, final.theta)}
    else:
        save(db, user_id, final, "rejected", n, {"check": numbers, "reason": reason}, now)
    ledger.note_retrain(db, user_id, report, now)
    db.commit()
    return report


__all__ = ["Reranker", "fit", "fit_pairwise", "check", "promotable", "train", "load_active",
           "rollback", "ensure_columns", "generation", "bump_generation", "owner", "KIND",
           "SHARED", "GUARD_MIN_REQUESTS", "sign_test"]
