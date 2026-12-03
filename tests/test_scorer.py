"""The reranker's model: gradients, the sign test, the pairwise fit, the
promotion rule, persistence across handles, and the read path's cost."""

import random
import time

import numpy as np
import pytest

from aimemory import Config, MemorySystem, features, rerank
from aimemory.learn import LinearModel, MLPModel, log_loss, sigmoid, sign_test


def numeric_grad(model, Xs, y, w, l2, eps=1e-6):
    grads = []
    for param in model.params():
        g = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = param[i]
            param[i] = old + eps
            up, _ = model.loss_and_grads(Xs, y, w, l2)
            param[i] = old - eps
            down, _ = model.loss_and_grads(Xs, y, w, l2)
            param[i] = old
            g[i] = (up - down) / (2 * eps)
        grads.append(g)
    return grads


@pytest.mark.parametrize("cls", [LinearModel, MLPModel])
def test_backprop_matches_numerical_gradient(cls):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(12, 5))
    y = (rng.random(12) > 0.5).astype(float)
    w = rng.random(12) + 0.5
    model = cls(5) if cls is LinearModel else cls(5, hidden=4, rng=rng)
    if cls is LinearModel:
        model.w[...] = rng.normal(size=5)
    _, analytic = model.loss_and_grads(X, y, w, 0.01)
    numeric = numeric_grad(model, X, y, w, 0.01)
    for a, n in zip(analytic, numeric):
        assert np.allclose(a, n, atol=1e-5), (a, n)


def test_sign_test():
    assert sign_test(30, 5)
    assert not sign_test(10, 8)
    assert not sign_test(0, 0)
    assert log_loss(np.array([0.9]), np.array([1.0])) < log_loss(np.array([0.1]), np.array([1.0]))
    assert abs(float(sigmoid(np.array([0.0]))[0]) - 0.5) < 1e-12


def synthetic(n, rng, planted, shown=8, region=16, noise=0.0):
    """Requests in the ledger's shape: `region` candidates with random
    features; the used one is the shown candidate the planted weights like
    best (with probability 1 - noise)."""
    out = []
    for r in range(n):
        X = rng.normal(size=(region, features.N_FEATURES)).astype(np.float32)
        best = int(np.argmax((X @ planted)[:shown]))
        if noise and rng.random() < noise:
            best = int(rng.integers(shown))
        rows = []
        for i in range(region):
            label = (1.0 if i == best else 0.0) if i < shown else None
            rows.append({"memory_id": i, "retrieval_rank": i, "served_rank": i,
                         "shown_pos": i if i < shown else None, "injected": i < shown,
                         "propensity": 1.0, "explore": False,
                         "feature_version": features.FEATURE_VERSION,
                         "features": features.pack(X[i:i + 1]), "label": label,
                         "weight": None if label is None else 1.0})
        out.append({"request_id": f"r{r}", "at": float(r), "rows": rows})
    return out


def test_the_pairwise_fit_recovers_planted_weights():
    rng = np.random.default_rng(5)
    planted = np.zeros(features.N_FEATURES)
    planted[[0, 3, 12]] = [2.0, -1.5, 1.0]
    model = rerank.fit(synthetic(400, rng, planted), l2=1.0)
    fitted = model.theta[:features.N_FEATURES] / model.std
    cosine = float(fitted @ planted / (np.linalg.norm(fitted) * np.linalg.norm(planted)))
    assert cosine > 0.95, cosine
    # And it picks the planted favourite among all candidates, below the cut too.
    hits = 0
    test = synthetic(200, rng, planted, shown=16)
    for request in test:
        X = np.vstack([features.unpack(r["features"]) for r in request["rows"]])
        hits += int(model.order(X)[0] == int(np.argmax(X @ planted)))
    assert hits / len(test) > 0.8


def test_the_cross_check_passes_signal_and_rejects_noise():
    rng = np.random.default_rng(6)
    planted = np.zeros(features.N_FEATURES)
    planted[[1, 7]] = [1.5, 1.0]
    real = rerank.cross_check(synthetic(120, rng, planted), l2=1.0)
    assert rerank.promotable(real, 40, 120)[0], real
    noise = rerank.cross_check(synthetic(120, rng, planted, noise=1.0), l2=1.0)
    assert not rerank.promotable(noise, 40, 120)[0], noise


def test_an_old_feature_layout_is_never_loaded():
    model = rerank.Reranker(np.zeros(features.N_FEATURES), np.ones(features.N_FEATURES),
                            np.zeros(features.N_FEATURES + features.N_POSITIONS))
    blob = model.to_bytes()
    assert rerank.Reranker.from_bytes(blob) is not None
    import io
    data = dict(np.load(io.BytesIO(blob)))
    data["feature_version"] = np.array(features.FEATURE_VERSION - 1)
    buffer = io.BytesIO()
    np.savez(buffer, **data)
    assert rerank.Reranker.from_bytes(buffer.getvalue()) is None


@pytest.fixture
def served(db_path, embedder):
    config = Config()
    config.use_extractor = False
    config.procedures = False
    config.explore = 0.0
    config.holdback = 0.0
    memory = MemorySystem.open(db_path, identity="served", embedder=embedder,
                               config=config, background=False, rng=random.Random(0))
    yield memory
    memory.close()


def test_the_read_path_stays_fast_with_a_reranker_and_learning_on(served):
    services = ["billing", "search", "auth", "indexer", "gateway", "ledger", "notifier"]
    for i in range(300):
        served.remember(f"Service {services[i % 7]} note {i}: owner team {i % 9}, "
                        f"runbook page {i}, deploy window {i % 24}:00.")
    planted = np.zeros(features.N_FEATURES + features.N_POSITIONS)
    planted[features.INDEX["length_log"]] = 1.0
    model = rerank.Reranker(np.zeros(features.N_FEATURES), np.ones(features.N_FEATURES),
                            planted)
    owner = rerank.owner(served.config.rerank_scope, served.identity)
    rerank.save(served.store.db, owner, model, "active", 1, {}, time.time())
    served.store.db.commit()
    rerank.bump_generation(served.store.database, owner)
    assert served.reranker() is not None
    timings = []
    for i in range(30):
        start = time.perf_counter()
        served.context(f"how do I deploy {services[i % 7]} to production")
        timings.append(time.perf_counter() - start)
    p50 = sorted(timings)[len(timings) // 2]
    assert p50 < 0.15, f"read p50 {p50 * 1000:.1f} ms"
