"""The relevance gate: what every request records for it, the threshold set
from labels alone, promotion only when it would block something, and a
promoted gate that keeps unrelated requests empty while the related ones go
through."""

import random
import time

import numpy as np
import pytest

from aimemory import Config, MemorySystem
from aimemory import gate as gatelib


@pytest.fixture
def loop(db_path, embedder):
    config = Config()
    config.use_extractor = False
    config.procedures = False
    config.explore = 0.0
    config.holdback = 0.0
    config.relevance_floor = 0.0          # the fake embedder's cosines are not bge's
    config.gate = True
    config.gate_min_labelled = 60
    config.learn_retrain_labels = 20
    config.rerank_min_labelled = 20
    memory = MemorySystem.open(db_path, identity="loop", embedder=embedder, config=config,
                               background=False, rng=random.Random(0))
    yield memory
    memory.close()


def test_every_recorded_request_keeps_a_gate_row(loop):
    loop.remember("The staging database is called heron and runs Postgres 15.")
    block = loop.context("what is the staging database called?")
    assert block is not None
    row = loop.store.db.execute("SELECT * FROM gate_rows WHERE request_id=?",
                                (block.request_id,)).fetchone()
    assert row is not None and row["blocked"] == 0 and row["propensity"] == 1.0
    assert len(np.frombuffer(row["features"], dtype=np.float64)) == len(gatelib.FEATURES)
    loop.context("what is the staging database called?", record=False)
    assert loop.store.db.execute("SELECT COUNT(*) FROM gate_rows").fetchone()[0] == 1


def test_the_label_threshold_blocks_at_most_the_budget():
    rng = np.random.default_rng(0)
    scores = rng.random(1000)
    weights = np.ones(1000)
    for budget in (0.01, 0.02, 0.05, 0.2):
        t = gatelib.label_threshold(scores, weights, budget)
        assert (scores < t).mean() <= budget
        assert (scores < t).mean() > budget - 0.01
    # An explored request counts for its inverse propensity.
    weights[scores < 0.1] = 10.0
    t = gatelib.label_threshold(scores, weights, 0.05)
    assert weights[scores < t].sum() / weights.sum() <= 0.05


def test_decide_explores_what_it_blocks():
    gate = gatelib.Gate(np.zeros(len(gatelib.FEATURES)), np.zeros(len(gatelib.FEATURES)),
                        np.ones(len(gatelib.FEATURES)), threshold=0.9)
    x = np.zeros(len(gatelib.FEATURES))
    decisions = [gatelib.decide(gate, x, 0.1, random.Random(i)) for i in range(2000)]
    explored = [d for d in decisions if d[3]]
    assert all(d[2] == 0.1 and not d[0] for d in explored)
    assert 0.07 < len(explored) / len(decisions) < 0.13
    assert gatelib.decide(None, x, 0.1, random.Random(0)) == (False, None, 1.0, False)


def plant(db, rows, user="u"):
    """gate_rows and labels for (features, used) pairs."""
    now = time.time()
    for i, (x, used) in enumerate(rows):
        request = f"r{i}"
        gatelib.record(db, request, user, {"x": x, "p": None, "blocked": False,
                                           "explored": False, "propensity": 1.0,
                                           "gate_id": None}, now + i)
        db.execute("INSERT INTO labels (request_id, user_id, memory_id, source, value, at) "
                   "VALUES (?,?,?,?,?,?)", (request, user, 1, "used", float(used), now + i))
    db.commit()


def features_with(cos1):
    x = np.zeros(len(gatelib.FEATURES))
    x[gatelib.FEATURES.index("cos1")] = cos1
    x[-1] = 1.0
    return x


def test_a_gate_is_promoted_when_labels_separate_and_never_on_noise(loop):
    rng = np.random.default_rng(1)
    db = loop.store.db
    # Used when the best cosine is high; unrelated requests score low.
    rows = []
    for _ in range(300):
        related = rng.random() < 0.5
        cos1 = rng.normal(0.75 if related else 0.45, 0.06)
        rows.append((features_with(cos1), related and rng.random() < 0.9))
    plant(db, rows)
    report = gatelib.train(db, "*", window=2000, min_labelled=100, budget=0.02)
    assert report["promoted"], report
    assert report["blocked_used"] <= 0.04 and report["blocked_unused"] > 0.5
    gate = gatelib.load_active(db, "*")
    assert gate.p(features_with(0.40)) < gate.threshold < gate.p(features_with(0.80))

    db.execute("DELETE FROM gate_rows")
    db.execute("DELETE FROM labels")
    db.execute("DELETE FROM models")
    db.commit()
    noise = [(features_with(rng.normal(0.6, 0.1)), rng.random() < 0.5) for _ in range(300)]
    plant(db, noise)
    report = gatelib.train(db, "*", window=2000, min_labelled=100, budget=0.02)
    assert not report["promoted"], report


def test_a_requests_gate_label_takes_the_apps_feedback_over_the_reply(loop):
    db = loop.store.db
    now = time.time()
    # (reply's label, app's feedback) on one memory -> the request's label.
    cases = [(1.0, 0.0, 0.0), (0.0, 1.0, 1.0), (1.0, None, 1.0), (None, 0.0, 0.0)]
    for i, (reply, feedback, _) in enumerate(cases):
        request = f"r{i}"
        gatelib.record(db, request, "u", {"x": features_with(0.5), "p": None, "blocked": False,
                                          "explored": False, "propensity": 1.0,
                                          "gate_id": None}, now + i)
        for source, value in (("used", reply), ("feedback", feedback)):
            if value is not None:
                db.execute("INSERT INTO labels (request_id, user_id, memory_id, source, value, at) "
                           "VALUES (?,?,?,?,?,?)", (request, "u", 1, source, value, now + i))
    # Another memory the reply read as unused does not change the request.
    db.execute("INSERT INTO labels (request_id, user_id, memory_id, source, value, at) "
               "VALUES (?,?,?,?,?,?)", ("r0", "u", 2, "used", 0.0, now))
    db.commit()
    _, y, _ = gatelib.labelled_rows(db, "u")
    assert list(y) == [want for _, _, want in cases]


def test_a_promoted_gate_keeps_unrelated_requests_empty(loop):
    facts = ["The staging database is called heron and runs Postgres 15.",
             "Production deploys happen on Tuesdays after the change review.",
             "The on-call rotation hands over every Monday at nine.",
             "Our build cache lives on the machine called osprey."]
    for fact in facts:
        loop.remember(fact)
    related = ["what is the staging database called?", "when do production deploys happen?",
               "when does the on-call rotation hand over?", "where does the build cache live?"]
    unrelated = ["what is the capital of Australia?", "write a haiku about the ocean",
                 "how do I reverse a linked list in C?", "explain TCP versus UDP"]
    rng = random.Random(3)
    for n in range(200):
        text = rng.choice(related if n % 2 else unrelated)
        block = loop.context(text)
        if block is None:
            continue
        ids = [m.id for m in block.memories]
        if n % 2:
            target = next(m.id for m in block.memories
                          if any(w in m.text.lower() for w in text.split()[-2:]))
            loop.feedback(block.request_id, used=[target],
                          unused=[i for i in ids if i != target])
        else:
            loop.feedback(block.request_id, used=[], unused=ids)
    assert loop.gate() is not None, loop.store.db.execute(
        "SELECT metrics FROM models WHERE kind='gate'").fetchall()
    loop.config.gate_explore = 0.0
    assert all(loop.context(q, record=False) is None for q in unrelated)
    assert all(loop.context(q, record=False) is not None for q in related)
    assert loop.learning_stats()["gate_version"] is not None


def test_with_the_gate_off_nothing_is_blocked(loop):
    loop.config.gate = False
    assert loop.gate() is None
