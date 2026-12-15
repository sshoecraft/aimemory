"""The learning loop end to end: what a request records, labels from feedback
and from the reply, counters kept by increment, and a reranker that is
promoted only when it beats similarity order -- and then changes the block."""

import random
import time

import pytest

from aimemory import Config, MemorySystem, features, ledger


@pytest.fixture
def loop(db_path):
    config = Config()
    config.use_extractor = False
    config.procedures = False
    config.explore = 0.0
    config.holdback = 0.0
    config.half_life_days = 1e9            # nothing decays inside a test
    memory = MemorySystem.open(db_path, identity="loop", with_embedder=False,
                               config=config, background=False, rng=random.Random(0))
    yield memory
    memory.close()


def project_notes(memory, n_useful=6, n_other=26):
    """Memories that all match "project rollout status" about equally; the
    useful ones are the decisions."""
    useful, other = [], []
    for i in range(n_useful):
        useful.append(memory.remember(
            f"Decision {i}: the project rollout status moves to phase {i} after review.",
            kind="decision").id)
    for i in range(n_other):
        other.append(memory.remember(
            f"Note {i}: someone mentioned the project rollout status in passing, topic {i}.",
            kind="utterance").id)
    return set(useful), set(other)


def test_a_request_records_its_trust_region_with_features(loop):
    project_notes(loop)
    block = loop.context("project rollout status")
    assert block is not None and block.request_id
    rows = loop.store.db.execute(
        "SELECT * FROM impressions WHERE request_id=? ORDER BY retrieval_rank",
        (block.request_id,)).fetchall()
    assert len(rows) == min(32, loop.per_read_max + loop.config.rerank_depth)
    assert all(len(r["features"]) == 4 * features.N_FEATURES for r in rows)
    injected = [r for r in rows if r["injected"]]
    assert {r["memory_id"] for r in injected} == {m.id for m in block.memories}
    assert sorted(r["shown_pos"] for r in injected) == list(range(len(block.memories)))
    stats = ledger.stats_for(loop.store.db, [m.id for m in block.memories], time.time(), 1e9)
    # Approximate: even a 1e9-day half-life decays a counter below 1.0 in
    # float64 once a few milliseconds pass between the write and this read.
    assert all(stats[m.id][0] == pytest.approx(1.0) for m in block.memories)


def test_record_false_writes_nothing(loop):
    project_notes(loop)
    assert loop.context("project rollout status", record=False) is not None
    for table in ("impressions", "requests", "injections", "memory_stats"):
        assert loop.store.db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


def test_mentions_keeps_only_memories_naming_the_thing_and_records_only_them(loop):
    laes = loop.remember("Closed a long of 360 LAES, realized -151.23 USD.", kind="event").id
    ehgo = loop.remember("Closed a long of 320 EHGO, realized -220.83 USD.", kind="event").id
    plaes = loop.remember("Closed a long of 100 PLAES, realized +12.00 USD.", kind="event").id
    owner = loop.remember("Owner said: a closed long that lost twice means stop for the day.",
                          kind="utterance").id
    block = loop.context("closed long realized", mentions=["laes"],
                         mention_exempt_kinds=("utterance",))
    shown = {m.id for m in block.memories}
    assert laes in shown and owner in shown
    assert ehgo not in shown and plaes not in shown
    recorded = {r["memory_id"] for r in loop.store.db.execute(
        "SELECT memory_id FROM impressions WHERE request_id=?", (block.request_id,))}
    assert recorded == shown
    # Without the filter the other tickers come back.
    assert ehgo in {m.id for m in loop.context("closed long realized", record=False).memories}


def test_feedback_labels_only_what_was_shown_and_counts_it(loop):
    useful, other = project_notes(loop)
    block = loop.context("project rollout status")
    shown = [m.id for m in block.memories]
    never_shown = next(iter(set(useful | other) - set(shown)))
    loop.feedback(block.request_id, used=[shown[0], never_shown], unused=shown[1:])
    labels = loop.store.db.execute("SELECT memory_id, value FROM labels").fetchall()
    assert {r["memory_id"]: r["value"] for r in labels} == \
        {shown[0]: 1.0, **{m: 0.0 for m in shown[1:]}}
    state = ledger.state(loop.store.db, loop.identity)
    assert state["labelled_requests"] == 1 and state["used"] == 1.0
    stats = ledger.stats_for(loop.store.db, shown, time.time(), 1e9)
    assert stats[shown[0]][1:3] == pytest.approx((1.0, 1.0))


@pytest.mark.parametrize("feedback_first", [True, False])
def test_the_apps_feedback_wins_over_the_replys_label_whichever_came_first(loop, feedback_first):
    project_notes(loop)
    block = loop.context("project rollout status")
    shown = [m.id for m in block.memories]
    db = loop.store.db

    def reply_label():
        # What the reply reader stores: source 'used'.
        db.execute("INSERT INTO labels (request_id, user_id, memory_id, source, value, at) "
                   "VALUES (?,?,?,?,?,?)", (block.request_id, loop.identity, shown[0], "used",
                                            1.0, time.time()))
        db.commit()

    if not feedback_first:
        reply_label()
    loop.feedback(block.request_id, used=[], unused=[shown[0]])
    if feedback_first:
        reply_label()
    (request,) = ledger.labelled_requests(db, loop.identity, 10)
    label = {r["memory_id"]: r["label"] for r in request["rows"]}[shown[0]]
    assert label == 0.0


def test_counters_kept_by_increment_equal_a_full_recount(loop):
    project_notes(loop)
    rng = random.Random(3)
    for n in range(30):
        block = loop.context(rng.choice(["project rollout status", "rollout phase review",
                                         "status of the project"]))
        if block is None:
            continue
        ids = [m.id for m in block.memories]
        picked = rng.sample(ids, k=min(2, len(ids)))
        loop.feedback(block.request_id, used=picked,
                      unused=[m for m in ids if m not in picked])
    db = loop.store.db
    recount = {}
    for row in db.execute("SELECT memory_id, COUNT(*) AS n FROM injections "
                          "GROUP BY memory_id").fetchall():
        recount[row["memory_id"]] = [float(row["n"]), 0.0, 0.0]
    for row in db.execute("SELECT memory_id, COUNT(*) AS n, SUM(value) AS u FROM labels "
                          "GROUP BY memory_id").fetchall():
        recount.setdefault(row["memory_id"], [0.0, 0.0, 0.0])
        recount[row["memory_id"]][1:] = [float(row["n"]), float(row["u"])]
    kept = ledger.stats_for(db, list(recount), time.time(), 1e9)
    for memory_id, (shown, labelled, used_count) in recount.items():
        assert kept[memory_id][:3] == pytest.approx((shown, labelled, used_count))


def test_reply_is_read_for_labels_and_never_stored(loop):
    deploy = loop.remember("Production deploys use the blue-green script on bastion-7.").id
    loop.remember("The cafeteria serves lasagna with ricotta every Thursday.")
    for i in range(40):
        loop.remember(f"Unrelated chatter number {i} about weekend plans and weather.")
    block = loop.context("how do production deploys work")
    assert deploy in [m.id for m in block.memories]
    reply = "Use the blue-green script on bastion-7 and watch the health checks."
    loop.reply(block.request_id, reply, present="how do production deploys work")
    labels = {r["memory_id"]: r["value"] for r in loop.store.db.execute(
        "SELECT memory_id, value FROM labels WHERE source='used'").fetchall()}
    assert labels.get(deploy) == 1.0
    dump = "\n".join(str(row) for table in ("labels", "impressions", "requests", "events")
                     for row in loop.store.db.execute(f"SELECT * FROM {table}").fetchall())
    assert "health checks" not in dump


def test_an_outcome_is_not_a_label(loop):
    project_notes(loop)
    block = loop.context("project rollout status", episode="ep1")
    loop.outcome("ep1", "failure")
    assert loop.store.db.execute("SELECT COUNT(*) FROM labels").fetchone()[0] == 0
    assert block is not None


def learn_decisions(memory, useful, requests, rng):
    """Feedback that says the decisions are the useful rows."""
    for n in range(requests):
        block = memory.context(rng.choice(["project rollout status",
                                           "where is the project rollout",
                                           "rollout status of the project"]))
        if block is None:
            continue
        ids = [m.id for m in block.memories]
        memory.feedback(block.request_id, used=[m for m in ids if m in useful],
                        unused=[m for m in ids if m not in useful])


def test_a_reranker_is_promoted_when_it_beats_similarity_and_changes_the_block(loop):
    useful, other = project_notes(loop)
    loop.config.explore = 0.5
    before = loop.context("project rollout status", record=False)
    shown_before = len(useful & {m.id for m in before.memories})
    assert loop.learning_stats()["stage"] == "similarity"
    learn_decisions(loop, useful, 160, random.Random(7))
    stats = loop.learning_stats()
    assert stats["stage"] == "reranker", stats
    assert stats["promotions"] >= 1
    after = loop.context("project rollout status", record=False)
    shown_after = len(useful & {m.id for m in after.memories})
    assert shown_after == len(useful) > shown_before


def test_labels_that_carry_no_signal_never_promote(loop):
    useful, other = project_notes(loop)
    loop.config.explore = 0.5
    rng = random.Random(11)
    for n in range(160):
        block = loop.context("project rollout status")
        ids = [m.id for m in block.memories]
        picked = [m for m in ids if rng.random() < 0.25]
        loop.feedback(block.request_id, used=picked, unused=[m for m in ids if m not in picked])
    stats = loop.learning_stats()
    assert stats["retrains"] >= 3
    assert stats["stage"] == "similarity" and stats["promotions"] == 0


def test_rollback_returns_to_similarity_order(loop):
    useful, _ = project_notes(loop)
    loop.config.explore = 0.5
    learn_decisions(loop, useful, 160, random.Random(7))
    assert loop.learning_stats()["stage"] == "reranker"
    assert loop.rollback_model() in ("similarity", "reranker")
    while loop.learning_stats()["stage"] == "reranker":
        loop.rollback_model()
    assert loop.reranker() is None


def test_learning_stats_keys_never_change(loop):
    empty = set(loop.learning_stats())
    useful, _ = project_notes(loop)
    loop.config.explore = 0.5
    learn_decisions(loop, useful, 60, random.Random(1))
    assert set(loop.learning_stats()) == empty
    loop.config.learn = False
    assert set(loop.learning_stats()) == empty
    assert loop.learning_stats()["stage"] == "off"


def test_exploration_draws_below_the_cut_and_logs_propensity(loop):
    project_notes(loop)
    loop.config.explore = 1.0
    block = loop.context("project rollout status")
    rows = {r["memory_id"]: r for r in loop.store.db.execute(
        "SELECT * FROM impressions WHERE request_id=?", (block.request_id,)).fetchall()}
    explored = [r for r in rows.values() if r["explore"]]
    assert len(explored) == 1
    pick = explored[0]
    region = len(rows)
    assert loop.per_read_max <= pick["retrieval_rank"] < region
    assert pick["injected"] == 1
    eligible = region - loop.per_read_max
    assert pick["propensity"] == pytest.approx(1.0 / eligible)
    swapped = [r for r in rows.values() if r["propensity"] == 0.0]
    assert len(swapped) == 1 and swapped[0]["injected"] == 0


def test_a_promotion_reaches_another_handle_on_the_same_file(loop):
    useful, _ = project_notes(loop)
    other = loop.for_thread()
    assert other.reranker() is None
    loop.config.explore = 0.5
    learn_decisions(loop, useful, 160, random.Random(7))
    assert loop.reranker() is not None
    assert other.reranker() is not None
    other.store.close()


def test_one_reranker_learns_from_every_identity_in_the_file(loop):
    """The "database" scope: labels from two identities train one model, and
    it serves a third identity that has given no labels at all."""
    assert loop.config.rerank_scope == "database"
    loop.config.explore = 0.5
    second = loop.for_identity("second")
    third = loop.for_identity("third")
    useful_a, _ = project_notes(loop)
    useful_b, _ = project_notes(second)
    useful_c, _ = project_notes(third)
    before = third.context("project rollout status", record=False)
    shown_before = len(useful_c & {m.id for m in before.memories})
    rng = random.Random(7)
    for n in range(80):
        learn_decisions(loop, useful_a, 1, rng)
        learn_decisions(second, useful_b, 1, rng)
    stats = third.learning_stats()
    assert stats["stage"] == "reranker", stats
    assert stats["labelled_requests"] == 0 and stats["trained_on"] >= 150
    after = third.context("project rollout status", record=False)
    assert len(useful_c & {m.id for m in after.memories}) == len(useful_c) > shown_before


def test_identity_scope_keeps_each_identity_to_its_own_model(loop):
    loop.config.rerank_scope = "identity"
    loop.config.explore = 0.5
    other = loop.for_identity("other")
    useful, _ = project_notes(loop)
    project_notes(other)
    learn_decisions(loop, useful, 160, random.Random(7))
    assert loop.learning_stats()["stage"] == "reranker"
    assert other.learning_stats()["stage"] == "similarity"
    assert other.reranker() is None


def test_one_request_id_in_two_identities_stays_two_requests(loop):
    """An app may reuse a request id across identities; training must not
    merge their impressions and labels into one request."""
    other = loop.for_identity("other")
    project_notes(loop)
    project_notes(other)
    mine = loop.context("project rollout status", request_id="r1")
    theirs = other.context("project rollout status", request_id="r1")
    loop.feedback("r1", used=[mine.memories[0].id], unused=[m.id for m in mine.memories[1:]])
    other.feedback("r1", used=[theirs.memories[0].id],
                   unused=[m.id for m in theirs.memories[1:]])
    requests = ledger.labelled_requests(loop.store.db, None, 10)
    assert sorted(r["user_id"] for r in requests) == ["loop", "other"]
    for request in requests:
        handle = loop if request["user_id"] == "loop" else other
        owned = {m.id for m in handle.all()}
        assert {row["memory_id"] for row in request["rows"]} <= owned
        assert sum(1 for row in request["rows"] if row["label"] == 1.0) == 1


def plant(memory, weights):
    """Promote a hand-made reranker: `weights` maps feature name -> weight."""
    import numpy as np
    from aimemory import rerank
    theta = np.zeros(features.N_FEATURES + features.N_POSITIONS)
    for name, value in weights.items():
        theta[features.INDEX[name]] = value
    model = rerank.Reranker(np.zeros(features.N_FEATURES), np.ones(features.N_FEATURES), theta)
    owner = rerank.owner(memory.config.rerank_scope, memory.identity)
    rerank.save(memory.store.db, owner, model, "active", 1, {}, time.time())
    memory.store.db.commit()
    rerank.bump_generation(memory.store.database, owner)
    assert memory.reranker() is not None
    return model


def test_team_draft_is_a_fair_permutation():
    from aimemory.recall import team_draft
    rng = random.Random(5)
    policy = [3, 1, 4, 0, 5, 9, 2, 6, 8, 7]
    similarity = list(range(10))
    for _ in range(50):
        merged, teams = team_draft(policy, similarity, rng)
        assert sorted(merged) == similarity
        for k in range(1, len(merged) + 1):
            drafted = [teams[i] for i in merged[:k]]
            assert abs(drafted.count("policy") - drafted.count("similarity")) <= 1
        for team, order in (("policy", policy), ("similarity", similarity)):
            mine = [i for i in merged if teams[i] == team]
            assert mine == [i for i in order if i in set(mine)]


def test_an_interleaved_request_credits_the_ranking_that_drafted_what_was_used(loop):
    useful, _ = project_notes(loop)
    loop.config.learn_retrain_labels = 10 ** 6
    loop.config.interleave = 1.0
    model = plant(loop, {"kind_decision": 1.0})
    block = loop.context("project rollout status")
    teams = {r["memory_id"]: r["team"] for r in loop.store.db.execute(
        "SELECT memory_id, team FROM impressions WHERE request_id=? AND injected=1",
        (block.request_id,)).fetchall()}
    assert set(teams.values()) == {"policy", "similarity"}
    ids = [m.id for m in block.memories]
    loop.feedback(block.request_id, used=[m for m in ids if m in useful],
                  unused=[m for m in ids if m not in useful])
    row = loop.store.db.execute("SELECT * FROM interleavings WHERE request_id=?",
                                (block.request_id,)).fetchone()
    assert row["policy_id"] == model.model_id
    drafted = {team: sum(1 for m, t in teams.items() if t == team and m in useful)
               for team in ("policy", "similarity")}
    assert (row["policy_used"], row["similarity_used"]) == \
        (drafted["policy"], drafted["similarity"])
    assert row["policy_used"] > row["similarity_used"]


def test_the_guard_rolls_back_a_model_whose_picks_lose(loop):
    useful = {loop.remember(f"Rollout status for the project: phase {i} rollout status "
                            f"approved.", kind="decision").id for i in range(6)}
    for i in range(26):
        loop.remember(f"Note {i}: weekend plans mention the project once.", kind="utterance")
    loop.config.learn_retrain_labels = 10 ** 6
    loop.config.interleave = 1.0
    plant(loop, {"kind_decision": -1.0})          # prefers exactly what is never used
    for n in range(60):
        block = loop.context("project rollout status")
        ids = [m.id for m in block.memories]
        loop.feedback(block.request_id, used=[m for m in ids if m in useful],
                      unused=[m for m in ids if m not in useful])
        if loop.reranker() is None:
            break
    stats = loop.learning_stats()
    assert stats["stage"] == "similarity", stats
    assert "interleaved" in stats["last_retrain"]["reason"]
    assert n + 1 >= 20                             # never before the minimum


def test_the_guard_keeps_a_model_whose_picks_win(loop):
    useful, _ = project_notes(loop)
    loop.config.learn_retrain_labels = 10 ** 6
    loop.config.interleave = 1.0
    plant(loop, {"kind_decision": 1.0})
    for n in range(60):
        block = loop.context("project rollout status")
        ids = [m.id for m in block.memories]
        loop.feedback(block.request_id, used=[m for m in ids if m in useful],
                      unused=[m for m in ids if m not in useful])
    stats = loop.learning_stats()
    assert stats["stage"] == "reranker", stats
    assert stats["guard_wins"] > stats["guard_losses"]
