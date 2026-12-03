"""remember(observed_at=): a line written later carries the time it was said,
and time order holds whatever order the writes arrive in -- the case a
backfill of old chat produces."""

import time

from aimemory.inject import Injector

DAY = 86400.0


def row(memory, memory_id):
    return memory.store.db.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()


def test_a_new_line_takes_the_time_it_was_observed(plain):
    said = time.time() - 30 * DAY
    written = plain.remember("The staging host is called wren.", observed_at=said)
    r = row(plain, written.id)
    assert r["created_at"] == r["last_seen_at"] == r["valid_from"] == said
    # The block shows when it was said, not when it was written.
    memory = [m for m in plain.all() if m.id == written.id][0]
    assert Injector.render(memory).startswith(
        "- " + time.strftime("[%Y-%m-%d %H:%M]", time.localtime(said)))


def test_without_observed_at_nothing_changes(plain):
    before = time.time()
    written = plain.remember("The on-call rotation hands over on Monday.")
    r = row(plain, written.id)
    assert before <= r["created_at"] == r["last_seen_at"] <= time.time()


def test_a_restatement_never_moves_last_seen_backwards(plain):
    now = time.time()
    first = plain.remember("I use pnpm, never npm.", observed_at=now - 2 * DAY)
    # Backfilled later, observed earlier: first seen moves back, last seen stays.
    again = plain.remember("I use pnpm, never npm.", observed_at=now - 9 * DAY)
    assert again.id == first.id
    r = row(plain, first.id)
    assert r["created_at"] == now - 9 * DAY
    assert r["last_seen_at"] == now - 2 * DAY
    assert r["seen_count"] == 2
    # A newer observation moves last seen forward as before.
    plain.remember("I use pnpm, never npm.", observed_at=now - DAY)
    assert row(plain, first.id)["last_seen_at"] == now - DAY


def test_an_older_keyed_value_arriving_late_is_history_not_the_current_value(plain):
    now = time.time()
    current = plain.remember("Ticket 112 is closed", key="ticket:112", observed_at=now - DAY)
    late = plain.remember("Ticket 112 is open", key="ticket:112", observed_at=now - 5 * DAY)
    assert late.superseded_id is None
    live = [m for m in plain.all() if m.key == "ticket:112"]
    assert [m.text for m in live] == ["Ticket 112 is closed"]
    history = row(plain, late.id)
    assert history["status"] == "superseded"
    assert history["superseded_by"] == current.id
    assert history["valid_from"] == now - 5 * DAY
    assert history["valid_to"] == now - DAY
    assert row(plain, current.id)["status"] == "live"


def test_keyed_values_in_time_order_supersede_as_before(plain):
    now = time.time()
    old = plain.remember("Ticket 7 is open", key="ticket:7", observed_at=now - 5 * DAY)
    new = plain.remember("Ticket 7 is closed", key="ticket:7", observed_at=now - DAY)
    assert new.superseded_id == old.id
    r = row(plain, old.id)
    assert r["status"] == "superseded" and r["valid_to"] == now - DAY
    assert [m.text for m in plain.all() if m.key == "ticket:7"] == ["Ticket 7 is closed"]


def test_late_history_with_an_embedder_is_never_recalled(semantic):
    now = time.time()
    semantic.config.relevance_floor = 0.0
    semantic.remember("The deploy window is Tuesday afternoon", key="deploy-window",
                      observed_at=now - DAY)
    semantic.remember("The deploy window is Friday morning", key="deploy-window",
                      observed_at=now - 9 * DAY)
    block = semantic.context("When is the deploy window?", record=False)
    assert block is not None
    assert "Tuesday" in block.text and "Friday" not in block.text


def test_a_backfill_in_any_order_ends_with_the_newest_value_live(plain):
    now = time.time()
    values = [("Owner of billing-api is Dana", 3), ("Owner of billing-api is Sam", 1),
              ("Owner of billing-api is Lee", 2)]              # (text, days ago)
    for text, days in values:                                  # arrival order scrambled
        plain.remember(text, key="owner:billing-api", observed_at=now - days * DAY)
    live = [m for m in plain.all() if m.key == "owner:billing-api"]
    assert [m.text for m in live] == ["Owner of billing-api is Sam"]
    rows = plain.store.db.execute(
        "SELECT text, status FROM memories WHERE key='owner:billing-api'").fetchall()
    assert sorted(r["status"] for r in rows) == ["live", "superseded", "superseded"]
