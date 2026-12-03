import sqlite3

import pytest

from aimemory import Store


def test_only_user_turns_are_captured_verbatim(plain):
    captured = plain.ingest([
        ("user", "We moved the indexer off Redis last week, it is on Postgres now."),
        ("assistant", "Great, I will remember the indexer is on Postgres."),
        ("user", "ok"),
    ])
    texts = [m.text for m in plain.all()]
    assert texts == ["We moved the indexer off Redis last week, it is on Postgres now."]
    assert all(m.attribution == "user" for m in plain.all())
    assert captured.method == "chunks"
    # Both user turns are in the event log, even the one too short to store.
    assert len(plain.events(kind="user_turn")) == 2


def test_secrets_are_refused(plain):
    captured = plain.ingest([("user", "The staging db password is Tr0ub4dor-and-3")])
    assert plain.all() == []
    assert captured.refused and captured.refused[0][1] == "credential assignment"


def test_resent_transcript_captures_each_turn_once(plain):
    turns = [("user", "The deploy target is the blue cluster in us-east."),
             ("user", "Builds run on the self-hosted runner pool.")]
    for _ in range(3):
        plain.ingest(turns, source="turn:ep1", seq_start=0)
    assert len(plain.all()) == 2
    assert len(plain.events(kind="user_turn")) == 2
    assert all(m.seen_count == 1 for m in plain.all())


def test_restating_strengthens_instead_of_duplicating(plain):
    plain.ingest([("user", "Our CI provider is Buildkite for every repository.")])
    plain.ingest([("user", "Our CI provider is Buildkite for every repository.")])
    rows = plain.all()
    assert len(rows) == 1 and rows[0].seen_count == 2


def test_remember_supersedes_on_key_and_refuses_unknown_attribution(plain):
    first = plain.remember("The indexer uses Redis.", key="indexer.storage")
    second = plain.remember("The indexer uses Postgres.", key="indexer.storage")
    assert second.superseded_id == first.id
    assert [m.text for m in plain.all()] == ["The indexer uses Postgres."]
    with pytest.raises(ValueError):
        plain.remember("something", attribution="observation")


def test_render_marks_every_non_user_row(plain):
    from aimemory import Injector

    plain.remember("agent inferred this", attribution="agent")
    plain.remember("the tool said that", attribution="tool")
    plain.remember("the user said this")
    import re

    lines = {m.text: Injector.render(m) for m in plain.all()}
    assert lines["agent inferred this"].endswith("(agent)")
    assert lines["the tool said that"].endswith("(tool)")
    assert re.fullmatch(r"- \[\d{4}-\d\d-\d\d \d\d:\d\d\] the user said this",
                        lines["the user said this"])


def test_rederive_rebuilds_from_the_event_log(plain):
    plain.ingest([("user", "The search service is written in Rust and runs on k8s.")])
    events, stored = plain.rederive()
    assert events == 1 and stored == 1
    live = plain.all()
    assert len(live) == 1 and live[0].text.startswith("The search service")
    statuses = {r["status"] for r in plain.store.db.execute(
        "SELECT status FROM memories").fetchall()}
    assert statuses == {"live", "rederived"}


def test_migrates_a_0_15_database(tmp_path):
    path = str(tmp_path / "old.db")
    db = sqlite3.connect(path)
    db.executescript("""
    CREATE TABLE memories (
        id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL,
        project TEXT NOT NULL DEFAULT '', scope TEXT NOT NULL DEFAULT 'user',
        kind TEXT NOT NULL DEFAULT 'fact', attribution TEXT NOT NULL DEFAULT 'user',
        key TEXT, subject_type TEXT, subject_key TEXT, predicate TEXT, text TEXT NOT NULL,
        expansion TEXT NOT NULL DEFAULT '', confidence REAL NOT NULL DEFAULT 0.5,
        seen_count INTEGER NOT NULL DEFAULT 1, created_at REAL NOT NULL,
        last_seen_at REAL NOT NULL, status TEXT NOT NULL DEFAULT 'live',
        superseded_by INTEGER, valid_from REAL, valid_to REAL, superseded_at REAL,
        contradictions INTEGER NOT NULL DEFAULT 0, map_id INTEGER, x REAL, y REAL, z REAL,
        source TEXT NOT NULL DEFAULT '');
    CREATE VIRTUAL TABLE memories_fts USING fts5(text, expansion, content='memories',
        content_rowid='id', tokenize='porter unicode61');
    CREATE TRIGGER memories_au AFTER UPDATE ON memories BEGIN
        INSERT INTO memories_fts(memories_fts, rowid, text, expansion)
            VALUES ('delete', old.id, old.text, old.expansion);
        INSERT INTO memories_fts(rowid, text, expansion) VALUES (new.id, new.text, new.expansion);
    END;
    INSERT INTO memories (user_id, text, created_at, last_seen_at)
        VALUES ('steve', 'an old memory about the indexer', 1, 1);
    """)
    db.commit()
    db.close()

    store = Store(path)
    columns = store.columns("memories")
    assert {"object_type", "object_key", "suspect", "suspect_cleared_at", "text_key"} <= columns
    assert [m.text for m in store.all_live("steve")] == ["an old memory about the indexer"]
    triggers = {r["name"] for r in store.db.execute(
        "SELECT name FROM sqlite_master WHERE type='trigger'").fetchall()}
    assert "memories_au" not in triggers and "memories_au_text" in triggers
    # The old row got its text_key, so restating it strengthens it.
    memory_id, _ = store.add("steve", "An old memory  about the indexer", source="capture")
    assert [(m.id, m.seen_count) for m in store.all_live("steve")] == [(memory_id, 2)]
    store.close()


def test_a_resent_page_stores_only_what_changed(plain):
    from test_text import PAGE

    plain.ingest([("user", PAGE.format(n=13))])
    first = len(plain.all())
    plain.ingest([("user", PAGE.format(n=14))])
    rows = plain.all()
    assert len(rows) == first + 1
    assert sum(1 for m in rows if m.seen_count == 2) == first - 1


def test_render_shows_when_last_said_and_lists_oldest_first(plain):
    import time

    from aimemory import Injector

    plain.ingest([("user", "The deploy target moved to the green cluster.")])
    plain.ingest([("user", "The deploy target is the blue cluster in us-east.")])
    rows = {m.text: m for m in plain.all()}
    green = rows["The deploy target moved to the green cluster."]
    blue = rows["The deploy target is the blue cluster in us-east."]
    plain.store.db.execute("UPDATE memories SET last_seen_at=? WHERE id=?", (1000.0, blue.id))
    plain.store.db.execute("UPDATE memories SET last_seen_at=? WHERE id=?", (2000.0, green.id))
    plain.store.db.commit()
    blue, green = (plain.store.by_ids([blue.id])[0], plain.store.by_ids([green.id])[0])
    stamp = time.strftime("[%Y-%m-%d %H:%M] ", time.localtime(2000.0))
    assert Injector.render(green) == f"- {stamp}The deploy target moved to the green cluster."
    # Ranked green first; shown oldest first, so the later statement reads last.
    block = Injector(plain.store).build([green, blue])
    assert [m.id for m in block.memories] == [green.id, blue.id]
    assert block.text.index("blue cluster") < block.text.index("green cluster")


def test_memories_the_request_already_carries_are_not_injected(semantic):
    fact = "The staging host is called wren and runs Debian 13."
    semantic.ingest([("user", fact)])
    query = "What is the staging host called?"
    assert "wren" in semantic.context(query).text
    assert semantic.context(query, present=f"System: notes\n{fact}\n{query}") is None
