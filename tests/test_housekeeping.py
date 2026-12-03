"""What is kept, for how long, and how it is removed: credentials blanked
wherever text is kept verbatim, erase and wipe that reach the event log and
stop at one identity, rederive that leaves revoked text out, and pruning of
the request record that never touches what a retrain reads."""

import json
import time

import pytest

from aimemory import Config, MemorySystem, mcp


def events_text(memory):
    return [json.loads(e["data"]).get("text", "") for e in
            memory.store.db.execute("SELECT data FROM events WHERE user_id=? AND kind='user_turn'",
                                    (memory.identity,)).fetchall()]


def test_a_refused_secret_does_not_live_on_in_the_event_log(plain):
    plain.ingest([("user", "The wiki is at wiki.local. The password for the wiki is tulip7.")])
    assert all("tulip7" not in m.text for m in plain.all())
    logged = events_text(plain)
    assert logged == ["The wiki is at wiki.local. The password for the wiki is [redacted]"]
    # Re-deriving from the log refuses the blanked chunk as capture refused
    # the original.
    plain.rederive()
    assert all("[redacted]" not in m.text and "tulip7" not in m.text for m in plain.all())


def test_request_queries_and_tool_events_are_blanked(plain):
    block = plain.context("my api key is sk-abcdefghijklmnopqrstuvwx1234 -- what was it for?",
                          episode="e1")
    del block
    query = plain.store.db.execute("SELECT query FROM requests").fetchone()["query"]
    assert "sk-abc" not in query and "[redacted]" in query
    plain.record_tool("e1", "call-1", "login", {"user": "ann", "password": "pw: Hunter22!"},
                      "ok, token: zz99yy88xx")
    data = json.loads(plain.store.db.execute(
        "SELECT data FROM events WHERE kind='tool_result'").fetchone()["data"])
    assert data["arguments"] == {"user": "ann", "password": "pw: [redacted]"}
    assert data["result"] == "ok, token: [redacted]"


def test_remember_and_mcp_writes_refuse_credentials(db_path, plain):
    with pytest.raises(ValueError, match="credential"):
        plain.remember("the staging db password is Tulip77!")
    assert plain.remember("rotate the api key monthly").id
    server = mcp.Server(db_path, "agent", with_embedder=False)
    refused = server.memory_write({"text": "AWS_SECRET_ACCESS_KEY=abc123def456ghi"})
    assert "refused" in refused
    assert server.memory_write({"text": "the deploy window is Tuesday 02:00"})["id"]
    server.store.close()


def test_mcp_history_never_shows_another_identity(db_path):
    first = MemorySystem.open(db_path, identity="ann", with_embedder=False, background=False)
    first.ingest([("user", "Ann's private note about the harbor schedule.")])
    memory_id = first.all()[0].id
    first.close()
    server = mcp.Server(db_path, "bob", with_embedder=False)
    assert server.memory_history({"memory_id": memory_id}) == {"chain": [], "evidence": []}
    server.store.close()
    owner = mcp.Server(db_path, "ann", with_embedder=False)
    shown = owner.memory_history({"memory_id": memory_id})
    assert shown["chain"][0]["id"] == memory_id and shown["evidence"]
    owner.store.close()


def test_erase_removes_the_memory_and_its_words_from_the_log(plain):
    plain.ingest([("user", "Line one about the harbor master.\nThe locker code is behind "
                           "the third crate on the left.\nLine three about the tide."
                   + "\n" + "x" * 600)])
    target = next(m for m in plain.all() if "locker code" in m.text)
    assert plain.erase(target.id)
    assert target.id not in {m.id for m in plain.all()}
    assert not plain.store.db.execute("SELECT 1 FROM memories WHERE id=?", (target.id,)).fetchone()
    assert not plain.store.vectors_for([target.id])
    assert "third crate" not in events_text(plain)[0] and "[erased]" in events_text(plain)[0]
    assert not plain.store.search(plain.identity, "third crate locker")
    plain.rederive()
    assert all("third crate" not in m.text and "[erased]" not in m.text for m in plain.all())
    assert not plain.erase(target.id)


def test_rederive_leaves_revoked_text_out(plain):
    plain.ingest([("user", "We moved the standup to 9:30 every weekday.")])
    memory = plain.all()[0]
    assert plain.revoke(memory.id)
    plain.rederive()
    assert not [m for m in plain.all() if "standup" in m.text]


def test_wipe_stops_at_one_identity(db_path):
    ann = MemorySystem.open(db_path, identity="ann", with_embedder=False, background=False)
    bob = ann.for_identity("bob")
    ann.ingest([("user", "Ann likes the window seat on long flights.")])
    bob.ingest([("user", "Bob keeps his bike in the second shed.")])
    ann.context("window seat", episode="a1")
    bob.context("bike shed", episode="b1")
    assert ann.wipe(events=True) == 1
    assert ann.all() == [] and len(bob.all()) == 1
    assert ann.store.db.execute("SELECT COUNT(*) FROM events WHERE user_id='ann'").fetchone()[0] == 0
    assert ann.store.db.execute("SELECT COUNT(*) FROM events WHERE user_id='bob'").fetchone()[0] == 1
    assert ann.store.db.execute("SELECT COUNT(*) FROM requests WHERE user_id='bob'").fetchone()[0]
    ann.close()


def test_prune_keeps_what_a_retrain_reads(db_path):
    config = Config()
    config.use_extractor = False
    config.learn_window = 3
    memory = MemorySystem.open(db_path, identity="u", with_embedder=False, config=config,
                               background=False)
    db = memory.store.db
    now = time.time()
    day = 86400.0
    # Six labelled requests 200..195 days old, two unlabelled ones 10 days old,
    # one unlabelled from today.
    for i in range(6):
        at = now - (200 - i) * day
        db.execute("INSERT INTO requests (request_id, episode_id, user_id, at) VALUES (?,?,?,?)",
                   (f"old{i}", f"old{i}", "u", at))
        db.execute("INSERT INTO injections (request_id, episode_id, user_id, memory_id, rank, at) "
                   "VALUES (?,?,?,?,?,?)", (f"old{i}", f"old{i}", "u", 1, 0, at))
        db.execute("INSERT INTO impressions (request_id, user_id, memory_id, retrieval_rank, "
                   "served_rank, feature_version, at) VALUES (?,?,?,?,?,?,?)",
                   (f"old{i}", "u", 1, 0, 0, 3, at))
        db.execute("INSERT INTO labels (request_id, user_id, memory_id, source, value, at) "
                   "VALUES (?,?,?,?,?,?)", (f"old{i}", "u", 1, "used", 1.0, at))
    for name, age in (("idle1", 10), ("idle2", 10), ("fresh", 0)):
        db.execute("INSERT INTO impressions (request_id, user_id, memory_id, retrieval_rank, "
                   "served_rank, feature_version, at) VALUES (?,?,?,?,?,?,?)",
                   (name, "u", 1, 0, 0, 3, now - age * day))
    db.commit()
    deleted = memory.prune()
    assert deleted["requests"] == 6 and deleted["injections"] == 6
    assert deleted["labels"] == 3                 # the newest three labelled requests stay
    kept = {r[0] for r in db.execute("SELECT DISTINCT request_id FROM impressions")}
    assert kept == {"old3", "old4", "old5", "fresh"}
    assert memory.store.pruned_at() >= int(now)
    memory.close()


def test_capture_stores_a_chat_line_once_whatever_its_age_says(plain):
    plain.ingest([("user", "Bob: meet at the north docks at noon (35 s ago)")])
    plain.ingest([("user", "Bob: meet at the north docks at noon (2 min ago)")])
    rows = [m for m in plain.all() if "north docks" in m.text]
    assert len(rows) == 1 and rows[0].text == "Bob: meet at the north docks at noon"
    assert rows[0].seen_count == 2


def test_the_aimemory_command_erases_prunes_and_reports(db_path, capsys):
    from aimemory import cli
    memory = MemorySystem.open(db_path, identity="u", with_embedder=False, background=False)
    written = memory.remember("the boat is moored at pier 4")
    memory.close()
    assert cli.main(["stats", db_path]) == 0
    assert '"user_id": "u"' in capsys.readouterr().out
    assert cli.main(["erase", db_path, "u", str(written.id)]) == 0
    assert cli.main(["erase", db_path, "u", str(written.id)]) == 1
    assert cli.main(["prune", db_path, "--days", "30"]) == 0
    assert '"requests": 0' in capsys.readouterr().out
