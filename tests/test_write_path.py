"""The write path: capture identity, atomic adds, concurrent writers, the queue.

Each test reproduces a data-loss path the audit probes in tests/audit/ found
(probe_growth.py's trimmed history, probe_proxy.py section F,
probe_correctness.py sections 1, 1b, 2, 6 and 12) and holds the fix in place.
"""

import hashlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time

import httpx
import numpy as np
import pytest

from aimemory import Config, MemorySystem, Store, Turn, embed
from aimemory import text as textutil
from aimemory.background import WriteQueue
from aimemory.capture import turn_seqs
from aimemory.proxy.identity import Identities
from aimemory.proxy.server import Proxy, Server
from conftest import free_port


class StandInEmbedder(embed.Embedder):
    """Stands in for a real encoder: a vector derived from the text, an
    optional delay per call, and an optional call number on which it raises."""

    name = "stand-in"
    dim = 8

    def __init__(self, fail_on=None, delay=0.0):
        self.calls = 0
        self.fail_on = fail_on
        self.delay = delay

    def vector(self, text):
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return np.frombuffer(digest, dtype=np.uint32).astype(np.float32) / 2**32 + 0.01

    def embed_documents(self, texts):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        if self.fail_on is not None and self.calls == self.fail_on:
            raise RuntimeError("embedder failed")
        return [self.vector(text) for text in texts]

    def embed_query(self, text):
        return self.vector(text)


def rows_without_vector(store):
    return store.db.execute(
        "SELECT COUNT(*) AS n FROM memories m LEFT JOIN vectors v ON v.memory_id = m.id "
        "WHERE v.memory_id IS NULL").fetchone()["n"]


def end_turn(conv, messages):
    """conv.end for a transcript, without the read path: what the proxy's
    `end` route does."""
    conv.end(Turn("", messages, None, messages), {"role": "assistant", "content": "ok"})


# -- capture identity is the turn's words, not its position -------------------------

def test_turn_seqs_are_words_and_occurrence_not_position():
    first, again = turn_seqs(["Deploy to the blue  cluster.", "deploy to the BLUE cluster."])
    # The format is persisted in every database: changing it would make every
    # resent transcript capture its turns a second time.
    said = "deploy to the blue cluster."
    expected = int.from_bytes(hashlib.sha256(f"{said}\0{0}".encode()).digest()[:8], "big") >> 1
    assert first == expected
    # Said again later, it is a new turn; and a seq fits SQLite's INTEGER.
    assert again != first and 0 <= again < 2**63
    # The history in front of a turn does not change its seq.
    assert turn_seqs(["Something else first.", "Deploy to the blue cluster."])[-1] == first


def test_a_sliding_window_client_stores_every_turn(plain):
    # A client that sends only its last three user messages. By position,
    # every turn from the fourth on landed on a position already used and was
    # skipped as a replay: 3 of 8 stored.
    conv = plain.conversation()
    history, said = [], []
    for i in range(8):
        text = f"Fact number {i}: the service called svc{i} listens on port {8000 + i}."
        said.append(text)
        history.append({"role": "user", "content": text})
        end_turn(conv, history[-3:])
    assert sorted(m.text for m in plain.all()) == sorted(said)
    assert len(plain.events(kind="user_turn", limit=100)) == 8

    # The same window sent again captures nothing new.
    end_turn(conv, history[-3:])
    assert len(plain.events(kind="user_turn", limit=100)) == 8
    assert all(m.seen_count == 1 for m in plain.all())


def test_saying_the_same_thing_again_is_a_new_turn(plain):
    conv = plain.conversation()
    again = "Please rerun the integration tests on the staging cluster."
    transcript = [{"role": "user", "content": again},
                  {"role": "assistant", "content": "done"},
                  {"role": "user", "content": "The flaky one is the payments suite."},
                  {"role": "assistant", "content": "noted"},
                  {"role": "user", "content": again}]
    for end in (1, 3, 5):
        end_turn(conv, transcript[:end])
    assert len(plain.events(kind="user_turn", limit=100)) == 3
    assert {m.text: m.seen_count for m in plain.all()} == {
        again: 2, "The flaky one is the payments suite.": 1}


@pytest.fixture
def proxy_without_recall(tmp_path, json_server):
    """A capturing proxy with no embedder and no injection, in front of a
    scripted upstream."""
    def handler(method, path, headers, raw):
        body = {"id": "x", "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "ok"}}]}
        return 200, {"Content-Type": "application/json"}, json.dumps(body).encode()

    upstream = json_server(handler)
    config = Config()
    config.use_extractor = False
    config.explore = 0.0
    identities = Identities(str(tmp_path / "mem"), config, with_embedder=False)
    identities.start_writes()
    proxy = Proxy(identities, config, upstream=upstream.url, inject=False)
    server = Server(("127.0.0.1", 0), proxy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", proxy
    server.shutdown()
    server.server_close()
    proxy.writes.drain(5)
    proxy.writes.stop()
    proxy.close()


def test_two_conversations_with_one_opening_keep_their_own_turns(proxy_without_recall):
    url, proxy = proxy_without_recall
    opening = [{"role": "system", "content": "You are a helper."},
               {"role": "user", "content": "Start the daily review."},
               {"role": "assistant", "content": "ok"}]
    a = opening + [{"role": "user",
                    "content": "Conversation A says the staging database is called heron."}]
    b = opening + [{"role": "user",
                    "content": "Conversation B says the build server is called osprey."}]
    episodes = []
    for messages in (a, b, a):          # A sent again at the end: a replay
        reply = httpx.post(f"{url}/i/conf/v1/chat/completions",
                           json={"model": "m", "messages": messages})
        assert reply.status_code == 200
        episodes.append(reply.headers["X-AIMemory-Episode"])
        assert proxy.writes.drain(10)
    # Same system prompt and first message, so one episode: by position, B's
    # second turn was a replay of A's and was never captured.
    assert len(set(episodes)) == 1
    memory = proxy.identities.memory("conf")
    turns = [json.loads(e["data"])["text"] for e in memory.events(kind="user_turn")]
    assert sorted(turns) == sorted([a[-1]["content"], b[-1]["content"]])
    assert {m.text: m.seen_count for m in memory.all()} == {
        a[-1]["content"]: 1, b[-1]["content"]: 1}


# -- no half-captured turns ------------------------------------------------------------

def test_add_writes_nothing_when_the_embedder_fails(db_path):
    store = Store(db_path, embedder=StandInEmbedder(fail_on=1))
    fact = "The staging host is called wren and runs Debian 13."
    with pytest.raises(RuntimeError):
        store.add("u", fact)
    # The row used to be committed before the vector, and stay without one.
    assert store.db.execute("SELECT COUNT(*) AS n FROM memories").fetchone()["n"] == 0
    assert not store.db.in_transaction

    memory_id, superseded = store.add("u", fact)
    assert superseded is None and list(store.vectors_for([memory_id])) == [memory_id]
    # A restatement is decided under the lock and never reaches the embedder.
    calls = store.embedder.calls
    assert store.add("u", "the staging host is called WREN and runs Debian 13.") == (memory_id, None)
    assert store.embedder.calls == calls
    store.close()


def test_an_embedder_failure_mid_message_is_derived_again_on_resend(db_path, config):
    embedder = StandInEmbedder(fail_on=4)
    memory = MemorySystem.open(db_path, identity="u", embedder=embedder, config=config,
                               background=False)
    message = "\n".join(f"Line {i}: the service number {i} runs on host alpha-{i} in rack {i}."
                        for i in range(20))
    chunks = [message[start:end] for start, end in textutil.chunks(message,
                                                                    config.max_chunk_chars)]
    assert len(chunks) == 20

    with pytest.raises(RuntimeError):
        memory.ingest([("user", message)], source="turn:e1", seq_start=0)
    # Nothing half-written: the three chunks before the failure, each with
    # its vector, and no row for the chunk whose embedding failed.
    assert len(memory.all()) == 3
    assert rows_without_vector(memory.store) == 0

    # The resend was a replay -- the event existed -- and 16 chunks were lost.
    captured = memory.ingest([("user", message)], source="turn:e1", seq_start=0)
    assert captured.replayed == 0 and len(captured.stored) == 17
    live = memory.all()
    assert sorted(m.text for m in live) == sorted(chunks)
    assert rows_without_vector(memory.store) == 0
    # Derived again, not counted again: each line was said once.
    assert all(m.seen_count == 1 for m in live)
    events = memory.events(kind="user_turn")
    assert len(events) == 1 and events[0]["derived_at"] is not None

    # Fully derived now, so the next resend is a replay.
    assert memory.ingest([("user", message)], source="turn:e1", seq_start=0).replayed == 1
    memory.close()


EVENTS_BEFORE_DERIVED_AT = """
CREATE TABLE events_before (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL,
    project TEXT NOT NULL DEFAULT '', kind TEXT NOT NULL, subject_type TEXT,
    subject_key TEXT, data TEXT NOT NULL DEFAULT '{}', map_id INTEGER, x REAL, y REAL,
    z REAL, observed_at REAL NOT NULL, seq INTEGER, source TEXT NOT NULL DEFAULT '');
INSERT INTO events_before SELECT id, user_id, project, kind, subject_type, subject_key,
    data, map_id, x, y, z, observed_at, seq, source FROM events;
DROP TABLE events;
ALTER TABLE events_before RENAME TO events;
"""


def test_a_turn_logged_before_derived_at_existed_is_still_a_replay(db_path, config):
    turns = [("user", "The deploy target is the blue cluster in us-east.")]
    memory = MemorySystem.open(db_path, identity="u", with_embedder=False, config=config,
                               background=False)
    memory.ingest(turns, source="turn:ep1", seq_start=0)
    memory.close()
    # Rewrite the events table as it was before the column existed.
    db = sqlite3.connect(db_path)
    db.executescript(EVENTS_BEFORE_DERIVED_AT)
    db.close()

    memory = MemorySystem.open(db_path, identity="u", with_embedder=False, config=config,
                               background=False)
    assert "derived_at" in memory.store.columns("events")
    assert memory.ingest(turns, source="turn:ep1", seq_start=0).replayed == 1
    assert [m.seen_count for m in memory.all()] == [1]
    memory.close()


# -- concurrent writers cannot duplicate ----------------------------------------------

def test_concurrent_adds_of_one_key_leave_one_live_row(db_path):
    Store(db_path).close()
    threads, each = 6, 50
    barrier = threading.Barrier(threads)
    errors = []

    def writer():
        store = Store(db_path, busy_timeout_ms=30000)
        try:
            barrier.wait()
            for attempt in range(each):
                store.add("u", "The deploy target is the blue cluster.", key="deploy.target")
        except Exception as error:
            errors.append(error)
        finally:
            store.close()

    workers = [threading.Thread(target=writer) for number in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert errors == []

    store = Store(db_path)
    rows = store.db.execute(
        "SELECT seen_count FROM memories WHERE user_id='u' AND key='deploy.target' "
        "AND status='live'").fetchall()
    store.close()
    assert len(rows) == 1
    # Every restatement counted: none read a seen_count another was replacing.
    assert rows[0]["seen_count"] == threads * each


def test_racing_writers_never_leave_two_live_rows(db_path):
    Store(db_path).close()
    rounds = 150
    barrier = threading.Barrier(2)
    errors = []

    def writer(who):
        store = Store(db_path, busy_timeout_ms=30000)
        try:
            for n in range(rounds):
                barrier.wait()
                store.add("u", f"value {who} for slot {n}", key=f"slot:{n}")
                barrier.wait()
                store.add("u", f"the same sentence number {n}" if who == "a"
                          else f"The same  sentence number {n}")
        except Exception as error:
            errors.append(error)
            barrier.abort()
        finally:
            store.close()

    workers = [threading.Thread(target=writer, args=(who,)) for who in ("a", "b")]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert errors == []

    store = Store(db_path)
    keyed = store.db.execute(
        "SELECT key, status, superseded_by, id FROM memories WHERE key IS NOT NULL").fetchall()
    unkeyed = store.db.execute(
        "SELECT text_key, seen_count FROM memories WHERE key IS NULL AND status='live'"
    ).fetchall()
    store.close()
    live = [r for r in keyed if r["status"] == "live"]
    # Two values per slot: one supersedes the other, whichever came second.
    assert sorted(r["key"] for r in live) == sorted(f"slot:{n}" for n in range(rounds))
    live_by_key = {r["key"]: r["id"] for r in live}
    for row in keyed:
        if row["status"] != "live":
            assert row["status"] == "superseded"
            assert row["superseded_by"] == live_by_key[row["key"]]
    # One sentence per round, said twice.
    assert len(unkeyed) == rounds and len({r["text_key"] for r in unkeyed}) == rounds
    assert all(r["seen_count"] == 2 for r in unkeyed)


def test_a_keyed_write_keeps_its_key_when_its_words_are_taken(plain):
    first = plain.remember("Ticket is open", key="ticket:1")
    second = plain.remember("Ticket is open", key="ticket:2")
    # It used to strengthen ticket:1's row and lose ticket:2 altogether.
    assert second.id != first.id
    closed = plain.remember("Ticket is closed", key="ticket:2")
    assert closed.superseded_id == second.id
    assert sorted((m.key, m.text) for m in plain.all()) == [
        ("ticket:1", "Ticket is open"), ("ticket:2", "Ticket is closed")]

    said = plain.remember("The staging host is called wren.")
    keyed = plain.remember("The staging host is called wren.", key="host.staging")
    assert keyed.id != said.id
    assert plain.store.by_ids([keyed.id])[0].key == "host.staging"

    # A write without a key still strengthens the row holding its words.
    fact = plain.remember("Backups run nightly at 02:00.", key="backups.schedule")
    again = plain.remember("backups run nightly at 02:00.")
    assert again.id == fact.id and plain.store.by_ids([fact.id])[0].seen_count == 2


def test_duplicate_live_keys_in_an_older_file_are_resolved_on_open(db_path):
    store = Store(db_path)
    store.db.execute("DROP INDEX idx_mem_live_key")
    now = time.time()
    for text, key in (("The indexer uses Redis.", "indexer.storage"),
                      ("The indexer uses Postgres.", "indexer.storage"),
                      ("The indexer uses SQLite.", "indexer.storage"),
                      ("A line written with an empty key.", ""),
                      ("Another line written with an empty key.", "")):
        store.db.execute(
            "INSERT INTO memories (user_id, key, text, text_key, created_at, last_seen_at) "
            "VALUES ('u', ?, ?, ?, ?, ?)", (key, text, textutil.normalize(text), now, now))
    store.db.commit()
    store.close()

    store = Store(db_path)           # opens, rather than failing to build the index
    rows = {r["text"]: r for r in store.db.execute("SELECT * FROM memories").fetchall()}
    newest = rows["The indexer uses SQLite."]
    assert newest["status"] == "live"
    for older in ("The indexer uses Redis.", "The indexer uses Postgres."):
        assert rows[older]["status"] == "superseded"
        assert rows[older]["superseded_by"] == newest["id"]
    # An empty key never identified anything: both rows stay live, keyless.
    for text in ("A line written with an empty key.", "Another line written with an empty key."):
        assert rows[text]["status"] == "live" and rows[text]["key"] is None
    assert store.db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='index' AND name='idx_mem_live_key'").fetchone()
    store.close()


# -- the write queue never drops silently ----------------------------------------------

def test_a_full_queue_waits_instead_of_dropping():
    logged, ran = [], []
    writes = WriteQueue(lambda: None, maxsize=16, timeout=5.0, log=logged.append)

    def slow(context, n):
        time.sleep(0.001)
        ran.append(n)

    # Refused at once, everything past the 17th was dropped.
    accepted = sum(1 for n in range(1000) if writes.submit(slow, n))
    assert writes.drain(60)
    writes.stop()
    assert accepted == 1000
    assert ran == list(range(1000))
    assert writes.stats()["dropped"] == 0 and logged == []


def test_a_write_that_cannot_be_queued_is_counted_and_logged():
    release = threading.Event()
    logged, ran = [], []
    writes = WriteQueue(lambda: None, maxsize=4, timeout=0.05, log=logged.append)

    def held(context, n):
        release.wait(10)
        ran.append(n)

    results = [writes.submit(held, n) for n in range(20)]
    release.set()
    assert writes.drain(10)
    writes.stop()
    refused = results.count(False)
    assert refused > 0
    # Every submission either ran or was refused, and every refusal was
    # counted and logged -- it used to be counted only.
    assert sorted(ran) == [n for n, ok in enumerate(results) if ok]
    assert writes.stats()["dropped"] == refused
    assert len([line for line in logged if "dropped" in line]) == refused


def test_stop_queues_its_stop_however_long_the_queue_stays_full():
    started, release = threading.Event(), threading.Event()
    ran = []
    writes = WriteQueue(lambda: None, maxsize=2, timeout=5.0, log=lambda message: None)

    def held(context, n):
        started.set()
        release.wait(10)
        ran.append(n)

    assert writes.submit(held, 0)
    assert started.wait(5)               # the worker is held on job 0
    assert writes.submit(held, 1) and writes.submit(held, 2)    # and the queue is full
    worker = writes.worker
    threading.Timer(0.5, release.set).start()
    # Still full when this timeout passes: STOP used to be given up on, and
    # the worker ran on with nothing to stop it.
    writes.stop(timeout=0.1)
    worker.join(10)
    assert not worker.is_alive()
    assert ran == [0, 1, 2]


def test_captures_against_a_slow_embedder_are_never_dropped(db_path, config):
    # More captures than the queue holds, each waiting on a slow embedder.
    memory = MemorySystem.open(db_path, identity="u", embedder=StandInEmbedder(delay=0.001),
                               config=config)
    total = 400
    accepted = sum(1 for i in range(total) if memory.ingest_async(
        [("user", f"distinct message number {i} about topic {i}")]))
    assert memory.drain(120)
    stats = memory.writes.stats()
    live = len(memory.all())
    memory.close()
    assert accepted == total
    assert stats["dropped"] == 0 and stats["failed"] == 0
    assert live == total


EXITS_WITH_WRITES_QUEUED = """
import sys, time
import numpy as np
from aimemory import Config, MemorySystem, embed

class Slow(embed.Embedder):
    name = "test-slow"
    dim = 4

    def embed_documents(self, texts):
        time.sleep(0.02)
        return [np.ones(4, np.float32) for text in texts]

    def embed_query(self, text):
        return np.ones(4, np.float32)

config = Config()
config.use_extractor = False
memory = MemorySystem.open(sys.argv[1], identity="u", embedder=Slow(), config=config)
for i in range(40):
    memory.ingest_async([("user", f"queued message number {i} about topic {i}")])
# The script ends with the writes still queued: no drain(), no close().
"""


def test_writes_still_queued_at_exit_are_finished(db_path):
    subprocess.run([sys.executable, "-c", EXITS_WITH_WRITES_QUEUED, db_path],
                   check=True, timeout=120, capture_output=True)
    store = Store(db_path)
    live = store.db.execute(
        "SELECT COUNT(*) AS n FROM memories WHERE status='live'").fetchone()["n"]
    store.close()
    # The worker is a daemon thread: without the exit drain it died with the
    # interpreter and took the queue with it.
    assert live == 40


def test_the_proxy_drains_its_writes_on_sigterm(tmp_path):
    port = free_port()
    directory = str(tmp_path / "mem")
    process = subprocess.Popen(
        [sys.executable, "-m", "aimemory.proxy", "--upstream", "http://127.0.0.1:9",
         "--host", "127.0.0.1", "--port", str(port), "--memory-dir", directory,
         "--no-embedder", "--no-extractor"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    said = [f"Turn number {i}: the cache node c{i} sits in rack {i}." for i in range(5)]
    try:
        base = f"http://127.0.0.1:{port}"
        deadline = time.time() + 60
        while True:
            try:
                if httpx.get(f"{base}/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            assert process.poll() is None and time.time() < deadline, "proxy did not start"
            time.sleep(0.1)
        for i, text in enumerate(said):
            reply = httpx.post(f"{base}/i/term/aimemory/end", timeout=10, json={
                "episode": f"e{i}", "messages": [{"role": "user", "content": text}]})
            assert reply.status_code == 200
        process.send_signal(signal.SIGTERM)
        output = process.communicate(timeout=60)[0]
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    # Handled as Ctrl-C: serve()'s drain ran and the process exited cleanly,
    # where SIGTERM's default action used to end it on the spot.
    assert process.returncode == 0, output
    assert "shutting down" in output
    store = Store(os.path.join(directory, "term.db"))
    rows = store.db.execute("SELECT data FROM events WHERE kind='user_turn'").fetchall()
    store.close()
    assert sorted(json.loads(r["data"])["text"] for r in rows) == sorted(said)
