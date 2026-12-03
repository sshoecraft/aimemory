"""Correctness probes for aimemory store/capture. Scratch only."""
import os
import sqlite3
import sys
import tempfile
import threading
import time

import numpy as np

sys.path.insert(0, "/src/aimemory")
from aimemory import Config, MemorySystem, Store, embed  # noqa: E402
from aimemory import capture, text as textutil  # noqa: E402
from aimemory.store import keywords  # noqa: E402

WORK = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__)))


def fresh(name):
    return os.path.join(WORK, name)


class FakeEmbedder(embed.Embedder):
    def __init__(self, dim=768, name="fake", fail_after=None):
        self.dim = dim
        self.name = name
        self.calls = 0
        self.fail_after = fail_after

    def embed_documents(self, texts):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("embedder failure")
        rng = np.random.default_rng(abs(hash(texts[0])) % (2**32))
        return [rng.standard_normal(self.dim).astype(np.float32) for _ in texts]

    def embed_query(self, text):
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        return rng.standard_normal(self.dim).astype(np.float32)


def cfg():
    c = Config()
    c.use_extractor = False
    c.explore = 0.0
    c.learn = False
    return c


print("== 1. concurrent add() race: same key, two connections ==")
path = fresh("race.db")
Store(path).close()
dups = 0
TRIALS = 300
for trial in range(TRIALS):
    a, b = Store(path), Store(path)
    barrier = threading.Barrier(2)
    key = f"k{trial}"

    def go(store, text):
        barrier.wait()
        store.add("u", text, key=key)

    # sqlite3 connections are thread-affine: open inside threads instead
    a.close(); b.close()

    def worker(text):
        s = Store(path)
        barrier.wait()
        s.add("u", text, key=key)
        s.close()

    t1 = threading.Thread(target=worker, args=(f"value A {trial}",))
    t2 = threading.Thread(target=worker, args=(f"value B {trial}",))
    t1.start(); t2.start(); t1.join(); t2.join()
s = Store(path)
rows = s.db.execute("SELECT key, COUNT(*) n FROM memories WHERE status='live' "
                    "GROUP BY key HAVING n > 1").fetchall()
print(f"keys with >1 live row after {TRIALS} concurrent supersede pairs: {len(rows)}")
same = 0
for trial in range(TRIALS):
    pass
s.close()

print("== 1b. concurrent add() race: identical text, two connections ==")
path = fresh("race2.db")
Store(path).close()
for trial in range(TRIALS):
    barrier = threading.Barrier(2)

    def worker2(text):
        s = Store(path)
        barrier.wait()
        s.add("u", text)
        s.close()

    t1 = threading.Thread(target=worker2, args=(f"the same sentence {trial}",))
    t2 = threading.Thread(target=worker2, args=(f"The same  sentence {trial}",))
    t1.start(); t2.start(); t1.join(); t2.join()
s = Store(path)
rows = s.db.execute("SELECT text_key, COUNT(*) n FROM memories WHERE status='live' "
                    "GROUP BY text_key HAVING n > 1").fetchall()
print(f"text_keys with >1 live row after {TRIALS} pairs: {len(rows)}")
s.close()

print("== 2. embedder failure mid-capture, then resend with same seq ==")
path = fresh("partial.db")
fe = FakeEmbedder(fail_after=1)
m = MemorySystem.open(path, identity="u", embedder=fe, config=cfg(), background=False)
long_msg = "\n".join([f"Line {i}: the service number {i} runs on host alpha-{i} in rack {i}."
                      for i in range(20)])  # > 600 chars -> per-line chunks
try:
    m.ingest([("user", long_msg)], source="turn:e1", seq_start=0)
except Exception as e:
    print("first ingest raised:", type(e).__name__, e)
live = m.all()
vec = m.store.db.execute("SELECT COUNT(*) n FROM vectors").fetchone()["n"]
print(f"after failure: live memories={len(live)} vectors={vec} events="
      f"{len(m.events(kind='user_turn'))}")
fe.fail_after = None
cap = m.ingest([("user", long_msg)], source="turn:e1", seq_start=0)
print(f"resend: replayed={cap.replayed} stored={len(cap.stored)}; live now={len(m.all())} "
      f"(message had {len(textutil.chunks(long_msg, 600))} chunks)")
missing = m.store.db.execute(
    "SELECT COUNT(*) n FROM memories m LEFT JOIN vectors v ON v.memory_id=m.id "
    "WHERE v.memory_id IS NULL").fetchone()["n"]
print(f"memories with no vector (invisible to vector ranker, dropped by floor in hybrid): {missing}")
m.close()

print("== 3. embedder model change: dim mismatch ==")
path = fresh("dim.db")
s = Store(path, embedder=FakeEmbedder(768, "m768"))
s.add("u", "The staging host is called wren.")
s.close()
s = Store(path, embedder=FakeEmbedder(384, "m384"))
s.add("u", "The prod host is called finch.")
try:
    out = s.search("u", "what is the host called")
    print("search ok, n=", len(out))
except Exception as e:
    print("search raised:", type(e).__name__, e)
s.close()

print("== 4. wipe() on a shared file ==")
path = fresh("wipe.db")
s = Store(path)
s.add("alice", "Alice's memory about the indexer")
s.add("bob", "Bob's memory about the scheduler")
s.wipe()
print("rows left for bob after store.wipe():",
      s.db.execute("SELECT COUNT(*) n FROM memories WHERE user_id='bob'").fetchone()["n"])
s.close()

print("== 5. rederive resurrects a revoked memory ==")
path = fresh("rederive.db")
m = MemorySystem.open(path, identity="u", with_embedder=False, config=cfg(), background=False)
m.ingest([("user", "My home address is 12 Elm Street, Springfield.")])
mid = m.all()[0].id
m.revoke(mid)
print("live after revoke:", [x.text for x in m.all()])
m.rederive()
print("live after rederive:", [x.text for x in m.all()])
m.close()

print("== 6. key lost when text matches another live row ==")
path = fresh("keys.db")
m = MemorySystem.open(path, identity="u", with_embedder=False, config=cfg(), background=False)
w1 = m.remember("Quest is open", key="quest:1")
w2 = m.remember("Quest is open", key="quest:2")
print("quest:2 write returned id", w2.id, "== quest:1 id", w1.id)
w3 = m.remember("Quest is handed in", key="quest:2")
print("quest:2 update superseded:", w3.superseded_id,
      "| live:", [(x.key, x.text) for x in m.all()])
m.close()

print("== 7. kind upgrade lost on restatement ==")
path = fresh("kind.db")
m = MemorySystem.open(path, identity="u", with_embedder=False, config=cfg(), background=False)
m.ingest([("user", "I always want answers in British English spelling.")])
m.remember("I always want answers in British English spelling.", kind="preference")
print("kinds:", [(x.kind) for x in m.all()], "pinned:", len(m.pinned()))
m.close()

print("== 8. secrets ==")
probes = [
    "my password is hunter22",
    "the password for the staging db is hunter22",
    "pw: hunter22",
    "db creds: admin / Hunter22!",
    "my PIN is 4921",
    "card 4111 1111 1111 1111 exp 04/29 cvv 123",
    "SSN 123-45-6789",
    "export AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    "OPENAI_API_KEY=sk-proj-abcdefghijklmnopqrstuvwxyz0123",
    "postgres://admin:hunter22@db.internal:5432/app",
    "I need a password to login to the portal",
    "remember the token to access the API rotates weekly",
    "commit 3f2a9c1e8b7d6a5f4e3d2c1b0a9f8e7d6c5b4a39 fixed it",
    "the wifi passphrase: correct horse battery staple",
    "Contraseña: hunter22",
]
for p in probes:
    print(f"  {textutil.secret_reason(p)!r:28} <- {p}")

print("  split across lines in a long message:")
lines_msg = ("x" * 590) + "\nmy database password is\nhunter22-and-more\n"
for s0, e0 in textutil.chunks(lines_msg, 600):
    chunk = lines_msg[s0:e0]
    print(f"    chunk {chunk[:30]!r}... refused={textutil.secret_reason(chunk)!r}")

print("  event log keeps the raw secret:")
path = fresh("secret.db")
m = MemorySystem.open(path, identity="u", with_embedder=False, config=cfg(), background=False)
m.ingest([("user", "The staging db password is Tr0ub4dor-and-3")])
ev = m.events(kind="user_turn")[0]["data"]
print("    memories:", len(m.all()), "| event data:", ev)
m.close()

print("== 9. keywords on non-ASCII ==")
for q in ["Where is the café near the résumé office?", "東京のサーバーはどこ", "Müller's Straße"]:
    print(f"  {q!r} -> {keywords(q)}")

print("== 10. Cue.kinds / Cue.at ignored ==")
path = fresh("cue.db")
m = MemorySystem.open(path, identity="u", with_embedder=False, config=cfg(), background=False)
m.remember("The indexer uses Postgres for storage", kind="fact")
m.remember("The indexer should use Postgres for storage", kind="decision")
print("recall(kinds=['decision']):", [x.kind for x in m.recall("indexer storage",
                                                                kinds=["decision"])])
m.close()

print("== 11. Injector() executescript on a connection while another holds the write lock ==")
path = fresh("lock.db")
s = Store(path, busy_timeout_ms=300)
from aimemory import Injector
Injector(s)
other = sqlite3.connect(path, isolation_level=None)
other.execute("BEGIN IMMEDIATE")
other.execute("INSERT INTO events (user_id, kind, observed_at) VALUES ('x','y',1)")
t0 = time.time()
try:
    Injector(s)
    print(f"  Injector() ok in {1000*(time.time()-t0):.1f} ms while writer held lock")
except Exception as e:
    print(f"  Injector() raised after {1000*(time.time()-t0):.0f} ms:", e)
t0 = time.time()
try:
    s.record_request("r1", "ep", "u", "q")
    s.record_injections("r1", "ep", "u", [])
    print("  record_request ok")
except Exception as e:
    print(f"  record_request/injections raised after {1000*(time.time()-t0):.0f} ms:", e)
other.execute("ROLLBACK")
other.close()
s.close()

print("== 12. queue overflow drops captures ==")
path = fresh("queue.db")
slow = FakeEmbedder()
orig = slow.embed_documents


def slow_docs(texts):
    time.sleep(0.01)
    return orig(texts)


slow.embed_documents = slow_docs
m = MemorySystem.open(path, identity="u", embedder=slow, config=cfg(), background=True)
accepted = sum(1 for i in range(1000)
               if m.ingest_async([("user", f"distinct message number {i} about topic {i}")]))
m.drain(120)
print(f"  submitted 1000, accepted {accepted}, stats {m.writes.stats()}, live {len(m.all())}")
m.close()
print("WORK dir:", WORK)
