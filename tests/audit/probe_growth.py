"""Trimmed-history capture loss; learning-record growth cost. Scratch only."""
import os
import sys
import tempfile
import time
import uuid

import numpy as np

sys.path.insert(0, "/src/aimemory")
from aimemory import Config, MemorySystem, Store, embed  # noqa: E402

WORK = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__)))
cfg = Config()
cfg.use_extractor = False
cfg.learn = False
cfg.explore = 0.0

print("== trimmed history: client keeps a sliding window of 3 user messages ==")
m = MemorySystem.open(os.path.join(WORK, "trim.db"), identity="u", with_embedder=False,
                      config=cfg, background=False)
conv = m.conversation()
history = []
said = []
for i in range(8):
    text = f"Fact number {i}: the service called svc{i} listens on port {8000 + i}."
    said.append(text)
    history.append({"role": "user", "content": text})
    window = history[-3:]
    turn = conv.begin(window)
    conv.end(turn, {"role": "assistant", "content": "ok"})
stored = {x.text for x in m.all()}
print(f"user said {len(said)} facts; stored {len(stored)}; lost: "
      f"{[s[:14] for s in said if s not in stored]}")
m.close()

print("== learning record cost: labelled_injections / base_rate / update_suspicion ==")


class FakeEmbedder(embed.Embedder):
    name = "fake"
    dim = 768

    def embed_documents(self, texts):
        return [np.zeros(768, np.float32) for _ in texts]

    def embed_query(self, text):
        return np.zeros(768, np.float32)


rng = np.random.default_rng(1)
for n_requests in (5000, 50000):
    path = os.path.join(WORK, f"learn{n_requests}.db")
    s = Store(path)
    now = time.time()
    s.db.executemany("INSERT INTO memories (user_id, text, text_key, created_at, last_seen_at) "
                     "VALUES ('u', ?, ?, ?, ?)",
                     [(f"m{i}", f"m{i}", now, now) for i in range(2000)])
    req, inj, out = [], [], []
    vec = np.zeros(768, np.float32).tobytes()
    for r in range(n_requests):
        ep = f"ep{r // 5}"
        rid = uuid.uuid4().hex
        at = now - (n_requests - r) * 60
        req.append((rid, ep, "u", "q" * 300, "fake", 768, vec, at))
        for rank, mid in enumerate(rng.choice(2000, size=8, replace=False)):
            inj.append((rid, ep, "u", int(mid) + 1, rank, 0.0, 0.6, None, 0, at))
        if r % 5 == 4:
            out.append(("u", ep, "success" if rng.random() < 0.7 else "failure", at + 1))
    s.db.executemany("INSERT INTO requests VALUES (?,?,?,?,?,?,?,?)", req)
    s.db.executemany("INSERT INTO injections VALUES (?,?,?,?,?,?,?,?,?,?)", inj)
    s.db.executemany("INSERT INTO outcomes (user_id, episode_id, result, at) VALUES (?,?,?,?)", out)
    s.db.commit()
    s.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    size = os.path.getsize(path)
    t0 = time.perf_counter()
    rows = s.labelled_injections("u")
    t_li = time.perf_counter() - t0
    t0 = time.perf_counter()
    ids = list({r[3] for r in inj[-40:]})  # an episode's worth of injected ids
    s.update_suspicion("u", ids)
    t_us = time.perf_counter() - t0
    print(f"requests={n_requests:>6} injections={len(inj):>7} outcomes={len(out):>6} "
          f"db={size/2**20:6.1f} MiB  labelled_injections {t_li*1000:7.0f} ms ({len(rows)} units)  "
          f"update_suspicion({len(ids)} ids) {t_us*1000:8.0f} ms")
    s.close()
