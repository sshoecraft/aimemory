"""Real-embedder probes: latency, truncation, floor vs lexical hit. Scratch only."""
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, "/src/aimemory")
from aimemory import Config, MemorySystem, embed  # noqa: E402
from aimemory.rankers import Fts5Ranker  # noqa: E402
from aimemory.store import Cue  # noqa: E402

WORK = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__)))
t0 = time.time()
e = embed.build()
print(f"embedder {e.name} dim={e.dim} load {time.time()-t0:.1f}s")


def med(fn, reps=7):
    fn()
    xs = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        xs.append(time.perf_counter() - t)
    return 1000 * float(np.median(xs))


short = "What is the staging host called?"
page = " ".join(["The agent must answer every numbered item with exactly one tool call and "
                 "must never restate the instructions in its reply."] * 40)
print(f"embed_query short: {med(lambda: e.embed_query(short)):.1f} ms")
print(f"embed_query ~{len(page.split())} words: {med(lambda: e.embed_query(page), 3):.1f} ms")
print(f"embed_documents 1 chunk (600 chars): "
      f"{med(lambda: e.embed_documents([page[:600]])):.1f} ms")


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


tail = " Question: what is the staging host called?"
a = e.embed_query(page)
b = e.embed_query(page + tail)
print(f"cosine(page, page+question at end) = {cos(a, b):.6f}  (1.0 = tail ignored)")
c = e.embed_query(short)
mem = e.embed_documents(["The staging host is called wren and runs Debian 13."])[0]
print(f"cosine(memory, short cue) = {cos(mem, c):.4f}; cosine(memory, page+cue) = {cos(mem, b):.4f}")

cfg = Config()
cfg.use_extractor = False
cfg.learn = False
cfg.explore = 0.0
m = MemorySystem.open(os.path.join(WORK, "floor.db"), identity="u", embedder=e, config=cfg,
                      background=False)
facts = [
    "The zxqv-7731 build flag breaks the ARM release.",
    "Ticket INC-48213 was caused by the nightly cron on db7.",
    "Our on-call rotation changes every Monday at 9am.",
    "I prefer short answers with code first.",
    "The staging host is called wren and runs Debian 13.",
]
for f in facts:
    m.remember(f)
for q in ["zxqv-7731", "INC-48213", "what broke in INC-48213?", "is zxqv-7731 safe to enable?"]:
    fts = Fts5Ranker().rank(m.store, "u", Cue(text=q, limit=40))
    hyb = m.recall(q)
    block = m.context(q)
    top = hyb[0] if hyb else None
    print(f"q={q!r}: fts top={fts[0].text[:30] if fts else None!r} | hybrid top cos="
          f"{top.cosine if top else 0:.3f} | context() -> "
          f"{'None' if block is None else block.shown}")

# A memory with no vector (embedding failed) found by FTS
m.store.db.execute("DELETE FROM vectors WHERE memory_id=(SELECT id FROM memories WHERE text LIKE 'Our on-call%')")
m.store.db.commit()
q = "when does the on-call rotation change?"
r = m.recall(q)
print("no-vector memory via FTS:", [(x.text[:25], round(x.cosine, 3)) for x in r][:3],
      "| context():", None if m.context(q) is None else m.context(q).text)
m.close()
