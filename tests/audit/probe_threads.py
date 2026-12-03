"""Thread-affinity and handle leaks. Scratch only."""
import os, sys, tempfile, threading
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "/src/aimemory")
from aimemory import Config, MemorySystem
WORK = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__)))
cfg = Config(); cfg.use_extractor = False; cfg.learn = False
m = MemorySystem.open(os.path.join(WORK, "t.db"), identity="u", with_embedder=False, config=cfg)
m.remember("The staging host is called wren.")
with ThreadPoolExecutor(2) as pool:
    try:
        print("context from pool thread:", pool.submit(m.context, "staging host").result())
    except Exception as e:
        print("context from pool thread raised:", type(e).__name__, e)
before = len(os.listdir(f"/proc/{os.getpid()}/fd"))
for _ in range(200):
    m.for_thread().context("staging host")
after = len(os.listdir(f"/proc/{os.getpid()}/fd"))
print(f"open fds before {before}, after 200 for_thread() calls without close: {after}")
m.close()
