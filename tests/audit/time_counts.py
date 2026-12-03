"""Time the scorer's request-path cache rebuild after one new outcome. Scratch only."""
import glob, os, sys, time
sys.path.insert(0, "/src/aimemory")
from aimemory import Config, MemorySystem
cfg = Config(); cfg.use_extractor = False; cfg.explore = 0.0; cfg.learn = True
for path in sorted(glob.glob(os.path.join(sys.argv[1], "learn*.db"))):
    m = MemorySystem.open(path, identity="u", with_embedder=False, config=cfg, background=False)
    t0 = time.perf_counter(); m.context("m123 m456 m789"); t1 = time.perf_counter()
    m.store.record_outcome("u", "epX", "success")
    t2 = time.perf_counter(); m.context("m123 m456 m789"); t3 = time.perf_counter()
    m.context("m123 m456 m789"); t4 = time.perf_counter()
    print(f"{os.path.basename(path)}: first context {1000*(t1-t0):.0f} ms; "
          f"context after 1 new outcome {1000*(t3-t2):.0f} ms; cached {1000*(t4-t3):.1f} ms")
    m.close()
