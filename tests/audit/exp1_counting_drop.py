"""Does ONE failed episode drop every memory it injected, at the counting stage?"""
import os, sys, tempfile, random
sys.path.insert(0, "/src/aimemory")
from aimemory import Config, MemorySystem

d = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__)))
cfg = Config(); cfg.use_extractor = False; cfg.explore = 0.0; cfg.procedures = False
m = MemorySystem.open(os.path.join(d, "m.db"), identity="t", with_embedder=False,
                      config=cfg, background=False, rng=random.Random(0))
deploy = [m.remember(t).id for t in [
    "deploy production via the bastion blue green script",
    "deploy production requires the release tag first",
    "deploy production on fridays is forbidden by policy"]]
other = m.remember("billing service owner is team falcon").id
# establish a base success rate of ~0.8 with 10 episodes on an unrelated memory
for i in range(10):
    b = m.context("billing service owner", episode=f"b{i}")
    m.outcome(f"b{i}", "success" if i < 8 else "failure")
print("profile", m.profile, "stage", m.scorer.model.stage)
blk = m.context("deploy production", episode="e1")
print("before failure injected:", [x.id for x in blk.memories])
m.outcome("e1", "failure")
blk = m.context("deploy production", episode="e2")
print("after ONE failure injected:", None if blk is None else [x.id for x in blk.memories])
cands = m.recall("deploy production")
p, base = m.scorer.score(None, cands)
print("base_success", round(base, 3), "threshold", round(base - cfg.learn_margin, 3))
print("p_help", {c.id: round(v, 3) for c, v in zip(cands, p)})
print("suspects:", [s.id for s in m.suspects()])
m.close()
