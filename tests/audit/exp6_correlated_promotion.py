"""No-signal data: random outcomes. Units per outcome = 8 (shared label) vs 1.
How often does the promotion check accept a candidate anyway? Also times an
MLP-stage retrain at realistic size with real embeddings."""
import os, sys, tempfile, random, time
sys.path.insert(0, "/src/aimemory")
import numpy as np
from aimemory import Config, MemorySystem, embed

DEPLOY = ["how do I deploy the {s} service to production", "ship {s} to prod tonight",
          "roll out the new {s} build to the live cluster", "what are the steps to release {s}",
          "push {s} to production safely"]
TESTS = ["the {s} unit tests are failing", "run the {s} test suite before merging",
         "pytest for {s} is red", "how do I execute the integration tests for {s}",
         "check that {s} passes its tests"]
SERVICES = ["billing", "search", "auth", "indexer", "gateway", "ledger", "notifier",
            "scheduler", "exporter", "profile"]
TEXTS = [t.format(s=s) for t in DEPLOY + TESTS for s in SERVICES]

emb = embed.build()
VEC = {t: emb.embed_query(t) for t in TEXTS}
here = os.path.dirname(os.path.abspath(__file__))


def trial(seed, per_episode, episodes, mlp=False):
    d = tempfile.mkdtemp(dir=here)
    cfg = Config(); cfg.use_extractor = False; cfg.explore = 0.0; cfg.procedures = False
    cfg.learn_retrain = 10 ** 9
    if not mlp:
        cfg.learn_min_mlp = 10 ** 9
    m = MemorySystem.open(os.path.join(d, "m.db"), identity="t", embedder=emb, config=cfg,
                          background=False, rng=random.Random(seed))
    m.scorer.rng = np.random.default_rng(seed)
    ids = [m.remember(f"Note {i}: the {SERVICES[i % 10]} team uses runbook page {i * 7} "
                      f"and deploys on {['monday', 'tuesday', 'thursday'][i % 3]}.").id
           for i in range(24)]
    rng = random.Random(seed)
    st = m.store
    t0 = time.time() - episodes * 60
    for i in range(episodes):
        text = rng.choice(TEXTS)
        ep, req, at = f"e{i}", f"r{i}", t0 + i * 60
        st.record_request(req, ep, "t", text, VEC[text], at=at)
        rows = st.by_ids(rng.sample(ids, per_episode))
        for r in rows:
            r.cosine = 0.55 + 0.1 * rng.random()
        st.record_injections(req, ep, "t", rows, at=at)
        st.record_outcome("t", ep, rng.choice(["success", "failure"]), at=at + 1)
    t = time.perf_counter()
    rep = m.retrain()
    dt = time.perf_counter() - t
    m.close()
    return rep, dt


if __name__ == "__main__":
    for per, eps in ((8, 300), (1, 2400)):
        promoted = 0
        details = []
        for seed in range(12):
            rep, dt = trial(seed, per, eps)
            promoted += rep["promoted"] is not None
            tr = rep["tried"][0] if rep["tried"] else {}
            details.append((tr.get("fixed"), tr.get("broken"), tr.get("loss"), tr.get("loss_in_use")))
        print(f"{per} units/outcome, {eps} outcomes: false promotions {promoted}/12; "
              f"(fixed, broken, loss, loss_in_use) samples {details[:4]}")
    rep, dt = trial(99, 8, 300, mlp=True)
    print(f"MLP-target retrain on {rep['units']} units: {dt:.2f} s; tried "
          f"{[(t['stage'], t['accepted']) for t in rep['tried']]}")
