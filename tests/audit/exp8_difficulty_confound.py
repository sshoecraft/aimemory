"""Memories have NO effect on outcomes; only the request family does (deploy
fails 70%, tests succeed 90%). Does the scorer get promoted anyway, and what
does it then do to memories for deploy requests?"""
import os, sys, tempfile, random, time
sys.path.insert(0, "/src/aimemory")
import numpy as np
from aimemory import Config, MemorySystem
from exp6_correlated_promotion import DEPLOY, TESTS, SERVICES, VEC, emb

here = os.path.dirname(os.path.abspath(__file__))
EPISODES = int(sys.argv[1]) if len(sys.argv) > 1 else 300
SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
promoted = 0
for seed in range(SEEDS):
    d = tempfile.mkdtemp(dir=here)
    cfg = Config(); cfg.use_extractor = False; cfg.explore = 0.0; cfg.procedures = False
    cfg.learn_retrain = 10 ** 9; cfg.learn_min_mlp = 10 ** 9
    m = MemorySystem.open(os.path.join(d, "m.db"), identity="t", embedder=emb, config=cfg,
                          background=False, rng=random.Random(seed))
    m.scorer.rng = np.random.default_rng(seed)
    ids = [m.remember(f"Note {i}: the {SERVICES[i % 10]} team uses runbook page {i * 7} "
                      f"and deploys on {['monday', 'tuesday', 'thursday'][i % 3]}.").id
           for i in range(24)]
    rng = random.Random(seed)
    st = m.store
    t0 = time.time() - EPISODES * 60
    for i in range(EPISODES):
        fam = rng.choice(["deploy", "tests"])
        text = rng.choice(DEPLOY if fam == "deploy" else TESTS).format(s=rng.choice(SERVICES))
        ep, req, at = f"e{i}", f"r{i}", t0 + i * 60
        st.record_request(req, ep, "t", text, VEC[text], at=at)
        rows = st.by_ids(rng.sample(ids, 8))
        for r in rows:
            r.cosine = 0.55 + 0.1 * rng.random()
        st.record_injections(req, ep, "t", rows, at=at)
        ok = rng.random() < (0.3 if fam == "deploy" else 0.9)
        st.record_outcome("t", ep, "success" if ok else "failure", at=at + 1)
    rep = m.retrain()
    tr = rep["tried"][0]
    promoted += rep["promoted"] is not None
    cands = st.by_ids(ids)
    for c in cands:
        c.cosine = 0.6
    _, base = m.scorer.score(VEC[DEPLOY[0].format(s="billing")], cands)
    pd = [c.p_help for c in cands]
    m.scorer.score(VEC[TESTS[0].format(s="billing")], cands)
    pt = [c.p_help for c in cands]
    thr = base - cfg.learn_margin
    print(f"seed {seed}: promoted={rep['promoted']} fixed={tr['fixed']} broken={tr['broken']} "
          f"loss {tr['loss']} vs {tr['loss_in_use']}; base={base:.2f} threshold={thr:.2f}; "
          f"deploy request: {sum(p < thr for p in pd)}/24 memories dropped "
          f"(median p {np.median(pd):.2f}); tests request: {sum(p < thr for p in pt)}/24 dropped")
    m.close()
print("episodes", EPISODES, "promoted", promoted, "/", SEEDS)
