"""Label regimes: how much of the reranker's ceiling survives real labels?

The ceiling (`ceiling`, `lab`) fits the pairwise model on clean labels for
EVERY candidate of the trust region. Online, a label exists only for what was
shown -- the top cut of similarity order, plus an explored memory now and
then -- and it is the detector's reading of a reply, or a click. This command
fits the same model offline on each identity's training groups under each
label regime and scores the held-out groups, with no promotion gate and no
sequence, so the distance from the ceiling to the online result splits into
what the labels cost and what the online loop costs.

    python3 tools/bench regimes [--depth 32] [--seeds 3] [--regimes ...]
                                [--drop GROUP,...] [--l2 1.0]

Regimes:
    clean-all       every candidate labelled by evidence (the ceiling)
    clean-shown     only the static block's memories, labelled by evidence
    lexical-shown   only the static block, labelled by `used.detect` on the
                    gold answer (what `MemorySystem.reply` does)
    lexical-all     the detector run over every candidate, as if all shown
    click-shown     only the static block, by the position-based click model

`--drop` zeroes feature groups (see DROP) to see what each contributes.
"""

import numpy as np

from aimemory import features, rerank, terms, used

from . import metrics, simulators, splits

DROP = {
    "stats": ["used_rate", "labelled_log", "shown_log", "unused_log", "missed_log"],
    "cluster": ["cluster3", "cluster10"],
    "session": ["sess_max", "sess_count"],
    "time": ["has_time", "when_x_time", "age_log"],
    "digit": ["has_digit", "howmany_x_digit"],
    "lexical": ["overlap_idf", "overlap_count", "query_terms_log", "in_fts",
                "fts_rank_inv", "bm25_rel"],
    "kind": [n for n in features.NAMES if n.startswith("kind_") or n.startswith("attr_")],
}

REGIMES = ("clean-all", "clean-shown", "lexical-shown", "lexical-all", "click-shown")


def collect(bench, cfg, depth, static_block):
    """Per identity, per scorable question: the trust region, its feature rows,
    the static block and every regime's raw ingredients."""
    out = {}
    for identity in bench.identities:
        memory = bench.memory(identity, cfg)
        termstats = terms.stats_for(memory.store, identity.name)
        items = []
        for question in identity.questions:
            if not question.evidence:
                continue
            gathered, choice = static_block(memory, question.text)
            shown = choice.block.memories if choice.block else []
            top = gathered.found[:memory.per_read_max + depth]
            static = metrics.fraction(question.evidence, bench.turns(identity, shown))
            if not top:
                items.append({"question": question, "top": [], "static": static, "cut": 0})
                continue
            context = features.context_for(memory.store, identity.name, top, gathered.vector)
            X = features.compute(top, features.Query(question.text, termstats), {},
                                 0.25, context=context).astype(np.float64)
            turns = [bench.turns(identity, [m]) for m in top]
            evidence = [1.0 if t & question.evidence else 0.0 for t in turns]
            shown_ids = [m.id for m in shown]
            positions = choice.block.positions if choice.block else {}
            lexical_shown = {}
            lexical_all = {}
            if question.answer:
                for label in used.detect(shown, question.answer, question.text, termstats):
                    lexical_shown[label.memory_id] = label.value
                for label in used.detect(top, question.answer, question.text, termstats):
                    lexical_all[label.memory_id] = label.value
            items.append({"question": question, "top": top, "X": X, "turns": turns,
                          "evidence": evidence, "shown": shown_ids, "positions": positions,
                          "lexical_shown": lexical_shown, "lexical_all": lexical_all,
                          "static": static, "cut": len(shown)})
        memory.close()
        out[identity.name] = items
    return out


def labels_for(item, regime, rng):
    """One label per trust-region row (None = no label) under `regime`."""
    top = item["top"]
    shown = set(item["shown"])
    if regime == "clean-all":
        return list(item["evidence"])
    if regime == "clean-shown":
        return [item["evidence"][r] if m.id in shown else None for r, m in enumerate(top)]
    if regime == "lexical-shown":
        return [item["lexical_shown"].get(m.id) if m.id in shown else None for m in top]
    if regime == "lexical-all":
        return [item["lexical_all"].get(m.id) for m in top]
    if regime == "click-shown":
        relevant = {m.id for r, m in enumerate(top) if item["evidence"][r] and m.id in shown}
        clicked, _ = simulators.Click(0.5, 0.1).feedback(item["shown"], item["positions"],
                                                         relevant, rng)
        clicked = set(clicked)
        return [(1.0 if m.id in clicked else 0.0) if m.id in shown else None for m in top]
    raise ValueError(regime)


def request_of(item, labels, mask):
    X = item["X"] * mask
    shown = set(item["shown"])
    return {"request_id": item["question"].id, "at": 0.0, "rows": [
        {"memory_id": m.id, "retrieval_rank": r, "served_rank": r,
         "shown_pos": item["positions"].get(m.id), "injected": m.id in shown,
         "propensity": 1.0, "explore": False, "feature_version": features.FEATURE_VERSION,
         "features": features.pack(X[r:r + 1]), "label": labels[r], "weight": 1.0}
        for r, m in enumerate(item["top"])]}


def block_recall(item, model, mask):
    if not item["top"] or not item["cut"]:
        return item["static"]
    order = model.order(item["X"] * mask) if model is not None else list(range(len(item["top"])))
    got = set()
    for i in order[:item["cut"]]:
        got |= item["turns"][i]
    return metrics.fraction(item["question"].evidence, got)


def run(collected, regimes, seeds, l2, drop, pooled=False):
    """Per regime: fit on training groups, score held-out groups. `pooled`
    fits one model on every identity's training groups (one deployment
    serving them all) instead of one model per identity."""
    mask = np.ones(features.N_FEATURES)
    for group in drop:
        for name in DROP[group]:
            mask[features.INDEX[name]] = 0.0
    results = {}
    for regime in regimes:
        held, base, coverage = [], [], []
        for seed in range(seeds):
            per_identity = {}
            for name, items in collected.items():
                rng = simulators.seeded(seed, name, regime)
                train_q, test_q = splits.group_split([it["question"] for it in items], seed)
                test_ids = {q.id for q in test_q}
                train = []
                for item in items:
                    if item["question"].id in test_ids or not item["top"]:
                        continue
                    labels = labels_for(item, regime, rng)
                    if any(v is not None and v >= 0.5 for v in labels) and \
                            any(v is not None and v < 0.5 for v in labels):
                        train.append(request_of(item, labels, mask))
                coverage.append(len(train) / max(1, len(items) - len(test_ids)))
                per_identity[name] = (train, test_ids)
            shared = None
            if pooled:
                everything = [r for train, _ in per_identity.values() for r in train]
                shared = rerank.fit(everything, l2=l2) if everything else None
            for name, items in collected.items():
                train, test_ids = per_identity[name]
                model = shared if pooled else (rerank.fit(train, l2=l2) if train else None)
                for item in items:
                    if item["question"].id in test_ids:
                        held.append(block_recall(item, model, mask))
                        base.append(item["static"])
        deltas = [h - b for h, b in zip(held, base) if h is not None and b is not None]
        mean, lo, hi = metrics.bootstrap_fast(deltas, seed=1)
        results[regime] = (metrics.mean(base), metrics.mean(held), mean, lo, hi,
                           metrics.mean(coverage))
        print(f"  {regime:<14} static {metrics.mean(base):.1%} learned {metrics.mean(held):.1%}"
              f"  delta {mean * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}]"
              f"  training requests with a pair: {metrics.mean(coverage):.0%}", flush=True)
    return results


def main(bench, cfg, args, static_block):
    """Every combination of scope (per identity / pooled), L2 strength and
    dropped group runs on one collection: the collection is the slow part."""
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    drop = [d.strip() for d in (args.drop or "").split(",") if d.strip()]
    l2s = [float(v) for v in str(args.l2).split(",") if v.strip()]
    variants = [drop] + [drop + [g.strip()] for g in (args.drop_each or "").split(",")
                         if g.strip()]
    scopes = (True,) if args.pooled_only else ((False, True) if args.pooled else (False,))
    collected = collect(bench, cfg, args.depth, static_block)
    out = {}
    for pooled in scopes:
        for l2 in l2s:
            for dropped in variants:
                print(f"\n  regimes: depth {args.depth}, {args.seeds} group-split seeds, l2 {l2}, "
                      f"dropped {dropped or 'nothing'}, "
                      f"{'pooled' if pooled else 'per identity'}", flush=True)
                out[(pooled, l2, tuple(dropped))] = run(collected, regimes, args.seeds, l2,
                                                        dropped, pooled=pooled)
    return out


__all__ = ["main", "collect", "run", "REGIMES", "DROP"]
