"""LongMemEval cold transfer: do weights learned on one deployment hurt another?

LongMemEval gives each question its own haystack, so nothing can be learned
per identity there. What it can show is whether a reranker learned elsewhere
(saved by `online --deployment`) makes retrieval worse on conversations it
never saw. The main criterion allows at most 1 point of block recall below
similarity order.

    python3 tools/bench longmemeval [--models results/models/*.npz] [--limit N]

Every haystack lives in one store (each question an identity: none sees
another's memories), built once and cached. aimemory stores user turns only,
so a question whose evidence is only in assistant turns is unanswerable by
design and reported apart; abstention questions (`_abs`) have no evidence and
count only toward the leak line.
"""

import glob
import os
import statistics

from aimemory import Config, MemorySystem, features, recall, rerank
from aimemory import gate as gatelib

from . import build, datasets, embedcache, metrics
from .regimes import DROP


def gather_for(memory, text):
    return recall.gather(memory.binding, memory.identity, text, memory.per_read_max,
                         memory.relevance_floor, memory.pinned_budget, present="",
                         keep_raw=True)


def block_for(memory, text, policy, gathered=None, gate=None):
    """The block `policy` serves for `text`, behind `gate` when one is given.
    Neither the gate nor `choose` changes `gathered`, so one gather serves
    every policy compared."""
    gathered = gathered if gathered is not None else gather_for(memory, text)
    if gate is not None:
        row = recall.gate_decision(memory.store, memory.identity, gathered,
                                   memory.relevance_floor, gate)
        if row is not None and row["blocked"]:
            gathered = recall.Gathered(gathered.query, gathered.vector, gathered.pinned, [],
                                       gathered.raw)
    choice = recall.choose(memory.store, memory.identity, gathered, memory.per_read_max,
                           memory.token_budget, memory.pinned_budget, policy=policy,
                           explore=0.0, depth=memory.config.rerank_depth, holdback=0.0,
                           rng=memory.rng, learning=False,
                           half_life_days=memory.config.half_life_days)
    return choice.block


def without(model, names):
    """A copy of `model` with the weights of the features `names` zeroed:
    what the model does on this data without that group."""
    theta = model.theta.copy()
    for name in names:
        theta[features.INDEX[name]] = 0.0
    return rerank.Reranker(model.mean, model.std, theta)


def gate_for(model_path):
    """The relevance gate saved beside a reranker (models/gates/<same name>),
    or None when the run promoted none."""
    path = os.path.join(os.path.dirname(model_path), "gates", os.path.basename(model_path))
    if not os.path.exists(path):
        return None
    with open(path, "rb") as handle:
        return gatelib.Gate.from_bytes(handle.read())


def load_model(path):
    with open(path, "rb") as handle:
        model = rerank.Reranker.from_bytes(handle.read())
    if model is None:
        raise SystemExit(f"{path}: saved with another feature layout")
    return model


def main(args, results_dir):
    base = datasets.bench_dir()
    cache = embedcache.open_cache(base)
    identities = datasets.load_longmemeval(limit=args.limit)
    cache.warm(queries=[q.text for i in identities for q in i.questions])
    built = build.build_deployment(identities, cache, base, "dated")
    cfg = Config()
    cfg.use_extractor = False
    cfg.procedures = False
    cfg.explore = 0.0
    cfg.holdback = 0.0
    if args.floor is not None:
        cfg.relevance_floor = args.floor
    paths = []
    for pattern in args.models or [os.path.join(results_dir, "models", "*.npz")]:
        paths.extend(sorted(glob.glob(pattern)))
    models = [(os.path.basename(p) + ("+gate" if gate_for(p) else ""), load_model(p),
               gate_for(p)) for p in paths]
    groups = [g.strip() for g in (getattr(args, "drop_each", "") or "").split(",") if g.strip()]
    if groups:
        models = models + [(f"{name}-{group}", without(model, DROP.get(group, [group])), gate)
                           for name, model, gate in models for group in groups]
    print(f"  {len(identities)} LongMemEval questions, {len(models)} saved models", flush=True)

    root = MemorySystem.open(built.path, identity=identities[0].name, embedder=cache,
                             config=cfg, background=False)
    rows = []
    leaks = []
    model_leaks = {name: [] for name, _, _ in models}
    for identity in identities:
        question = identity.questions[0]
        memory = root.for_identity(identity.name)
        gathered = gather_for(memory, question.text)
        static_block = block_for(memory, question.text, None, gathered)
        if question.abstain:
            leaks.append(len(static_block.memories) if static_block else 0)
            for name, model, gate in models:
                block = block_for(memory, question.text, model, gathered, gate)
                model_leaks[name].append(len(block.memories) if block else 0)
            continue
        if not question.evidence:
            continue
        static_turns = built.turns_of(m.id for m in static_block.memories) \
            if static_block else set()
        row = {"question": question.id, "category": question.category,
               "static": metrics.fraction(question.evidence, static_turns)}
        for name, model, gate in models:
            block = block_for(memory, question.text, model, gathered, gate)
            turns = built.turns_of(m.id for m in block.memories) if block else set()
            row[name] = metrics.fraction(question.evidence, turns)
        rows.append(row)
    root.close()

    unanswerable = sum(1 for i in identities
                       if i.questions[0].unanswerable and not i.questions[0].abstain)
    static = metrics.mean(r["static"] for r in rows)
    print(f"  scored {len(rows)} questions ({unanswerable} unanswerable by design, "
          f"{len(leaks)} abstentions): static block recall {static:.2%}")
    if leaks:
        print(f"  abstentions: {sum(1 for n in leaks if n) / len(leaks):.0%} injected "
              f"something, {statistics.mean(leaks):.1f} memories on average")
    worst = None
    for name, _, _ in models:
        mean, lo, hi = metrics.bootstrap_fast([r[name] - r["static"] for r in rows], seed=1)
        worst = mean if worst is None else min(worst, mean)
        injected = model_leaks[name]
        abstained = (f"; abstentions {sum(1 for n in injected if n) / len(injected):.0%} "
                     f"injected") if injected else ""
        print(f"  {name}: learned {metrics.mean(r[name] for r in rows):.2%} delta "
              f"{mean * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}] -> "
              f"{'PASS' if mean * 100 >= -1.0 else 'FAIL'} (no more than 1 point below)"
              f"{abstained}")
    by_type = {}
    for row in rows:
        by_type.setdefault(row["category"], []).append(row)
    for category, group in sorted(by_type.items(), key=lambda kv: str(kv[0])):
        cells = " ".join(f"{metrics.mean(r[name] for r in group) - metrics.mean(r['static'] for r in group):+.3f}"
                         for name, _, _ in models)
        print(f"    {str(category):<28} n={len(group):>4} static "
              f"{metrics.mean(r['static'] for r in group):.1%}  deltas {cells}")
    return rows, worst


__all__ = ["main"]
