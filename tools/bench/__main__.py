"""aimemory's evaluation bench.

    python3 tools/bench static  [--legacy] [--profiles fts,hybrid] [--floor F]
    python3 tools/bench ceiling [--depths 4,12,32]
    python3 tools/bench detector
    python3 tools/bench online  [--simulators lexical,click] [--seeds 5] [--split group]
    python3 tools/bench leak
    python3 tools/bench online  --deployment [...]   (one store, one reranker for all)
    python3 tools/bench regimes [--pooled] [--l2 1,10,100] [--drop-each GROUPS]
    python3 tools/bench longmemeval [--models results/models/*.npz] [--limit N]
    python3 tools/bench report  [results files]

Everything runs on CPU. Vectors are cached under AIMEM_BENCH_DIR (default
~/.cache/aimemory/bench), so only the first run embeds. Results go to
<bench dir>/results/*.jsonl with the configuration, seed and dataset hash on
every row. docs/bench.md says what each command measures and the gates its
numbers are judged against; those gates were written before the learner.

The read path measured is the shipped one: `recall.gather` (retrieval, the
cosine floor, the identity hop) and `recall.choose` (reranker, exploration,
packing), on stores built with the real `Store.add`. The learner is driven
through the real label and retrain path (`MemorySystem.feedback`/`reply`).
"""

import argparse
import json
import os
import random
import re
import statistics
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from bench import build, datasets, embedcache, metrics, simulators, splits  # noqa: E402

from aimemory import Config, MemorySystem, features, recall, rerank, terms, used  # noqa: E402
from aimemory import gate as gatelib  # noqa: E402

#: Questions no LoCoMo conversation bears on. The right block for each is
#: empty; every memory injected is a leak. (The same ten as tools/benchmark.py.)
OFF_TOPIC = [
    "What is the boiling point of water at sea level?",
    "Write me a haiku about the ocean.",
    "How do I reverse a linked list in C?",
    "What is the capital of Australia?",
    "Explain the difference between TCP and UDP.",
    "Convert 72 degrees Fahrenheit to Celsius.",
    "Who wrote Pride and Prejudice?",
    "What does the HTTP status code 418 mean?",
    "Summarise the plot of Hamlet in two sentences.",
    "How many bytes are in a kilobyte?",
]

#: LoCoMo identities the detector's thresholds are tuned on; the rest are the
#: held-out report.
TUNE = ("conv-26", "conv-30", "conv-41", "conv-42", "conv-43", "conv-44")


# -- setup --------------------------------------------------------------------------

def results_dir(args):
    path = args.results or os.path.join(datasets.bench_dir(), "results")
    os.makedirs(path, exist_ok=True)
    return path


def bench_config(args):
    cfg = Config()
    cfg.use_extractor = False
    cfg.procedures = False
    cfg.explore = 0.0
    cfg.holdback = 0.0
    if not hasattr(cfg, "rerank_depth"):
        cfg.rerank_depth = 12
    if getattr(args, "floor", None) is not None:
        cfg.relevance_floor = args.floor
    if getattr(args, "depth", None) is not None:
        cfg.rerank_depth = args.depth
    return cfg


class Bench:
    """The loaded dataset, its stores and the cached embedder.

    With `deployment`, every identity lives in ONE store, as one aimemory
    deployment serving ten users would: each sees only its own memories, and
    what is kept per database (the "database"-scope reranker) is shared."""

    def __init__(self, args, legacy=False, deployment=False):
        self.args = args
        self.base = datasets.bench_dir()
        self.legacy = legacy
        self.variant = "legacy" if legacy else "dated"
        self.cache = embedcache.open_cache(self.base)
        self.identities = datasets.load_locomo(legacy=legacy)
        if getattr(args, "only", None):
            wanted = set(args.only.split(","))
            self.identities = [i for i in self.identities if i.name in wanted]
        self.cache.warm(queries=[q.text for i in self.identities for q in i.questions]
                        + OFF_TOPIC)
        self.deployment = None
        if deployment:
            self.deployment = build.build_deployment(self.identities, self.cache, self.base,
                                                     self.variant)
            self.built = {i.name: self.deployment for i in self.identities}
        else:
            self.built = {i.name: build.build(i, self.cache, self.base, self.variant)
                          for i in self.identities}
        self.workdir = tempfile.mkdtemp(prefix="aimbench-")

    def memory(self, identity, cfg, seed=0, profile=None, path=None):
        """A handle on a private copy of the identity's store, or on `path`
        (a deployment copy several handles share)."""
        if path is None:
            built = self.built[identity.name]
            path = built.working_copy(tempfile.mkdtemp(dir=self.workdir))
        return MemorySystem.open(path, identity=identity.name, embedder=self.cache,
                                 config=cfg, profile=profile or cfg.retrieval_mode,
                                 background=False, rng=random.Random(seed))

    def turns(self, identity, memories):
        """Evidence turn ids a list of memories holds."""
        built = self.built[identity.name]
        if self.legacy:
            # tools/benchmark.py matched on the memory's `source`: the first
            # turn of identical text only.
            return {m.source for m in memories}
        return built.turns_of(m.id for m in memories)

    def turn_sets(self, identity, memories):
        built = self.built[identity.name]
        if self.legacy:
            return [{m.source} for m in memories]
        return [built.memory_turns.get(m.id, set()) for m in memories]


def static_block(memory, text, record=False, policy=None, gate=None):
    """The block similarity order serves (or `policy`, a reranker; behind
    `gate`, a relevance gate, when given), plus what gather found."""
    gathered = recall.gather(memory.binding, memory.identity, text, memory.per_read_max,
                             memory.relevance_floor, memory.pinned_budget, present="",
                             keep_raw=True)
    if gate is not None:
        row = recall.gate_decision(memory.store, memory.identity, gathered,
                                   memory.relevance_floor, gate)
        if row is not None and row["blocked"]:
            gathered = recall.Gathered(gathered.query, gathered.vector, gathered.pinned, [],
                                       gathered.raw)
    choice = recall.choose(memory.store, memory.identity, gathered, memory.per_read_max,
                           memory.token_budget, memory.pinned_budget, policy=policy,
                           explore=0.0, depth=memory.config.rerank_depth,
                           holdback=0.0, rng=memory.rng, learning=False,
                           half_life_days=memory.config.half_life_days)
    return gathered, choice


def write_rows(path, rows):
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=str) + "\n")
    print(f"  wrote {path}")


def category_table(rows, columns, title):
    print(f"\n  {title}")
    head = "  " + f"{'category':>10} {'n':>5} " + " ".join(f"{c:>9}" for c in columns)
    print(head)
    print("  " + "-" * (len(head) - 2))
    groups = {}
    for row in rows:
        groups.setdefault(row["category"], []).append(row)
    for category in sorted(groups, key=lambda c: (c is None, str(c))):
        group = groups[category]
        cells = " ".join(f"{metrics.mean(r[c] for r in group):>9.1%}" for c in columns)
        print(f"  {('cat ' + str(category)):>10} {len(group):>5} {cells}")
    cells = " ".join(f"{metrics.mean(r[c] for r in rows):>9.1%}" for c in columns)
    print(f"  {'OVERALL':>10} {len(rows):>5} {cells}")


# -- static -------------------------------------------------------------------------

def cmd_static(args):
    bench = Bench(args, legacy=args.legacy)
    out = []
    for profile in [p.strip() for p in args.profiles.split(",") if p.strip()]:
        rows, leaks = [], []
        cfg = bench_config(args)
        cfg.retrieval_mode = profile
        for identity in bench.identities:
            memory = bench.memory(identity, cfg, profile=profile)
            for question in identity.questions:
                if not question.evidence:
                    continue
                start = time.time()
                gathered, choice = static_block(memory, question.text)
                elapsed = time.time() - start
                ranked = bench.turn_sets(identity, gathered.found)
                shown = choice.block.memories if choice.block else []
                block_turns = bench.turns(identity, shown)
                ev = question.evidence
                row = {"identity": identity.name, "question": question.id,
                       "category": question.category, "profile": profile,
                       "floor": memory.relevance_floor,
                       "recall10": metrics.recall_at(ev, ranked, 10),
                       "block": metrics.fraction(ev, block_turns),
                       "complete": float(ev <= block_turns), "any": float(bool(ev & block_turns)),
                       "r8": metrics.recall_at(ev, ranked, 8),
                       "r12": metrics.recall_at(ev, ranked, 12),
                       "r20": metrics.recall_at(ev, ranked, 20),
                       "r40": metrics.recall_at(ev, ranked, 40),
                       "candidates": len(gathered.found),
                       "binds": float(len(gathered.found) > memory.per_read_max),
                       "shown": len(shown), "oversized": choice.block.oversized
                       if choice.block else 0, "elapsed": elapsed}
                if gathered.raw is not None and memory.relevance_floor > 0:
                    raw = bench.turn_sets(identity, gathered.raw)
                    in_raw = set().union(*raw) if raw else set()
                    above = set().union(*ranked) if ranked else set()
                    row["below_floor"] = metrics.fraction(ev, (in_raw - above) & ev)
                rows.append(row)
            for probe in OFF_TOPIC:
                _, choice = static_block(memory, probe)
                leaks.append(len(choice.block.memories) if choice.block else 0)
            memory.close()
        columns = ["recall10", "block", "complete", "any", "r12", "r20", "r40", "binds"]
        category_table(rows, columns, f"profile={profile} floor={cfg.relevance_floor} "
                                      f"variant={bench.variant}")
        lat = sorted(r["elapsed"] for r in rows)
        print(f"  retrieval p50 {statistics.median(lat) * 1000:.1f}ms "
              f"p95 {lat[int(0.95 * (len(lat) - 1))] * 1000:.1f}ms; "
              f"mean candidates {metrics.mean(r['candidates'] for r in rows):.1f}")
        if any("below_floor" in r for r in rows):
            print(f"  evidence below the floor: "
                  f"{metrics.mean(r.get('below_floor') for r in rows):.1%} of evidence turns")
        print(f"  off-topic: {sum(1 for n in leaks if n) / len(leaks):.0%} of {len(leaks)} "
              f"unrelated probes injected something, {statistics.mean(leaks):.1f} memories "
              f"on average (right answer: 0)")
        out.extend(rows)
    path = os.path.join(results_dir(args), f"static-{bench.variant}-{int(time.time())}.jsonl")
    write_rows(path, out)


# -- ceiling ------------------------------------------------------------------------

def request_dict(top, X, labels):
    return {"request_id": "", "at": 0.0, "rows": [
        {"memory_id": m.id, "retrieval_rank": r, "served_rank": r, "shown_pos": None,
         "injected": False, "propensity": 1.0, "explore": False,
         "feature_version": features.FEATURE_VERSION, "features": features.pack(X[r:r + 1]),
         "label": float(labels[r]), "weight": 1.0} for r, m in enumerate(top)]}


def pick(order, top, cut):
    return [top[i] for i in order[:cut]]


def cmd_ceiling(args):
    bench = Bench(args)
    cfg = bench_config(args)
    depths = [int(d) for d in args.depths.split(",")]
    summary = []
    for depth in depths:
        rows = []
        for identity in bench.identities:
            memory = bench.memory(identity, cfg)
            termstats = terms.stats_for(memory.store, identity.name)
            items = []
            for question in identity.questions:
                if not question.evidence:
                    continue
                gathered, choice = static_block(memory, question.text)
                cut = len(choice.block.memories) if choice.block else 0
                top = gathered.found[:memory.per_read_max + depth]
                if not top:
                    items.append((question, [], None, [], cut, choice))
                    continue
                context = features.context_for(memory.store, identity.name, top,
                                               gathered.vector)
                X = features.compute(top, features.Query(question.text, termstats), {}, 0.25,
                                     context=context)
                labels = [1.0 if bench.turns(identity, [m]) & question.evidence else 0.0
                          for m in top]
                items.append((question, top, X, labels, cut, choice))
            model = rerank.fit([request_dict(t, X, lab) for _, t, X, lab, _, _ in items
                                if t and sum(lab) > 0], l2=args.l2)
            train_q, test_q = splits.group_split([it[0] for it in items], seed=0)
            test_ids = {q.id for q in test_q}
            cv_model = rerank.fit([request_dict(t, X, lab) for q, t, X, lab, _, _ in items
                                   if t and sum(lab) > 0 and q.id not in test_ids], l2=args.l2)
            for question, top, X, labels, cut, choice in items:
                ev = question.evidence
                static_turns = bench.turns(identity, choice.block.memories) if choice.block \
                    else set()
                row = {"identity": identity.name, "category": question.category,
                       "depth": depth, "static": metrics.fraction(ev, static_turns)}
                if top:
                    oracle = sorted(range(len(top)), key=lambda i: (-labels[i], i))
                    row["oracle"] = metrics.fraction(
                        ev, bench.turns(identity, pick(oracle, top, cut)))
                    row["fitted"] = metrics.fraction(
                        ev, bench.turns(identity, pick(model.order(X), top, cut))) \
                        if model else row["static"]
                    if question.id in test_ids:
                        row["cv"] = metrics.fraction(
                            ev, bench.turns(identity, pick(cv_model.order(X), top, cut))) \
                            if cv_model else row["static"]
                        row["cv_static"] = row["static"]
                else:
                    row["oracle"] = row["fitted"] = row["static"]
                rows.append(row)
            memory.close()
        static = metrics.mean(r["static"] for r in rows)
        oracle = metrics.mean(r["oracle"] for r in rows)
        fitted = metrics.mean(r["fitted"] for r in rows)
        cv = metrics.mean(r.get("cv") for r in rows)
        cv_static = metrics.mean(r.get("cv_static") for r in rows)
        print(f"\n  depth {depth} (top {cfg.inject_max + depth}): static block recall "
              f"{static:.1%}, oracle reorder {oracle:.1%} ({(oracle - static) * 100:+.1f}), "
              f"pairwise fitted in-sample {fitted:.1%} ({(fitted - static) * 100:+.1f}), "
              f"cross-validated on held-out groups {cv:.1%} vs {cv_static:.1%} "
              f"({(cv - cv_static) * 100:+.1f})")
        category_table(rows, ["static", "oracle", "fitted"], f"ceiling depth={depth}")
        summary.extend(rows)
    path = os.path.join(results_dir(args), f"ceiling-{int(time.time())}.jsonl")
    write_rows(path, summary)


# -- detector -----------------------------------------------------------------------

def detector_items(bench, cfg):
    """Per identity: its handle, term statistics, and each scorable question's
    static block with the shown memories that hold evidence -- computed once,
    since only the detector's thresholds change across the tuning grid."""
    prepared = []
    for identity in bench.identities:
        memory = bench.memory(identity, cfg)
        termstats = terms.stats_for(memory.store, identity.name)
        answers = [q.answer for q in identity.questions if q.answer]
        rng = random.Random(identity.name)
        items = []
        for question in identity.questions:
            if not question.evidence or not question.answer:
                continue
            _, choice = static_block(memory, question.text)
            if not choice.block:
                continue
            shown = choice.block.memories
            relevant = {m.id for m in shown if bench.turns(identity, [m]) & question.evidence}
            other = rng.choice([a for a in answers if a != question.answer] or [""])
            items.append((question, shown, relevant, other))
        prepared.append((identity, memory, termstats, items))
    return prepared


def detector_rows(prepared, settings, names):
    rows = []
    for identity, memory, termstats, items in prepared:
        if identity.name not in names:
            continue
        for question, shown, relevant, other in items:
            for mode, reply in (("answer", question.answer),
                                ("echo", f"{question.text} {question.answer}"),
                                ("null", other)):
                labels = used.detect(shown, reply, question.text, termstats, **settings)
                rows.append({"identity": identity.name, "category": question.category,
                             "mode": mode, "relevant": len(relevant),
                             "tp": sum(1 for l in labels if l.value == 1
                                       and l.memory_id in relevant),
                             "fp": sum(1 for l in labels if l.value == 1
                                       and l.memory_id not in relevant),
                             "abstain": sum(1 for l in labels if l.value is None),
                             "labelled": sum(1 for l in labels if l.value is not None),
                             "shown": len(shown)})
    return rows


def detector_numbers(rows, categories=(1, 3, 4)):
    sel = [r for r in rows if r["mode"] == "answer" and r["category"] in categories]
    tp = sum(r["tp"] for r in sel)
    fp = sum(r["fp"] for r in sel)
    with_ev = [r for r in sel if r["relevant"]]
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall_ = tp / sum(r["relevant"] for r in sel) if sum(r["relevant"] for r in sel) \
        else float("nan")
    coverage = sum(1 for r in with_ev if r["tp"] > 0) / len(with_ev) if with_ev else float("nan")
    null = [r for r in rows if r["mode"] == "null"]
    null_rate = sum(r["tp"] + r["fp"] for r in null) / max(1, sum(r["shown"] for r in null))
    echo = [r for r in rows if r["mode"] == "echo" and r["category"] in categories]
    echo_tp = sum(r["tp"] for r in echo)
    echo_fp = sum(r["fp"] for r in echo)
    return {"precision": precision, "recall": recall_, "coverage": coverage,
            "null_used_rate": null_rate,
            "echo_precision": echo_tp / (echo_tp + echo_fp) if echo_tp + echo_fp else float("nan"),
            "requests": len(sel)}


def cmd_detector(args):
    bench = Bench(args)
    cfg = bench_config(args)
    grid = []
    for min_distinctive in (1, 2, 3):
        for min_credit in (1.0, 1.5, 2.0):
            for min_coverage in (0.25, 0.34, 0.5, 1.01):
                grid.append({"min_distinctive": min_distinctive, "min_credit": min_credit,
                             "min_coverage": min_coverage})
    tune = [i for i in bench.identities if i.name in TUNE]
    held = [i for i in bench.identities if i.name not in TUNE]
    prepared = detector_items(bench, cfg)
    best = None
    for settings in grid:
        numbers = detector_numbers(detector_rows(prepared, settings, set(TUNE)))
        ok = numbers["precision"] >= 0.75 and numbers["null_used_rate"] <= 0.05
        key = (ok, numbers["coverage"] if ok else numbers["precision"])
        if best is None or key > best[0]:
            best = (key, settings, numbers)
        print(f"  tune {settings}: precision {numbers['precision']:.3f} recall "
              f"{numbers['recall']:.3f} coverage {numbers['coverage']:.3f} null "
              f"{numbers['null_used_rate']:.3f}", flush=True)
    _, settings, tuned = best
    rows = detector_rows(prepared, settings, {i.name for i in held})
    shipped = detector_numbers(detector_rows(prepared, {}, {i.name for i in held}))
    for _, memory, _, _ in prepared:
        memory.close()
    report = detector_numbers(rows)
    print(f"\n  chosen on {', '.join(TUNE)}: {settings}")
    print(f"  tuned:    precision {tuned['precision']:.3f} coverage {tuned['coverage']:.3f}")
    print(f"  held out ({', '.join(i.name for i in held)}), categories 1/3/4: precision "
          f"{report['precision']:.3f}, recall {report['recall']:.3f}, coverage "
          f"{report['coverage']:.3f}, null used-rate {report['null_used_rate']:.3f}, echo "
          f"precision {report['echo_precision']:.3f} ({report['requests']} requests)")
    for category in (1, 2, 3, 4, 5):
        numbers = detector_numbers(rows, categories=(category,))
        print(f"    cat {category}: precision {numbers['precision']:.3f} recall "
              f"{numbers['recall']:.3f} coverage {numbers['coverage']:.3f}")
    gate = report["precision"] >= 0.75 and report["coverage"] >= 0.4 \
        and report["null_used_rate"] <= 0.05
    print(f"  detector gate (tuned settings): {'PASS' if gate else 'FAIL'}")
    shipped_gate = shipped["precision"] >= 0.75 and shipped["coverage"] >= 0.4 \
        and shipped["null_used_rate"] <= 0.05
    print(f"  shipped defaults (used.py), held out: precision {shipped['precision']:.3f}, "
          f"recall {shipped['recall']:.3f}, coverage {shipped['coverage']:.3f}, null used-rate "
          f"{shipped['null_used_rate']:.3f} -> {'PASS' if shipped_gate else 'FAIL'}")
    path = os.path.join(results_dir(args), f"detector-{int(time.time())}.jsonl")
    write_rows(path, [dict(r, settings=settings) for r in rows])


# -- online -------------------------------------------------------------------------

def evaluate(bench, memory, identity, questions):
    """Block recall per question with the memory's current policy; nothing
    recorded, no exploration."""
    out = {}
    saved = memory.config.explore
    memory.config.explore = 0.0
    try:
        for question in questions:
            block = memory.context(question.text, record=False)
            shown = block.memories if block else []
            out[question.id] = metrics.fraction(question.evidence, bench.turns(identity, shown))
    finally:
        memory.config.explore = saved
    return out


def give_feedback(bench, memory, identity, simulator, question, block, request_id, rng):
    if block is None:
        return
    if isinstance(simulator, simulators.Lexical):
        memory.reply(request_id, question.answer or "", present=question.text)
        return
    shown = [m.id for m in block.memories]
    relevant = set()
    if question.identity == identity.name:
        relevant = {m.id for m in block.memories
                    if bench.turns(identity, [m]) & question.evidence}
    used_ids, unused_ids = simulator.feedback(shown, block.positions, relevant, rng)
    memory.feedback(request_id, used_ids, unused_ids)


def online_config(args):
    cfg = bench_config(args)
    cfg.explore = args.explore
    if args.min_labelled is not None:
        cfg.rerank_min_labelled = args.min_labelled
    if args.retrain_every is not None:
        cfg.learn_retrain_labels = args.retrain_every
    if args.l2 is not None:
        cfg.rerank_l2 = args.l2
    cfg.rerank_scope = "database" if args.deployment else "identity"
    return cfg


def split_of(identity, seed, split):
    if split == "repeat":
        return splits.repeat_split(identity.questions, seed)
    return splits.group_split(identity.questions, seed)


def negatives_for(bench, identity, train, fraction, rng):
    others = [q for i in bench.identities if i.name != identity.name for q in i.questions]
    return rng.sample(others, min(len(others), int(round(fraction * len(train)))))


def result_rows(identity, test, static, learned, seed, split, simulator, own=True,
                learn_half=None, arms=None):
    """One row per held-out question. `own`: the reranker learned from this
    identity's own requests (False in a `--learn-half` run for the other
    half). `arms`: arm name -> {question id: block recall} (`--ablate`)."""
    rows = []
    for q in test:
        row = {"identity": identity.name, "question": q.id, "category": q.category,
               "seed": seed, "split": split, "simulator": simulator.name,
               "static": static[q.id], "learned": learned[q.id],
               "delta": None if static[q.id] is None else learned[q.id] - static[q.id],
               "own": own, "learn_half": learn_half}
        if arms:
            row["arms"] = {name: scores[q.id] for name, scores in arms.items()}
        rows.append(row)
    return rows


def learn_set(bench, args):
    """Names of the identities whose requests the deployment learns from:
    all of them, or with `--learn-half H` every other one (index % 2 == H).
    The rest are still scored, by a reranker that never saw their traffic."""
    half = getattr(args, "learn_half", None)
    if half is None:
        return {i.name for i in bench.identities}
    return {i.name for k, i in enumerate(bench.identities) if k % 2 == half}


def ablation_scores(bench, handles, tests, row, groups):
    """Arm name -> identity -> {question id: block recall}, served from the
    run's final store (its usage counters intact) through `static_block`:
    "direct" is the promoted reranker unchanged -- it must equal the run's
    own learned score, which checks this path -- and "-<group>" the same
    reranker with that feature group's weights zeroed (regimes.DROP, or one
    feature name)."""
    if row is None or not row["weights"] or not groups:
        return {}
    from bench import longmemeval
    from bench.regimes import DROP
    model = rerank.Reranker.from_bytes(row["weights"])
    arms = {"direct": model}
    for group in groups:
        arms[f"-{group}"] = longmemeval.without(model, DROP.get(group, [group]))
    out = {}
    for name, policy in arms.items():
        out[name] = {}
        for identity in bench.identities:
            scores = {}
            for question in tests[identity.name]:
                _, choice = static_block(handles[identity.name], question.text, policy=policy)
                shown = choice.block.memories if choice.block else []
                scores[question.id] = metrics.fraction(question.evidence,
                                                       bench.turns(identity, shown))
            out[name][identity.name] = scores
    return out


def run_deployment(bench, args, simulator, seed, split):
    """Every identity in one store, their training questions (and each one's
    share of cross-conversation negatives) interleaved in one stream, one
    reranker learned from all of them; each identity scored on its own
    held-out groups. Returns (rows, curve, state)."""
    cfg = online_config(args)
    path = bench.deployment.working_copy(tempfile.mkdtemp(dir=bench.workdir))
    rng = simulators.seeded(seed, "deployment", simulator.name)
    learn = learn_set(bench, args)
    handles, tests, static, stream = {}, {}, {}, []
    for k, identity in enumerate(bench.identities):
        train, test = split_of(identity, seed, split)
        handle = bench.memory(identity, cfg, seed=seed * 1000 + k, path=path)
        handles[identity.name] = handle
        tests[identity.name] = test
        static[identity.name] = evaluate(bench, handle, identity, test)
        if identity.name in learn:
            negatives = negatives_for(bench, identity, train, args.negatives, rng)
            stream.extend((identity, q) for q in train + negatives)
    rng.shuffle(stream)

    def score_all():
        return {i.name: evaluate(bench, handles[i.name], i, tests[i.name])
                for i in bench.identities}

    def mean_of(scores):
        return metrics.mean(v for per in scores.values() for v in per.values())

    curve = []
    for n, (identity, question) in enumerate(stream, 1):
        handle = handles[identity.name]
        request_id = f"{identity.name}/s{seed}-{n}"
        block = handle.context(question.text, request_id=request_id, episode=request_id)
        give_feedback(bench, handle, identity, simulator, question, block, request_id, rng)
        if args.curve and n % args.curve == 0:
            curve.append({"n": n, "learned": mean_of(score_all()), "static": mean_of(static)})
    learned = score_all()
    state = handles[bench.identities[0].name].stats()["learning"]
    first = handles[bench.identities[0].name]
    directory = os.path.join(results_dir(args), "models")
    name = re.sub(r"[^a-z0-9.=-]+", "-", simulator.name.lower()).strip("-")
    row = rerank.active_row(first.store.db, rerank.SHARED)
    groups = [g.strip() for g in (getattr(args, "ablate", "") or "").split(",") if g.strip()]
    arms = ablation_scores(bench, handles, tests, row, groups)
    if row is not None and row["weights"]:
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, f"{name}-seed{seed}.npz"), "wb") as handle:
            handle.write(row["weights"])
    # The relevance gate the run promoted, beside its reranker: leak and
    # longmemeval serve the pair.
    row = gatelib.active_row(first.store.db, rerank.SHARED)
    if row is not None and row["weights"]:
        os.makedirs(os.path.join(directory, "gates"), exist_ok=True)
        with open(os.path.join(directory, "gates", f"{name}-seed{seed}.npz"), "wb") as handle:
            handle.write(row["weights"])
    rows = []
    for identity in bench.identities:
        rows.extend(result_rows(
            identity, tests[identity.name], static[identity.name], learned[identity.name],
            seed, split, simulator, own=identity.name in learn,
            learn_half=getattr(args, "learn_half", None),
            arms={name: per[identity.name] for name, per in arms.items()}))
    for handle in handles.values():
        handle.close()
    return rows, curve, state


def run_identity(bench, args, identity, simulator, seed, split):
    cfg = online_config(args)
    train, test = split_of(identity, seed, split)
    rng = simulators.seeded(seed, identity.name, simulator.name)
    negatives = negatives_for(bench, identity, train, args.negatives, rng)
    stream = train + negatives
    rng.shuffle(stream)

    memory = bench.memory(identity, cfg, seed=seed)
    static = evaluate(bench, memory, identity, test)
    curve = []
    for n, question in enumerate(stream, 1):
        request_id = f"s{seed}-{n}"
        block = memory.context(question.text, request_id=request_id, episode=request_id)
        give_feedback(bench, memory, identity, simulator, question, block, request_id, rng)
        if args.curve and n % args.curve == 0:
            now = evaluate(bench, memory, identity, test)
            curve.append({"n": n, "learned": metrics.mean(now.values()),
                          "static": metrics.mean(static.values())})
    learned = evaluate(bench, memory, identity, test)
    state = memory.stats()["learning"]
    memory.close()
    return result_rows(identity, test, static, learned, seed, split, simulator), curve, state


def report_run(args, label, rows, curve, state, start):
    deltas = [r["delta"] for r in rows]
    print(f"  {label}: static {metrics.mean(r['static'] for r in rows):.1%} learned "
          f"{metrics.mean(r['learned'] for r in rows):.1%} "
          f"({metrics.mean(deltas) * 100:+.1f}) stage={state.get('stage')} "
          f"trained_on={state.get('trained_on')} retrains={state.get('retrains')} "
          f"promotions={state.get('promotions')} [{time.time() - start:.0f}s]", flush=True)
    last = state.get("last_retrain") or {}
    if isinstance(last, dict) and args.verbose:
        print(f"    last retrain: {last.get('reason')} {last.get('check')}")
        if last.get("weights"):
            top = sorted(last["weights"].items(), key=lambda kv: -abs(kv[1]))[:12]
            print("    weights " + " ".join(f"{k}={v:+.2f}" for k, v in top))
    if curve:
        print("    curve " + " ".join(f"{c['n']}:{(c['learned'] - c['static']) * 100:+.1f}"
                                      for c in curve))


def cmd_online(args):
    bench = Bench(args, deployment=args.deployment)
    out = []
    summary = {}
    for name in re.findall(r"[a-z]+(?:\([^)]*\))?", args.simulators):
        simulator = simulators.named(name.strip())
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            if args.deployment:
                start = time.time()
                rows, curve, state = run_deployment(bench, args, simulator, seed, args.split)
                out.extend(rows)
                report_run(args, f"{simulator.name} seed {seed} deployment", rows, curve, state,
                           start)
                for identity in bench.identities:
                    mine = [r for r in rows if r["identity"] == identity.name]
                    print(f"    {identity.name}: static "
                          f"{metrics.mean(r['static'] for r in mine):.1%} learned "
                          f"{metrics.mean(r['learned'] for r in mine):.1%} "
                          f"({metrics.mean(r['delta'] for r in mine) * 100:+.1f})")
                continue
            for identity in bench.identities:
                start = time.time()
                rows, curve, state = run_identity(bench, args, identity, simulator, seed,
                                                  args.split)
                out.extend(rows)
                report_run(args, f"{simulator.name} seed {seed} {identity.name}", rows, curve,
                           state, start)
        sel = [r for r in out if r["simulator"] == simulator.name]
        mean, lo, hi = metrics.bootstrap_fast([r["delta"] for r in sel], seed=1)
        wins, losses = metrics.sign_counts([r["delta"] for r in sel])
        summary[simulator.name] = (mean, lo, hi)
        print(f"\n  {simulator.name} ({args.split} split, {args.seeds} seeds, {len(sel)} "
              f"question-runs): static {metrics.mean(r['static'] for r in sel):.2%} learned "
              f"{metrics.mean(r['learned'] for r in sel):.2%} delta {mean * 100:+.2f} points, "
              f"95% CI [{lo * 100:+.2f}, {hi * 100:+.2f}], questions better {wins} / worse "
              f"{losses}\n", flush=True)
    for name, (mean, lo, hi) in summary.items():
        verdict = "PASS" if mean * 100 >= 5.0 and lo * 100 > 2.0 else "FAIL"
        print(f"  criterion [{name}]: {mean * 100:+.2f} (lower bound {lo * 100:+.2f}) -> {verdict}")
    # Seed and half in the name: parallel runs ending in the same second
    # would otherwise write one file.
    half = f"-half{args.learn_half}" if args.learn_half is not None else ""
    tag = (f"online-{args.split}{'-deployment' if args.deployment else ''}{half}"
           f"-s{args.first_seed}-{int(time.time())}")
    path = os.path.join(results_dir(args), f"{tag}.jsonl")
    write_rows(path, [dict(r, config={"explore": args.explore, "negatives": args.negatives,
                                      "depth": args.depth, "l2": args.l2,
                                      "min_labelled": args.min_labelled,
                                      "retrain_every": args.retrain_every,
                                      "deployment": args.deployment,
                                      "learn_half": args.learn_half,
                                      "ablate": args.ablate},
                           sha=bench.identities[0].sha) for r in out])


# -- leak ---------------------------------------------------------------------------

def cmd_leak(args):
    """Off-topic leakage for similarity order and for each saved reranker
    (`--models`, default <results>/models/*.npz): a reranker reorders the
    candidates retrieval found and cannot add one, so its numbers should
    equal similarity order's -- measured here rather than assumed."""
    import glob
    from bench import longmemeval
    bench = Bench(args)
    cfg = bench_config(args)
    paths = []
    for pattern in args.models or [os.path.join(results_dir(args), "models", "*.npz")]:
        paths.extend(sorted(glob.glob(pattern)))
    arms = [("similarity", None, None)] + [
        (os.path.basename(p) + ("+gate" if longmemeval.gate_for(p) else ""),
         longmemeval.load_model(p), longmemeval.gate_for(p)) for p in paths]
    counts = {name: {"off-topic probes": [], "cross-conversation": []} for name, _, _ in arms}
    for identity in bench.identities:
        memory = bench.memory(identity, cfg)
        others = [q for i in bench.identities if i.name != identity.name for q in i.questions]
        cross = random.Random(identity.name).sample(others, min(200, len(others)))
        for name, policy, gate in arms:
            for probe in OFF_TOPIC:
                _, choice = static_block(memory, probe, policy=policy, gate=gate)
                counts[name]["off-topic probes"].append(
                    len(choice.block.memories) if choice.block else 0)
            for question in cross:
                _, choice = static_block(memory, question.text, policy=policy, gate=gate)
                counts[name]["cross-conversation"].append(
                    len(choice.block.memories) if choice.block else 0)
        memory.close()
    for name, _, _ in arms:
        for kind, values in counts[name].items():
            print(f"  {name} {kind}: {sum(1 for v in values if v) / len(values):.1%} of "
                  f"{len(values)} injected something, {statistics.mean(values):.2f} memories "
                  f"on average")


# -- lab ----------------------------------------------------------------------------

def cmd_lab(args):
    from bench import featlab
    bench = Bench(args)
    cfg = bench_config(args)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    featlab.lab(bench, cfg, args.depth, groups, args.l2, static_block)


def cmd_longmemeval(args):
    from bench import longmemeval
    longmemeval.main(args, results_dir(args))


def cmd_regimes(args):
    from bench import regimes
    bench = Bench(args)
    cfg = bench_config(args)
    regimes.main(bench, cfg, args, static_block)


def cmd_gate(args):
    from bench import gate
    bench = Bench(args)
    cfg = bench_config(args)
    gate.main(bench, cfg, args, static_block, OFF_TOPIC)


# -- report -------------------------------------------------------------------------

def cmd_replies(args):
    from bench import replies
    bench = Bench(args)
    replies.main(bench, bench_config(args), args, static_block, TUNE, OFF_TOPIC)


def cmd_control(args):
    from bench import control
    control.main(args.files)


def cmd_report(args):
    """Combine result files. `--exclude FILE:SIMULATOR` leaves out one
    simulator's rows from one file (a run superseded by a rerun)."""
    rules = [rule.split(":", 1) for rule in args.exclude]
    rows = []
    for path in args.files:
        with open(path) as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if any(part in path and str(row.get("simulator", "")).startswith(sim)
                       for part, sim in rules):
                    continue
                rows.append(row)
    by = {}
    for row in rows:
        if "delta" in row:
            by.setdefault((row["simulator"], row["split"]), []).append(row)
    for (sim, split), sel in sorted(by.items()):
        mean, lo, hi = metrics.bootstrap_fast([r["delta"] for r in sel], seed=1)
        seeds = sorted({r["seed"] for r in sel})
        wins, losses = metrics.sign_counts([r["delta"] for r in sel])
        print(f"\n  {sim} {split}: {len(sel)} question-runs, seeds {seeds}: static "
              f"{metrics.mean(r['static'] for r in sel):.2%} learned "
              f"{metrics.mean(r['learned'] for r in sel):.2%} delta {mean * 100:+.2f} "
              f"[{lo * 100:+.2f}, {hi * 100:+.2f}], questions better {wins} / worse {losses}")
        for seed in seeds:
            mine = [r["delta"] for r in sel if r["seed"] == seed]
            print(f"    seed {seed}: {metrics.mean(mine) * 100:+.2f}")
        category_table(sel, ["static", "learned"], f"{sim} {split}")
        if split == "group":
            verdict = "PASS" if mean * 100 >= 5.0 and lo * 100 > 2.0 else "FAIL"
            print(f"  criterion [{sim}]: {mean * 100:+.2f} (lower bound {lo * 100:+.2f}) "
                  f"-> {verdict}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=None)
    parser.add_argument("--only", default=None, help="comma-separated identity names")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("static")
    p.add_argument("--legacy", action="store_true")
    p.add_argument("--profiles", default="fts,hybrid")
    p.add_argument("--floor", type=float, default=None)
    p.set_defaults(func=cmd_static)

    p = sub.add_parser("ceiling")
    p.add_argument("--depths", default="4,12,32")
    p.add_argument("--l2", type=float, default=1.0)
    p.add_argument("--floor", type=float, default=None)
    p.set_defaults(func=cmd_ceiling)

    p = sub.add_parser("detector")
    p.add_argument("--floor", type=float, default=None)
    p.set_defaults(func=cmd_detector)

    p = sub.add_parser("online")
    p.add_argument("--simulators", default="lexical,click(eta=0.5,eps=0.1)")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--split", default="group", choices=("group", "repeat"))
    p.add_argument("--explore", type=float, default=0.1)
    p.add_argument("--negatives", type=float, default=0.2)
    p.add_argument("--depth", type=int, default=None)
    p.add_argument("--l2", type=float, default=None)
    p.add_argument("--min-labelled", type=int, default=None)
    p.add_argument("--retrain-every", type=int, default=None)
    p.add_argument("--curve", type=int, default=0, help="evaluate every N requests")
    p.add_argument("--floor", type=float, default=None)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--learn-half", type=int, choices=(0, 1), default=None,
                   help="with --deployment: learn only from every other identity "
                        "(index %% 2 == N); the rest are scored by a reranker that never "
                        "saw their traffic (see `control`)")
    p.add_argument("--ablate", default="",
                   help="with --deployment: also score the final reranker with each of "
                        "these feature groups zeroed (bench/regimes.py DROP, or a feature)")
    p.add_argument("--deployment", action="store_true",
                   help="every identity in one store, one reranker learned from all")
    p.set_defaults(func=cmd_online)

    p = sub.add_parser("leak")
    p.add_argument("--floor", type=float, default=None)
    p.add_argument("--models", nargs="*", default=None)
    p.set_defaults(func=cmd_leak)

    p = sub.add_parser("lab")
    p.add_argument("--depth", type=int, default=32)
    p.add_argument("--groups", default="context,cluster,session")
    p.add_argument("--l2", type=float, default=1.0)
    p.add_argument("--floor", type=float, default=None)
    p.set_defaults(func=cmd_lab)

    p = sub.add_parser("longmemeval")
    p.add_argument("--models", nargs="*", default=None,
                   help="saved reranker files (default: <results>/models/*.npz)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--floor", type=float, default=None)
    p.add_argument("--drop-each", default="",
                   help="also score each model with each of these feature groups zeroed "
                        "(groups: see bench/regimes.py DROP; a feature name drops that one)")
    p.set_defaults(func=cmd_longmemeval)

    p = sub.add_parser("regimes")
    p.add_argument("--depth", type=int, default=32)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--regimes", default="clean-all,clean-shown,lexical-shown,lexical-all,"
                                        "click-shown")
    p.add_argument("--drop", default="")
    p.add_argument("--drop-each", default="", help="also run with each of these groups dropped")
    p.add_argument("--l2", default="1.0", help="comma-separated L2 strengths")
    p.add_argument("--pooled", action="store_true",
                   help="also fit one model over every identity's training groups")
    p.add_argument("--pooled-only", action="store_true")
    p.add_argument("--floor", type=float, default=None)
    p.set_defaults(func=cmd_regimes)

    p = sub.add_parser("gate")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--labels", default="oracle,lexical")
    p.add_argument("--max-loss", type=float, default=1.0, help="points of block recall")
    p.add_argument("--l2", type=float, default=1.0)
    p.add_argument("--cross-encoder", action="store_true")
    p.add_argument("--floor", type=float, default=None)
    p.set_defaults(func=cmd_gate)

    p = sub.add_parser("replies")
    p.add_argument("--endpoint", required=True, help="OpenAI-compatible base URL")
    p.add_argument("--model", required=True)
    p.add_argument("--api-key-env", default="", help="environment variable holding the key")
    p.add_argument("--limit", type=int, default=0, help="questions per conversation (0: all)")
    p.add_argument("--cross", type=int, default=50,
                   help="questions from other conversations per conversation")
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=8192,
                   help="room for a reasoning model's thinking plus the answer")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--floor", type=float, default=None)
    p.add_argument("--cached-only", action="store_true",
                   help="report on the replies already cached; ask the endpoint nothing")
    p.set_defaults(func=cmd_replies)

    p = sub.add_parser("control")
    p.add_argument("files", nargs="+")
    p.set_defaults(func=cmd_control)

    p = sub.add_parser("report")
    p.add_argument("files", nargs="+")
    p.add_argument("--exclude", action="append", default=[],
                   help="FILE:SIMULATOR -- skip that simulator's rows from that file")
    p.set_defaults(func=cmd_report)

    args = parser.parse_args()
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
