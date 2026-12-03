"""Does the reranker learn from use, or is it a better fixed ranking?

    python3 tools/bench control RESULTS.jsonl ...

Reads `online --deployment` result files and answers two questions, each
paired per (simulator, seed, identity, question):

1. Own use (`--learn-half 0` and `--learn-half 1` runs). Each run learns
   from half the identities and scores all of them. For every identity
   there is a run that learned from its own requests ("own") and one that
   never saw them ("transfer"), on the same amount of training data. If
   own and transfer gain the same over similarity order, what was learned
   is a ranking that any similar corpus teaches, and a deployment's own
   traffic adds nothing to it. A full run's rows (no `--learn-half`), when
   given, are shown on the same questions.

2. Usage history (`--ablate` runs). The promoted reranker re-served from
   the run's final store with a feature group's weights zeroed. "stats" is
   the per-memory record of being shown and used -- the only input that is
   about a particular memory's past rather than the request in front of it.
   "direct", the reranker unchanged, must reproduce the run's own learned
   score; the agreement is printed as a check on the path.
"""

import json

from . import metrics


def load(paths):
    rows = []
    for path in paths:
        with open(path) as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
    return [r for r in rows if r.get("static") is not None]


def key_of(row):
    return (row["simulator"], row["seed"], row["identity"], row["question"])


def line(label, deltas):
    mean, lo, hi = metrics.bootstrap_fast(deltas, seed=1)
    wins, losses = metrics.sign_counts(deltas)
    return (f"  {label:<38} {mean * 100:+6.2f} [{lo * 100:+6.2f}, {hi * 100:+6.2f}]  "
            f"better {wins} / worse {losses}  (n={len([d for d in deltas if d is not None])})")


def own_use(rows):
    halves = [r for r in rows if r.get("learn_half") is not None]
    if not halves:
        return
    full = {key_of(r): r for r in rows if r.get("learn_half") is None and "own" in r}
    own = {key_of(r): r for r in halves if r["own"]}
    transfer = {key_of(r): r for r in halves if not r["own"]}
    for simulator in sorted({k[0] for k in own}):
        keys = sorted(k for k in own if k[0] == simulator and k in transfer)
        if not keys:
            print(f"\n{simulator}: no question has both an own and a transfer run")
            continue
        mismatched = sum(1 for k in keys if abs(own[k]["static"] - transfer[k]["static"]) > 1e-9)
        seeds = sorted({k[1] for k in keys})
        print(f"\n{simulator}: own use vs transfer, seeds {seeds}, {len(keys)} questions"
              f"{f' (static differs on {mismatched})' if mismatched else ''}")
        print(line("own (learned from this identity)", [own[k]["delta"] for k in keys]))
        print(line("transfer (never saw this identity)", [transfer[k]["delta"] for k in keys]))
        print(line("own - transfer", [own[k]["learned"] - transfer[k]["learned"] for k in keys]))
        both = [k for k in keys if k in full]
        if both:
            print(line("full run, same questions", [full[k]["delta"] for k in both]))
            print(line("full - transfer", [full[k]["learned"] - transfer[k]["learned"]
                                           for k in both]))
        for identity in sorted({k[2] for k in keys}):
            mine = [k for k in keys if k[2] == identity]
            print(f"    {identity}: own {metrics.mean(own[k]['delta'] for k in mine) * 100:+.2f}"
                  f"  transfer {metrics.mean(transfer[k]['delta'] for k in mine) * 100:+.2f}")


def ablations(rows):
    with_arms = [r for r in rows if r.get("arms")]
    if not with_arms:
        return
    groups = {}
    for r in with_arms:
        kind = "full run" if r.get("learn_half") is None else (
            "half run, own identities" if r["own"] else "half run, other identities")
        groups.setdefault((r["simulator"], kind), []).append(r)
    for (simulator, kind), sel in sorted(groups.items()):
        agree = sum(1 for r in sel if abs(r["arms"]["direct"] - r["learned"]) <= 1e-9)
        print(f"\n{simulator}, {kind}: {len(sel)} questions; direct reproduces learned on "
              f"{agree}/{len(sel)}")
        print(line("learned over similarity order", [r["delta"] for r in sel]))
        for arm in sorted({a for r in sel for a in r["arms"] if a != "direct"}):
            print(line(f"direct - ({arm[1:]} zeroed)",
                       [r["arms"]["direct"] - r["arms"][arm] for r in sel]))


def main(paths):
    rows = load(paths)
    own_use(rows)
    ablations(rows)


__all__ = ["main"]
