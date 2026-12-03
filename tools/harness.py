#!/usr/bin/env python3
"""Scenario harness: seed user turns, probe, check the retrieved block.

Assertions run against the RETRIEVED BLOCK, never a model's prose -- grading
generated text hides bad retrieval behind a capable reader. No model is called.

    python3 tools/harness.py                     # every scenario, configured floor
    python3 tools/harness.py --floor 0.62        # try a floor
    python3 tools/harness.py --measure           # the cosines a floor must separate

`--measure` prints, for every probe, the best cosine of a memory it must
recall and the best cosine of anything when it must recall nothing. The floor
belongs in the gap between the lowest "must recall" and the highest "must be
empty"; if the two overlap, no fixed floor can pass both and that is reported.

`expect_stored` / `expect_not_stored` judge what capture keeps. Without an
extractor every user turn is kept verbatim, so `expect_not_stored` (transient
chatter) can only pass with one; those checks are reported as extractor-only
rather than failed.

Scenarios are YAML (needs PyYAML) in tests/scenarios/.
"""

import argparse
import glob
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from aimemory import Config, MemorySystem, embed  # noqa: E402


def load(path):
    import yaml

    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def any_match(patterns, texts):
    return [p for p in patterns if any(re.search(p, t) for t in texts)]


def run(scenario, embedder, config, floor, measure, use_extractor):
    directory = tempfile.mkdtemp(prefix="aimem-harness-")
    handles = {}

    def memory_for(user):
        if user not in handles:
            handles[user] = MemorySystem.open(
                os.path.join(directory, f"{user}.db"), identity=user, embedder=embedder,
                config=config, background=False, relevance_floor=floor)
        return handles[user]

    default_user = scenario.get("user", "default")
    results = []
    for turn in scenario.get("turns", []):
        user = turn.get("user", default_user) if isinstance(turn.get("user"), str) \
            else default_user
        memory = memory_for(user)
        if "seed" in turn:
            text = turn["seed"].get("user", "")
            captured = memory.ingest([("user", text)])
            stored = [m.text for m in memory.all()]
            for pattern in turn.get("expect_stored", []):
                ok = any(re.search(pattern, s) for s in stored)
                results.append(("stored", pattern, ok, ""))
            for pattern in turn.get("expect_not_stored", []):
                ok = not any(re.search(pattern, s) for s in stored)
                tag = "" if ok or use_extractor else "extractor-only"
                results.append(("not_stored", pattern, ok, tag))
            if captured.refused:
                results.append(("refused", captured.refused[0][1], True, "info"))
            continue

        probe = turn.get("probe")
        if probe is None:
            continue
        block = memory.context(probe)
        texts = [m.text for m in block.memories] if block else []
        if measure:
            ranked = memory.recall(probe)
            want = turn.get("expect_recall", [])
            best_hit = max((m.cosine for m in ranked if any(re.search(p, m.text) for p in want)),
                           default=None)
            best_any = max((m.cosine for m in ranked), default=None)
            results.append(("measure", probe, (best_hit, best_any,
                                               bool(turn.get("expect_empty"))), ""))
        for pattern in turn.get("expect_recall", []):
            results.append(("recall", f"{probe!r} -> {pattern}", bool(any_match([pattern], texts)),
                            ""))
        only = turn.get("extractor_only") and not use_extractor
        for pattern in turn.get("expect_absent", []):
            ok = not any_match([pattern], texts)
            results.append(("absent", f"{probe!r} !-> {pattern}", ok,
                            "extractor-only" if only and not ok else ""))
        if turn.get("expect_empty"):
            results.append(("empty", repr(probe), block is None,
                            "" if block is None else f"got {texts}"))

    for memory in handles.values():
        memory.close()
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scenarios", default=os.path.join(os.path.dirname(HERE), "tests",
                                                            "scenarios"))
    parser.add_argument("--only", default="", help="run scenarios whose name contains this")
    parser.add_argument("--floor", type=float, default=None)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--extractor", action="store_true",
                        help="use a running extractor daemon for capture")
    args = parser.parse_args(argv)

    config = Config()
    config.use_extractor = args.extractor
    config.learn = False
    floor = args.floor if args.floor is not None else config.relevance_floor
    embedder = embed.build(config.embed_model, config.embed_backend)
    print(f"embedder={embedder.name} floor={floor} extractor={args.extractor}")

    failures = 0
    hits, empties = [], []
    for path in sorted(glob.glob(os.path.join(args.scenarios, "*.yaml"))):
        scenario = load(path)
        if args.only and args.only not in scenario.get("name", ""):
            continue
        results = run(scenario, embedder, config, floor, args.measure, args.extractor)
        print(f"\n== {scenario.get('name')}")
        for kind, what, ok, note in results:
            if kind == "measure":
                best_hit, best_any, expect_empty = ok
                if expect_empty:
                    empties.append(best_any or 0.0)
                    print(f"   measure  empty-probe best={best_any:.4f}  {what}")
                elif best_hit is not None:
                    hits.append(best_hit)
                    print(f"   measure  recall-probe hit={best_hit:.4f}  {what}")
                continue
            mark = "ok  " if ok else ("skip" if note == "extractor-only" else "FAIL")
            if mark == "FAIL":
                failures += 1
            print(f"   {mark} {kind:<10} {what} {note}")

    if args.measure and hits:
        low, high = min(hits), max(empties) if empties else 0.0
        print(f"\nlowest must-recall cosine {low:.4f}; highest must-be-empty cosine {high:.4f}")
        if low > high:
            print(f"a floor in ({high:.4f}, {low:.4f}) passes both; midpoint {(low + high) / 2:.4f}")
        else:
            print("the bands overlap: no fixed floor passes every probe")
    print(f"\n{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
