#!/usr/bin/env python3
"""Score aimemory retrieval against LoCoMo.

WHAT THIS MEASURES, AND WHAT IT DOES NOT

LoCoMo tags every question with the `evidence` dialogue turns needed to answer
it. That makes it possible to score RETRIEVAL directly -- did the right turns
come back -- instead of grading generated prose, which lets a system dump its
whole store, score well, and hide that its retrieval is useless.

**These numbers are NOT comparable to published LoCoMo accuracy figures.**
Those are end-to-end QA accuracy with a reader model answering from retrieved
context. This is retrieval recall: an upper bound on what any reader could
then reach.

Turns are stored verbatim (`speaker: text`), which is exactly what capture
stores, so this measures the shipped read path: `Store.recall`, then the
relevance floor the proxy and library apply. `--floor 0` shows what the floor
costs.

Category semantics: counts match the published split, but only category 5 is
structurally confirmed (it alone carries `adversarial_answer`); the others are
reported by number.

    python3 tools/benchmark.py                          # all 10 conversations
    python3 tools/benchmark.py --samples 3 --floor 0    # no relevance floor
"""

import argparse
import json
import os
import statistics
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aimemory import Config, Store, embed  # noqa: E402
from aimemory.store import Cue  # noqa: E402

LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"


def load_dataset(path):
    if not os.path.exists(path):
        print(f"downloading LoCoMo -> {path}")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        urllib.request.urlretrieve(LOCOMO_URL, path)
    with open(path) as handle:
        return json.load(handle)


def turns_of(sample):
    """Every session flattened into (dia_id, speaker, text)."""
    conversation = sample["conversation"]
    out = []
    for key in sorted(conversation):
        if not key.startswith("session_") or not isinstance(conversation[key], list):
            continue
        for turn in conversation[key]:
            text = (turn.get("text") or "").strip()
            if text:
                out.append((turn["dia_id"], turn.get("speaker", ""), text))
    return out


def ingest(store, user_id, turns):
    for dia_id, speaker, text in turns:
        store.add(user_id, f"{speaker}: {text}" if speaker else text, kind="turn", source=dia_id)


def score_sample(store, user_id, sample, profile, top_k, floor):
    """Per question: what fraction of its evidence turns came back in the top k."""
    results = []
    for question in sample["qa"]:
        evidence = set(question.get("evidence") or [])
        if not evidence:
            continue
        start = time.time()
        found = store.recall(user_id, Cue(text=question["question"], limit=top_k * 4),
                             profile=profile)
        if floor > 0 and profile in ("vector", "hybrid"):
            found = [m for m in found if m.cosine >= floor]
        elapsed = time.time() - start
        retrieved = [m.source for m in found[:top_k]]
        hit = evidence & set(retrieved)
        results.append({
            "category": question.get("category"),
            "recall": len(hit) / len(evidence),
            "complete": len(hit) == len(evidence),
            "any": bool(hit),
            "returned": len(retrieved),
            "elapsed": elapsed,
        })
    return results


#: Questions no LoCoMo conversation bears on. The right block for each is empty;
#: every memory returned is a leak, injected into a prompt it has nothing to do
#: with. The scenario fixtures check this on stores of three memories, where the
#: highest irrelevant cosine sits just under the floor; this checks it on stores
#: the size of a real conversation history.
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


def leaks(store, user_id, profile, top_k, floor):
    """Memories returned for each off-topic question."""
    out = []
    for question in OFF_TOPIC:
        found = store.recall(user_id, Cue(text=question, limit=top_k * 4), profile=profile)
        if floor > 0 and profile in ("vector", "hybrid"):
            found = [m for m in found if m.cosine >= floor]
        out.append(len(found[:top_k]))
    return out


def report(rows, label, top_k):
    print(f"\n  {label}   (k={top_k}, {len(rows)} questions)")
    print(f"  {'category':>10} {'n':>6} {'recall':>8} {'complete':>9} {'any':>7} {'ret':>6}")
    print(f"  {'-' * 10} {'-' * 6} {'-' * 8} {'-' * 9} {'-' * 7} {'-' * 6}")
    by_category = {}
    for row in rows:
        by_category.setdefault(row["category"], []).append(row)
    for category in sorted(by_category, key=lambda c: (c is None, c)):
        group = by_category[category]
        name = f"cat {category}" + (" (adv)" if category == 5 else "")
        print(f"  {name:>10} {len(group):>6} "
              f"{statistics.mean(r['recall'] for r in group):>7.1%} "
              f"{statistics.mean(r['complete'] for r in group):>8.1%} "
              f"{statistics.mean(r['any'] for r in group):>6.1%} "
              f"{statistics.mean(r['returned'] for r in group):>6.1f}")
    latencies = sorted(r["elapsed"] for r in rows)
    p95 = latencies[min(len(latencies) - 1, int(0.95 * (len(latencies) - 1)))] * 1000
    print(f"  {'OVERALL':>10} {len(rows):>6} "
          f"{statistics.mean(r['recall'] for r in rows):>7.1%} "
          f"{statistics.mean(r['complete'] for r in rows):>8.1%} "
          f"{statistics.mean(r['any'] for r in rows):>6.1%} "
          f"{statistics.mean(r['returned'] for r in rows):>6.1f}")
    print(f"  retrieval p50 {statistics.median(latencies) * 1000:.1f}ms  p95 {p95:.1f}ms")


def main():
    # Per process: the run unlinks its database at startup, so a fixed path
    # would let a second run delete the one a first run is using.
    scratch = os.environ.get("AIMEM_BENCH_DIR", f"/tmp/aimemory-bench-{os.getpid()}")
    parser = argparse.ArgumentParser(description="LoCoMo retrieval benchmark")
    parser.add_argument("--data", default=os.path.join(scratch, "locomo10.json"))
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--profiles", default="fts,hybrid")
    parser.add_argument("--floor", type=float, default=None,
                        help="relevance floor (default: the configured one; 0 = none)")
    args = parser.parse_args()

    dataset = load_dataset(args.data)[: args.samples]
    config = Config()
    floor = config.relevance_floor if args.floor is None else args.floor
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]

    embedder = embed.NullEmbedder()
    if any(p in ("vector", "hybrid") for p in profiles):
        embedder = embed.build(config.embed_model, config.embed_backend)
        print(f"  embedder {embedder.name if embedder.available else 'unavailable'}")

    database = os.path.join(scratch, "bench.db")
    os.makedirs(scratch, exist_ok=True)
    total_turns = sum(len(turns_of(s)) for s in dataset)
    total_questions = sum(len(s["qa"]) for s in dataset)
    print(f"  {len(dataset)} conversations, {total_turns} turns, {total_questions} questions, "
          f"floor={floor}")

    for profile in profiles:
        rows, leaked = [], []
        for sample in dataset:
            if os.path.exists(database):
                os.unlink(database)
            store = Store(database, embedder=embedder)
            user_id = sample["sample_id"]
            ingest(store, user_id, turns_of(sample))
            rows.extend(score_sample(store, user_id, sample, profile, args.top_k, floor))
            leaked.extend(leaks(store, user_id, profile, args.top_k, floor))
            store.close()
        report(rows, f"profile={profile}", args.top_k)
        print(f"  off-topic: {sum(1 for n in leaked if n) / len(leaked):.0%} of "
              f"{len(leaked)} unrelated questions returned something, "
              f"{statistics.mean(leaked):.1f} memories on average (right answer: 0)")

    print("\n  NOTE: retrieval recall, not end-to-end QA accuracy; published LoCoMo")
    print("  figures are the latter and are NOT comparable.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
