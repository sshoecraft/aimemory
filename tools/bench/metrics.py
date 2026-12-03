"""What the bench reports.

    block recall    the fraction of a question's evidence turns inside the
                    injected block -- what the model could actually read. The
                    main criterion's metric.
    recall@k        the fraction in the top k of the ranked candidates
                    (tools/benchmark.py's recall@10, kept for comparison).
    complete / any  all evidence in the block / at least one.
    ndcg@10         graded by evidence membership.

Comparisons between two arms are PAIRED, per question: the bootstrap
resamples per-question deltas (learned minus static), and the sign test
counts questions where one arm beat the other.
"""

import math
import random
import statistics


def fraction(evidence, turns):
    if not evidence:
        return None
    return len(evidence & turns) / len(evidence)


def recall_at(evidence, ranked_turn_sets, k):
    """`ranked_turn_sets`: list, one set of turn ids per ranked memory."""
    got = set()
    for turns in ranked_turn_sets[:k]:
        got |= turns
    return fraction(evidence, got)


def ndcg_at(evidence, ranked_turn_sets, k=10):
    if not evidence:
        return None
    gains = [1.0 if turns & evidence else 0.0 for turns in ranked_turn_sets[:k]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(evidence))))
    return dcg / ideal if ideal else 0.0


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else float("nan")


def bootstrap(deltas, n=10000, seed=0, level=0.95):
    """(mean, low, high) of the mean of paired deltas."""
    deltas = [d for d in deltas if d is not None]
    if not deltas:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    size = len(deltas)
    means = []
    for _ in range(n):
        total = 0.0
        for _ in range(size):
            total += deltas[rng.randrange(size)]
        means.append(total / size)
    means.sort()
    lo = means[int((1.0 - level) / 2.0 * n)]
    hi = means[min(n - 1, int((1.0 + level) / 2.0 * n))]
    return sum(deltas) / size, lo, hi


def bootstrap_fast(deltas, n=10000, seed=0, level=0.95):
    """The same estimate with numpy, for large runs."""
    import numpy as np
    values = np.asarray([d for d in deltas if d is not None], dtype=np.float64)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    means = np.sort(values[idx].mean(axis=1))
    lo = float(means[int((1.0 - level) / 2.0 * n)])
    hi = float(means[min(n - 1, int((1.0 + level) / 2.0 * n))])
    return float(values.mean()), lo, hi


def sign_counts(deltas, eps=1e-9):
    wins = sum(1 for d in deltas if d is not None and d > eps)
    losses = sum(1 for d in deltas if d is not None and d < -eps)
    return wins, losses


__all__ = ["fraction", "recall_at", "ndcg_at", "mean", "bootstrap", "bootstrap_fast",
           "sign_counts"]
