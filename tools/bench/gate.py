"""Can a request-level gate stop off-topic injection without losing recall?

    python3 tools/bench gate [--seeds 3] [--labels oracle,lexical] [--cross-encoder]

The fixed cosine floor (0.51) lets 56% of off-topic probes and 89% of
questions about other conversations inject something. A gate decides per
request whether to inject at all, from what retrieval found. This measures,
on held-out LoCoMo groups:

  floor+      the fixed floor raised until block recall falls 1 point
  gate        logistic p(the block will hold something used) over request
              features (`FEATURES`), its threshold set on the training
              questions to cost at most 1 point of block recall
  ce          the same threshold rule on the best cross-encoder score among
              the top candidates (fastembed's ms-marco-MiniLM-L-6-v2): the
              reference a model of aimemory's own is compared against (it is
              never shipped)

and reports for each: the block recall lost on held-out in-conversation
questions, and how often held-out cross-conversation questions and the ten
off-topic probes still inject something.

Training labels: `oracle` -- the block holds evidence (an in-conversation
question) or it cannot (another conversation's question); `lexical` -- the
detector read the gold answer as the reply and marked some injected memory
used: what a deployment could learn from.
"""

import random
import zlib

import numpy as np

from aimemory import terms
# The shipped gate's features and fit (aimemory/gate.py): the bench measures
# exactly what a deployment trains.
from aimemory.gate import FEATURES, predict, request_features
from aimemory.gate import fit_logistic as fit_weighted

from . import metrics, splits


def fit_logistic(X, y, l2=1.0):
    return fit_weighted(X, y, None, l2)


def threshold_for(scores, recalls, n_questions, max_loss):
    """The highest threshold whose blocked in-conversation questions cost at
    most `max_loss` of mean block recall: block every request scoring under
    it. `scores`/`recalls` are the in-conversation questions'."""
    order = np.argsort(scores)
    lost = 0.0
    threshold = -np.inf
    for i in order:
        lost += recalls[i] / n_questions
        if lost > max_loss:
            break
        threshold = scores[i]
    # Block strictly below the next score up: everything at or under
    # `threshold` costs at most max_loss.
    above = scores[scores > threshold]
    return (threshold + above.min()) / 2 if above.size and np.isfinite(threshold) else threshold


def label_threshold(positive_scores, budget):
    """The deployable rule: a deployment never sees recall, only labels. Block
    below the score under which at most `budget` of the requests whose reply
    used something fall."""
    scores = np.sort(np.asarray(positive_scores, dtype=np.float64))
    if scores.size == 0:
        return -np.inf
    k = int(np.floor(budget * scores.size))
    return float(scores[k]) if k < scores.size else float(scores[-1])


def cross_scores(cross_encoder, text, gathered, top=8):
    best = sorted(gathered.raw or [], key=lambda m: -(m.cosine or 0.0))[:top]
    if not best:
        return -np.inf
    return float(max(cross_encoder.rerank(text, [m.text for m in best])))


def collect(bench, cfg, static_block, off_topic, cross_encoder=None, n_cross=200):
    """Per identity: rows for in-conversation questions, other conversations'
    questions and the off-topic probes, with features, the similarity-order
    block's recall, and the lexical detector's verdict."""
    from aimemory import used as usedlib

    rows = []
    for identity in bench.identities:
        memory = bench.memory(identity, cfg)
        store = memory.store
        others = [q for i in bench.identities if i.name != identity.name for q in i.questions]
        cross = random.Random(identity.name).sample(others, min(n_cross, len(others)))
        items = [("in", q) for q in identity.questions if q.evidence] + \
                [("cross", q) for q in cross] + [("offtopic", text) for text in off_topic]
        for kind, item in items:
            text = item if kind == "offtopic" else item.text
            gathered, choice = static_block(memory, text)
            shown = choice.block.memories if choice.block else []
            recall_value = metrics.fraction(item.evidence, bench.turns(identity, shown)) \
                if kind == "in" else 0.0
            lexical = 0.0
            if shown and kind != "offtopic":
                stats = terms.stats_for(store, identity.name)
                labels = usedlib.detect(shown, item.answer or "", text, stats)
                lexical = 1.0 if any(label.value == 1 for label in labels) else 0.0
            row = {"identity": identity.name, "kind": kind,
                   "question": None if kind == "offtopic" else item.id,
                   "category": None if kind == "offtopic" else item.category,
                   "x": request_features(store, identity.name, gathered,
                                         memory.relevance_floor),
                   "cos1": max((m.cosine or 0.0 for m in gathered.raw or []), default=0.0),
                   "injected": bool(shown), "recall": recall_value,
                   "any": float(recall_value > 0), "lexical": lexical}
            if cross_encoder is not None:
                row["ce"] = cross_scores(cross_encoder, text, gathered)
            rows.append(row)
        memory.close()
    return rows


def split_rows(bench, rows, seed):
    """Held-out groups for in-conversation questions (group split); cross
    questions by a hash of their id and the identity; probes test only."""
    test_ids = set()
    for identity in bench.identities:
        _, test = splits.group_split(identity.questions, seed)
        test_ids |= {(identity.name, q.id) for q in test}
    train, test = [], []
    for row in rows:
        if row["kind"] == "offtopic":
            test.append(row)
        elif row["kind"] == "in":
            (test if (row["identity"], row["question"]) in test_ids else train).append(row)
        else:
            h = zlib.crc32(f"{seed}|{row['identity']}|{row['question']}".encode())
            (test if h % 2 else train).append(row)
    return train, test


def evaluate(test, blocked, n_in):
    """(recall lost, cross injection rate, off-topic injection rate)."""
    lost = sum(r["recall"] for r, b in zip(test, blocked) if b and r["kind"] == "in") / n_in
    rate = {}
    for kind in ("cross", "offtopic"):
        sel = [(r, b) for r, b in zip(test, blocked) if r["kind"] == kind]
        rate[kind] = sum(1 for r, b in sel if r["injected"] and not b) / max(1, len(sel))
    return lost, rate["cross"], rate["offtopic"]


def main(bench, cfg, args, static_block, off_topic):
    cross_encoder = None
    if args.cross_encoder:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        from aimemory import embed
        cross_encoder = TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2",
                                         cache_dir=embed.cache_dir())
    rows = collect(bench, cfg, static_block, off_topic, cross_encoder)
    max_loss = args.max_loss / 100.0
    print(f"  {len(rows)} requests; similarity order without a gate: cross-conversation "
          f"{np.mean([r['injected'] for r in rows if r['kind'] == 'cross']):.1%}, off-topic "
          f"{np.mean([r['injected'] for r in rows if r['kind'] == 'offtopic']):.1%} inject")
    results = {}
    for seed in range(args.seeds):
        train, test = split_rows(bench, rows, seed)
        n_in_train = sum(1 for r in train if r["kind"] == "in")
        n_in_test = sum(1 for r in test if r["kind"] == "in")
        in_train = [r for r in train if r["kind"] == "in"]

        def arm(name, train_scores, test_scores):
            scores = np.array([s for s, r in zip(train_scores, train) if r["kind"] == "in"])
            recalls = np.array([r["recall"] for r in in_train])
            t = threshold_for(scores, recalls, n_in_train, max_loss)
            blocked = [s < t for s in test_scores]
            results.setdefault(name, []).append(evaluate(test, blocked, n_in_test))

        arm("floor+", [r["cos1"] for r in train], [r["cos1"] for r in test])
        for labels in [s.strip() for s in args.labels.split(",") if s.strip()]:
            fit_rows = [r for r in train if r["injected"]]
            y = np.array([(r["any"] if r["kind"] == "in" else 0.0) if labels == "oracle"
                          else r["lexical"] for r in fit_rows])
            model = fit_logistic(np.vstack([r["x"] for r in fit_rows]), y, l2=args.l2)
            arm(f"gate[{labels}]", predict(model, np.vstack([r["x"] for r in train])),
                predict(model, np.vstack([r["x"] for r in test])))
            if labels == "lexical":
                fitted = predict(model, np.vstack([r["x"] for r in fit_rows]))
                positive = [s for s, v in zip(fitted, y) if v > 0]
                test_scores = predict(model, np.vstack([r["x"] for r in test]))
                for budget in (0.01, 0.02, 0.05):
                    t = label_threshold(positive, budget)
                    results.setdefault(f"deployed b={budget:.2f}", []).append(
                        evaluate(test, [s < t for s in test_scores], n_in_test))
            if seed == 0:
                w, _, std = model
                print(f"    gate[{labels}] weights (standardized): " +
                      " ".join(f"{n}={v:+.2f}" for n, v in zip(FEATURES, w)))
        if cross_encoder is not None:
            arm("ce", [r["ce"] for r in train], [r["ce"] for r in test])
    print(f"\n  held-out, threshold set on training questions for at most "
          f"{args.max_loss:.1f} point(s) of block recall, {args.seeds} group-split seeds:")
    print(f"  {'arm':<16} {'recall lost':>12} {'cross injects':>14} {'off-topic injects':>18}")
    for name, values in results.items():
        lost, cross, off = (float(np.mean([v[i] for v in values])) for i in range(3))
        print(f"  {name:<16} {lost * 100:>11.2f}p {cross:>14.1%} {off:>18.1%}")
    return results


__all__ = ["main", "request_features", "fit_logistic", "FEATURES"]
