"""Feature lab: does a candidate feature group raise the reranker's ceiling?

Before a feature goes into `aimemory/features.py` (and so into every served
impression), its value is measured here: the pairwise model is fitted with
clean labels on every candidate of the trust region, in-sample and on held-out
evidence groups, with and without the group. A group that does not move the
held-out ceiling does not ship.

    python3 tools/bench lab [--depth 32] [--groups context,cluster,...]

Groups (computed here from the store, not from labels):
    context   cosine of the query with the memory's neighbours in time
              (previous, next, best of the two before and after): a short
              reply means something only next to what it answers
    cluster   how many other candidates sit within a few positions of the
              memory in time: a topic is discussed in one stretch
    session   the best cosine and the candidate count within the memory's
              stretch (memories said within an hour of it)
"""

import numpy as np

from aimemory import features, rerank, terms

from . import metrics, splits


def time_order(store, identity):
    """Live memory ids in the order they were said, and each id's position."""
    rows = store.db.execute(
        "SELECT id, created_at FROM memories WHERE user_id=? AND status='live' "
        "ORDER BY created_at, id", (identity,)).fetchall()
    ids = [r["id"] for r in rows]
    at = {r["id"]: r["created_at"] for r in rows}
    return ids, {mid: i for i, mid in enumerate(ids)}, at


def unit_matrix(store, ids):
    vectors = store.vectors_for(ids)
    dim = next(iter(vectors.values())).shape[0] if vectors else 0
    matrix = np.zeros((len(ids), dim), dtype=np.float32)
    for i, mid in enumerate(ids):
        v = vectors.get(mid)
        if v is not None:
            n = np.linalg.norm(v)
            matrix[i] = v / n if n else v
    return matrix


class Context:
    """Per identity: time order, unit vectors, for neighbour cosines."""

    def __init__(self, store, identity):
        self.ids, self.pos, self.at = time_order(store, identity)
        self.matrix = unit_matrix(store, self.ids)

    def cosines(self, query_vector):
        q = np.asarray(query_vector, dtype=np.float32)
        n = np.linalg.norm(q)
        return self.matrix @ (q / n if n else q)


GROUPS = {
    "context": ["ctx_prev", "ctx_next", "ctx_max2", "ctx_gain"],
    "cluster": ["cluster3", "cluster10"],
    "session": ["sess_max", "sess_count"],
}


def extra(group, top, ctx, cos_all, own_cos):
    """Columns for one group, rows aligned with `top`."""
    out = np.zeros((len(top), len(GROUPS[group])), dtype=np.float64)
    positions = [ctx.pos.get(m.id) for m in top]
    if group == "context":
        last = len(ctx.ids) - 1
        for r, p in enumerate(positions):
            if p is None:
                continue
            prev = cos_all[p - 1] if p > 0 else 0.0
            nxt = cos_all[p + 1] if p < last else 0.0
            window = [cos_all[q] for q in range(max(0, p - 2), min(last, p + 2) + 1) if q != p]
            best = max(window) if window else 0.0
            out[r] = [prev, nxt, best, max(0.0, best - own_cos[r])]
    elif group == "cluster":
        known = [p for p in positions if p is not None]
        for r, p in enumerate(positions):
            if p is None:
                continue
            out[r, 0] = sum(1 for q in known if q != p and abs(q - p) <= 3) / 3.0
            out[r, 1] = sum(1 for q in known if q != p and abs(q - p) <= 10) / 10.0
    elif group == "session":
        for r, m in enumerate(top):
            p = positions[r]
            if p is None:
                continue
            t = ctx.at[m.id]
            lo, hi = p, p
            while lo > 0 and t - ctx.at[ctx.ids[lo - 1]] <= 3600:
                lo -= 1
            while hi < len(ctx.ids) - 1 and ctx.at[ctx.ids[hi + 1]] - t <= 3600:
                hi += 1
            span = cos_all[lo:hi + 1]
            out[r, 0] = float(span.max()) if len(span) else 0.0
            members = {ctx.ids[q] for q in range(lo, hi + 1)}
            out[r, 1] = sum(1 for x in top if x.id in members and x.id != m.id) / 5.0
    return out


def fit_and_score(items, cols, l2, test_ids):
    """In-sample and held-out block recall for a column selection."""

    def requests(selected):
        out = []
        for item in selected:
            X, labels = item["X"][:, cols], item["labels"]
            if sum(labels) == 0 or sum(labels) == len(labels):
                continue
            out.append((X, labels))
        return out

    def train(reqs):
        if not reqs:
            return None
        allx = np.vstack([x for x, _ in reqs])
        mean, std = allx.mean(axis=0), allx.std(axis=0)
        std[std < 1e-6] = 1.0
        diffs, weights = [], []
        for X, labels in reqs:
            Z = (X - mean) / std
            pos = [i for i, v in enumerate(labels) if v]
            neg = [j for j, v in enumerate(labels) if not v]
            w = 1.0 / (len(pos) * len(neg))
            for i in pos:
                for j in neg:
                    diffs.append(Z[i] - Z[j])
                    weights.append(w)
        theta = rerank.fit_pairwise(np.vstack(diffs), np.asarray(weights), l2=l2)
        return mean, std, theta

    def score(model, item):
        mean, std, theta = model
        s = ((item["X"][:, cols] - mean) / std) @ theta
        order = list(np.argsort(-s, kind="stable"))[:item["cut"]]
        return metrics.fraction(item["evidence"], set().union(
            *[item["turns"][i] for i in order]) if order else set())

    full = train(requests(items))
    cv = train(requests([it for it in items if it["qid"] not in test_ids]))
    ins = [score(full, it) if full and it["cut"] else it["static"] for it in items]
    held = [(score(cv, it) if cv and it["cut"] else it["static"], it["static"])
            for it in items if it["qid"] in test_ids]
    return ins, held


def lab(bench, cfg, depth, groups, l2, static_block, production_context=True):
    """With `production_context`, the base rows already carry the shipped
    context columns, and `groups` measure what is added on top of them."""
    names = list(features.NAMES)
    group_cols = {}
    for group in groups:
        group_cols[group] = list(range(len(names), len(names) + len(GROUPS[group])))
        names += GROUPS[group]
    all_items = []
    for identity in bench.identities:
        memory = bench.memory(identity, cfg)
        termstats = terms.stats_for(memory.store, identity.name)
        ctx = Context(memory.store, identity.name)
        items = []
        for question in identity.questions:
            if not question.evidence:
                continue
            gathered, choice = static_block(memory, question.text)
            cut = len(choice.block.memories) if choice.block else 0
            top = gathered.found[:memory.per_read_max + depth]
            static = metrics.fraction(question.evidence, bench.turns(
                identity, choice.block.memories) if choice.block else set())
            if not top:
                continue
            context = features.context_for(memory.store, identity.name, top, gathered.vector)
            X = features.compute(top, features.Query(question.text, termstats), {}, 0.25,
                                 context=context if production_context else None)
            cos_all = ctx.cosines(gathered.vector)
            own = [float(getattr(m, "cosine", 0.0) or 0.0) for m in top]
            blocks = [X.astype(np.float64)] + [extra(g, top, ctx, cos_all, own) for g in groups]
            items.append({"qid": question.id, "X": np.hstack(blocks), "cut": cut,
                          "labels": [1 if bench.turns(identity, [m]) & question.evidence else 0
                                     for m in top],
                          "turns": [bench.turns(identity, [m]) for m in top],
                          "evidence": question.evidence, "static": static,
                          "category": question.category})
        memory.close()
        all_items.append(items)

    base_cols = list(range(features.N_FEATURES))
    selections = [("base", base_cols)]
    for group in groups:
        selections.append((f"base+{group}", base_cols + group_cols[group]))
    if len(groups) > 1:
        selections.append(("base+all", base_cols + [c for g in groups for c in group_cols[g]]))
    print(f"\n  lab depth {depth} (top {cfg.inject_max + depth}), l2={l2}")
    for label, cols in selections:
        ins_all, held_all, static_all, held_static = [], [], [], []
        for items in all_items:
            _, test = splits.group_split([type("Q", (), {"evidence": it["evidence"],
                                                         "id": it["qid"]})()
                                          for it in items], seed=0)
            test_ids = {q.id for q in test}
            ins, held = fit_and_score(items, cols, l2, test_ids)
            ins_all += ins
            static_all += [it["static"] for it in items]
            held_all += [h for h, _ in held]
            held_static += [s for _, s in held]
        s, i = metrics.mean(static_all), metrics.mean(ins_all)
        h, hs = metrics.mean(held_all), metrics.mean(held_static)
        print(f"    {label:<22} in-sample {i:.1%} ({(i - s) * 100:+.1f})   held-out "
              f"{h:.1%} vs {hs:.1%} ({(h - hs) * 100:+.1f})")
    return all_items


__all__ = ["lab", "Context", "GROUPS"]
