"""Query -> memory block. The one implementation of the read path.

The library, the proxy and the service all call `build_block`, so the cosine
floor, the pinned pass, the reranker and exploration behave identically
however a request arrived. Three stages:

  gather   embed the query; pinned rows (durable preferences) against a
           reserved slice of the budget; retrieval over-fetch, the cosine
           floor, and anything the request already carries (`present`) --
           pinned rows too; the identity hop (`Store.bridge`), only off a hit
  choose   the reranker, when one is promoted, reorders the trust region (the
           top per_read_max + rerank_depth of similarity order); exploration
           and hold-back; budget and render (`Injector.build`). With learning
           on, every candidate in the region gets its feature row here
  record   the request, its impressions, its injections and the shown
           counters, in one transaction

Nothing is dropped by learning: the reranker only reorders what retrieval
found, and with no promoted model the order is similarity order.

No claim ledger and no session: a proxy's block does not survive into the next
request (the client never sees the edit and resends its own transcript), so
"already shown this session" would suppress memories that are not in the
prompt. Each request carries exactly one block, rebuilt from live rows.

The floor applies to the relevance pass only. A pinned row is pinned whatever
it scores.
"""

import random
import re
import time
import uuid

from . import text as textutil
from .store import Cue

OVER_FETCH_FACTOR = 5
OVER_FETCH_FLOOR = 40


#: About what the embedder reads of its input (512 tokens): text past it does
#: not reach the vector.
QUERY_WINDOW_CHARS = 2000


def query_text(store, identity, message, max_chars=2000):
    """What to search with for a user `message`.

    A message up to `max_chars` is searched as it is. A longer one -- a page
    an app generates every turn, a pasted document -- is searched with its
    parts (the storage chunks capture would cut: its own lines) that this
    identity does not already hold, in order, up to about the embedder's
    window. The embedder reads only the first ~512 tokens of its input, so a
    long page was searched by its preamble, and on a live run every block
    came back as the page's own standing lines; what changed since the page
    was last sent is what the turn is about. With nothing new, the parts
    are taken from the top."""
    text = message or ""
    if len(text) <= max_chars:
        return text
    parts = [text[start:end] for start, end in textutil.chunks(text)]
    # As capture stores them: without a relative time at a line's end.
    keys = [textutil.normalize(textutil.strip_relative_times(part)) for part in parts]
    held = store.live_text_keys(identity, keys)
    fresh = [part for part, key in zip(parts, keys) if key not in held] or parts
    out, used = [], 0
    for part in fresh:
        if out and used + len(part) + 1 > QUERY_WINDOW_CHARS:
            break
        out.append(part[:QUERY_WINDOW_CHARS])
        used += len(out[-1]) + 1
    return "\n".join(out)


def carried_by(present):
    """A test for "the request already says this": a memory whose text appears
    in `present` (case and whitespace ignored) tells the model nothing new."""
    haystack = textutil.normalize(present) if present else ""
    if not haystack:
        return lambda memory: False
    return lambda memory: textutil.normalize(memory.text) in haystack


def naming(mentions, exempt_kinds=()):
    """A test for "this memory names one of `mentions`": each a whole word,
    case ignored. A memory of a kind in `exempt_kinds` passes regardless.
    None when there is nothing to require."""
    words = [str(m).strip() for m in (mentions or []) if str(m).strip()]
    if not words:
        return None
    pattern = re.compile(r"(?<![0-9A-Za-z])(?:" + "|".join(re.escape(w) for w in words)
                         + r")(?![0-9A-Za-z])", re.IGNORECASE)
    exempt = set(exempt_kinds or ())
    return lambda memory: memory.kind in exempt or bool(pattern.search(memory.text or ""))


def build_block(identities, identity, query, per_read_max, token_budget,
                floor, pinned_budget=0, policy=None, explore=0.0, depth=32, holdback=0.0,
                rng=None, episode=None, request_id=None, present="", record=True,
                learning=True, half_life_days=30.0, interleave=0.0, gate=None,
                gate_explore=0.0, mentions=None, mention_exempt_kinds=()):
    """Recall for `query` and render a bounded block, or None if nothing fits.

    `present` is the text the request already carries -- its system prompt and
    every message. A memory found in it is not injected: it would spend a slot
    and the budget repeating what the model is reading. An app that sends a
    generated page each turn otherwise got its block filled with the page's
    own boilerplate, since the page's standing sections are the closest match
    to the page (six of eight slots, measured on a live run).

    `policy` is the promoted reranker (`rerank.Reranker`) or None for
    similarity order. With `learning`, the request is recorded (impressions
    with features, injections) under `request_id` -- generated when absent --
    so the reply or the app can label it; with an `episode` it is recorded
    either way, so a later outcome can be credited, and a considered-but-empty
    request is recorded too. The block carries `request_id` and `episode`.
    `record=False` builds the block and writes nothing.

    `mentions`, when given, keeps only the retrieval candidates that name one
    of those strings as a whole word (kinds in `mention_exempt_kinds` pass
    regardless; pinned rows are not affected). It applies before the gate,
    the reranker and the record, so nothing the model was not shown is
    recorded as shown -- filtering the block afterwards would have the reply
    label memories it never saw as unused.

    `gate` is the promoted relevance gate (`gate.Gate`) or None. A request it
    blocks gets no relevance memories (pinned rows still go in), except with
    probability `gate_explore`, logged. With `learning` every recorded
    request keeps the gate's feature row, so a first gate has rows to train
    on.
    """
    store = identities.store(identity)
    keep_gate_row = record and learning
    gathered = gather(identities, identity, query, per_read_max, floor, pinned_budget,
                      present, keep_raw=keep_gate_row or gate is not None,
                      mentions=mentions, mention_exempt_kinds=mention_exempt_kinds)
    gate_row = None
    if keep_gate_row or gate is not None:
        gate_row = gate_decision(store, identity, gathered, floor, gate,
                                 gate_explore if record else 0.0, rng)
        if gate_row is not None and gate_row["blocked"]:
            gathered.found = []
    choice = choose(store, identity, gathered, per_read_max, token_budget, pinned_budget,
                    policy=policy, explore=explore if record else 0.0, depth=depth,
                    holdback=holdback if record else 0.0, rng=rng,
                    learning=learning and record, half_life_days=half_life_days,
                    interleave=interleave if (record and learning) else 0.0)
    block = choice.block
    if record and (episode or (learning and gathered.query)):
        request_id = request_id or uuid.uuid4().hex
        if store.db.in_transaction:
            store.db.commit()
        record_choice(store, identity, request_id, episode, gathered, choice,
                      half_life_days, gate_row=gate_row if keep_gate_row else None)
        if block is not None:
            block.request_id = request_id
            block.episode = episode
    return block


def gate_decision(store, identity, gathered, floor, gate, explore=0.0, rng=None):
    """The relevance gate's row for a gathered request: its features, the
    gate's probability, whether it blocks, whether it explored, the
    propensity. None when retrieval found nothing (there is nothing to
    gate). `gathered.raw` must have been kept. Changes nothing: the caller
    empties `gathered.found` when the row says blocked."""
    if not gathered.found:
        return None
    from . import gate as gatelib
    x = gatelib.request_features(store, identity, gathered, floor)
    blocked, p, propensity, explored = gatelib.decide(gate, x, explore, rng or random)
    return {"x": x, "p": p, "blocked": blocked, "explored": explored,
            "propensity": propensity, "gate_id": gate.model_id if gate is not None else None}


class Gathered:
    """What retrieval found for one request, before any choice is made.

    `found` is in similarity order (index = retrieval rank) after the floor
    and the `present` filter, with identity-hop rows appended (`bridged`).
    `raw` is the pre-floor list, kept only when asked for (diagnostics)."""

    def __init__(self, query, vector, pinned, found, raw=None):
        self.query = query
        self.vector = vector
        self.pinned = pinned
        self.found = found
        self.raw = raw


def gather(identities, identity, query, per_read_max, floor, pinned_budget=0, present="",
           keep_raw=False, mentions=None, mention_exempt_kinds=()):
    """Embed, pinned pass, retrieval over-fetch, floor, present filter,
    mentions filter, hop."""
    store = identities.store(identity)
    carried = carried_by(present)
    names = naming(mentions, mention_exempt_kinds)
    text = (query or "").strip()
    vector = None
    if text and store.embedder.available:
        vector = store.embedder.embed_query(text)

    pinned = []
    if pinned_budget > 0:
        pinned = [m for m in store.pinned(identity, limit=per_read_max) if not carried(m)]

    found, raw = [], None
    if text:
        cue = Cue(text=text, vector=vector,
                  limit=max(per_read_max * OVER_FETCH_FACTOR, OVER_FETCH_FLOOR))
        found = store.recall(identity, cue, profile=identities.profile)
        if keep_raw:
            raw = list(found)
        if floor > 0 and identities.profile in ("vector", "hybrid"):
            found = [m for m in found if m.cosine >= floor]
        found = [m for m in found if not carried(m)]
        if names is not None:
            found = [m for m in found if names(m)]
        bridged = [m for m in store.bridge(identity, found[:per_read_max])
                   if not carried(m) and (names is None or names(m))]
        for memory in bridged:
            memory.bridged = True
        found = found + bridged
    return Gathered(text, vector, pinned, found, raw)


class Choice:
    """What the choose stage decided: the block, and one impression row per
    candidate in the trust region (what training will read)."""

    def __init__(self):
        self.block = None
        self.rows = []
        self.policy_id = None
        self.explored = None
        self.withheld = None
        self.teams = None        # region index -> 'policy' | 'similarity', when interleaved


def team_draft(policy_order, similarity_order, rng):
    """Team-draft interleaving (Radlinski, Kurup and Joachims, 2008) of two
    orders over the same indices. The team with fewer picks drafts next, a
    coin deciding when they are even; each drafts its best index not yet
    taken. Returns (merged order, {index: team})."""
    merged, teams = [], {}
    picks = {"policy": 0, "similarity": 0}
    orders = {"policy": policy_order, "similarity": similarity_order}
    cursor = {"policy": 0, "similarity": 0}
    while len(merged) < len(policy_order):
        if picks["policy"] < picks["similarity"] or \
                (picks["policy"] == picks["similarity"] and rng.random() < 0.5):
            team = "policy"
        else:
            team = "similarity"
        order = orders[team]
        while order[cursor[team]] in teams:
            cursor[team] += 1
        index = order[cursor[team]]
        merged.append(index)
        teams[index] = team
        picks[team] += 1
    return merged, teams


def pack(identities_or_store, identity, pinned, ranked, per_read_max, token_budget,
         pinned_budget, injector=None):
    pinned_max = per_read_max if not ranked else max(1, per_read_max // 2)
    ordered = order_candidates(pinned, ranked, pinned_budget, pinned_max)
    if not ordered:
        return None
    from .inject import Injector
    injector = injector or Injector(identities_or_store, token_budget=token_budget,
                                    per_read_max=per_read_max)
    block = injector.build(ordered, session="")
    return None if block.empty else block


def choose(store, identity, gathered, per_read_max, token_budget, pinned_budget=0,
           policy=None, explore=0.0, depth=12, holdback=0.0, rng=None, learning=True,
           half_life_days=30.0, now=None, interleave=0.0):
    """Order the trust region, explore, hold back, pack. Returns a Choice.

    The policy (a `rerank.Reranker`, or None for similarity order) reorders
    only the top `per_read_max + depth` of similarity order; everything below
    keeps its place. Features are computed for that region whenever learning
    is on, so similarity-order serving logs what a first model will train on.

    Interleaving, with probability `interleave` while a policy serves: the
    region is ordered by team-draft interleaving of the policy's order and
    similarity order, and each memory records which ranking drafted it. The
    labels the request then gets credit one ranking or the other: the
    ongoing check (`api.guard`) that rolls a policy back once similarity
    order's picks are clearly used more. An interleaved request is neither
    explored nor held back.

    Exploration, with probability `explore`: the last relevance memory that
    made the block is swapped for one memory drawn uniformly from the rest of
    the trust region that fits the budget, and both are logged with their
    probability of having been shown. Hold-back, with probability `holdback`:
    one injected memory at served ranks 2..per_read_max is withheld and logged,
    for unbiased outcome effects later.
    """
    from . import features, ledger, terms

    rng = rng or random
    now = now if now is not None else time.time()
    choice = Choice()
    found = list(gathered.found)
    cut_region = per_read_max + max(0, depth)
    top = found[:cut_region]

    X = None
    if (learning or policy is not None) and top:
        termstats = terms.stats_for(store, identity)
        stats = ledger.stats_for(store.db, [m.id for m in top], now, half_life_days)
        prior = ledger.prior(store.db, identity)
        context = features.context_for(store, identity, top, gathered.vector)
        X = features.compute(top, features.Query(gathered.query, termstats), stats, prior, now,
                             context=context)

    order = list(range(len(top)))
    if policy is not None and len(top) > 1:
        order = policy.order(X)
        choice.policy_id = policy.model_id
        if interleave > 0 and rng.random() < interleave:
            order, choice.teams = team_draft(order, list(range(len(top))), rng)
    ranked = [top[i] for i in order] + found[cut_region:]

    block = pack(store, identity, gathered.pinned, ranked, per_read_max, token_budget,
                 pinned_budget)
    propensity = {m.id: 1.0 for m in top}
    if choice.teams is not None:
        explore = holdback = 0.0

    if block is not None and explore > 0 and rng.random() < explore:
        injected = {m.id for m in block.memories}
        region = ranked[:len(top)]
        shown_relevance = [m for m in region if m.id in injected]
        if shown_relevance:
            last = shown_relevance[-1]
            from .inject import Injector, estimate_tokens
            spare = token_budget - block.tokens + estimate_tokens(Injector.render(last))
            eligible = [m for m in region[region.index(last) + 1:]
                        if m.id not in injected
                        and estimate_tokens(Injector.render(m)) <= spare]
            if eligible:
                picked = eligible[int(rng.random() * len(eligible)) % len(eligible)]
                swapped = list(ranked)
                i, j = swapped.index(last), swapped.index(picked)
                swapped[i], swapped[j] = swapped[j], swapped[i]
                trial = pack(store, identity, gathered.pinned, swapped, per_read_max,
                             token_budget, pinned_budget)
                if trial is not None and picked.id in {m.id for m in trial.memories}:
                    ranked, block = swapped, trial
                    picked.explore = True
                    choice.explored = picked.id
                    propensity[picked.id] = explore / len(eligible)
                    propensity[last.id] = 1.0 - explore

    if block is not None and holdback > 0 and rng.random() < holdback:
        region_ids = {m.id for m in top}
        injected = [m for m in ranked if m.id in {x.id for x in block.memories}
                    and m.id in region_ids]
        if len(injected) >= 2:
            victim = injected[1 + int(rng.random() * (len(injected) - 1)) % (len(injected) - 1)]
            trial = pack(store, identity, gathered.pinned,
                         [m for m in ranked if m.id != victim.id], per_read_max,
                         token_budget, pinned_budget)
            if trial is not None:
                block = trial
                choice.withheld = victim.id
                propensity[victim.id] = 1.0 - holdback

    choice.block = block
    if X is not None:
        served = {m.id: i for i, m in enumerate(ranked)}
        injected = {m.id for m in block.memories} if block else set()
        positions = block.positions if block else {}
        for rank, memory in enumerate(top):
            choice.rows.append({
                "memory_id": memory.id, "retrieval_rank": rank,
                "served_rank": served.get(memory.id, -1),
                "shown_pos": positions.get(memory.id),
                "injected": memory.id in injected,
                "withheld": memory.id == choice.withheld,
                "propensity": propensity.get(memory.id, 1.0),
                "explore": memory.id == choice.explored,
                "policy_id": choice.policy_id,
                "feature_version": features.FEATURE_VERSION,
                "features": features.pack(X[rank:rank + 1]),
                "team": choice.teams.get(rank) if choice.teams is not None else None})
    return choice


def record_choice(store, identity, request_id, episode, gathered, choice,
                  half_life_days=30.0, now=None, gate_row=None):
    """Write the request, its impressions, its gate row, its injections and
    the shown counters in one transaction."""
    from . import gate as gatelib
    from . import ledger

    now = now if now is not None else time.time()
    block = choice.block
    if choice.rows:
        ledger.record_impressions(store.db, request_id, identity, choice.rows, now)
    if gate_row is not None:
        gatelib.record(store.db, request_id, identity, gate_row, now)
    for memory in (block.memories if block else []):
        ledger.bump(store.db, identity, memory.id, now, half_life_days, shown=1.0)
    store.record_request(request_id, episode or request_id, identity, gathered.query,
                         gathered.vector, at=now)
    store.record_injections(request_id, episode or request_id, identity,
                            block.memories if block else [], at=now)


def order_candidates(pinned, found, pinned_budget, pinned_max):
    """Pinned first up to its reservation, then relevance, deduplicated.

    The pinned pass stops at its own reservation; everything after it is
    filled best-first by Injector.build within the whole budget.
    """
    from .inject import Injector, estimate_tokens

    ordered = []
    seen = set()

    used = 0
    for memory in pinned:
        if len(ordered) >= pinned_max:
            break
        cost = estimate_tokens(Injector.render(memory))
        if used + cost > pinned_budget:
            break
        ordered.append(memory)
        seen.add(memory.id)
        used += cost

    for memory in found:
        if memory.id not in seen:
            ordered.append(memory)
            seen.add(memory.id)

    return ordered
