"""Configuration for the memory system.

Every field has an environment override, so a deployment retargets without
editing code. There is no model endpoint anywhere in here: aimemory never sends
requests of its own to a language model. The one optional model it can use is
the extractor daemon, configured separately in `extractor.toml` (see
`aimemory.extractor.config`).
"""

import os
from dataclasses import dataclass, field


def env(name, default):
    return os.environ.get(name, default)


def env_int(name, default):
    raw = os.environ.get(name)
    return int(raw) if raw else default


def env_float(name, default):
    raw = os.environ.get(name)
    return float(raw) if raw else default


def env_bool(name, default):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Config:
    database: str = field(default_factory=lambda: env("AIMEM_DATABASE", "aimemory.db"))

    # -- retrieval ---------------------------------------------------------
    # over_fetch is how many candidates retrieval hands downstream; inject_max
    # is how many reach the block.
    over_fetch: int = field(default_factory=lambda: env_int("AIMEM_OVER_FETCH", 40))
    inject_max: int = field(default_factory=lambda: env_int("AIMEM_INJECT_MAX", 8))
    token_budget: int = field(default_factory=lambda: env_int("AIMEM_TOKEN_BUDGET", 1200))

    # Tokens reserved for pinned rows -- durable preferences that belong in
    # context whatever the query is. Reserved rather than shared: a preference
    # is never similar to the question being asked, so in one similarity-ranked
    # pass it loses every time. Unused reservation goes back to relevance.
    pinned_budget: int = field(default_factory=lambda: env_int("AIMEM_PINNED_BUDGET", 300))

    # Cosine floor below which nothing is injected -- what makes an empty block
    # possible for an unrelated query. Measured on verbatim memories with
    # tools/harness.py --measure (bge-base): must-recall probes 0.4755-0.8245,
    # must-be-empty probes up to 0.5072. The bands overlap -- without write-time
    # expansion no fixed floor passes every probe -- so this sits just above the
    # highest irrelevant score, keeping unrelated queries empty at the cost of
    # the two hardest paraphrases.
    relevance_floor: float = field(default_factory=lambda: env_float("AIMEM_RELEVANCE_FLOOR", 0.51))

    # 'fts' | 'vector' | 'hybrid' | 'keyed' | 'agent' | 'all'.
    retrieval_mode: str = field(default_factory=lambda: env("AIMEM_RETRIEVAL_MODE", "hybrid"))
    embed_model: str = field(default_factory=lambda: env("AIMEM_EMBED_MODEL", "BAAI/bge-base-en-v1.5"))
    embed_backend: str = field(default_factory=lambda: env("AIMEM_EMBED_BACKEND", "auto"))

    # -- capture -----------------------------------------------------------
    # A user message up to max_chunk_chars is stored whole: a sentence cut out
    # of its message loses the context that made it mean anything ("B-tree, on
    # (user_id, status)."). A longer message is stored one chunk per line; a
    # line longer than this is cut into its sentences, grouped up to this
    # length.
    max_chunk_chars: int = field(default_factory=lambda: env_int("AIMEM_MAX_CHUNK_CHARS", 600))
    # Below this many characters a chunk carries nothing retrievable ("ok",
    # "thanks", "try again"). A fact about the text, not a judgement of it.
    min_chunk_chars: int = field(default_factory=lambda: env_int("AIMEM_MIN_CHUNK_CHARS", 16))
    # Use the extractor daemon when one is reachable. Without it, chunks are
    # stored as they are.
    use_extractor: bool = field(default_factory=lambda: env_bool("AIMEM_USE_EXTRACTOR", True))
    # Refuse a daemon whose backend sends text off this machine.
    allow_remote_extractor: bool = field(
        default_factory=lambda: env_bool("AIMEM_ALLOW_REMOTE_EXTRACTOR", False))
    extractor_socket: str = field(default_factory=lambda: env("AIMEM_EXTRACTOR_SOCKET", ""))

    # -- learning: the reranker ---------------------------------------------
    # Record what each request was shown (with the reranker's features), take
    # labels from replies and feedback, and serve a promoted reranker. Off:
    # similarity order, nothing recorded beyond what an episode needs.
    learn: bool = field(default_factory=lambda: env_bool("AIMEM_LEARN", True))
    # Counters fade: a label this many days old counts half as much.
    half_life_days: float = field(default_factory=lambda: env_float("AIMEM_HALF_LIFE_DAYS", 30.0))
    # Candidates past the cut (per_read_max) the reranker may bring into the
    # block, and exploration draws from. On LoCoMo the cut binds on 99.7% of
    # requests, and the top 12 hold only 4 points of evidence the top 8 miss
    # while the top 40 hold 20 (docs/bench.md): the region is the whole
    # over-fetch.
    rerank_depth: int = field(default_factory=lambda: env_int("AIMEM_RERANK_DEPTH", 32))
    # Probability per request that the last relevance slot goes to a uniform
    # pick from the rest of the region, logged with its propensity. Without
    # it nothing below the cut is ever labelled.
    explore: float = field(default_factory=lambda: env_float("AIMEM_EXPLORE", 0.10))
    # Probability per request that one injected memory is withheld, logged,
    # for unbiased outcome effects later.
    holdback: float = field(default_factory=lambda: env_float("AIMEM_HOLDBACK", 0.02))
    # A user message longer than this is searched by its parts this identity
    # does not already hold, not as a whole (recall.query_text): the embedder
    # reads only the first ~512 tokens of its input.
    query_max_chars: int = field(default_factory=lambda: env_int("AIMEM_QUERY_MAX_CHARS", 2000))
    # Probability per request, while a reranker serves, that the block is
    # drafted from the reranker's order and similarity order in turn
    # (team-draft interleaving). Each ranking is credited with the used
    # labels on what it drafted, and the reranker is rolled back once
    # similarity order's picks are clearly used more.
    interleave: float = field(default_factory=lambda: env_float("AIMEM_INTERLEAVE", 0.10))
    # A retrain runs after this many newly labelled requests...
    learn_retrain_labels: int = field(
        default_factory=lambda: env_int("AIMEM_LEARN_RETRAIN_LABELS", 25))
    # ...and a model can be promoted once this many requests are labelled.
    rerank_min_labelled: int = field(
        default_factory=lambda: env_int("AIMEM_RERANK_MIN_LABELLED", 40))
    # L2 prior on the reranker's weights, worth this many requests of
    # evidence. Strong on purpose: labels are noisy and few, and a model that
    # fits their noise scrambles similarity order. On LoCoMo, held-out block
    # recall sat on a plateau from 100 to 3000 and fell away below it: at 1,
    # click-style labels fitted per identity cost 7 points against similarity
    # order, where at 300 they gain 7 (docs/bench.md).
    rerank_l2: float = field(default_factory=lambda: env_float("AIMEM_RERANK_L2", 300.0))
    # Whose labels a reranker learns from. "database": one model per database
    # file, trained on the labels of every identity in it. The features
    # describe a request and a candidate, never whose they are, so what one
    # identity's labels teach holds for the others: on LoCoMo, ten identities
    # pooled gained 1.6-1.9 points of held-out block recall more than each
    # fitted alone (click-style labels +8.8 vs +7.0, reply-read labels +10.8
    # vs +9.2; docs/bench.md), and a new identity is served by a model from
    # its first request. "identity": one model per identity.
    rerank_scope: str = field(default_factory=lambda: env("AIMEM_RERANK_SCOPE", "database"))
    # Most recent labelled requests a retrain reads.
    learn_window: int = field(default_factory=lambda: env_int("AIMEM_LEARN_WINDOW", 2000))

    # -- learning: the relevance gate ----------------------------------------
    # Whether a request gets relevance memories at all, learned from the same
    # labels (gate.py). Trained per database once gate_min_labelled requests
    # are labelled, at each reranker retrain; served once promoted. Off by
    # default: run end to end on LoCoMo it cut off-topic injection from 56%
    # to 1-29% but cost 0.6-3.1 points of block recall, and a gate learned on
    # one corpus blocked most questions on another (LongMemEval block recall
    # down 3-35 points): its inputs are cosines, whose scale is the corpus's.
    # For an app whose traffic stays the kind it learned on (docs/bench.md).
    gate: bool = field(default_factory=lambda: env_bool("AIMEM_GATE", False))
    # Share of the requests whose reply used something that the gate may
    # block, judged on labels (a deployment never sees recall).
    gate_budget: float = field(default_factory=lambda: env_float("AIMEM_GATE_BUDGET", 0.02))
    # Probability that a request the gate blocks is served anyway, logged
    # with its propensity, so blocked kinds of request are still labelled.
    gate_explore: float = field(default_factory=lambda: env_float("AIMEM_GATE_EXPLORE", 0.10))
    gate_min_labelled: int = field(
        default_factory=lambda: env_int("AIMEM_GATE_MIN_LABELLED", 200))

    # -- procedures --------------------------------------------------------
    procedures: bool = field(default_factory=lambda: env_bool("AIMEM_PROCEDURES", True))
    procedure_max_steps: int = field(default_factory=lambda: env_int("AIMEM_PROCEDURE_MAX_STEPS", 12))

    # -- retention ---------------------------------------------------------
    # Days the request record is kept: requests and injections, and labels
    # and impressions beyond the newest learn_window labelled requests (an
    # impression never labelled goes after a week). Pruned at most once a day,
    # on the write queue. 0 keeps everything. Memories, the event log,
    # outcomes and the per-memory counters are never pruned.
    retain_days: float = field(default_factory=lambda: env_float("AIMEM_RETAIN_DAYS", 90.0))

    # -- writes ------------------------------------------------------------
    # Seconds a write waits for room in a full write queue before it is
    # dropped (counted and logged). Refused at once instead, a burst longer
    # than the queue -- an import, long messages against a slow embedder --
    # lost every capture past the queue's 256th without a word.
    write_timeout: float = field(default_factory=lambda: env_float("AIMEM_WRITE_TIMEOUT", 5.0))
