# Architecture

aimemory is a shim between an application and the language model it uses. It
puts memory into requests on the way in, records what happened on the way out,
and trains a reranker on which injected memories the model's replies actually
use. It never sends a request of its own to that model. What the reranker
learns from those labels is a better general ranking of candidates, not which
of this deployment's memories have proved useful (see "Measured" below).

```
            app / client
                 |
     +-----------v------------+        library (in-process)
     |  begin: build block    |        proxy (OpenAI/Anthropic HTTP)
     |  record injections     |        service routes (JSON over HTTP)
     +-----------+------------+
                 |  model call (the app's, unchanged)
     +-----------v------------+
     |  end: capture user     |----> write queue (one worker, FIFO)
     |  turn, note tool calls |        capture, outcomes, learning,
     +------------------------+        procedures
```

## Four layers and a learning loop

| Layer | What | Written by |
|---|---|---|
| 1 events | append-only log: every user turn verbatim, tool results, outcomes | code |
| 2 assertions | memories: the user's own words, code-written facts, procedures | code |
| 3 retrieval | `Cue` -> rankers (FTS5, vector, keyed, spatial) -> reciprocal-rank fusion | -- |
| 4 injection | floor, pinned pass, reranker, exploration, budget -> one block | -- |

The learning loop runs beside layer 4: `impressions` record what each request
was shown and the reranker's features for every candidate it chose from,
`labels` record which injected memories the reply (or the app) used, and the
reranker trains on the join of the two.

## Design rules

Each one was paid for, mostly by the 0.x line before this repository.

- **aimemory never calls the app's model.** No extraction call, no summary
  call. On a server with prefix caching any extra request evicts cache the
  app's conversations were using, and on a local model it competes for the
  same context. The proxy refuses an extractor whose backend is its own
  upstream.
- **Memories are observations.** The user's words, tool results, events written
  by code. The model's replies are never stored: generated text is not
  evidence. 0.x stored model-extracted facts and ended up holding invented
  credentials and an agent's one-second tactical intent as durable facts.
- **A reply may be read, never stored.** Which injected memories a reply used
  is the one label that is about a single memory in a single request, so the
  reply is read -- in memory, on the write queue, by code (`used.detect`) --
  and discarded. Only the labels are kept; generated text never becomes a
  memory, an event or a log line.
- **Stored text is a slice of what the user typed.** There is no write-time
  interpretation for a model to get wrong -- small models produce junk at that
  step, and even a 31B model's paraphrase could not be checked by code (a quote
  check proves the quote exists, not that the paraphrase reads it correctly).
- **Code decides outcomes, confidence and usefulness.** The model never asserts
  any of them.
- **Usefulness is not truth.** Outcome credit has its own tables and its own
  score, and is never folded into `confidence`. A memory can be true and
  useless, or useful and since superseded.
- **Learning reorders; it never drops.** The reranker chooses which of the
  candidates retrieval found make the cut. Nothing is withheld, flagged or
  deleted by it, and with no promoted model the order is similarity order.
- **No generative model on the read path.** Retrieval plus the reranker is a
  few SQLite queries and one small dot product per candidate.
- **Writes are serialized by SQLite transactions; capture order is queue
  order.** The write queue is not the only writer: `remember()` runs on the
  caller's thread, the MCP server and the proxy's request threads write too,
  and other processes may share the file. `Store.add` does its lookup and the
  write it leads to in one `BEGIN IMMEDIATE` transaction, so a second writer
  waits for the first instead of reading a state the first is about to
  change, and a key has at most one live row (a partial unique index backs
  that). Captures run in the order they were queued, on one worker, so for
  captures supersession order is queue order. More throughput would mean one
  queue per identity, never a pool over one queue.

## Capture

Every user turn goes to the event log verbatim (`user_turn`), then into
memories:

- **with an extractor** (see extractor.md): only the sentence spans it keeps,
  each labelled `fact`, `preference`, `decision` or `procedure`. Preferences
  are pinned -- served in a reserved slice of every block, because a durable
  preference is never similar to the question being asked.
- **without one**: the whole message if it is at most `max_chunk_chars`,
  otherwise one chunk per line, a line longer than that as its sentences
  grouped up to that length (kind `utterance`). A sentence cut from its
  message loses the context that made it mean anything, so messages are split
  only when they must be, and then at their own lines: cut by a running
  character count, one changed line moved every boundary after it, and an app
  resending a mostly unchanged long message stored all of it again each turn.

Chunks shorter than `min_chunk_chars` are not stored (they stay in the log).
Secrets are refused by code whoever typed them: a credential named and given
(`password: ...`, `api key is ...`) or a credential shape (provider keys, AWS
key ids, private key blocks, JWTs, URL credentials, long hex). Mentioning a
credential is not one.

Because the log holds every turn, memories can be re-derived at any time
(`rederive()`), for instance when an extractor becomes available.

A transcript resent every turn captures each turn once. A turn's identity
(the event's `seq`) is its words and how many identical turns precede it in
the transcript, never its position: positions move when a client trims its
history or edits a message, and two conversations that open the same way
share an episode, so by position their later turns were taken for replays of
each other. A turn counts as captured once its memories are derived
(`derived_at`); one whose derivation failed part way -- the embedder raised
mid-message -- is derived again from the logged event when the transcript
comes back, instead of staying half-captured.

Every line is rendered with when it was last said or written, to the minute,
and a block lists its lines oldest first. Verbatim memory does not rewrite an
earlier statement when a later one contradicts it -- nothing on the write path
interprets "I switched off vim" as replacing "I use vim" -- so the time, and
the later line reading last, is what lets the model see which is newer.
Code-written facts (`remember(key=...)`) still supersede exactly.

Identical text (case and whitespace ignored, matched on the indexed
`text_key`) strengthens the existing row (`seen_count`, `last_seen_at`, folded
confidence) instead of duplicating it; nothing looser is merged, because
near-duplicate merging would eventually merge a correction with the value it
corrects.

## Tool results and outcomes

Tool calls and results are environment output: recorded as `tool_result`
events, idempotent on the call id, so a transcript resent every turn records
each call once. A result explicitly marked as an error is a `failure` outcome.
Anything else becomes an outcome only through `OutcomeRules`, a table the
consumer writes (`{"run_tests": lambda args, result: ...}`). Text heuristics
are deliberately absent.

Apps report outcomes they know: `outcome(episode, "success" | "failure")`, or
`POST /i/<id>/aimemory/outcome` with the episode id the proxy returned.

Outcomes are recorded and drive procedures (below). They are not labels for
the reranker: an outcome belongs to a whole episode, and crediting every
memory present taught the old learner task difficulty -- every memory shown
during a hard task looked harmful, one failure dropped every new memory in
the episode, and 15-20% of the memories it flagged were flagged wrongly.

## Learning: which memories get used

What the reranker learns from is one label per injected memory per request:
was it used?

**Labels.** `MemorySystem.reply(request_id, text, present, tool_args)` reads
the model's reply on the write queue (`used.detect`): a memory counts as used
when its distinctive tokens -- rare in this identity's store, from its own
text, never its rendered date -- appear in the reply text or in the leaf
values of its tool-call arguments, after removing every token the request
already showed the model (a token it could copy from the transcript proves
nothing). A token several memories share credits each in proportion; a
tool argument that is literally a piece of a memory is a strong match.
Where the reply cannot speak -- a preference, a memory with too few
distinctive tokens left, an empty or truncated reply -- the detector
abstains rather than guess unused; a reply that "uses" nearly the whole
block restated it, and all its labels are dropped. The thresholds were tuned
on six LoCoMo conversations and frozen: precision 0.758 at coverage 0.497 on
the four held out (`docs/bench.md`). `feedback(request_id, used, unused)` is
the app's own word and wins over the reply's. The proxy and
`Conversation.end` call `reply` themselves.

**Impressions and features.** Every request records the candidates its
policy chose from -- the top `per_read_max + rerank_depth` (40) of similarity
order, the trust region -- each with its retrieval rank, whether it was
injected and where it was rendered, its probability of having been shown,
and its feature row exactly as served (`features.py`): cosine and lexical
overlap with the query, how candidates cluster in time and the best cosine
in each one's stretch of conversation, kind and
attribution, time and number cues against "when" and "how many" questions,
and the memory's own decayed counts of being shown, labelled and used.
Training reads only these stored rows, so a training row is the row that was
served. No transform of a retrieval rank is a feature: labels sit almost all
on shown memories, ranks 0-7, and a rank transform fitted there says nothing
true at ranks 8-39 (`docs/bench.md`). Neither is the query's cosine with
the memory said just before or after a candidate: on a benchmark that
stores both speakers it learns that the turn before a reply is the
question it answers, which is not true of aimemory's own capture (the
user's turns only), and it cost up to 2.8 points carried to such a store.

**Model.** Linear, trained pairwise: for each labelled request, every (used,
unused) pair of its memories, logistic loss on the difference of their rows,
each request summing to one. A pair compares two memories shown for the
same request, so whatever the request itself contributes cancels. The
rendered position is added as one-hot columns in training, to absorb a
reader's bias toward some positions, and dropped at serving. An explored
memory is weighted by the inverse of its probability of being shown, capped
at 10. The L2 prior is strong (`rerank_l2`, worth 300 requests): labels are
few and noisy, and a model that fits their noise scrambles similarity order
-- with a prior worth one request, click-style labels fitted per identity
lost 7 points of block recall on LoCoMo; at 300 they gain 7.

**Scope.** One model per database file by default (`rerank_scope =
"database"`), trained on every identity's labelled requests and serving them
all: the features describe a request and a candidate, never whose they are.
Pooled over ten LoCoMo identities it gained 1.6-1.9 points more than one
model per identity, and a new identity is served by it from the first
request. `"identity"` keeps a model per identity.

**Promotion.** Against SIMILARITY ORDER, never in place. Every
`learn_retrain_labels` (25) newly labelled requests, once
`rerank_min_labelled` (40) exist, a candidate is cross-checked over
contiguous time folds of the newest `learn_window` labelled requests (each
held out once, scored by a model fitted on the rest). The unit is the
request: a request is "fixed" when the candidate orders more of its (used,
unused) pairs correctly than similarity order, "broken" when fewer. The
candidate is promoted only if fixed beats broken by `learn.sign_test`, and it
is not worse than the model in use by the same test. Counting pairs instead
of requests promoted a model fitted to coin flips; counting requests, noise
promoted once in 330 retrains. Each version is a `models` row with its check
numbers; a promoted one keeps its weights, so `rollback_model()` restores the
previous one or similarity order. Readers reload when the active version
changes.

**Exploration and hold-back.** With probability `explore` (0.10) the last
relevance slot goes to a uniform pick from the rest of the trust region that
fits the budget, logged with its propensity: without it nothing below the
cut would ever be labelled. With probability `holdback` (0.02) one injected
memory is withheld and logged, for unbiased outcome effects later.

**Where it acts.** Only on the trust region, after the floor, the `present`
filter and the identity hop: it reorders, and the block takes the first
`per_read_max` that fit the budget. Pinned rows stay outside it. Nothing is
dropped; with no promoted model the order is similarity order.

**Measured** (`docs/bench.md`): on LoCoMo held-out evidence groups, with
every identity in one store and the loop run end to end -- labels, retrains,
promotions -- block recall rose over similarity order under both simulated
label sources: +9.4 points with the reply-read detector on the gold answer,
+7.1 with a position-biased click model whose "used" labels are about half
false (5 seeds; 95% lower bounds +8.5 and +6.2). Off-topic injection is
unchanged, and the learned models carried to LongMemEval stay within 0.31
points of similarity order or above it (`tools/criterion.sh`).

What that gain is made of (`tools/control.sh`): a reranker learned only from
other conversations gains as much on a conversation as one learned from its
own requests (own minus other -0.01 points with click labels, -0.63 with
reply-read labels), and zeroing the memory's own counts of being shown and
used IMPROVES held-out block recall by 0.8-1.0 points. The loop learns one
ranking over request and memory features, mostly keyword overlap, that any
similar corpus teaches; it does not learn which of a deployment's memories
have proved useful. The benchmark's split keeps every evidence turn on one
side, so a memory's history could only help a new question whose answer was
already used for another, and that has not been measured.

With a real model (Gemma 4 31B, `tools/bench replies`): token F1 against the
gold answer 0.7 with no memory, 38.3 with the block, 54.1 with exactly the
evidence; a third of questions get a block holding none of their evidence.
The detector reading those replies: precision 0.70 at coverage 0.48, against
0.76 / 0.50 reading the gold answer, so the reply-read simulation above is a
fair stand-in for that model.

## Procedures

On a verified success, the episode's tool-call sequence -- names, arguments,
which steps failed -- is stored as a `procedure` memory attributed `observed`,
headed by the user's first message of the episode verbatim. The next similar
request retrieves it. Both halves are observations: the request the user made
and the calls that actually ran before code confirmed success.

## The read path

`recall.build_block` is the one implementation, used by the library, the proxy
and the service routes:

1. pinned rows against `pinned_budget` (a floor on pinned, not a ceiling on
   retrieval: unused reservation goes back to relevance)
2. retrieval over-fetch, the cosine floor, and anything the request already
   carries (`present`)
3. the identity hop (`Store.bridge`, `predicate='name'` rows only, only off a
   real hit)
4. the relevance gate, when one is enabled and promoted: no relevance
   memories for a request it blocks
5. the reranker over the trust region, exploration, hold-back
6. budget and render; record the request, its gate row, impressions and
   injections

It returns `None` when nothing qualifies, so `if block:` is the whole "inject
anything?" test.

### Relevance floor

Measured with `tools/harness.py --measure` on the scenario fixtures, verbatim
memories, bge-base: probes that must recall scored 0.4755-0.8245 against their
memory; probes that must stay empty scored up to 0.5072. The bands overlap --
in 0.x, write-time expansion by the writer model is what separated them
(0.6329 vs 0.4915), and there is no writer model now. The default floor, 0.51,
sits just above the highest irrelevant score: unrelated queries stay empty, at
the cost of the two hardest paraphrases ("What is my name?" against "I'm
Steve...", 0.4755; "throwing away stale entries" against "LRU eviction with a
300 second TTL", 0.4940). Lowering the floor trades those for leaks that grow
with store size.

### Relevance gate

A fixed floor cannot tell a question the store bears on from one it does
not: on LoCoMo 56% of off-topic probes and 89% of questions about other
conversations still injected something at 0.51. The gate (`gate.py`)
decides per request, from what retrieval found -- the best cosines and the
gap between them, how many cleared the floor, how much of the query's rare
vocabulary the best candidates hold and how much of it the store has never
seen -- whether anything should be injected. It is a logistic model learned
from the reranker's labels (a labelled request is positive when any
injected memory was used), one per database, trained at each reranker
retrain once `gate_min_labelled` (200) requests are labelled.

A deployment never sees recall, so the threshold is set from labels alone:
block below the score under which at most `gate_budget` (2%) of the
requests whose reply used something fall, on out-of-fold scores. A gate is
promoted only if, out of fold, it would block at least 5% of the requests
whose memories went unused; labels that carry no signal promote nothing. A
blocked request is served anyway with probability `gate_explore` (0.10) and
logged with that propensity, so a blocked kind of request keeps being
labelled. Pinned rows are not gated.

The threshold rule was chosen on the bench, fitted offline: with the label
quantile at 2%, held-out block recall fell 0.16 points while off-topic
injection fell from 56% to 15% and cross-conversation from 89% to 43%; at 5%
recall fell 1.9 points. With the threshold set from true recall, which only
a benchmark has, the same model reached 7.7% off-topic at 0.86 points. A
cross-encoder reranking the candidates is the bench's reference (2%
off-topic at 0.63 points) and is not shipped: no second model runs in
production.

**The gate is off by default** (`gate = False`). Run end to end -- trained
online from the loop's own labels, beside the reranker -- it cut off-topic
injection to 1-29% but cost 0.6-3.1 points of LoCoMo block recall, far more
than the offline fit promised, and a gate learned on LoCoMo carried to
LongMemEval blocked most of its questions (block recall 3-35 points below
similarity order). Its inputs are cosines and keyword overlaps whose scale
belongs to the corpus, so what it learned in one deployment says little
about another, or about the same deployment once its traffic changes. It
is there for an app whose traffic stays the kind it learned on; the fixed
floor decides leakage otherwise.

## Concurrency

A `Store` wraps one sqlite3 connection, which belongs to the thread that
opened it. `for_thread()` gives a thread its own handle sharing the embedder
(~9.4 s to build) and the write queue. The database is in WAL mode with a 5 s
busy timeout. The write queue's worker opens its own handle; `background="pump"`
defers writes until `pump_writes()` for apps whose resources are not
thread-safe.

`Store.add` is one `BEGIN IMMEDIATE` transaction: lookup, insert, strengthen
or supersede, evidence and vector commit together or not at all. The embedder
runs before the transaction, so a slow one never holds the write lock and a
failing one raises with nothing written -- a row is never left without its
vector. A restatement is decided inside the transaction and never embeds.

A full write queue makes the submitter wait up to `write_timeout` (5 s) for
room; a write still not queued then is counted in the queue's `dropped` (in
`stats()` and the proxy's `/health`) and logged, never dropped silently. A
handle drains the queue it owns when the interpreter exits, and the proxy
drains on SIGTERM as on Ctrl-C.

## What is deliberately not here

- **Changing the LLM's weights.** A local model is usually fully occupied
  serving; training it means stopping it, and CPU-only hosts cannot. The
  learning that improves with use lives in aimemory's own state.
- **Model-written lessons.** Procedures come only from what ran and succeeded.
- **General multi-hop traversal.** Only the identity hop, which has a cost
  bound and a precision guard.
