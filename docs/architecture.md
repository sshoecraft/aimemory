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
     |  turn, note tool calls |        capture, labels, retrains,
     +------------------------+        procedures, pruning
```

## Four layers and a learning loop

| Layer | What | Written by |
|---|---|---|
| 1 events | append-only log (only `erase` and `wipe` take from it): every user turn with credentials blanked, tool results, outcomes | code |
| 2 assertions | memories: the user's own words, code-written facts, procedures | code |
| 3 retrieval | `Cue` -> rankers (FTS5, vector, keyed, spatial) -> reciprocal-rank fusion | -- |
| 4 injection | floor, pinned pass, gate, reranker, exploration, hold-back, budget -> one block | -- |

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
- **Stored text is a slice of what the user typed**, less a trailing
  relative time (see Capture). There is no write-time
  interpretation for a model to get wrong -- small models produce junk at that
  step, and even a 31B model's paraphrase could not be checked by code (a quote
  check proves the quote exists, not that the paraphrase reads it correctly).
- **Code decides outcomes, confidence and usefulness.** The model never asserts
  any of them.
- **Usefulness is not truth.** Outcome credit has its own tables and its own
  score, and is never folded into `confidence`. A memory can be true and
  useless, or useful and since superseded.
- **The reranker reorders; it never drops.** It chooses which of the
  candidates retrieval found make the cut, and with no promoted model the
  order is similarity order. Learning flags and deletes nothing.
  Exploration swaps the last slot for a memory from further down, which
  keeps the block's size. A memory that made the cut is withheld from a
  block in exactly two places, each logged with its propensity so its cost
  can be measured: hold-back (one injected memory, 2% of requests) and the
  relevance gate (every relevance memory of a request it blocks; off by
  default).
- **No generative model on the read path.** The read path is one embedding
  of the query, an in-process vector search, a keyword query, two indexed
  lookups per trust-region candidate for its time features, and one small
  dot product per candidate.
- **Writes are serialized by SQLite transactions; capture order is queue
  order.** The write queue is not the only writer: `remember()`,
  `outcome()` and `record_tool()` run on the caller's thread, the MCP server
  and the proxy's request threads write too, and other processes may share
  the file. `Store.add` does its lookup and the
  write it leads to in one `BEGIN IMMEDIATE` transaction, so a second writer
  waits for the first instead of reading a state the first is about to
  change, and a key has at most one live row (a partial unique index backs
  that). Captures run in the order they were queued, on one worker, so for
  captures supersession order is queue order. More throughput would mean one
  queue per identity, never a pool over one queue.

## Capture

Every user turn goes to the event log verbatim (`user_turn`), except that
every credential value in it is blanked to `[redacted]` -- a refused chunk's
secret would otherwise live on in the log and come back on every rederive --
then into memories:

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

A relative time at the end of a line -- "(35 s ago)", "- 3 hours ago",
"(just now)" -- is removed before a chunk is stored. Chat logs and status
pages print one, it changes every time the same line is shown, and kept, it
made an unchanged line a new row each turn.

Chunks shorter than `min_chunk_chars` (16) are not stored (they stay in the
log). Secrets are refused by code whoever typed them: a credential named and
given (`password: ...`, `api key is ...`, `DB_PASSWORD=...`) or a credential
shape (provider keys, AWS key ids, GitHub and Slack tokens, bearer headers,
private key blocks, JWTs, URL credentials, hex longer than a commit id).
Mentioning a credential is not one.

Because the log holds every turn, memories can be re-derived at any time
(`rederive()`), for instance when an extractor becomes available: captured
memories are retired (status `rederived`, kept) and every logged turn is
captured again. What the user took back stays out. `revoke()` retires a
memory and keeps it, and a rederive leaves its text out. `erase()` deletes
the row, its vector and its counters, and replaces its words in the event
it came from with `[erased]` -- the one edit made to the log, for what must
not be kept at all -- so neither a rederive nor a reader of the log gets
them back. A re-derived chunk holding `[redacted]` or `[erased]` is refused
as the original was. `wipe()` deletes an identity's memories and request
record, and with `events=True` its event log, outcomes, learning record and
models; other identities in the file are untouched.

A transcript resent every turn captures each turn once. A turn's identity
(the event's `seq`) is its words and how many identical turns precede it in
the transcript, never its position: positions move when a client trims its
history or edits a message, and two conversations that open the same way
share an episode, so by position their later turns were taken for replays of
each other. A turn counts as captured once its memories are derived
(`derived_at`); one whose derivation failed part way -- the embedder raised
mid-message -- is derived again from the logged event when the transcript
comes back, instead of staying half-captured.

Every line is rendered with when it was last said or observed, to the
minute, and a block lists its lines oldest first. Verbatim memory does not
rewrite an earlier statement when a later one contradicts it -- nothing on
the write path interprets "I switched off vim" as replacing "I use vim" -- so
the time, and the later line reading last, is what lets the model see which
is newer. Code-written facts still supersede exactly (below).

Without a key, identical text (case and whitespace ignored, matched on the
indexed `text_key`) strengthens the existing row (`seen_count`,
`last_seen_at`, folded confidence) instead of duplicating it; nothing looser
is merged, because near-duplicate merging would eventually merge a correction
with the value it corrects.

A key is the caller's own statement of identity. A write with a `key`
matches only the live row under that key, never on text: matching text as
well let a keyed write strengthen a row holding the same words under another
key or none, and the write's key was lost. The same text under the key
strengthens that row; different text supersedes it -- the old row's
validity is closed and it is chained to the new one (`superseded_by`), never
deleted. A write with no key but a subject and predicate is matched the same
way on that pair before text is tried. A key has at most one live row.

Code writing later -- a backfill of old chat, a line carrying its packet's
time -- passes `remember(..., observed_at=)` (epoch seconds, default now).
The new row is created, first seen and valid from that time, and that is the
time its line shows. Writes may arrive in any order and time order holds
anyway: a restatement never moves `last_seen_at` backwards, and one observed
earlier than the row moves its `created_at` back to it; a keyed (or
subject/predicate) value observed before the live row was last seen is an
older value arriving late, not a change, and is stored as history --
superseded by the live row, valid until it, never shown -- instead of
replacing it. Captured turns carry the time they were captured.

## Tool results and outcomes

Tool calls and results are environment output: recorded as `tool_result`
events, idempotent on the call id, so a transcript resent every turn records
each call once. Arguments and result are kept for procedures and audit,
never injected as they are, with credentials blanked and the result cut to
8000 characters. A result explicitly marked as an error is a `failure`
outcome.
Anything else becomes an outcome only through `OutcomeRules`, a table the
consumer writes (`{"run_tests": lambda args, result: ...}`). Text heuristics
are deliberately absent.

Apps report outcomes they know: `outcome(episode, "success" | "failure")`, or
`POST /i/<id>/aimemory/outcome` with the episode id the proxy returned.
Tool results and outcomes are written on the caller's thread; only the
procedure a success leads to runs on the write queue.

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
when its distinctive tokens -- from its own text, never its rendered date --
appear in the reply text or in the leaf values of its tool-call arguments,
after removing every token the request already showed the model (a token it
could copy from the transcript proves nothing). A token is distinctive when
it is rare in this identity's store (an IDF at least 0.35 of the largest
possible); in a store under 30 memories, where frequencies mean nothing,
when it is long, holds a digit or is capitalized mid-sentence. A token
several memories share credits each 1/k; a memory is used when its credit
reaches 1.5 or its matches cover a quarter of its distinctive tokens. A
tool argument that is literally a piece of it is a strong match on its own,
under the same echo rule: at least 8 characters, not already in the request,
and holding one of the memory's distinctive tokens. Without those three
conditions, on an agent's live traffic every "used" label came from this rule
and none was a real use. The agent passed back the ticker it was acting on,
the order text it repeats on every call, and quantities, and every memory
that held them counted as used. LoCoMo has almost no tool calls, so the
bench below never exercised this path.
Where the reply cannot speak -- a preference, a memory with fewer than 3
distinctive tokens left, an empty or truncated reply, one over 40,000
characters -- the detector abstains rather than guess unused. A reply
that "uses" most of the block restated it: with at least 4 memories labelled
and at least 75% of them used, all its labels are dropped. The thresholds
were tuned on six LoCoMo conversations and frozen: precision 0.758 at
coverage 0.497 on the four held out (`docs/bench.md`).
`feedback(request_id, used, unused)` is the app's own word and wins over the
reply's, memory by memory; it is taken only for memories that were injected
into that request, and other ids are ignored. The proxy and
`Conversation.end` call `reply` themselves.

**Impressions and features.** While learning is on, every request with a
query records the candidates its policy chose from -- the top
`inject_max + rerank_depth` (8 + 32 = 40) of similarity order, the trust
region -- each with its retrieval rank, whether it was injected and where it
was rendered, its probability of having been shown, and its feature row
exactly as served (`features.py`):

- retrieval evidence: `cosine`, `has_cosine`, `cosine_gap` (below the best
  cosine), `in_fts`, `fts_rank_inv`, `bm25_rel` (to the best bm25)
- overlap with the query: `overlap_idf`, `overlap_count`, `query_terms_log`
- the memory: `age_log`, `seen_log`, `length_log`, `bridge` (brought in by
  the identity hop), one-hot kind (`kind_fact`, `kind_preference`,
  `kind_utterance`, `kind_procedure`, `kind_decision`, `kind_other`) and
  attribution (`attr_user`, `attr_observed`, `attr_tool`, `attr_agent`,
  `attr_external`)
- time and number cues: `has_digit`, `has_time`, and `when_x_time` and
  `howmany_x_digit` against "when" and "how many" questions
- time context: `cluster3`, `cluster10` (how many of its neighbours in time
  are candidates too), `sess_max` (the best cosine in its stretch of
  conversation, an hour either side), `sess_count` (candidates in that
  stretch)
- its own decayed counts: `used_rate` (smoothed toward the identity's rate),
  `labelled_log`, `shown_log`, `unused_log`, `missed_log` (no label source
  writes `missed`, so it is 0)

Training reads only these stored rows, so a training row is the row that was
served. No transform of the fused retrieval rank -- the order the region is
ranked and cut in -- is a feature: not 1/(1+rank), not log rank, not the
vector ranker's rank, not the RRF score. Labels sit almost all on shown
memories, ranks 0-7, and a rank transform fitted there says nothing true at
ranks 8-39 (`docs/bench.md`). `fts_rank_inv` is 1/(1+rank) in the keyword
ranker's own list, not in the fused order; it is the one rank-shaped input,
and it is correlated with that order. Neither is the query's cosine with
the memory said just before or after a candidate: on a benchmark that
stores both speakers it learns that the turn before a reply is the
question it answers, which is not true of aimemory's own capture (the
user's turns only), and it cost up to 2.8 points carried to such a store.

**Model.** Linear, trained pairwise: for each labelled request, every (used,
unused) pair of its memories, logistic loss on the difference of their rows,
each request summing to one. A pair compares two memories shown for the
same request, so whatever the request itself contributes cancels. The
rendered position is added as one-hot columns in training, to absorb a
reader's bias toward some positions, and dropped at serving (8 columns, the
last shared by later positions). Each memory carries the inverse of its
logged probability of having been shown, capped at 10, and a pair the
product of its two. Of the memories that get labels -- the injected ones --
only an explored memory was shown with probability below one (`explore`
over the number it was drawn from), so it is the one that counts up. The L2
prior is strong (`rerank_l2`, worth 300 requests): labels are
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

The counters that trigger a retrain count label batches, not distinct
requests: each reply read or feedback call that stores a label adds one, so
a request labelled by both counts twice toward `learn_retrain_labels`,
`rerank_min_labelled` and `gate_min_labelled`. The retrain counts the
distinct labelled requests it reads before it may promote.

**Interleaving and the guard.** A promotion is judged on labels similarity
order chose; the guard judges a serving reranker on what it put in front
of the language model itself. While a reranker serves, with probability `interleave`
(0.10) a request's trust region is ordered by team-draft interleaving of the
reranker's order and similarity order -- the ranking with fewer picks
drafts next, a coin deciding ties, each taking its best memory not yet
taken -- and each memory records which ranking drafted it. Such a request is
neither explored nor held back. When its labels arrive, each ranking is
credited with the used labels on what it drafted (the app's feedback winning
as everywhere), and the request goes to whichever got more. Once at least 20
interleaved requests are decided and similarity order's wins beat the
model's by the same sign test, the model is rolled back as by
`rollback_model()`, the reason kept in the retrain report.
`learning_stats()` shows the serving model's `guard_wins` and
`guard_losses`.

**Exploration and hold-back.** With probability `explore` (0.10) the last
relevance slot goes to a uniform pick from the rest of the trust region below
it that fits the budget, and both memories are logged with their
propensities: without it nothing below the cut would ever be labelled. With
probability `holdback` (0.02) one injected memory from the trust region,
never the first-ranked, is withheld from the block and logged with its
propensity (1 - `holdback`), for unbiased outcome effects later. Hold-back
and the gate are the only places a memory that made the cut is withheld.
Neither exploration nor hold-back runs on an interleaved request or on a
look that records nothing (`record=False`).

**Where it acts.** Only on the trust region, after the floor, the `present`
filter, the identity hop and the gate: it reorders, and the block takes,
best-first, the first `inject_max` (8) that fit the budget. Pinned rows stay
outside the reorder but share those slots: they come first, at most
`inject_max // 2` of them (at least one) when there are relevance
candidates. The reranker drops nothing; with no promoted model the order is
similarity order.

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
headed by the user's first message of the episode verbatim (its first 300
characters), listing at most `procedure_max_steps` (12) steps. The next
similar request retrieves it. Both halves are observations: the request the
user made and the calls that actually ran before code confirmed success. It
is kept only when `procedures` is on and the episode has both a user turn
and a tool call, and never when it would hold a credential.

## Retention

The request record is pruned; what the system knows is not. At most once a
day, on the write queue, rows older than `retain_days` (90) go: `requests`
and `injections`, and labels -- except the newest `learn_window` labelled
requests in the file, which are what a retrain reads. An impression or gate
row whose request has no label and is a week old goes too: a reply is read
seconds after the request, an app's feedback comes when it knows, and
nothing trains on an unlabelled request. Memories, the event log, outcomes,
the per-memory counters and the guard's interleaving results are never
pruned. `retain_days = 0` keeps everything.

## The read path

`recall.build_block` is the one implementation, used by the library, the proxy
and the service routes. In the order it runs:

1. embed the query
2. pinned rows (`kind='preference'`), less any the request already carries
3. retrieval: the profile's rankers fused by reciprocal rank, over-fetching
   `max(5 * inject_max, 40)` candidates -- fixed in the read path;
   `Config.over_fetch` sizes only `MemorySystem.recall()`
4. the cosine floor, under the `vector` and `hybrid` profiles only -- an
   FTS-only profile, including the fallback when no embedder is available,
   has no cosine and so no floor; then anything the request already carries
   (`present`)
5. the identity hop (`Store.bridge`, `predicate='name'` rows only, off the
   top `inject_max` real hits)
6. the relevance gate's feature row, kept whenever learning is on; when the
   gate is enabled and promoted, a request it blocks loses every relevance
   candidate
7. features for the trust region, and the reranker's order over it (or an
   interleaved one)
8. budget and render: pinned rows first, up to `pinned_budget` tokens (a
   reservation, not a ceiling on retrieval: what pinned rows leave goes to
   relevance), then relevance best-first within `token_budget`, a line that
   does not fit skipped and filling continued, at most `inject_max` lines,
   shown oldest first
9. exploration, then hold-back, each packing the block again
10. record the request, its gate row, impressions, injections and shown
    counters, in one transaction

It returns `None` when nothing qualifies, so `if block:` is the whole "inject
anything?" test.

A user message longer than `query_max_chars` (2000) is not searched whole:
the embedder reads only its first ~512 tokens, so a long page an app sends
every turn was searched by its preamble and every block came back as the
page's own standing lines. `apply()`, `Conversation.begin` and the proxy
search instead with the message's lines this identity does not already
hold, in order, up to about 2000 characters (from the top when none is
new): what changed since the page was last sent is what the turn is about.
`context(text)` searches what it is given.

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
from the reranker's labels: a labelled request is positive when any injected
memory's label -- the app's feedback where it gave one, the reply's reading
otherwise -- is used. It follows `rerank_scope` (one per database by
default, one per identity under `"identity"`) and is trained at each
reranker retrain once `gate_min_labelled` (200) requests are labelled, and
only while `gate` is on. Every recorded request keeps the gate's feature
row while learning is on, gate enabled or not, so a first gate has rows to
train on.

A deployment never sees recall, so the threshold is set from labels alone:
block below the score under which at most `gate_budget` (2%) of the
requests whose reply used something fall. Out-of-fold scores decide
promotion: a gate is promoted only if, out of fold, that threshold would
block at least 5% of the requests whose memories went unused; labels that
carry no signal promote nothing. The served model is then refitted on every
row, and its threshold is the same label quantile over its own in-sample
scores, so the budget holds in-sample too and the out-of-fold numbers are
what it is judged by. A blocked request is served anyway with probability
`gate_explore` (0.10) and logged with that propensity, so a blocked kind of
request keeps being labelled. Pinned rows are not gated.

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
(~9.4 s to build) and the write queue. The database is in WAL mode with
`synchronous=NORMAL` -- a power cut can lose the last commits, never the
file, and an application crash loses nothing, where FULL fsynced twice per
request -- and a 5 s busy timeout. The write queue's worker opens its own handle; `background="pump"`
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
