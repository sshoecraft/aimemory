# Changelog

## 0.18.1 — clearing labels known to be wrong

0.17.2 left the labels a deployment had already stored unchanged, and
rolling a reranker back alone does not stop the next retrain from reading
the same rows again. There was no tool to clear them.

Added:

- `tools/reset_labels.py DB IDENTITY --before EPOCH [--source used]
  [--backup TABLE] [--dry-run]`. It copies one source's labels written
  before the cut-off to a backup table, then deletes them, in one
  transaction, which is safe beside a running service. It then rolls the
  reranker back until similarity order serves, and prints
  `learning_stats()` before and after. Models are retired, never deleted.
  `learn_state`'s cumulative counters are not recounted, and the
  per-memory counters decay on their own.
- First run, on the trading agent's store with the cut-off at its 0.17.2
  deploy: 827 reply labels copied and dropped, 51 of them "used". Two
  promoted models rolled back. Similarity order serves again on the 46
  labels written since.

## 0.18.0 — memories that name the thing

A trading agent searched its memory with the bare ticker of the stock it
was reading. Most of each block was memories about other stocks, because a
short symbol's embedding is close to every other ticker-heavy line. The app
cannot filter the block after `context()`. The request has already
recorded those memories as shown, and the reply would label them unused
although the model never saw them: a new false-label source of the kind
0.17.2 removed.

Added:

- `context(..., mentions=, mention_exempt_kinds=)`. With `mentions`, only
  retrieval candidates that name one of those strings as a whole word, case
  ignored, go on to the gate, the reranker, the block and the record. Kinds
  in `mention_exempt_kinds` pass regardless, and pinned rows are not
  affected. The proxy's `POST context` route takes the same two fields.
- Test: only the named memories are shown and recorded, a longer symbol
  containing the name does not count, and an exempt kind passes.
- interface.md, proxy.md and embedding.md document it, including why
  filtering `block.memories` afterwards is not the same.

## 0.17.2 — reading an agent's tool calls

The reply detector was checked by hand against an agent's live traffic, a
trading agent whose replies are mostly tool calls. On 27 requests matched
to their transcripts, all 28 "used" labels came from the strong
tool-argument match, and none was a real use. 22 matched a string the
request already held: the ticker the agent was acting on, the order text it
repeats on every call, quantities. The other 6 matched generic strings
("1 min", "2000", "0.06"). Every memory holding such a string counted as
used, so a reranker trained on those labels learns which memories contain
what the agent is about to type, not which ones it used. LoCoMo has almost
no tool calls, so the detector bench never exercised this path.

Fixed:

- A tool-argument string is a strong match only when it is at least 8
  characters (was 4), the request did not already show it (the echo rule
  that already applied to words), and it holds one of the memory's
  distinctive tokens. Re-run on the same traffic, all 28 false labels
  become unused and no other label changes.
- Tests: a ticker and order text the request already showed, and short
  generic arguments, are no match. The existing quoted-bucket case still
  is one.

Labels stored before this release are unchanged. A deployment whose
replies carry tool calls should roll its reranker back
(`rollback_model()`), and drop its reply labels (source `used`) written
before upgrading if it does not want the next retrain to learn from them
again.

## 0.17.1 — the docs, checked against the code

The README and docs were read against the code, claim by claim, and
corrected where they had drifted. Where a doc's claim was the intended
behaviour and the code was wrong, the code was fixed instead.

Fixed:

- The app's feedback now wins over the reply's reading for the same
  memory everywhere, as documented. Training read both kinds of label
  in insertion order, so a reply labelled after the app's feedback
  overrode it. The gate took the maximum of the two, so a reply that
  read "used" counted even when the app said "unused". Only the
  interleaving comparison had the documented order.
- Two extractor tests failed on a Mac or without torch, through no fault
  in the code they test. The device-choice test now pins the CUDA path,
  where Apple Silicon took Metal before free memory was read. The
  held-back-hub test stubs torch, so the transformers check it exercises
  is reached.

Docs:

- `embedding.md`'s `reply()` example passed the prompt with the block in
  it as `present`, which removes every memory's distinctive words, so an
  app that copied it labelled nothing. It now passes the request without
  the block, and says why.
- `proxy.md` documents `end`'s `request_id`, `system` and `finish_reason`.
  The reply is labelled only when `request_id` is sent, so an app
  following the old table never trained the reranker.
- Pinned preferences are documented: they go into every block, ahead of
  and regardless of the relevance floor and the gate. The README and
  interface said the floor alone decides.
- The README's "never stores generated text" is made exact. Text an
  agent writes through MCP `memory_write` is stored, attributed `agent`,
  and procedures keep the tool calls that ran.
- `architecture.md` now covers interleaving and the automatic rollback,
  `observed_at`, key-only matching for keyed writes, retention,
  long-query search, redaction, `erase`/`revoke`/`wipe`, the read path in
  the order it runs, every feature, and how the gate's served threshold
  is set. "Learning never withholds" now names the two places that do:
  hold-back and the gate.
- `interface.md` gains an MCP server section, `observe(observed_at=)`,
  `context(record=False)`, `remember()`'s return value and `turn.system`,
  and `produce()`'s real signature.
- `extractor.md`'s device choice now matches the code. MLX is used only as
  a configured backend, and `device = "gpu"` refuses to start rather than
  falling back. It also adds the runtime commands, every config key and
  environment variable, and a correct cache path.
- `bench.md` says what each command's result rows actually carry, lists
  `lab`, `gate`, `replies` and `control`, marks the removed `ctx_*`
  ablation as history, and says the gate runs only with `AIMEM_GATE=1`.
- Stale code comments corrected: chunking in `config.py`, device choice
  in `extractor/device.py`, the MCP `memory_history` description, and the
  memory routes in `proxy/server.py`.

## 0.17.0 — observed time

Lines written by code can carry the time they were said, not the time they
were written: an app backfilling old chat stamped every line with the day
of the backfill, and a live line got the wall clock instead of the time on
the packet it came from.

Added:

- `remember(..., observed_at=)` (epoch seconds; default now), through
  `Store.add`. A new row is created, first seen and valid from that time.
  Time order holds whatever order the writes arrive in:
  - restating a line never moves its last-seen time backwards, and a
    restatement observed earlier than the row moves its first-seen time
    back to it;
  - a keyed (or subject/predicate) value observed before the live value
    under the same key is stored as history -- superseded by the live row,
    valid until it, never shown -- instead of replacing it. Backfilling old
    values after newer ones used to be the only order a backfill could not
    survive.

## 0.16.0 — learning from use

Opens the public repository. Memories become the user's own words, and which
injected memories the model's replies actually use trains a reranker that
decides which candidates make the cut. Measured, that reranker is a better
general ranking (+7 to +9 points of block recall on LoCoMo), not learning
from a deployment's own use: one trained on other conversations does as well
(docs/bench.md). The 0.15 line (a private tree) is the base; the version
continues from it so hosts that have 0.15 installed see an upgrade.

Changed, and why:

- **No model calls of aimemory's own.** The LLM writer and reader are gone
  (`writer.py`, `reader.py`, `llm.py`, `LLMProducer`, every writer/reader
  endpoint setting). Extraction requests to the app's model polluted its cache,
  and only very large writers produced usable memories.
- **Memories are the user's words, verbatim.** Every user turn goes to the
  event log; memories are chunks of it (or extractor-kept spans). Secrets are
  refused by code. Captured lines render with the date they were said.
  Supersession now happens only where code supplies a key.
- **Relevance floor 0.56 -> 0.51**, measured on verbatim memories
  (`tools/harness.py --measure`): without write-time expansion the relevant and
  irrelevant bands overlap. Two hard paraphrase probes in the scenario suite
  now miss.
- **Repeated text is stored once and never re-injected.** A live run with an
  app that sends a generated page each turn stored one instruction line 119
  times in four and a half hours, and six of the eight memories in its block
  were text the page already held. Now: a long message is split at its own
  lines, not a running character count, so an unchanged line is the
  same text and is counted again (`seen_count`, `last_seen_at`) instead of
  stored again; the match is an indexed `text_key` column (backfilled on open)
  instead of a scan; recall drops any memory the request already carries
  (`present`); every line, captured or written with `remember`, shows when it
  was last said to the minute, oldest first, where a date alone (and on
  captured lines only) stamped a whole day's lines the same.
- **docs/embedding.md**: building the library into an app that writes its own
  prompts -- what to write and never write, keys for facts that change,
  searching with a specific cue and `present`, outcomes, one identity per agent
  plus a shared one.
- **Attribution is enforced.** `remember()` refuses labels outside
  `ATTRIBUTIONS`; every non-user row is marked when rendered; MCP writes are
  attributed `agent`.
- **No local model runtime in the plain install.** `llama-cpp-python` is the
  `[gguf]` extra and `mlx-lm` the `[mlx]` extra (it had installed itself on
  Apple Silicon): running a model is something a person configures, and its
  runtime comes with that choice.
- **Python 3.11+** (stdlib `tomllib`; 3.9 and 3.10 are past end of life).

Added:

- Episodes and the injection record (`requests`, `injections`, `outcomes`);
  `conversation()` with `begin`/`end`/`tool_result`/`outcome`/`send`;
  `record_tool`, `outcome`, `OutcomeRules`.
- The learning loop (docs/architecture.md, "Learning"), replacing a counting
  stage and learned scorer that an audit measured harmful: one failure
  dropped every new memory in its episode, the scorer learned task
  difficulty rather than usefulness, 15-20% of its suspect flags were wrong
  and never cleared, and the read path rescanned all outcome history after
  every outcome (18 s at 40k outcomes).
  - `reply(request_id, text, present, tool_args)`: the reply is read on the
    write queue for which injected memories it used (`used.py`) and
    discarded; only labels are kept. The proxy and `Conversation.end` call
    it. `feedback(request_id, used, unused)`: the app's own labels, which win.
  - `impressions` (what each request chose from, with its feature row as
    served), `labels`, `memory_stats` (decayed counters kept by increment,
    never recomputed), `learn_state` (`ledger.py`).
  - The reranker (`rerank.py`): linear over `features.py`, trained pairwise
    within requests with rendered position absorbed in training, a strong L2
    prior, one model per database by default (`rerank_scope`), promoted only
    when it beats similarity order on held-out requests by a request-level
    sign test, rolled back with `rollback_model`. It reorders the top 40 of
    similarity order and drops nothing; exploration (10%) and hold-back (2%)
    are logged with their propensities.
  - Measured on LoCoMo (docs/bench.md, `tools/criterion.sh`): held-out
    block recall over similarity order +9.4 points with reply-read labels
    and +7.1 with a position-biased click model (5 seeds, 95% lower bounds
    +8.5 and +6.2); off-topic injection unchanged; models carried to
    LongMemEval stay within 0.31 points of similarity order or above it.
    The gain does not come from a deployment's own traffic: a reranker
    trained only on other conversations gains as much, and the per-memory
    usage counts cost 0.8-1.0 points (`tools/control.sh`). With a real
    model (Gemma 4 31B), answers' token F1 is 0.7 without memory, 38.3 with
    the block, 54.1 with exactly the evidence, and the detector's precision
    on its replies is 0.70 against 0.76 on the gold answers
    (`tools/bench replies`).
  - A relevance gate (`gate.py`, `Config.gate`, off by default): a logistic
    p(anything injected is used) over request-level features, learned from
    the same labels, its threshold set from labels alone, served with
    exploration. Fitted offline it cut off-topic injection from 56% to 15%
    at 0.16 points of block recall; run end to end it cost 0.6-3.1 points
    on LoCoMo and 3-35 points carried to LongMemEval, so it does not ship
    on (docs/bench.md).
  - No feature reads the query's cosine with a memory's neighbour in time.
    Learned on LoCoMo, where the turn before a reply is the other speaker's
    question, it cost up to 2.8 points of block recall on LongMemEval,
    where (as in aimemory's own capture) neighbours are the user's own
    turns (`FEATURE_VERSION` 4).
  - `clear_suspect` and `suspects` stay for compatibility; nothing sets the
    flag, and existing flags are cleared once.
- `tools/bench`: LoCoMo and LongMemEval through the shipped read and learning
  paths -- static retrieval, the clean-label ceiling, label regimes, the
  detector's precision, the online loop (`--deployment`: every identity in
  one store), leakage, LongMemEval cold transfer. `tools/benchmark.py`'s
  numbers reproduce exactly. `tools/criterion.sh` runs the main criterion
  end to end; `longmemeval --drop-each` scores a saved model with feature
  groups zeroed. `tools/control.sh` asks whether the gain is learned from a
  deployment's own use: `online --deployment --learn-half N` learns from
  half the identities and scores all of them, `--ablate GROUPS` re-serves
  the final reranker with feature groups zeroed, and `control` pairs the
  runs (the criterion compares against untuned similarity order, which a
  one-time re-weighting passes without any learning from use). `replies
  --endpoint URL --model M` asks a real model each held-out question with
  the block attached as the proxy attaches it and scores the detector's
  labels on its replies against evidence, beside the gold answer's: every
  learning number so far reads labels off the gold answer, which no model
  writes, and the detector counts a memory a reply merely repeats as used.
- Reads that do not grow with the store (`tests/test_scale.py`,
  `tests/audit/bench_scale.py`): vectors held per process per identity
  (`vecindex.py`, appended incrementally, re-read when `reembed` changes
  them) instead of read and unpacked on every request (4 s at 100k
  memories); keyword search capped to a message's rarest words; neighbour
  lookups that range-scan the time index. BLAS products on the read path
  use at most 8 threads (`threadpoolctl`, a new dependency): waking every
  core of a 56-core machine cost more than the product. WAL files use
  `synchronous=NORMAL`: FULL fsynced twice per request. `context()` at 100k
  memories: 62 ms p50, 91 ms p95 (was 3.9 s).
- Housekeeping: `erase` (row, index, vector, and the words in the event
  log), `wipe` limited to one identity, `rederive` skipping revoked and
  erased text, pruning of the request record past `retain_days` (never what
  a retrain reads), credentials redacted wherever text is kept verbatim, a
  trailing relative time ("(35 s ago)") trimmed before a line is stored, the
  fastembed model cache under `~/.cache/aimemory/fastembed`. The `aimemory`
  command: `reembed`, `prune`, `erase`, `stats`.
- Procedures: a successful episode's tool sequence stored as an observed memory.
- Background write queue in the library (`background=True | "pump" | False`,
  `pump_writes`, `drain`); `HTTPBackend` and `LlamaCppBackend` for `send()`.
- Proxy: identity in the URL path (`/i/<identity>/...`), episode/request
  response headers, tool results from both wire formats, memory routes
  (`begin`, `end`, `tool`, `outcome`, `context`, `stats`), `--identity-keys`,
  `--outcome-rules`, refusal of an extractor on the upstream's server. The
  newest user turn is queued for capture as the request goes upstream, not after
  the reply: a client that sent its next request the moment a reply arrived beat
  the write and recalled nothing. `X-AIMemory-Capture: off` keeps a request's
  user turn out of memory (for apps whose "user" messages are generated status
  pages); `end` takes `capture: false` and `context` takes `present` for the
  same reasons. It listens on every interface by default
  (`--host 0.0.0.0`), so clients on other machines can use it, and refuses
  to start there without `--api-key` or `--identity-keys` (`--open` for a
  trusted network); `--host 127.0.0.1` keeps it local. Hardened against what
  an audit reproduced (`tests/test_proxy_hardening.py`): a request target
  not starting with "/" (`@host/x` reached any host with the upstream
  credential), chunked or negative-length bodies, lowercase credential
  headers relayed beside the upstream key, the OpenAI credential header on
  Anthropic side routes, idle connections held for ever
  (`--upstream-timeout`, a 300 s idle timeout), a second status line written
  into a stream the upstream dropped, a block attached to an old user message
  inside an OpenAI tool loop, `/health` showing everything to a caller
  without the key.
- The extractor (`aimemory-extractor`): one daemon per system (flock + Unix
  socket, peer-credential checks, user/shared/system modes), `extractor.toml`,
  backends `openai`, `gguf` (fine-tuned logits or grammar), `mlx`, device choice
  by free GPU memory, `fetch` with sha256, client fallback to chunks,
  `rederive()`. Training pipeline: `label`, `dataset`, `train`, `evaluate`,
  `convert` (Gemma tokenizer fixes for llama.cpp's converter). The daemon
  answers a malformed line with an error instead of dropping the connection,
  and opens its lock with O_NOFOLLOW. Training trains the label, slot and
  answer token rows (`trainable_token_indices`, peft >= 0.15: they are
  reserved tokens with untrained rows, which LoRA on the linear layers never
  touches), puts the base `config.json` back after saving (a newer
  transformers rewrote Gemma 4's `global_head_dim` and the converter
  failed), and says to train in a separate environment when fastembed holds
  huggingface-hub below what transformers needs. The proxy's refusal of an
  extractor on its upstream's server also holds for a daemon first reached
  after startup.
- `tools/harness.py` (scenarios on verbatim capture, `--measure`),
  `tools/show_memory.py`, pytest suite.

Known:

- The `train` extra pulls `huggingface-hub` 2.x, which fastembed 0.9 declares
  incompatible; fastembed worked with it in testing here, and pip prints a
  resolver warning.
