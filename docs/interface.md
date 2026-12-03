# Interface

Names exported from the `aimemory` package root are the supported surface and
follow semver. Anything reached through a submodule path is internal and may
move, except where this page names it.

## MemorySystem

```python
from aimemory import MemorySystem

memory = MemorySystem.open("./memory.db", identity="bot-1",
                           background=True,        # True | "pump" | False
                           backend=None,           # the app's model, for send()
                           outcome_rules=None)     # OutcomeRules or a dict
```

### The turn

| | |
|---|---|
| `conversation(episode=None, placement="block")` | a `Conversation`: one episode |
| `conv.begin(messages, system=None)` | a `Turn`: `turn.messages` carry the block; `turn.injected` |
| `conv.end(turn, reply)` | notes tool calls; captures the newest user message (write queue) |
| `conv.tool_result(call_id, result, is_error=None, name=None, arguments=None)` | records a tool result; returns the outcome it caused, if any |
| `conv.outcome("success" \| "failure", evidence="")` | records the episode's outcome; a success stores its procedure |
| `conv.send(messages, tools=None, run_tool=None, max_tool_rounds=8)` | the whole turn through `backend`, running tools if `run_tool` is given |

`run_tool(name, arguments)` returns the result text or `(text, is_error)`.

### Pieces

| | |
|---|---|
| `context(text, episode=None, present="")` | the block, or `None` when nothing qualifies; memories found in `present` (the prompt you are about to send) are left out |
| `prompt(text)` | the block as a string, `""` when empty |
| `apply(messages, query=None, system=None, placement="block", episode=None)` | attach the block; returns `(messages, system)` |
| `recall(text, ...)` | ranked memories, no floor, no reranker |
| `ingest(turns, source="", episode=None, seq_start=None, seqs=None)` | capture user turns now; returns `Captured`. With `source` and `seq_start` a resent transcript captures each turn once (identity is the turn's words, not its position); `seqs` gives identities computed with `aimemory.capture.turn_seqs` over a whole transcript when passing only part of it |
| `ingest_async(...)` | the same on the write queue; `False` if the queue stayed full for `write_timeout` (logged) |
| `remember(text, kind="fact", key=None, attribution="user", observed_at=None, ...)` | a code-written fact; `key` supersedes. `observed_at` (epoch seconds, default now) is when it was said: the block shows that time, and a keyed value observed before the live one is kept as history instead of replacing it |
| `observe(kind, subject=None, data=None, seq=None, source="")` | an event; idempotent on `(source, seq)` |
| `produce(producer, event)` | run a `RuleProducer` |
| `record_tool(episode, call_id, name, arguments, result, is_error=None)` | as `conv.tool_result` |
| `outcome(episode, result, evidence="", request_id=None)` | as `conv.outcome`; by request id works too |
| `revoke(id)` | retire a memory (kept for audit) |
| `erase(id)` | delete a memory for good: row, index, vector, and its words in the event log |
| `wipe(events=False)` | delete this identity's memories and request record (with `events`, its event log, outcomes and learning record too); other identities in the file are untouched |
| `prune()` | delete the request record older than `retain_days` (90); the write queue does this once a day |
| `rederive()` | rebuild captured memories from the event log |

### Learning

| | |
|---|---|
| `reply(request_id, text, present="", tool_args=None, finish_reason=None)` | label which injected memories the reply used; read on the write queue, never stored. `Conversation.end` and the proxy call it |
| `feedback(request_id, used=(), unused=(), weight=1.0)` | the app's own labels by memory id; they win over the reply's |
| `learning_stats()` | `stage` (off / similarity / reranker), `scope`, `model_version`, this identity's labelled requests and used rate, the serving model's `trained_on`, retrains, promotions and last retrain report, `guard_wins` / `guard_losses`, and `gate_version` / `gate_threshold` (`None` unless the relevance gate is on and promoted). The key set never changes |
| `models()` | every version of the reranker serving this identity, with its check numbers and status |
| `rollback_model()` | retire the reranker in use; the previous one, or similarity order, serves |
| `retrain()` | run a retrain now; returns its report |
| `suspects()`, `clear_suspect(id)` | compatibility only: the old counting stage's flag, which nothing sets now |

### Lifecycle

| | |
|---|---|
| `for_thread()` | a handle for another thread: own connection, shared embedder and queue |
| `for_identity(name, database=None)` | another identity; a separate file when `database` is given |
| `pump_writes(max_items=None)` | run queued writes now (`background="pump"`) |
| `drain(timeout)` | wait for queued writes |
| `stats()` | counts, learning state, extractor, write queue |
| `close()` | finish queued writes and close |

`attribution` must be one of `aimemory.ATTRIBUTIONS`
(`user`, `observed`, `tool`, `agent`, `external`); anything else raises.

## Backends

`HTTPBackend(endpoint, model, api_key="")` and `LlamaCppBackend(llama, lock=None)`
are the app's own model, used only by `Conversation.send()`. A backend is
anything with `generate(messages, tools=None, **params)` returning an
OpenAI-format assistant message (or a chat-completion response).

## Rules

```python
from aimemory import OutcomeRules, RuleProducer

OutcomeRules({"run_tests": lambda args, result: "success" if "passed" in result else "failure"})
RuleProducer({"host_seen": {"name": lambda d: d.get("name")}})
```

A rule returning `None` records nothing; a rule that raises records nothing.

## Services

`aimemory-proxy`, `aimemory-mcp`, `aimemory-extractor` -- see proxy.md and
extractor.md. The memory routes are the HTTP form of the turn methods above.
`aimemory-proxy` refuses to listen on a non-loopback address without
`--api-key` or `--identity-keys` (`--open` on a trusted network).

`aimemory reembed | prune | erase | stats` is the housekeeping command for a
database file.

## Configuration

Every `Config` field has an `AIMEM_*` environment override; see
`aimemory/config.py` for the full list with the reasoning behind each default.
The extractor is configured separately in `extractor.toml`. The ones an app
most often needs:

| Field | Default | |
|---|---|---|
| `inject_max`, `token_budget` | 8, 1200 | at most this many memories, this many tokens, per block |
| `relevance_floor` | 0.51 | cosine a candidate must reach. It alone decides whether an unrelated request gets memories: on LoCoMo 56% of off-topic questions still did |
| `learn` | True | record requests and labels, train the reranker |
| `rerank_scope` | `"database"` | one reranker per file, trained on every identity in it |
| `explore`, `holdback` | 0.10, 0.02 | share of requests that show one memory from below the cut / withhold one, logged |
| `gate` | False | the learned relevance gate; off because run end to end it cost recall and did not carry to another corpus (docs/bench.md) |
| `retain_days` | 90 | how long the request record is kept |

## Durability

SQLite in WAL mode with `synchronous=NORMAL`: an application crash loses
nothing, a power cut can lose the last few commits (never the file). FULL
would fsync twice per request.

## Versioning

Database files migrate forward automatically and additively (columns and
tables are added, never dropped or rewritten); a 0.15 database opens as-is.

A reranker is tied to the feature set it was trained on
(`features.FEATURE_VERSION`). When an upgrade changes the feature set, the
saved reranker and the training rows recorded under the old set are no
longer used: similarity order serves until `rerank_min_labelled` (40) new
labelled requests promote a new one. Nothing is deleted.
