# Interface

Names exported from the `aimemory` package root are the supported surface and
follow semver. Anything reached through a submodule path is internal and may
move, except where this page names it.

## MemorySystem

```python
from aimemory import MemorySystem

memory = MemorySystem.open("./memory.db", identity="bot-1",
                           config=None,            # a Config; default reads AIMEM_*
                           background=True,        # True | "pump" | False
                           backend=None,           # the app's model, for send()
                           outcome_rules=None)     # OutcomeRules or a dict
```

`open` creates the file's directory; it does not expand `~`.

### The turn

| | |
|---|---|
| `conversation(episode=None, placement="block", capture=True)` | a `Conversation`: one episode. `capture=False` stores no user turns |
| `conv.begin(messages, system=None, query=None)` | a `Turn`: send `turn.messages` and `turn.system`. With `placement="block"` the block is on the last user message; with `placement="system"` it is in `turn.system`. `turn.injected`, `turn.request_id`. `query` overrides what is searched with |
| `conv.end(turn, reply, finish_reason=None)` | notes tool calls; has the reply read for labels; captures the newest user message (write queue). `reply` is a string, an assistant message or a chat-completion response |
| `conv.tool_result(call_id, result, is_error=None, name=None, arguments=None)` | records a tool result; returns the outcome it caused, if any |
| `conv.outcome("success" \| "failure", evidence="", data=None)` | records the episode's outcome; a success stores its procedure (below) |
| `conv.send(messages, tools=None, run_tool=None, max_tool_rounds=8, **params)` | the whole turn through `backend`, running tools if `run_tool` is given; `params` go to `backend.generate` |

`run_tool(name, arguments)` returns the result text or `(text, is_error)`.

A procedure is stored on success only when the episode has recorded tool
results (`conv.tool_result` or `record_tool`) and a captured user turn
(`conv.end` or `ingest` with the episode). It keeps the first user turn and
the tool calls that ran, with their error state. An app that only calls
`remember` and `context` gets none.

### Pieces

| | |
|---|---|
| `context(text, episode=None, present="", record=True, mentions=None, mention_exempt_kinds=())` | the block, or `None` when nothing qualifies; memories found in `present` (the prompt you are about to send) are left out. `block.memories` (with their `id`s), `block.text`, `block.request_id`. `record=False` records nothing and does not explore: a look at what would be injected. `mentions` keeps only candidates that name one of those strings as a whole word, case ignored; kinds in `mention_exempt_kinds` pass regardless; pinned rows are not affected. It applies before the request is recorded, so a dropped memory is never labelled |
| `prompt(text)` | the block as a string, `""` when empty |
| `apply(messages, query=None, system=None, placement="block", episode=None)` | attach the block; returns `(messages, system)` |
| `recall(text, ...)` | ranked memories, no floor, no reranker |
| `ingest(turns, source="", episode=None, seq_start=None, seqs=None)` | capture user turns now; returns `Captured`. With `source` and `seq_start` a resent transcript captures each turn once (identity is the turn's words, not its position); `seqs` gives identities computed with `aimemory.capture.turn_seqs` over a whole transcript when passing only part of it |
| `ingest_async(...)` | the same on the write queue; `False` if the queue stayed full for `write_timeout` (logged) |
| `remember(text, kind="fact", key=None, attribution="user", observed_at=None, ...)` | a code-written fact; returns `Written` (`id`, `superseded_id`). `key` (or a `subject`/`predicate` pair) supersedes. `observed_at` (epoch seconds, default now) is when it was said: a new row shows that time, a restatement the latest. A keyed value observed before the live row's last-seen time is kept as history instead of replacing it. Text holding a credential raises `ValueError` |
| `observe(kind, subject=None, data=None, seq=None, source="", observed_at=None)` | an event; idempotent on `(source, seq)` |
| `produce(producer, payload, source="")` | run a `Producer` (a `RuleProducer`) over an event: its row or its id |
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
| `reply(request_id, text, present="", tool_args=None, finish_reason=None)` | label which injected memories the reply used; read on the write queue, never stored. `present` is the request without the block: words in it are ignored, so a `present` holding the block labels nothing. Preferences are never labelled. `Conversation.end` and the proxy call it |
| `feedback(request_id, used=(), unused=(), weight=1.0)` | the app's own labels by memory id; they win over the reply's. Ids not in that request's block are ignored |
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

Every live `kind="preference"` row is pinned. Pinned rows go in every block,
in their own reservation (`pinned_budget`, 300 tokens; at most half the
block's slots when relevance memories also qualify), before and regardless of
the relevance floor and the gate, unless `present` already holds them. With
one live preference that fits the reservation, `context` never returns
`None` for a request whose `present` lacks it.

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

`aimemory-proxy` and `aimemory-extractor` -- see proxy.md and extractor.md;
`aimemory-mcp` below. The memory routes are the HTTP form of the turn methods
above.
`aimemory-proxy` refuses to listen on a non-loopback address without
`--api-key` or `--identity-keys` (`--open` on a trusted network).

`aimemory reembed | prune | erase | stats` is the housekeeping command for a
database file.

### MCP server

```bash
aimemory-mcp --database ./memory.db --user bot-1 [--profile hybrid] [--no-embedder]
```

stdio JSON-RPC, one identity (`--user`) per process. Tools:

| | |
|---|---|
| `memory_recall` | `query`, `subjects`, `limit` (8), `session`: a block and its memories; a memory is shown at most once per `session` |
| `memory_write` | `text`, `kind` (`fact` / `preference` / `decision` / `procedure`), `expansion`, `subject_type` / `subject_key` / `predicate` (the triple supersedes). Attributed `agent`; credentials are refused; no `observed_at` |
| `memory_event` | `kind`, `subject_type`, `subject_key`, `data`, `seq`, `source`: an event, idempotent on `(source, seq)` |
| `memory_history` | `memory_id`: its supersession chain and evidence |
| `memory_stats` | counts by kind and status |

Its recall applies the relevance floor (when it has an embedder) and nothing
else of the library's read path: no reranker, no `present` filter, no pinned
pass, and no request record, so nothing it shows is labelled or learned from.

## Configuration

Pass a `Config` to `open(config=...)`. Every `Config` field has an `AIMEM_*`
environment override, read when the `Config` is made; see
`aimemory/config.py` for the full list with the reasoning behind each default.
The extractor is configured separately in `extractor.toml`. The ones an app
most often needs:

| Field | Default | |
|---|---|---|
| `inject_max`, `token_budget` | 8, 1200 | at most this many memories, this many tokens, per block |
| `pinned_budget` | 300 | tokens reserved for pinned preferences in every block |
| `relevance_floor` | 0.51 | cosine a relevance candidate must reach. It decides whether an unrelated request gets relevance memories: on LoCoMo 56% of off-topic questions still did. Pinned preferences go in regardless |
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
