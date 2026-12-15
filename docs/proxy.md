# The proxy and memory service

One HTTP server, many identities. It serves two kinds of client:

- **unmodified OpenAI/Anthropic clients**, which point their base URL at it and
  get memory without knowing aimemory exists;
- **apps that cannot import Python** (C++, llama.cpp, other languages), which
  call its memory routes around their own model call.

```bash
aimemory-proxy --upstream http://localhost:8000 --api-key "$AIMEM_PROXY_KEY"
# or, for this machine only:  aimemory-proxy --upstream http://localhost:8000 --host 127.0.0.1
# OpenAI base URL for identity "aitrader":   http://<this-host>:8080/i/aitrader/v1
# Anthropic base URL:                         http://<this-host>:8080/i/aitrader
```

## Identity

Resolved per request, first match wins:

1. the URL path, `/i/<identity>/...`
2. the `X-AIMemory-Identity` header
3. `--identity` (default `default`)

The path form exists because every client can set a base URL and not every
client can set headers. One process serves any number of identities, so N
instances of an app share one proxy: one embedder and one write queue, whose
single worker runs captures in the order they arrived, which keeps capture
order defined across instances.

Each identity is its own database file (`<memory-dir>/<identity>.db`). That is
the hard isolation boundary: a few lookups by id are not tenant-filtered, so a
filter on one shared file would not be a boundary. Identity names are
normalized to `[a-z0-9._-]` before touching the filesystem; they arrive from
URLs and headers, so this is a trust boundary.

`--identity-keys FILE` (JSON `{api_key: [identities] | "*"}`) requires every
request to present a key allowed for its identity. Without a key, anyone who
can reach the port can name any identity. The proxy listens on every interface
by default (`--host 0.0.0.0`), so clients on other machines can reach it, and
for that reason it refuses to start on a non-loopback address with neither
`--api-key` nor `--identity-keys`: bind `--host 127.0.0.1` to keep it to this
machine, set a key, or pass `--open` on a network you trust. The proxy's own
key is never relayed upstream; header names are matched without case, so a
lowercase `authorization` is replaced like any other. A non-chat route
(`/v1/messages/count_tokens`, `/v1/models`, ...) gets the upstream key in the
header its API expects.

Requests are checked before anything else: the target must be a path starting
with one `/`, with no `@`, backslash or `..` segment (the upstream URL is the
upstream base plus this path, and `@host/x` made it a URL to another host);
the body must have a plain `Content-Length` (411 for `Transfer-Encoding`, 400
for a negative or non-numeric length, 413 over 64 MiB). An idle client connection is closed
after 300 s; an upstream silent for `--upstream-timeout` (600 s) fails the
request. An upstream that dies mid-stream ends the client's chunked body
cleanly.

## The chat path

`POST /v1/chat/completions` (OpenAI) and `POST /v1/messages` (Anthropic):

1. **Strip** any block this process wrote. A retry guard: the client never sees
   the proxy's edit and resends its own transcript, so on real traffic there is
   nothing to strip -- but a replayed request must not carry two blocks. The
   markers carry a per-process nonce so a user typing them is not affected.
2. **Record tool results** in the transcript: OpenAI `tool_calls` + `role: tool`
   pairs, Anthropic `tool_use` + `tool_result` blocks. Idempotent on the call
   id. Anthropic's explicit `is_error: true` is a failure outcome; OpenAI has no
   error flag, so its results become outcomes only through `--outcome-rules`.
3. **Build the block** for the last user message's text, and record the request
   and what went in. A memory whose text the request already carries -- in the
   system prompt or any message -- is left out: it would repeat what the model
   is reading. Lines show when they were last said, to the minute, oldest
   first, so of two that disagree the later one reads last.
4. **Attach** it to the end of the last user message. The system prompt is
   never modified, so everything before the block stays a valid cache prefix.
   Nothing is attached to a tool-result turn (between a `tool_use` and its
   result is a protocol error on the Anthropic side), nor inside an OpenAI
   tool loop (an assistant `tool_calls` message or a `tool` message after the
   last user message): the turn's first request carried the block, and the
   last user message is now an old one.
5. **Forward** with the system prompt byte-identical, stream the response back
   as it arrives, and reply with `X-AIMemory-Episode`, `X-AIMemory-Request` and
   `X-AIMemory-Identity` headers.

The newest user message is queued for capture once the block is built (so a
turn never retrieves itself) and before the request goes upstream, so the write
finishes while the model is answering. A client may send its next request the
moment a reply arrives, and that request already sees the turn. Captured after
the reply instead, an immediate next request beat the write about 36 ms long and
recalled nothing. What the user said is captured whether or not the model
answers; a retried turn is a no-op, because its event's (source, seq) is unique.
The seq is the turn's words and how many identical turns precede it, not its
position, so a client that trims its history, or a second conversation that
opens the same way (and so shares the episode), still has every new turn
captured. The reply itself is never an input to memory.

**Keeping a turn out of memory.** Send `X-AIMemory-Capture: off` (or `0`,
`false`, `no`) on a request and its user turn is not stored; recall still runs
and tool results are still recorded. Use it when the "user" message is a page
your app generates -- a status page restating what is true now. Stored, each
page is state that the next page contradicts, and the block fills with stale
copies of it. The header never reaches the upstream.

**Choosing the query.** Recall searches with the newest user message. A
message over `query_max_chars` (2000) is searched by its lines this identity
does not already hold, so a generated page is searched by what changed on it.
Send `X-AIMemory-Query: <text>` to search with your own cue instead -- the
chat line being answered, the task being decided. Like every `X-AIMemory-*`
header, it never reaches the upstream.

A message up to `max_chunk_chars` (600) is stored whole. A longer one is
stored one line per memory, and a line itself longer than 600 as its
sentences grouped up to 600 (a sentence or code-fence line longer than that
is cut at whitespace into pieces of at most 600). A piece under
`min_chunk_chars` (16) is not stored. A line identical to one already stored
is counted again, not stored again. Hard-wrapped prose is not rejoined: a
lowercase start cannot tell a wrapped line from a list item, and joining
glued whole sections into one row that was new every turn. So text an app
repeats every turn is kept once, with the time it was last said.

**Episodes.** A chat request's episode is a hash of (identity, system prompt,
first user message), so the transcript a client resends every turn maps to one
episode. A client may pin it with an `X-AIMemory-Episode` header.

Everything else (`/v1/models`, embeddings, ...) is forwarded untouched.

The proxy never sends a request of its own upstream. If an extractor daemon's
backend points at the same host and port as `--upstream`, the proxy refuses to
use it and says so -- at startup, and on any later connection to a daemon that
was down at startup.

## Memory routes

Under `/i/<identity>/aimemory/`, each a thin call into the library: `begin`
and `end` drive a `Conversation`, the rest call the `MemorySystem` method of
the same name. The one thing a route adds is in `end`, which has the reply
read for labels against the messages with the block stripped out:

| Route | Body | Does |
|---|---|---|
| `POST begin` | `{messages, episode?, system?, placement?}` | builds and attaches the block; returns `messages`, `system`, `episode`, `request_id`, `block`, `injected`, `memories` |
| `POST end` | `{episode, messages, request_id?, reply?, system?, finish_reason?, capture?}` | captures the newest user message; with `request_id`, reads `reply` for which injected memories it used |
| `POST tool` | `{episode, call_id, name, arguments, result, is_error?}` | records a tool result; returns the outcome it caused, if any |
| `POST outcome` | `{episode` or `request, result, evidence?, data?}` | records `success`/`failure` |
| `POST context` | `{query, episode?, present?, mentions?, mention_exempt_kinds?}` | the block and its `request_id`; captures nothing. Memories found in `present` (the text you are about to send) are left out; with `mentions`, only memories naming one of them (as `context()` in interface.md) |
| `GET stats` (or `POST`) | | the identity's counts, learning state, write queue |

A C++ app keeps its llama.cpp call between `begin` and `end`, and passes
`begin`'s `request_id` to `end`. The reply is labelled -- read for which
injected memories it used, then discarded -- only when `request_id` is sent;
without it the request's memories are never labelled and the reranker learns
nothing from them. `reply` is an OpenAI-format assistant message (or a whole
chat-completion response); its text and tool-call arguments are what is read.
`system` is the system prompt you sent, so words the reply shares with it
prove nothing; `finish_reason` is the model's stop reason. `capture: false`
skips storing the user message; the reply is still labelled when
`request_id` is given. `end` keeps nothing about the reply's tool calls:
report tool results with `tool`.

`GET /health` (also `GET /`) reports version, the package path the process is
running from (a long-lived daemon runs whatever was on disk when it started),
counters, the write queue and the extractor. When keys are required, a caller
without one gets only `status` and `version`.

## Operational notes

- **Thinking left on** at the upstream shows up as replies with no content and
  `finish_reason: length`. The proxy forwards generation parameters untouched
  by design, so it cannot fix that; it prints a warning instead of hiding it.
- **Connection ceiling.** `--max-connections` (64); a connection over the limit
  gets a 503 with `Retry-After` before a thread exists for it.
- **Stopping.** SIGTERM (what `kill`, systemd and docker send) shuts down like
  Ctrl-C: the listener closes and queued captures are drained (up to 10 s)
  before the process exits. A capture that cannot be queued within
  `AIMEM_WRITE_TIMEOUT` (5 s) is logged and counted in `/health`'s
  `writes.dropped`, never lost silently.
- **Debugging.** `--verbose` (summary per request), `--trace` (one line per
  injected memory: its cosine, or `pinned`; id, kind, attribution, key, text,
  and `explore` when exploration put it in the block), `--dump` (whole
  payloads).

## Flags

Besides those above (`--upstream`, `--host`, `--open`, `--api-key`,
`--identity`, `--identity-keys`, `--upstream-timeout`, `--outcome-rules`,
`--max-connections`, `--verbose`, `--trace`, `--dump`):

| Flag | Default | |
|---|---|---|
| `--port` | 8080 | |
| `--memory-dir` | `~/.aimemory` | where `<identity>.db` files live |
| `--upstream-key` | `$AIMEM_UPSTREAM_KEY` | credential sent upstream; unset, the client's is relayed when the proxy takes no keys of its own |
| `--profile` | `hybrid` | `fts`, `vector`, `hybrid`, `keyed`, `agent`, `all`; `vector` and `hybrid` fall back to `fts` without an embedder |
| `--token-budget` | 1200 | tokens per block |
| `--max-memories` | 8 | memories per block |
| `--pinned-budget` | `AIMEM_PINNED_BUDGET` (300) | tokens reserved for pinned rows |
| `--relevance-floor` | `AIMEM_RELEVANCE_FLOOR` (0.51) | cosine below which nothing is injected |
| `--no-inject` | | chat routes: recall and attach nothing |
| `--no-capture` | | chat routes: store no user turns and record no tool results |
| `--no-embedder` | | no vectors; retrieval is keyword-only |
| `--no-extractor` | | ignore any extractor daemon; store plain chunks |
| `--wipe` | | delete `--identity`'s memories, events and learning record before serving |
