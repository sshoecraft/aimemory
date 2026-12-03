# Building aimemory into an app

The proxy gives an unmodified client memory by capturing every user message
and searching with it. That is right when the user message is what a person
typed. It is wrong when the app *generates* its prompts -- an agent loop that
sends a page of instructions, current state and recent events every turn. From
outside, the proxy cannot tell the instructions from the content, so it stores
the instructions, searches with them, and fills the block with old copies of
text the prompt already holds.

An app that builds its own prompts knows which part is which. It should call
the library directly and decide three things itself: what to write, what to
search with, and where the block goes.

## What to write

Write only what a later turn could not get from its own prompt.

| Kind of thing | Example | Call |
|---|---|---|
| What a person said | "Owner said: my name is Dana Reyes" | `remember(text, kind="utterance", attribution="user")` for the owner; `attribution="external"` for anyone else |
| An event | "Closed ticket 112 (build-2 disk full) by clearing the build cache" | `remember(text, kind="event", attribution="observed")` |
| A fact that changes | "Ticket 112 is closed" | `remember(text, key="ticket:112", attribution="observed")` |
| A standing preference | "Dana wants open tickets closed before new ones are picked up" | `remember(text, kind="preference", attribution="user")` |

Never write:

- **Instructions, rules, answer formats.** They are in every prompt; stored, they
  are the closest match to every prompt and crowd out everything else.
- **State the next prompt restates.** Current readings, the open-item list,
  the task queue, the goal list. A stored copy is either identical to the
  prompt or stale.

**Keys are how a changing fact stays true.** A `remember` with a `key` that is
already live replaces the old row (kept for audit, never shown). Without a key,
"ticket 112 is open" and "ticket 112 is closed" are both live and both
recalled, and only their times tell the model which is current. Key anything
that has a current value: `ticket:<id>`, `oncall`, `owner:<service>`.

**Write the text without relative times.** "(35 s ago)" makes the same line a
new row every time it is written, and freezes a wrong age into the row. Each row
carries when it was said; the block shows it to the minute.

**Pass the time it was said when you write later.** By default a row is
stamped when `remember` runs. A backfill of old chat, or a line whose packet
has its own time, passes `observed_at=` (epoch seconds) so the row carries the
time it was actually said. Order of arrival does not matter: restating a line
never moves its time backwards, and a keyed value observed before the current
one goes in as history rather than replacing it, so a backfill can run after
live traffic has already written newer values.

**Restating is free.** Writing a line identical to a live row (case and spacing
ignored) does not add a row; it bumps the row's `seen_count` and `last_seen_at`.

`remember` writes inline (one insert and one embedding, tens of milliseconds
on CPU). `attribution` must be one of `user`, `observed`, `tool`, `agent`,
`external`; every non-`user` row is marked as such in the block, so nothing an
agent inferred or a tool reported reads as something the owner said.

## What to search with

Search with the specific thing being decided, not the prompt:

```python
block = memory.context("Owner said: do you remember me?",
                       present=page_text, episode=f"goal:{goal_id}")
```

- **The first argument** is the cue: the chat line being answered, the goal
  being decided, the ticket in question. Not the whole page: the embedder reads
  roughly the first 512 tokens of its input, so a long page is searched by its
  preamble, and on a live run every block came back as the page's own
  instruction lines.
- **`present`** is the prompt you are about to send. Any memory whose text is in
  it is left out, so the block never repeats what the model is reading.
- **`episode`**, when you report outcomes, ties the request to the episode the
  outcome will describe.

The cue is the lever that matters most. Measured with a 31B model on LoCoMo
(docs/bench.md), answers scored 38 token F1 with the block against 54 with
exactly the evidence, and nearly all of that gap was questions whose block
held none of their evidence: when retrieval found it, the block did as well
as the evidence alone. A cue that names what is being decided finds it; a
cue full of boilerplate does not.

`context` returns memories for unrelated requests too, whenever a candidate
clears the cosine floor (0.51): on LoCoMo more than half of off-topic
questions got some. Nothing learned removes them. If your app knows a
request needs no memory, do not call `context` for it.

Every recorded request gets `block.request_id`; that is what the reply is
labelled against (next section).

`context` returns `None` when nothing qualifies, so `if block:` is the whole
test. `block.text` is ready to place: a heading and one line per memory, each
stamped `[YYYY-MM-DD HH:MM]`, oldest first, so of two lines that disagree the
later one reads last.

Put it in a section of your own prompt (a "WHAT YOU REMEMBER" section, say),
not in the system prompt: changing the system prompt every turn invalidates the
model's cached prefix.

## Telling it what was used

What aimemory learns from is which injected memories the model's answer
actually used. An app that writes its own prompts calls `reply` after its
model call, with the reply's text (and the decoded arguments of any tool
calls it made) and the prompt it sent:

```python
answer = my_model(prompt)
if block:
    memory.reply(block.request_id, answer.text, present=prompt,
                 tool_args=[call.arguments for call in answer.tool_calls])
```

The reply is read on the write queue, by code, for each memory's distinctive
words, and discarded; only the labels are stored. Words the prompt already
held prove nothing and are ignored. When the app itself knows what was used
-- it acted on a ticket id it was shown, the user confirmed a fact -- it says
so by memory id, and its word wins over the reply's:

```python
memory.feedback(block.request_id, used=[ticket_memory_id], unused=[...])
```

Labels train a reranker that decides which candidates make the block; it
serves only once it beats plain similarity order on requests held out from
its training. With no labels, retrieval stays similarity only.
`Conversation.end` and the proxy call `reply` themselves.

What the labels teach is a general ranking -- how much keyword overlap,
cosine, length, recency and the like should count -- not which of your
memories have proved useful. On LoCoMo it put 7-9 points more of the needed
evidence into the block, and a reranker trained on other conversations did
as well as one trained on the conversation's own traffic (docs/bench.md).
So labels from any of your identities help all of them, which is why the
reranker is kept per file; do not expect a memory to rise because it was
used before. Read off a 31B model's real replies, the labels were about as
accurate as on the benchmark's simulation (precision 0.70 against 0.76).

## Outcomes

When code knows whether something worked -- a goal met, a goal blocked, a test
that passed -- report it against the episode:

```python
memory.outcome(f"goal:{goal_id}", "success")      # or "failure"
```

It is recorded with the requests of its episode, and a success stores the
episode's tool sequence as a procedure the next similar request can recall.
Outcomes are not labels: an outcome is about a whole episode, and crediting
every memory shown during it teaches how hard the task was, not which memory
helped.

An episode is whatever unit an outcome describes. For an agent working
goals, one episode per goal (every `context` call made while deciding about
that goal passes `episode=f"goal:{id}"`).

## Identities

An identity is a database file. Give each agent its own:

```python
import os
from aimemory import MemorySystem

home = os.path.expanduser("~/.myapp/memory")       # open() does not expand ~
agent1 = MemorySystem.open(f"{home}/agent1.db", identity="agent1")
team = agent1.for_identity("team", database=f"{home}/team.db")
```

`open` creates the directory. `for_identity(..., database=...)` opens another
file sharing the first handle's embedder (about 9 seconds to load, so load it
once per process). Things every agent should know -- who the owner is, the
owner's preferences, group decisions -- go to a shared identity; each agent
then reads its own and the shared one:

```python
blocks = [m.context(cue, present=page_text) for m in (agent1, team)]
```

One file per identity means agents never contend for a write lock. Agents in
separate processes each open their own handle (and load their own embedder);
SQLite's WAL mode keeps readers clear of the one writer.

The reranker is kept per file (`rerank_scope = "database"`): identities in one
file share one model trained on all their labels, and identities in separate
files each learn alone. Many identities with few requests each learn sooner
together -- on LoCoMo, ten identities in one file gained 1.6-1.9 points of
block recall more than each learning alone (docs/bench.md) -- at the price of
sharing a write lock. Since what is learned is a ranking rather than any one
identity's history, nothing is given up by sharing it.

A handle belongs to the thread that opened it. Another thread takes
`memory.for_thread()`: its own connection, the same embedder and write queue.

## When the proxy is still the right tool

Use the proxy when the user messages are a person's words and you cannot or do
not want to change the client: a chat UI, a coding agent, any OpenAI- or
Anthropic-compatible client. Everything above is for the app that writes its
own prompts.
