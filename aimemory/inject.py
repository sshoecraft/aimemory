"""Layer 4: turn retrieved memories into a bounded, deduplicated block.

This layer exists because of ccmemory's version history, which is a list of
unbounded context surfaces found in production rather than predicted:

  - MEMORY.md grew to 52KB before a human pruned it
  - the Read-hook injector re-injected the same teasers until it held 55% of
    one session's entire context
  - memory_list returned 171,000 tokens -- 85.6% of a 200k window -- before the
    user's first message

All three have the same shape: an unbounded surface that an automatic path
touches every turn. Retrieval quality does not save you from it. Two mechanisms
do, and both live here:

  1. a hard token budget, filled best-first (a line that does not fit is
     skipped and filling continues), with explicit withheld accounting
  2. a per-session claim ledger, so a memory is shown at most once per session

Truncation is never silent. A caller always learns what was withheld.

The ledger assumes the consumer KEEPS what it was given -- a model holding an
MCP tool result in its context, or a proxy that appends a block to a message and
never removes it. A consumer that discards the previous block must not use the
ledger, or a memory is shown once, erased, and then suppressed forever because
the ledger has it marked as seen.
"""

LEDGER_SCHEMA = """
CREATE TABLE IF NOT EXISTS injection_ledger (
    session_id  TEXT    NOT NULL,
    memory_id   INTEGER NOT NULL,
    injected_at REAL    NOT NULL,
    tokens      INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (session_id, memory_id)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS idx_ledger_at ON injection_ledger(injected_at);
"""


def describe(memory, width=68):
    """One line describing a memory, for a human reading a trace.

    Deliberately not Injector.render: that renders FOR THE MODEL. This shows
    the fields that decide whether a memory should be shown at all --
    attribution, kind, its key, and whether exploration put it in the block.
    """
    text = memory.text if len(memory.text) <= width else memory.text[:width - 1] + "…"
    key = memory.key if memory.key else "-"
    flags = " explore" if getattr(memory, "explore", False) else ""
    return (f"id={memory.id:<5} {memory.kind}/{memory.attribution:<9} "
            f"key={key:<16} {text}{flags}")


def estimate_tokens(text):
    """Chars/4. Deliberately crude and deliberately consistent -- the budget is
    a safety rail, and a tokenizer per backend would make it a dependency."""
    return max(1, (len(text) + 3) // 4)


class Block:
    def __init__(self):
        self.memories = []
        self.text = ""
        self.shown = 0
        self.withheld = 0
        self.repeats = 0
        self.oversized = 0
        self.tokens = 0
        self.note = ""
        self.positions = {}
        # Set by the read path when the request was recorded.
        self.request_id = None
        self.episode = None

    @property
    def empty(self):
        return not self.memories

    def __repr__(self):
        return f"<Block shown={self.shown} withheld={self.withheld} tokens={self.tokens}>"


class Injector:
    """Placement is per-backend on purpose.

    The rule "never inject into the system prompt, it invalidates the KV cache
    from position 0" is correct for a local llama.cpp session and wrong for an
    API backend, where a stable block followed by an explicit cache breakpoint
    is the best position available: you pay full price only on turns where
    memory actually changed, and you avoid the strip-and-reinject machinery a
    message-placed block needs to keep long conversations from bloating.
    """

    def __init__(self, store, token_budget=1200, per_read_max=8,
                 session_max=40, placement="block"):
        self.store = store
        self.token_budget = token_budget
        self.per_read_max = per_read_max
        self.session_max = session_max
        self.placement = placement
        self.store.db.executescript(LEDGER_SCHEMA)
        self.store.db.commit()

    def build(self, memories, session="", header="## Memory"):
        """Bound, dedup and render. Best-first; the caller has already ranked.
        A memory too long for the budget left is skipped, not a stop."""
        import time

        block = Block()
        if not memories:
            return block

        # Claim lazily, one memory at a time, and only once it is certain the
        # memory will actually be rendered. Claiming the whole candidate list up
        # front burns everything that then fails to fit the budget -- those
        # memories would be marked shown-this-session without ever having been
        # shown, and would never surface again.
        room = self.session_room(session) if session else None

        lines = []
        used = estimate_tokens(header)
        for memory in memories:
            if len(block.memories) >= self.per_read_max:
                break
            line = self.render(memory)
            cost = estimate_tokens(line)
            if used + cost > self.token_budget:
                # Skip it and keep filling: stopping here let one long memory
                # at rank 3 cut the block down to two.
                block.oversized += 1
                continue
            if session:
                if room is not None and room <= 0:
                    break
                if not self.claim_one(session, memory):
                    block.repeats += 1
                    continue
                if room is not None:
                    room -= 1
            lines.append(line)
            block.memories.append(memory)
            used += cost

        block.shown = len(block.memories)
        block.withheld = len(memories) - block.shown
        block.tokens = used if block.memories else 0

        if block.memories:
            # Chosen best-first, shown oldest-first: of two lines that disagree,
            # the one said later reads last, which is how a model takes a
            # correction. `block.memories` keeps the ranked order for the
            # injection record.
            order = sorted(range(len(lines)),
                           key=lambda i: block.memories[i].last_seen_at or 0)
            block.text = header + "\n" + "\n".join(lines[i] for i in order)
            # Where each memory was rendered: a reader's attention depends on
            # position, so the learner needs it to tell position from use.
            block.positions = {block.memories[i].id: pos for pos, i in enumerate(order)}

        if block.withheld:
            parts = []
            if block.repeats:
                parts.append(f"{block.repeats} already shown this session")
            dropped = block.withheld - block.repeats
            if dropped > 0:
                parts.append(f"{dropped} over budget")
            block.note = f"{block.withheld} memories withheld ({'; '.join(parts)})"

        if session:
            if block.memories:
                now = time.time()
                self.store.db.executemany(
                    "UPDATE injection_ledger SET injected_at=?, tokens=? "
                    "WHERE session_id=? AND memory_id=?",
                    [(now, estimate_tokens(self.render(m)), session, m.id)
                     for m in block.memories],
                )
            # Commit whether or not anything was shown. claim_one issues an
            # INSERT, and sqlite3 opens a write transaction for DML even when
            # ON CONFLICT DO NOTHING matches every row -- which is the steady
            # state of an active session, where every candidate is a repeat.
            # Leaving that transaction open holds a write lock on the whole
            # database for the life of the connection; a second writer then
            # gets 'database is locked' forever rather than after a timeout.
            self.store.db.commit()

        return block

    def session_room(self, session):
        """How many more memories this session may be shown, or None if uncapped."""
        if not self.session_max:
            return None
        already = self.store.db.execute(
            "SELECT COUNT(*) AS n FROM injection_ledger WHERE session_id=?",
            (session,),
        ).fetchone()["n"]
        return max(0, self.session_max - already)

    def claim_one(self, session, memory):
        """Atomically take ownership of one memory for this session.

        ON CONFLICT DO NOTHING RETURNING makes the claim a single statement, so
        two concurrent callers cannot both believe they own it. Losing the race
        returns False and the caller skips rather than blocks.
        """
        import time

        row = self.store.db.execute(
            "INSERT INTO injection_ledger (session_id, memory_id, injected_at, tokens) "
            "VALUES (?,?,?,0) ON CONFLICT(session_id, memory_id) DO NOTHING "
            "RETURNING memory_id",
            (session, memory.id, time.time()),
        ).fetchone()
        return row is not None

    @staticmethod
    def render(memory):
        """One line for the model. Every row the user did not say is marked
        with where it came from, so an agent's inference or a tool's output can
        never read as something the user stated."""
        attribution = memory.attribution or "user"
        marker = "" if attribution == "user" else f" ({attribution})"
        # Every row is a statement at a moment, captured or written by code. Its
        # time is what lets the model tell "I use vim" from the later "I
        # switched off vim", or an event from an hour ago from one yesterday --
        # verbatim memory does not rewrite the earlier statement. The time is
        # when the row was LAST said or written, to the minute: a date alone
        # stamped every line of a day-long run the same, and an app restating a
        # line every turn is still saying it.
        dated = ""
        when = getattr(memory, "last_seen_at", None) or memory.created_at
        if when:
            import time
            dated = time.strftime("[%Y-%m-%d %H:%M] ", time.localtime(when))
        return f"- {dated}{memory.text}{marker}"

    def apply(self, block, messages, system=None):
        """Attach a block to a message list for the configured placement.

        Returns (messages, system). Both placements are non-destructive.
        """
        if block.empty:
            return messages, system

        if self.placement == "system":
            # API backends: stable prefix, cache breakpoint after it.
            combined = f"{system}\n\n{block.text}" if system else block.text
            return messages, combined

        # Local KV-cache backends: postfix onto the last user message so
        # everything before it stays a valid cache prefix.
        messages = list(messages)
        for index in range(len(messages) - 1, -1, -1):
            if messages[index].get("role") == "user":
                messages[index] = dict(messages[index])
                messages[index]["content"] = (
                    f"{messages[index]['content']}\n\n{block.text}"
                )
                break
        return messages, system

    def reset_session(self, session):
        cursor = self.store.db.execute(
            "DELETE FROM injection_ledger WHERE session_id=?", (session,))
        self.store.db.commit()
        return cursor.rowcount

    def prune(self, max_age_days=30):
        import time

        cutoff = time.time() - max_age_days * 86400
        cursor = self.store.db.execute(
            "DELETE FROM injection_ledger WHERE injected_at < ?", (cutoff,))
        self.store.db.commit()
        return cursor.rowcount
