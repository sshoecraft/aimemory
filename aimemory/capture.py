"""Capture: what gets written, and from what. No model is called here.

Three sources, all observations:

  user turns    every user message goes to the event log verbatim (the ground
                truth), then into memories: the extractor's kept spans when an
                extractor daemon is reachable, otherwise the splitter's chunks.
                Stored text is always a slice of what the user typed.
  tool results  recorded as `tool_result` events, idempotent on the call id. An
                explicit error, or a consumer's OutcomeRules verdict, becomes an
                outcome for the episode. Nothing is inferred from the text.
  procedures    on a verified success, the episode's tool-call sequence is
                stored as an `observed` procedure, found later by the request
                that started the episode.

The assistant's replies are never stored. Generated text is not evidence.
"""

import hashlib
import json
import time

from . import text as textutil
from .store import ERASED

#: Extractor label -> memory kind. 'preference' rows are pinned (Store.pinned).
LABEL_KINDS = {
    "preference": "preference",
    "fact": "fact",
    "decision": "decision",
    "procedure": "procedure",
}

#: Kind of a chunk stored without an extractor's judgement.
UTTERANCE = "utterance"


class Captured:
    """What one capture call did."""

    def __init__(self):
        self.stored = []        # memory ids written or strengthened
        self.superseded = []
        self.refused = []       # (text, reason)
        self.events = []        # user_turn event ids
        self.replayed = 0       # turns already captured (a resent transcript)
        self.method = "chunks"

    def __repr__(self):
        return (f"<Captured stored={len(self.stored)} refused={len(self.refused)} "
                f"replayed={self.replayed} via={self.method}>")


def message_text(content):
    """Plain text of a message's content: str, or a list of typed blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text" \
                    and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return ""


def request_text(messages, system=None):
    """Everything a request already shows the model: its system prompt and the
    text of every message, whoever wrote it. What recall must not repeat."""
    parts = [system] if isinstance(system, str) and system else []
    for message in messages or []:
        if isinstance(message, dict):
            parts.append(message_text(message.get("content")))
    return "\n".join(part for part in parts if part)


def spans_for(text, config, extractor):
    """(spans, labels, method). Extractor first; chunks when it is absent or fails."""
    if extractor is not None:
        result = extractor.extract(text)
        if result is not None:
            spans = [(s, e) for s, e, _ in result]
            labels = [label for _, _, label in result]
            return spans, labels, "extractor"
    spans = textutil.chunks(text, config.max_chunk_chars)
    return spans, [None] * len(spans), "chunks"


def turn_seqs(texts):
    """The capture identity (`seq`) of each user turn of a transcript, in order.

    A turn is identified by its words and by how many identical user turns
    came before it in the transcript sent -- never by its position. Positions
    move: a client that trims its history from the front or edits an earlier
    message puts every later turn on a position already used, and two
    conversations that open the same way share an episode, so their later
    turns share positions too. Each of those turns was skipped as a replay.

    The seq is the first 63 bits of sha256(normalize(text) + "\\0" + n), n
    counting the identical turns before it: a positive SQLite INTEGER. Saying
    the same thing again later in a conversation is a new turn (n grows); a
    resent transcript repeats every seq and captures nothing new.
    """
    earlier = {}
    seqs = []
    for text in texts:
        said = textutil.normalize(text)
        n = earlier.get(said, 0)
        earlier[said] = n + 1
        digest = hashlib.sha256(f"{said}\0{n}".encode("utf-8")).digest()
        seqs.append(int.from_bytes(digest[:8], "big") >> 1)
    return seqs


def capture_user_text(store, identity, text, config, project="", source="",
                      episode=None, seq=None, extractor=None, captured=None):
    """Capture one user message. Idempotent on (source, seq) when both are given.

    A resend is a replay only once the turn's memories were derived (the
    event's `derived_at`). When derivation failed part way -- the embedder
    raised on the fourth of twenty chunks -- the event is in the log but most
    of its chunks are not in memory, and treating the resend as a replay left
    them out for good. Such a turn is derived again from the logged event.
    """
    captured = captured or Captured()
    text = text or ""
    if not text.strip():
        return captured

    event_id = None
    done = frozenset()
    if seq is not None and source:
        row = store.db.execute(
            "SELECT id, data, derived_at FROM events WHERE user_id=? AND source=? AND seq=?",
            (identity, source, seq)).fetchone()
        if row is not None:
            if row["derived_at"] is not None:
                captured.replayed += 1
                return captured
            event_id = row["id"]
            text = json.loads(row["data"] or "{}").get("text") or text
            # Chunks stored before the failure are already linked to this
            # event; storing them again would count one statement twice.
            done = frozenset(r["text_key"] for r in store.db.execute(
                "SELECT m.text_key FROM evidence ev JOIN memories m ON m.id = ev.memory_id "
                "WHERE ev.event_id=? AND ev.disposition='supports'", (event_id,)).fetchall())

    if event_id is None:
        # The log keeps the turn with its credentials blanked: a refused
        # chunk's secret would otherwise live on in the ground truth, and
        # come back on every rederive.
        event_id = store.record_event(identity, "user_turn",
                                      data={"text": textutil.redact(text), "episode": episode},
                                      seq=seq, source=source, project=project)
    captured.events.append(event_id)
    derive_memories(store, identity, text, event_id, config, project, extractor, captured,
                    done=done)
    mark_derived(store, event_id)
    return captured


def mark_derived(store, event_id):
    """Record that every memory of this user turn has been derived."""
    store.db.execute("UPDATE events SET derived_at=? WHERE id=?", (time.time(), event_id))
    store.db.commit()


def derive_memories(store, identity, text, event_id, config, project, extractor, captured,
                    done=frozenset()):
    """Store the chunks (or kept spans) of one user turn. Chunks whose
    normalized text is in `done` are skipped: already stored from this event,
    or revoked (rederive)."""
    spans, labels, method = spans_for(text, config, extractor)
    captured.method = method
    for (start, end), label in zip(spans, labels):
        chunk = textutil.strip_relative_times(text[start:end]).strip()
        if len(chunk) < config.min_chunk_chars:
            continue
        # A chunk re-derived from the log carries "[redacted]" where its
        # secret was, or "[erased]" where an erased memory was, and is
        # refused as the original was.
        reason = textutil.secret_reason(chunk) or \
            ("redacted credential" if textutil.REDACTED in chunk else "") or \
            ("erased" if ERASED in chunk else "")
        if reason:
            captured.refused.append((chunk, reason))
            continue
        if textutil.normalize(chunk) in done:
            continue
        kind = LABEL_KINDS.get(label, UTTERANCE)
        memory_id, superseded = store.add(identity, chunk, kind=kind, attribution="user",
                                          project=project, source="capture",
                                          event_id=event_id)
        captured.stored.append(memory_id)
        if superseded:
            captured.superseded.append(superseded)


def capture_turns(store, identity, turns, config, project="", source="", episode=None,
                  seq_start=None, extractor=None, seqs=None):
    """Capture a list of (role, content) or {'role', 'content'} turns.

    Only user turns are read. With a `source` and either `seq_start` or
    `seqs`, a resent transcript is a no-op: each user turn gets a seq from
    `turn_seqs` -- its words plus how many identical turns precede it.
    `seq_start` asks for seqs computed over the turns given here (its value is
    not used: it was a position, and a position is what made a trimmed
    transcript lose turns). `seqs` gives them outright, one per user turn, for
    a caller that passes part of a transcript and computed them over all of it.
    """
    texts = []
    for turn in turns:
        if isinstance(turn, dict):
            role, content = turn.get("role"), turn.get("content")
        else:
            role, content = turn
        if role != "user":
            continue
        text = message_text(content)
        if text.strip():
            texts.append(text)
    if seqs is None and seq_start is not None:
        seqs = turn_seqs(texts)
    if seqs is not None and len(seqs) != len(texts):
        raise ValueError(f"{len(seqs)} seqs for {len(texts)} user turns")

    captured = Captured()
    for index, text in enumerate(texts):
        capture_user_text(store, identity, text, config, project=project, source=source,
                          episode=episode, seq=None if seqs is None else seqs[index],
                          extractor=extractor, captured=captured)
    return captured


def rederive(store, identity, config, extractor=None, project=""):
    """Rebuild captured memories from the event log with the current method.

    Memories that came from capture are retired (status 'rederived', kept for
    audit) and every user turn is captured again -- with the extractor when one
    is reachable now. Text the user revoked stays out: the log still holds it,
    and re-deriving it would undo the revocation. Returns (events replayed,
    memories stored).
    """
    rows = store.db.execute(
        "SELECT DISTINCT m.id FROM memories m JOIN evidence ev ON ev.memory_id = m.id "
        "JOIN events e ON e.id = ev.event_id WHERE m.user_id=? AND m.status='live' "
        "AND m.source='capture' AND e.kind='user_turn'", (identity,)).fetchall()
    for row in rows:
        store.db.execute("UPDATE memories SET status='rederived' WHERE id=?", (row["id"],))
    store.db.commit()
    revoked = frozenset(r["text_key"] for r in store.db.execute(
        "SELECT text_key FROM memories WHERE user_id=? AND status='revoked'",
        (identity,)).fetchall())

    stored = 0
    events = store.events_of(identity, "user_turn")
    for event in events:
        data = json.loads(event["data"] or "{}")
        captured = Captured()
        derive_memories(store, identity, data.get("text", ""), event["id"], config,
                        project or event.get("project", ""), extractor, captured,
                        done=revoked)
        mark_derived(store, event["id"])
        stored += len(captured.stored)
    return len(events), stored


# -- tool results -------------------------------------------------------------------

def record_tool(store, identity, episode, call_id, name, arguments, result,
                is_error=None, rules=None, project=""):
    """Record one tool call and its result. Returns (event_id, outcome or None, new).

    Idempotent on the call id: a transcript resent three times records one
    event. Only a NEW event can produce an outcome, so a resend never counts a
    failure twice.
    """
    if not call_id:
        raise ValueError("a tool result needs its call id")
    source = f"tool:{call_id}"
    existing = store.db.execute(
        "SELECT id FROM events WHERE user_id=? AND source=? AND seq=0",
        (identity, source)).fetchone()
    if existing is not None:
        return existing["id"], None, False

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            arguments = {"raw": arguments}
    result_text = result if isinstance(result, str) else json.dumps(result, default=str)
    # Kept for procedures and audit, never injected as it is: credentials in
    # a call's arguments or its output are blanked first.
    data = {"episode": episode, "name": name,
            "arguments": textutil.redact_value(arguments or {}),
            "result": textutil.redact((result_text or "")[:8000]), "is_error": is_error}
    event_id = store.record_event(identity, "tool_result", data=data, seq=0, source=source,
                                  project=project)

    verdict = None
    if is_error is True:
        verdict = "failure"
    elif rules:
        verdict = rules.classify(name, arguments or {}, result_text or "")
    return event_id, verdict, True


# -- procedures -------------------------------------------------------------------

def episode_events(store, identity, episode, kind):
    rows = store.db.execute(
        "SELECT * FROM events WHERE user_id=? AND kind=? "
        "AND json_extract(data, '$.episode') = ? ORDER BY id",
        (identity, kind, episode)).fetchall()
    return [dict(r) for r in rows]


def compact(value, limit=160):
    rendered = json.dumps(value, separators=(",", ":"), sort_keys=True, default=str)
    return rendered if len(rendered) <= limit else rendered[:limit - 1] + "…"


def procedure_text(request, steps, max_steps):
    lines = [f"Procedure that succeeded for: {request.strip()[:300]}"]
    for index, (name, arguments, failed) in enumerate(steps[:max_steps], 1):
        mark = " (failed)" if failed else ""
        lines.append(f"{index}. {name}({compact(arguments)}){mark}")
    if len(steps) > max_steps:
        lines.append(f"... {len(steps) - max_steps} more steps")
    return "\n".join(lines)


def store_procedure(store, identity, episode, config, outcome_event=None, project=""):
    """On a verified success, keep the episode's tool sequence. Returns the
    memory id, or None when there is nothing to keep.

    The request is the first user turn of the episode, verbatim; the steps are
    tool calls that actually ran, with their recorded error state. Both are
    observations -- nothing here is a model's claim about what worked.
    """
    tools = episode_events(store, identity, episode, "tool_result")
    if not tools:
        return None
    turns = episode_events(store, identity, episode, "user_turn")
    if not turns:
        return None
    request = json.loads(turns[0]["data"] or "{}").get("text", "")
    if not request.strip():
        return None

    steps = []
    for event in tools:
        data = json.loads(event["data"] or "{}")
        steps.append((data.get("name") or "?", data.get("arguments") or {},
                      data.get("is_error") is True))
    text = procedure_text(request, steps, config.procedure_max_steps)
    if textutil.secret_reason(text):
        return None
    memory_id, _ = store.add(identity, text, kind="procedure", attribution="observed",
                             project=project, source="procedure", event_id=outcome_event)
    return memory_id
