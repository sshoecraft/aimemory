"""Which injected memories did the model's reply use?

The per-memory label the reranker learns from. An outcome credited to a whole
episode (the old learner's only signal) taught task difficulty: every memory
present during a hard task looked harmful. A label per memory, per request,
compared within the request, cancels what the request itself contributed.

The reply is READ here and never stored: this module returns labels, and the
caller discards the text. Generated text never becomes a memory.

How a memory counts as used:

  - its *distinctive* tokens -- rare in this identity's store (IDF), from its
    own text (never the date it is rendered with) -- appear in the reply text
    or in the leaf values of the reply's tool-call arguments;
  - minus every token the request already showed the model (system prompt,
    messages, earlier replies, tool results; the injected block excluded): a
    token the model could have copied from the transcript proves nothing;
  - a token several memories share is credited to each in proportion (1/k);
  - a tool argument that is literally a piece of the memory is a strong match,
    when it is at least STRONG_LEAF_CHARS long, the request did not already
    show it, and it carries one of the memory's distinctive tokens.

Where the signal cannot speak, the detector abstains (None) rather than
guessing 0: preferences (style is not lexically visible), memories with too
few distinctive tokens left after the echo filter, empty or truncated
replies. And when a reply "uses" nearly every memory in the block, it
restated the block rather than used it; all its labels are dropped.

Overlap does not prove use (a reply can repeat a word for another reason), so
`tools/bench` measures this detector's precision against LoCoMo's evidence
labels before anything learns from it.
"""

from . import terms

#: The three thresholds below were tuned on six LoCoMo conversations
#: (`tools/bench detector`) and frozen; on the four held out, precision 0.758
#: at coverage 0.497 on the categories with lexical answers, and 0.5% of
#: memories marked used against another question's answer. The values before
#: (2, 1.0, 0.34) labelled more but at precision 0.723 there, under the 0.75
#: the reranker's training labels were held to before it was built.
#: Fewer distinctive tokens than this after the echo filter: abstain.
MIN_DISTINCTIVE = 3
#: Credited distinctive tokens a memory needs to count as used.
MIN_CREDIT = 1.5
#: ...or this fraction of its distinctive tokens, whichever is reached.
MIN_COVERAGE = 0.25
#: The dump guard: at least this many labelled memories, and this fraction of
#: them used, means the reply restated the block.
DUMP_MIN = 4
DUMP_FRACTION = 0.75
#: A reply longer than this is treated as a restatement, not an answer.
MAX_REPLY_CHARS = 40000
#: A tool-argument string at least this long that occurs verbatim in a
#: memory is a strong match on its own -- when the request did not already
#: show it and it carries one of the memory's distinctive words. At 4, on an
#: agent's live traffic, every "used" label came from this rule and none was
#: a real use: the ticker it was acting on ("LAES"), order text it repeats
#: on every call ("spread <= 0.02"), quantities ("1500"), "1 min".
STRONG_LEAF_CHARS = 8


class Label:
    """One memory's verdict for one reply."""

    def __init__(self, memory_id, value, weight=1.0, n_matched=0, coverage=0.0, reason=""):
        self.memory_id = memory_id
        self.value = value          # 1, 0, or None (abstain)
        self.weight = weight
        self.n_matched = n_matched
        self.coverage = coverage
        self.reason = reason

    def __repr__(self):
        return (f"<Label {self.memory_id} {self.value} matched={self.n_matched} "
                f"cov={self.coverage:.2f} {self.reason}>")


def leaves(value):
    """String values anywhere inside a decoded tool-argument structure."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from leaves(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from leaves(item)
    elif value is not None and not isinstance(value, bool):
        yield str(value)


def detect(memories, reply_text, present_text, termstats, tool_args=None,
           finish_reason=None, min_distinctive=MIN_DISTINCTIVE, min_credit=MIN_CREDIT,
           min_coverage=MIN_COVERAGE):
    """Labels for `memories` (the ones injected) given the reply.

    `tool_args` is a list of decoded argument structures (dicts) from the
    reply's tool calls. `present_text` is everything the request showed the
    model except the injected block. Returns one `Label` per memory.
    """
    reply_text = reply_text or ""
    leaf_values = [leaf for args in (tool_args or []) for leaf in leaves(args)]
    if (not reply_text.strip() and not leaf_values) or finish_reason == "length" \
            or len(reply_text) > MAX_REPLY_CHARS:
        reason = "truncated" if finish_reason == "length" else "no reply"
        return [Label(m.id, None, reason=reason) for m in memories]

    echo = terms.content(present_text or "")
    reply = terms.content(reply_text)
    for leaf in leaf_values:
        reply |= terms.content(leaf)
    # A string the request already held proves nothing, here as for words:
    # the model could have copied it from the request.
    present_key = " ".join((present_text or "").split()).casefold()
    leaf_keys = []
    for leaf in leaf_values:
        key = " ".join(leaf.split()).casefold()
        if len(key) >= STRONG_LEAF_CHARS and key not in present_key:
            leaf_keys.append((key, terms.content(leaf)))

    candidates = {}
    for memory in memories:
        if memory.kind == "preference":
            continue
        distinctive = termstats.distinctive(memory.text) - echo
        if len(distinctive) < min_distinctive:
            continue
        candidates[memory.id] = distinctive

    # A token matched by k memories credits each 1/k.
    sharers = {}
    for distinctive in candidates.values():
        for token in distinctive & reply:
            sharers[token] = sharers.get(token, 0) + 1

    out = []
    for memory in memories:
        distinctive = candidates.get(memory.id)
        if distinctive is None:
            reason = "preference" if memory.kind == "preference" else "too few distinctive"
            out.append(Label(memory.id, None, reason=reason))
            continue
        matched = distinctive & reply
        credit = sum(1.0 / sharers[t] for t in matched)
        coverage = len(matched) / len(distinctive)
        text_key = " ".join((memory.text or "").split()).casefold()
        strong = any(key in text_key and leaf_terms & distinctive for key, leaf_terms in leaf_keys)
        used = strong or credit >= min_credit or (matched and coverage >= min_coverage)
        out.append(Label(memory.id, 1 if used else 0, n_matched=len(matched),
                         coverage=coverage, reason="strong" if strong else ""))

    labelled = [label for label in out if label.value is not None]
    if len(labelled) >= DUMP_MIN and \
            sum(label.value for label in labelled) >= DUMP_FRACTION * len(labelled):
        return [Label(label.memory_id, None, reason="restated block") for label in out]
    return out


__all__ = ["detect", "Label", "leaves"]
