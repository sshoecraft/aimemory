"""The task every extractor backend performs, and how it is asked.

Input: a user message, split into numbered sentence slots by the library's one
splitter (`aimemory.text.sentences`). Output: which slots are worth keeping in
long-term memory, each with one label from `protocol.LABELS`. Never text.

Generative backends (a remote model, or any GGUF) get the prompt below and must
answer with slot numbers and labels as JSON; anything else in their answer is
discarded. The fine-tuned model answers the same question by emitting one label
token per slot, read off its logits (`frame.py`).

The same prompt is the teacher's: a large model labels the training corpus with
it, offline, and the small model is trained to agree.
"""

import json
import re

from .. import text as textutil
from .protocol import LABELS

MAX_SLOTS = 32

SYSTEM = """You decide which sentences of a user's message belong in a long-term memory about this user.

Keep a sentence only if it states something durable: a fact about the user, their work, projects, systems or environment; a preference about how they want things done; a decision they made; or a procedure they follow. It must still be true and useful in a future, unrelated conversation.

Do not keep: greetings, thanks, questions, requests for help with the task at hand, the current state of something that will change soon (today's error, a build that is failing right now, what they are doing this minute), or anything that only makes sense inside this conversation.

Labels:
- fact: a durable fact about the user or their world
- preference: how the user wants things done or presented
- decision: a choice the user made that should be remembered
- procedure: steps or a process the user follows

Answer with JSON only, in exactly this form:
{"keep": [{"slot": 0, "label": "fact"}]}
Use only slot numbers that appear in the message. If nothing is durable, answer {"keep": []}."""


def slots(text):
    """Sentence spans for a message, at most MAX_SLOTS per window."""
    spans = textutil.sentences(text)
    return [spans[i:i + MAX_SLOTS] for i in range(0, len(spans), MAX_SLOTS)] or [[]]


def render_user(text, spans):
    return "\n".join(f"[{i}] {' '.join(text[s:e].split())}" for i, (s, e) in enumerate(spans))


def json_schema(n_slots):
    """For backends that accept a JSON schema (response_format / grammars)."""
    return {
        "type": "object",
        "properties": {
            "keep": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "slot": {"type": "integer", "minimum": 0, "maximum": max(0, n_slots - 1)},
                        "label": {"type": "string", "enum": list(LABELS)},
                    },
                    "required": ["slot", "label"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["keep"],
        "additionalProperties": False,
    }


def gbnf(n_slots):
    """A llama.cpp grammar admitting only valid answers for n slots."""
    slot_alts = " | ".join(f'"{i}"' for i in range(max(1, n_slots)))
    label_alts = " | ".join(f'"\\"{label}\\""' for label in LABELS)
    return (
        'root ::= "{" ws "\\"keep\\"" ws ":" ws "[" ws (item (ws "," ws item)*)? ws "]" ws "}"\n'
        'item ::= "{" ws "\\"slot\\"" ws ":" ws slot ws "," ws "\\"label\\"" ws ":" ws label ws "}"\n'
        f"slot ::= {slot_alts}\n"
        f"label ::= {label_alts}\n"
        'ws ::= [ \\t\\n]*\n'
    )


JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def parse_answer(answer, n_slots):
    """{slot: label} from a generative answer. Invalid entries are dropped;
    nothing the model wrote besides slot numbers and labels is kept."""
    if not isinstance(answer, str):
        return {}
    match = JSON_OBJECT.search(answer)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return {}
    kept = {}
    for item in (data.get("keep") or []) if isinstance(data, dict) else []:
        if not isinstance(item, dict):
            continue
        slot, label = item.get("slot"), item.get("label")
        if isinstance(slot, bool) or not isinstance(slot, int):
            continue
        if 0 <= slot < n_slots and label in LABELS and slot not in kept:
            kept[slot] = label
    return kept


def to_spans(text, window, kept):
    """Kept slots -> merged (start, end, label) spans. Adjacent kept slots with
    the same label become one memory, so a statement spread over two sentences
    is stored whole."""
    out = []
    for slot in sorted(kept):
        start, end = window[slot]
        label = kept[slot]
        if out and out[-1][2] == label and slot - 1 in kept and kept[slot - 1] == label \
                and not text[out[-1][1]:start].strip():
            out[-1] = (out[-1][0], end, label)
        else:
            out.append((start, end, label))
    return out
