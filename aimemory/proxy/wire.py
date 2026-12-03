"""Wire-format surgery for the proxy.

The proxy edits requests in flight, so the guiding rule here is minimum blast
radius: touch message content and nothing else. A full normalize/denormalize
round-trip through an internal shape would be tidier to write and would
silently drop every field the internal shape does not model -- cache_control,
tool definitions, thinking blocks, metadata, whatever the provider adds next
month. Everything in this module therefore operates on the caller's own body
dict and leaves unrecognized keys strictly alone.

Two wire formats are supported. They differ in exactly two places that matter:

    system prompt   openai: messages[0] with role='system'
                    anthropic: top-level body['system'], str or block list

    content shape   both: str, or a list of typed blocks. The block types
                    differ (openai has image_url, anthropic has tool_result)
                    but both spell text blocks {'type': 'text', 'text': ...},
                    which is the only type this module needs to write into.
"""

import json
import re
import secrets

OPENAI = "openai"
ANTHROPIC = "anthropic"

# Paired markers wrapping every injected block, and the only reason the strip
# below can find its own work.
#
# The strip is a RETRY GUARD and nothing more. It was originally an accumulation
# control -- the design assumed injected blocks stayed in the conversation and
# had to be removed before the next inject. They do not: a proxy edits the
# request on its way upstream, the client never sees that edit, and next turn it
# resends its own untouched transcript. On real traffic there is never a block
# to remove. What remains is worth keeping: a replayed or retried request must
# not end up carrying two blocks.
#
# The nonce is what makes the marker ours. Without it the marker is plain text
# anyone can type, and a user who writes "<!-- aimem:begin -->" into their own
# prompt -- which happens the moment they ask a model about aimemory itself --
# gets everything up to the next marker silently deleted from their message.
# One process-lifetime random value fixes that: only blocks this proxy wrote
# match. It deliberately does not survive a restart, because a block from an
# earlier run cannot reach us anyway.
NONCE = secrets.token_hex(8)
BEGIN = f"<!-- aimem:begin {NONCE} -->"
END = f"<!-- aimem:end {NONCE} -->"

# Up to two leading newlines are eaten with the block so that strip(attach(x))
# returns x byte-for-byte rather than leaving the separator behind.
BLOCK_RE = re.compile(r"\n{0,2}" + re.escape(BEGIN) + r".*?" + re.escape(END), re.DOTALL)


def wrap(text):
    """Wrap a rendered memory block in the sentinel pair."""
    return f"{BEGIN}\n{text}\n{END}"


def strip_text(text):
    """Remove every injected block from a string."""
    if not isinstance(text, str) or BEGIN not in text:
        return text
    return BLOCK_RE.sub("", text)


def strip_content(content):
    """Remove injected blocks from a content field of either shape."""
    if isinstance(content, str):
        return strip_text(content)

    if not isinstance(content, list):
        return content

    cleaned = []
    for block in content:
        if isinstance(block, dict) and isinstance(block.get("text"), str):
            if BEGIN in block["text"]:
                stripped = strip_text(block["text"])
                # A block that existed only to carry an injection goes away
                # entirely rather than lingering as an empty text block.
                if not stripped.strip():
                    continue
                block = dict(block, text=stripped)
        cleaned.append(block)
    return cleaned


def strip_messages(messages):
    """Return a copy of `messages` with every injected block removed.

    Runs across all messages, not just the last one. Retries, agentic tool
    loops and clients that replay history can each put a block somewhere other
    than where it was written, and a whole-list strip is what makes the
    transform idempotent.
    """
    if not isinstance(messages, list):
        return messages

    out = []
    for message in messages:
        if not isinstance(message, dict):
            out.append(message)
            continue
        content = message.get("content")
        cleaned = strip_content(content)
        out.append(dict(message, content=cleaned) if cleaned is not content else message)
    return out


def block_text(content):
    """Plain text of a content field, for querying and for extraction."""
    if isinstance(content, str):
        return content

    if not isinstance(content, list):
        return ""

    parts = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            text = block.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "\n".join(parts)


def last_user_index(messages):
    """Index of the last user message, or -1."""
    if not isinstance(messages, list):
        return -1
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, dict) and message.get("role") == "user":
            return index
    return -1


def last_user_text(messages):
    index = last_user_index(messages)
    return block_text(messages[index].get("content")) if index >= 0 else ""


def recent_user_texts(messages, limit):
    """The last `limit` user messages, oldest first, non-empty only.

    Assistant turns are not merely skipped here, they are never collected --
    what this returns is the entire input to the writer. The window exists so a
    statement spread over several messages resolves ("I'm switching the index."
    / "B-tree, on (user_id, status)."); the last entry is the anchor and the
    earlier ones are context. `Writer.verify` is what stops the older messages
    being re-extracted on every subsequent turn.
    """
    found = []
    for message in reversed(messages or []):
        if len(found) >= limit:
            break
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if is_tool_result_turn(content):
            continue
        text = block_text(content).strip()
        if text:
            found.append(text)
    return list(reversed(found))


def is_tool_result_turn(content):
    """True when a user turn carries only tool results.

    Such a turn has no natural language to attach to, and injecting a memory
    block between a tool_use and its tool_result is a protocol error on the
    Anthropic side.
    """
    if not isinstance(content, list) or not content:
        return False
    return all(
        isinstance(block, dict) and block.get("type") == "tool_result"
        for block in content
    )


def in_tool_loop(messages, index):
    """True when, after the user message at `index`, the transcript has
    moved into a tool loop: an assistant message with OpenAI `tool_calls`,
    or a `tool` message. The turn's first request already carried a block;
    attaching another now puts it into an old user message, which changes
    the prefix the model has cached and repeats what it was already shown."""
    for message in (messages or [])[index + 1:]:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "tool":
            return True
        if message.get("role") == "assistant" and message.get("tool_calls"):
            return True
    return False


def attach_block(messages, text):
    """Append a wrapped memory block to the last user message.

    Returns (messages, attached). `messages` is a new list when something was
    attached and the original object otherwise. The system prompt is never a
    candidate -- keeping it byte-stable is the whole reason injection lands
    here instead.
    """
    index = last_user_index(messages)
    if index < 0 or not text:
        return messages, False

    content = messages[index].get("content")
    if is_tool_result_turn(content):
        return messages, False

    payload = wrap(text)

    if isinstance(content, str):
        updated = f"{content}\n\n{payload}"
    elif isinstance(content, list):
        updated = list(content)
        target = -1
        for position in range(len(updated) - 1, -1, -1):
            block = updated[position]
            if isinstance(block, dict) and block.get("type") == "text":
                target = position
                break
        if target >= 0:
            block = updated[target]
            updated[target] = dict(block, text=f"{block.get('text', '')}\n\n{payload}")
        else:
            # Content with no text block at all (images only, say). A trailing
            # text block is valid in both formats.
            updated.append({"type": "text", "text": payload})
    else:
        return messages, False

    messages = list(messages)
    messages[index] = dict(messages[index], content=updated)
    return messages, True


def assistant_text(body, flavor):
    """Assistant reply text from a non-streaming response body."""
    if not isinstance(body, dict):
        return ""

    if flavor == ANTHROPIC:
        return block_text(body.get("content"))

    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    return block_text(message.get("content")) if isinstance(message, dict) else ""


def decode_arguments(raw):
    """A tool call's arguments as a structure: JSON text decoded, a structure
    kept, anything unreadable wrapped so its words still count."""
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            return json.loads(raw)
        except ValueError:
            return {"raw": raw}
    return None


def reply_tool_arguments(body, flavor):
    """Decoded arguments of every tool call in a non-streaming reply. Read for
    which injected memories the reply used, then discarded."""
    out = []
    if not isinstance(body, dict):
        return out
    if flavor == ANTHROPIC:
        for block in body.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                out.append(decode_arguments(block.get("input")))
    else:
        choices = body.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            for call in (message.get("tool_calls") or []) if isinstance(message, dict) else []:
                function = call.get("function") if isinstance(call, dict) else None
                if isinstance(function, dict):
                    out.append(decode_arguments(function.get("arguments")))
    return [args for args in out if args]


def reply_tool_arguments_from_sse(buffer, flavor):
    """The same from a stream: Anthropic's `input_json_delta` pieces per tool
    block, OpenAI's `delta.tool_calls[i].function.arguments` pieces per index,
    each concatenated and decoded."""
    pieces = {}
    for event in sse_events(buffer):
        if not isinstance(event, dict):
            continue
        if flavor == ANTHROPIC:
            kind = event.get("type")
            if kind == "content_block_start" and \
                    (event.get("content_block") or {}).get("type") == "tool_use":
                pieces[event.get("index")] = []
            elif kind == "content_block_delta" and event.get("index") in pieces:
                delta = event.get("delta") or {}
                if delta.get("type") == "input_json_delta":
                    pieces[event["index"]].append(delta.get("partial_json") or "")
            continue
        for choice in event.get("choices") or []:
            delta = choice.get("delta") if isinstance(choice, dict) else None
            for call in (delta.get("tool_calls") or []) if isinstance(delta, dict) else []:
                if not isinstance(call, dict):
                    continue
                function = call.get("function") or {}
                pieces.setdefault(call.get("index", 0), []).append(
                    function.get("arguments") or "")
    return [args for args in (decode_arguments("".join(p)) for p in pieces.values()) if args]


def stop_reason(body, flavor):
    """Why generation ended, or "" if the response does not say.

    Only used to explain an EMPTY reply. A model that spends its whole budget
    on hidden reasoning returns `content: null` with `finish_reason: "length"`,
    which is indistinguishable from "the model had nothing to say" unless this
    is read -- and the two call for opposite responses from an operator.
    """
    if not isinstance(body, dict):
        return ""

    if flavor == ANTHROPIC:
        return body.get("stop_reason") or ""

    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    return first.get("finish_reason") or ""


def stop_reason_from_sse(buffer, flavor):
    """The last stop reason announced in a stream, or ""."""
    reason = ""
    for event in sse_events(buffer):
        if not isinstance(event, dict):
            continue
        if flavor == ANTHROPIC:
            if event.get("type") == "message_delta":
                delta = event.get("delta")
                if isinstance(delta, dict) and delta.get("stop_reason"):
                    reason = delta["stop_reason"]
            continue
        found = stop_reason(event, flavor)
        if found:
            reason = found
    return reason


def sse_events(buffer):
    """Yield parsed `data:` payloads from an SSE byte buffer.

    Tolerant by design: a truncated or malformed tail must not lose the events
    that already arrived, because this runs on a response the client has
    already received in full.
    """
    try:
        text = buffer.decode("utf-8", errors="replace")
    except Exception:
        return

    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            yield json.loads(payload)
        except ValueError:
            continue


def assistant_text_from_sse(buffer, flavor):
    """Reassemble assistant text from a streamed response.

    openai:    choices[0].delta.content
    anthropic: content_block_delta.delta.text
    """
    parts = []

    for event in sse_events(buffer):
        if not isinstance(event, dict):
            continue

        if flavor == ANTHROPIC:
            if event.get("type") != "content_block_delta":
                continue
            delta = event.get("delta")
            # thinking_delta and input_json_delta also arrive here; only
            # text_delta is the assistant's prose.
            if isinstance(delta, dict) and delta.get("type") == "text_delta":
                text = delta.get("text")
                if isinstance(text, str):
                    parts.append(text)
            continue

        choices = event.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
        if isinstance(delta, dict):
            text = delta.get("content")
            if isinstance(text, str):
                parts.append(text)

    return "".join(parts)


def system_text(body, flavor, messages):
    """The system prompt's text, for deriving a stable episode id."""
    if flavor == ANTHROPIC:
        system = body.get("system")
        if isinstance(system, str):
            return system
        return block_text(system) if isinstance(system, list) else ""
    for message in messages or []:
        if isinstance(message, dict) and message.get("role") == "system":
            return block_text(message.get("content"))
    return ""


def request_text(body, flavor, messages):
    """Everything the request shows the model -- the system prompt and the text
    of every message, whoever wrote it. What recall must not repeat."""
    parts = []
    if flavor == ANTHROPIC:
        parts.append(system_text(body, flavor, messages))
    for message in messages or []:
        if isinstance(message, dict):
            parts.append(block_text(message.get("content")))
    return "\n".join(part for part in parts if part)


def user_texts(messages):
    """(index, text) for every user message that carries prose, in order.

    Tool-result turns are skipped: they are environment output, recorded as
    tool events, never captured as the user's words.
    """
    out = []
    for index, message in enumerate(messages or []):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if is_tool_result_turn(content):
            continue
        text = block_text(content).strip()
        if text:
            out.append((index, text))
    return out


def tool_results(messages, flavor):
    """Every tool call in the transcript that has a result.

    Returns dicts: call_id, name, arguments, result, is_error. OpenAI pairs an
    assistant `tool_calls` entry with a `role: tool` message; Anthropic pairs a
    `tool_use` block with a `tool_result` block. Only Anthropic says whether a
    result was an error; for OpenAI `is_error` is None -- never guessed from
    the text.
    """
    calls = {}
    results = []
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if role == "assistant":
            for call in message.get("tool_calls") or []:
                if isinstance(call, dict) and call.get("id"):
                    function = call.get("function") or {}
                    arguments = function.get("arguments")
                    if isinstance(arguments, str):
                        try:
                            arguments = json.loads(arguments) if arguments.strip() else {}
                        except ValueError:
                            arguments = {"raw": arguments}
                    calls[call["id"]] = (function.get("name") or "", arguments or {})
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_use" \
                            and block.get("id"):
                        calls[block["id"]] = (block.get("name") or "", block.get("input") or {})
        elif role == "tool" and message.get("tool_call_id"):
            call_id = message["tool_call_id"]
            name, arguments = calls.get(call_id, (message.get("name") or "", {}))
            results.append({"call_id": call_id, "name": name, "arguments": arguments,
                            "result": block_text(content), "is_error": None})
        elif role == "user" and isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result" \
                        and block.get("tool_use_id"):
                    call_id = block["tool_use_id"]
                    name, arguments = calls.get(call_id, ("", {}))
                    inner = block.get("content")
                    text = inner if isinstance(inner, str) else block_text(inner)
                    error = block.get("is_error")
                    results.append({"call_id": call_id, "name": name, "arguments": arguments,
                                    "result": text, "is_error": True if error is True else
                                    (False if error is False else None)})
    return results
