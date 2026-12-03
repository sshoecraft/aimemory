"""The wire protocol between the library and the extractor daemon.

Newline-delimited JSON over a Unix stream socket, one request and one reply per
line. Stdlib only: both sides import this one module, so a protocol change lands
on both sides in one commit.

    -> {"op": "hello", "protocol": 1}
    <- {"ok": true, "protocol": 1, "backend": "gguf", "model": "...",
        "labels": [...], "labels_version": 1, "remote": false, "device": "cpu"}

    -> {"op": "extract", "text": "..."}
    <- {"ok": true, "spans": [[start, end, "preference"], ...]}

    -> {"op": "status"}
    <- {"ok": true, ...counters...}

    <- {"ok": false, "error": "..."}          on any failure

Spans are character offsets into the text the client sent. The client slices
its own copy -- no text the model produced is ever stored.

The major protocol number is checked on hello. A client refuses a daemon whose
major it does not know rather than misreading its answers.
"""

import json

PROTOCOL = 1

#: The fixed label set, and its version. A model is trained against one version
#: and the daemon refuses a model whose version differs: label ids that mean
#: something else must never load silently.
LABELS = ("fact", "preference", "decision", "procedure")
LABELS_VERSION = 1

MAX_LINE = 4 * 1024 * 1024


class ProtocolError(RuntimeError):
    pass


def encode(message):
    return (json.dumps(message, separators=(",", ":")) + "\n").encode("utf-8")


def decode(line):
    if len(line) > MAX_LINE:
        raise ProtocolError("message too large")
    try:
        message = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise ProtocolError(f"malformed message: {error}") from error
    if not isinstance(message, dict):
        raise ProtocolError("message is not an object")
    return message


def read_line(sock_file):
    line = sock_file.readline(MAX_LINE + 1)
    if not line:
        raise ProtocolError("connection closed")
    return decode(line)


def validate_spans(spans, text_length):
    """Spans from the daemon, checked before anything is sliced with them."""
    out = []
    for item in spans or []:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ProtocolError(f"bad span {item!r}")
        start, end, label = item
        if not (isinstance(start, int) and isinstance(end, int)):
            raise ProtocolError(f"bad span offsets {item!r}")
        if not (0 <= start < end <= text_length):
            raise ProtocolError(f"span {item!r} outside the text")
        if label not in LABELS:
            raise ProtocolError(f"unknown label {label!r}")
        out.append((start, end, label))
    return out
