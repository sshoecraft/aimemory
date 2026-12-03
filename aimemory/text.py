"""Text handling shared by capture, the extractor and its training pipeline.

One splitter, used everywhere text is cut: the chunks the library stores, the
sentence slots the extractor is asked about, and the rows the extractor is
trained on. A second splitter anywhere would train a model on boundaries that
do not exist at run time.

Every function here returns spans -- (start, end) offsets into the original
string -- rather than copies, so what gets stored is always a slice of what the
user actually typed.
"""

import re

# Abbreviations that end in a period without ending a sentence. Kept short on
# purpose: a missed abbreviation splits one sentence in two, which costs a
# little context; a wrong entry glues two sentences together.
ABBREVIATIONS = {
    "e.g", "i.e", "etc", "vs", "mr", "mrs", "ms", "dr", "prof", "sr", "jr",
    "st", "no", "fig", "approx", "cf", "inc", "ltd", "co",
}

# A sentence ends at . ! or ? followed by whitespace and something that can
# start a sentence. A period inside a token (v2.33.2, file.py, 3.14) has no
# whitespace after it and never splits.
END = re.compile(r"[.!?]+[\"')\]]*\s+(?=[A-Z0-9\"'(\[`*#-])")

FENCE = re.compile(r"```.*?(?:```|$)", re.DOTALL)
PARAGRAPH = re.compile(r"\n[ \t]*\n+")
BULLET = re.compile(r"\n(?=[ \t]*(?:[-*+]|\d+[.)])\s)")


def strip_span(text, start, end):
    """Shrink a span to exclude surrounding whitespace."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def blocks(text):
    """Paragraph-level spans. Fenced code blocks are kept whole."""
    spans = []
    position = 0
    pieces = []
    for match in FENCE.finditer(text):
        if match.start() > position:
            pieces.append((position, match.start(), False))
        pieces.append((match.start(), match.end(), True))
        position = match.end()
    if position < len(text):
        pieces.append((position, len(text), False))

    for start, end, is_code in pieces:
        if is_code:
            span = strip_span(text, start, end)
            if span[1] > span[0]:
                spans.append(span)
            continue
        cursor = start
        segment = text[start:end]
        cuts = sorted({m.start() + start for m in PARAGRAPH.finditer(segment)} |
                      {m.start() + start for m in BULLET.finditer(segment)})
        for cut in cuts:
            span = strip_span(text, cursor, cut)
            if span[1] > span[0]:
                spans.append(span)
            cursor = cut
        span = strip_span(text, cursor, end)
        if span[1] > span[0]:
            spans.append(span)
    return spans


def sentence_spans(text, start, end):
    """Sentence spans inside text[start:end], in order, whitespace-trimmed."""
    out = []
    cursor = start
    segment = text[start:end]
    for match in END.finditer(segment):
        stop = start + match.start()
        # The word before the period: skip abbreviations.
        word = re.findall(r"[A-Za-z.]+$", text[cursor:stop])
        if word and word[0].rstrip(".").lower() in ABBREVIATIONS:
            continue
        cut = start + match.end()
        span = strip_span(text, cursor, cut)
        if span[1] > span[0]:
            out.append(span)
        cursor = cut
    span = strip_span(text, cursor, end)
    if span[1] > span[0]:
        out.append(span)
    return out


def sentences(text):
    """Sentence spans over `text`, in order, whitespace-trimmed."""
    out = []
    for start, end in blocks(text):
        if text.startswith("```", start):
            out.append((start, end))
            continue
        out.extend(sentence_spans(text, start, end))
    return out


def lines(text):
    """One span per non-blank line, whitespace-trimmed. Fenced code blocks are
    kept whole.

    Hard-wrapped prose is NOT rejoined. Joining a line to the one above when it
    starts lowercase was tried, and a lowercase start cannot tell a wrapped line
    from a list item: on a live run every section of the form "HEADING / item 67
    added ... / item 68 added ..." became one memory, new each turn, and all
    eight slots of a block were old copies of one section. A wrapped sentence
    stored as two lines loses a little context; a section glued into one row
    defeats storing a repeated line once.
    """
    spans = []
    position = 0
    pieces = []
    for match in FENCE.finditer(text):
        if match.start() > position:
            pieces.append((position, match.start(), False))
        pieces.append((match.start(), match.end(), True))
        position = match.end()
    if position < len(text):
        pieces.append((position, len(text), False))

    for start, end, is_code in pieces:
        if is_code:
            span = strip_span(text, start, end)
            if span[1] > span[0]:
                spans.append(span)
            continue
        cursor = start
        while cursor < end:
            stop = text.find("\n", cursor, end)
            stop = end if stop < 0 else stop
            line = strip_span(text, cursor, stop)
            if line[1] > line[0]:
                spans.append(line)
            cursor = stop + 1
    return spans


def wrap_long(text, start, end, max_chars):
    """Cut one over-long span at whitespace into pieces of at most max_chars."""
    pieces = []
    while end - start > max_chars:
        cut = text.rfind(" ", start, start + max_chars)
        if cut <= start:
            cut = start + max_chars
        span = strip_span(text, start, cut)
        if span[1] > span[0]:
            pieces.append(span)
        start = cut
    span = strip_span(text, start, end)
    if span[1] > span[0]:
        pieces.append(span)
    return pieces


def chunks(text, max_chars=600):
    """Storage chunks: the whole message when it fits, otherwise one chunk per
    line, a line longer than max_chars as its sentences grouped up to
    max_chars.

    A sentence cut out of its message loses the context that made it mean
    anything, so messages are only split when they have to be. When they are,
    the cut follows the message's own lines and never a running character
    count. Grouped by count, one changed line moves every boundary after it,
    and an app that resends mostly the same long message each turn (a generated
    status page) stored every unchanged line again under a new boundary: one
    instruction line was stored 119 times in four and a half hours. Cut at its lines, a line
    that did not change is the same text, and the store keeps it once."""
    whole = strip_span(text, 0, len(text))
    if whole[1] <= whole[0]:
        return []
    if whole[1] - whole[0] <= max_chars:
        return [whole]

    out = []
    for line_start, line_end in lines(text):
        if line_end - line_start <= max_chars:
            out.append((line_start, line_end))
            continue
        if text.startswith("```", line_start):
            out.extend(wrap_long(text, line_start, line_end, max_chars))
            continue
        group = None
        for start, end in sentence_spans(text, line_start, line_end):
            if end - start > max_chars:
                if group:
                    out.append(group)
                    group = None
                out.extend(wrap_long(text, start, end, max_chars))
                continue
            if group is None:
                group = (start, end)
            elif end - group[0] <= max_chars:
                group = (group[0], end)
            else:
                out.append(group)
                group = (start, end)
        if group:
            out.append(group)
    return out


def merge_spans(spans, text, max_gap=2):
    """Join spans separated only by whitespace -- consecutive kept sentences
    become one memory instead of several fragments."""
    merged = []
    for start, end in sorted(spans):
        if merged and not text[merged[-1][1]:start].strip() and start - merged[-1][1] <= max_gap + 64:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


# -- secrets ----------------------------------------------------------------

#: Names a credential goes by, in prose or as a variable.
SECRET_NAMES = (
    r"password|passwd|passcode|passphrase|pwd|pw|contrase[ñn]a|mot de passe|passwort|"
    r"pin(?:[ _-]?code)?|api[ _-]?key|secret[ _-]?key|access[ _-]?key|private[ _-]?key|"
    r"auth[ _-]?token|bearer[ _-]?token|session[ _-]?token|access[ _-]?token|"
    r"refresh[ _-]?token|client[ _-]?secret|credentials?|token|secret")

#: A credential named and then given: "password: hunter2", "the api key is
#: sk-...", "the password for the wiki is tulip7", "db_password = x9!". After
#: ':' or '=' the next word is the value; after is/was/are it must look like
#: one (`assigned`) -- quoted, or holding a digit or a symbol -- so "the
#: password is expired" and "passwords are stored hashed" are prose and kept,
#: and with no connector at all ("I need a password to log in") nothing is
#: assigned. Mentioning the word alone ("rotate the API key monthly") is not a
#: secret.
SECRET_ASSIGN = re.compile(
    r"(?<![^\W_])(?:" + SECRET_NAMES + r")s?"
    r"(?:\s+(?:for|of|on)\s+(?:the\s+|my\s+|our\s+)?[\w.@/-]{1,40}(?:\s+[\w.@/-]{1,40})?)?"
    r"\s*(?P<connector>:|=|\bis\b|\bwas\b|\bare\b|\bes\b|\bera\b|\best\b|\bétait\b|\bist\b|"
    r"\bwar\b)\s*"
    r"(?P<value>\"[^\"\n]{4,}\"|'[^'\n]{4,}'|`[^`\n]{4,}`|[^\s\"'`]{4,})",
    re.I)

TRAILING = ".,;:!?)]}>"


def assigned(match):
    """The (start, end) of a SECRET_ASSIGN match's value if it is one, else
    None. Whether a word is a value is judged without trailing sentence
    punctuation ("expired." is a word); the span returned is the whole word,
    since a password may end in "!" and blanking all but its last character
    would still leak it."""
    value = match.group("value")
    start, end = match.start("value"), match.end("value")
    if value[0] in "\"'`":
        return start, end
    stripped = value.rstrip(TRAILING)
    if len(stripped) < 4:
        return None
    if match.group("connector") in (":", "=") or \
            any(c.isdigit() or not (c.isalnum() or c in "'’") for c in stripped):
        return start, end
    return None


def assignments(text):
    """Value spans of every credential assignment in `text`."""
    spans = [span for m in SECRET_ASSIGN.finditer(text) if (span := assigned(m))]
    spans += [(m.start("value"), m.end("value")) for m in SECRET_ENV.finditer(text)]
    return sorted(spans)

#: An environment-style assignment of a secret-named variable:
#: AWS_SECRET_ACCESS_KEY=..., DB_PASSWORD="...", export GITHUB_TOKEN=...
SECRET_ENV = re.compile(
    r"\b(?:export\s+)?(?P<name>[A-Z][A-Z0-9_]*(?:PASSWORD|PASSWD|SECRET|TOKEN|API_KEY|"
    r"ACCESS_KEY|PRIVATE_KEY|CREDENTIALS?)[A-Z0-9_]*)\s*=\s*(?P<value>\"[^\"\n]*\"|"
    r"'[^'\n]*'|[^\s\"']+)")

# Credential shapes, whoever typed them and whatever surrounds them.
SECRET_SHAPES = [
    ("openai-style key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    ("anthropic key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}")),
    ("aws access key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}")),
    ("slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("private key block",
     re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----(?:.*?-----END [A-Z ]*PRIVATE KEY-----)?",
                re.S)),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    ("bearer header", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{20,}")),
    ("url credentials", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:[^\s/@]+@")),
    # Longer than a git commit id (40 hex digits), which is an address, not a
    # secret, and is said all the time.
    ("long hex", re.compile(r"\b[0-9a-fA-F]{41,}\b")),
]

REDACTED = "[redacted]"


def secret_reason(text):
    """Why `text` must not be stored, or "" if it may be.

    Unconditional and about the value, not who said it: a password the user
    typed is still a password, and durable memory would re-inject it into every
    future prompt that retrieves it.
    """
    text = text or ""
    if assignments(text):
        return "credential assignment"
    for reason, pattern in SECRET_SHAPES:
        if pattern.search(text):
            return reason
    return ""


def redact(text):
    """`text` with every credential value replaced by "[redacted]": the name
    of an assigned credential stays ("password: [redacted]"), a credential
    shape goes whole. For what is kept verbatim but never injected -- the
    event log, a request's query, a tool's arguments and result -- where a
    refused memory's secret would otherwise live on."""
    if not text:
        return text
    out, cursor = [], 0
    for start, end in assignments(text):
        if start < cursor:
            continue
        out.append(text[cursor:start])
        out.append(REDACTED)
        cursor = end
    out.append(text[cursor:])
    out = "".join(out)
    for _, pattern in SECRET_SHAPES:
        out = pattern.sub(REDACTED, out)
    return out


def redact_value(value):
    """`redact` through a JSON-like value: strings anywhere in it."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: redact_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_value(v) for v in value]
    return value


# -- volatile suffixes ----------------------------------------------------------

#: A relative time at the end of a line, as chat logs and status pages print
#: them: "(35 s ago)", "(2 min ago)", "- 3 hours ago", "(just now)". It changes
#: every time the same line is shown, so a line stored with it was a new row
#: on every turn.
RELATIVE_TIME = re.compile(
    r"[ \t]*(?:\(\s*(?:\d+\s*(?:s|secs?|seconds?|m|mins?|minutes?|h|hrs?|hours?|d|days?)"
    r"\.?\s+ago|just now)\s*\)|[-–—][ \t]*\d+\s*(?:s|secs?|seconds?|mins?|minutes?|hrs?|"
    r"hours?|days?)\s+ago)[ \t]*$",
    re.I | re.M)


def strip_relative_times(text):
    """`text` without a relative time at the end of any of its lines."""
    return RELATIVE_TIME.sub("", text or "")


def normalize(text):
    """Casefold and collapse whitespace -- the identity used for dedup."""
    return " ".join((text or "").split()).casefold()
