"""LoCoMo and LongMemEval, loaded into one shape.

    Identity    one store's worth of history: turns, and the questions asked of it
    Turn        id, speaker, text, session number, when it was said (epoch)
    Question    id, text, gold answer, evidence turn ids, category, flags

LoCoMo (snap-research/locomo, locomo10.json): ten long two-person
conversations, each an identity. Evidence is the dialogue turns (`dia_id`)
needed to answer. Category 5 questions are adversarial (no answer in the
conversation).

LongMemEval (xiaowu0162/longmemeval-cleaned, longmemeval_s_cleaned.json): each
question has its OWN haystack of sessions, so each question is an identity of
one question. It cannot test learning per identity; it tests that weights
learned elsewhere do not make retrieval worse, and static retrieval. Evidence
is the user turns marked `has_answer`. aimemory stores user turns only, so a
question whose evidence is only in assistant turns is unanswerable by design
and reported apart; `_abs` questions are abstentions (the right block is empty).
"""

import datetime
import hashlib
import json
import os
import re
import urllib.request

LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
LONGMEMEVAL_URL = ("https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/"
                   "resolve/main/longmemeval_s_cleaned.json")

EVIDENCE_ID = re.compile(r"D\d+:\d+")


def bench_dir():
    path = os.environ.get("AIMEM_BENCH_DIR") or os.path.expanduser("~/.cache/aimemory/bench")
    os.makedirs(path, exist_ok=True)
    return path


def fetch(url, path):
    if not os.path.exists(path):
        print(f"  downloading {url} -> {path}", flush=True)
        partial = path + ".part"
        urllib.request.urlretrieve(url, partial)
        os.replace(partial, path)
    return path


def file_sha(path):
    digest = hashlib.sha1()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


class Turn:
    __slots__ = ("id", "speaker", "text", "session", "at", "role")

    def __init__(self, id, speaker, text, session, at, role="user"):
        self.id = id
        self.speaker = speaker
        self.text = text
        self.session = session
        self.at = at
        self.role = role

    def stored_text(self):
        """What capture would store: the turn as said, with its speaker."""
        return f"{self.speaker}: {self.text}" if self.speaker else self.text


class Question:
    __slots__ = ("id", "identity", "text", "answer", "evidence", "category", "abstain",
                 "unanswerable", "raw_evidence")

    def __init__(self, id, identity, text, answer, evidence, category, abstain=False,
                 unanswerable=False, raw_evidence=None):
        self.id = id
        self.identity = identity
        self.text = text
        self.answer = answer
        self.evidence = frozenset(evidence)
        self.category = category
        self.abstain = abstain
        self.unanswerable = unanswerable
        self.raw_evidence = raw_evidence


class Identity:
    def __init__(self, name, turns, questions, dataset, sha):
        self.name = name
        self.turns = turns
        self.questions = questions
        self.dataset = dataset
        self.sha = sha

    def __repr__(self):
        return f"<Identity {self.dataset}/{self.name} {len(self.turns)} turns " \
               f"{len(self.questions)} questions>"


LOCOMO_FORMATS = ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %b, %Y", "%I:%M %p on %d %B %Y")


def locomo_time(text):
    text = (text or "").strip()
    for fmt in LOCOMO_FORMATS:
        try:
            return datetime.datetime.strptime(text, fmt).timestamp()
        except ValueError:
            continue
    return None


def session_number(key):
    match = re.fullmatch(r"session_(\d+)", key)
    return int(match.group(1)) if match else None


def load_locomo(path=None, legacy=False):
    """Ten identities. `legacy` reproduces tools/benchmark.py exactly:
    sessions in string order (session_10 before session_2) and evidence ids
    taken as written (a malformed "D8:6; D9:17" stays one id that matches
    nothing). Otherwise sessions are in numeric order, each turn carries its
    session's date (spaced a second apart within the session), and evidence
    ids are every D<n>:<m> in the field."""
    path = path or os.path.join(bench_dir(), "locomo10.json")
    fetch(LOCOMO_URL, path)
    sha = file_sha(path)
    with open(path) as handle:
        data = json.load(handle)
    identities = []
    for sample in data:
        name = sample["sample_id"]
        conversation = sample["conversation"]
        keys = [k for k in conversation if session_number(k) is not None
                and isinstance(conversation[k], list)]
        keys = sorted(keys) if legacy else sorted(keys, key=session_number)
        turns = []
        for key in keys:
            number = session_number(key)
            base = locomo_time(conversation.get(f"{key}_date_time"))
            for index, turn in enumerate(conversation[key]):
                text = (turn.get("text") or "").strip()
                if not text:
                    continue
                at = None if (legacy or base is None) else base + index
                turns.append(Turn(turn["dia_id"], turn.get("speaker", ""), text, number, at))
        questions = []
        for index, qa in enumerate(sample["qa"]):
            raw = list(qa.get("evidence") or [])
            if legacy:
                evidence = set(raw)
            else:
                evidence = {m for item in raw for m in EVIDENCE_ID.findall(item)}
            answer = qa.get("answer")
            if answer is None:
                answer = qa.get("adversarial_answer")
            questions.append(Question(
                f"{name}:{index}", name, qa["question"],
                None if answer is None else str(answer), evidence, qa.get("category"),
                raw_evidence=raw))
        identities.append(Identity(name, turns, questions, "locomo", sha))
    return identities


def load_longmemeval(path=None, limit=None):
    """One identity per question, user turns only."""
    path = path or os.path.join(bench_dir(), "longmemeval_s_cleaned.json")
    fetch(LONGMEMEVAL_URL, path)
    sha = file_sha(path)
    with open(path) as handle:
        data = json.load(handle)
    identities = []
    for entry in data[:limit] if limit else data:
        qid = str(entry["question_id"])
        turns = []
        evidence_user = set()
        evidence_any = False
        dates = entry.get("haystack_dates") or []
        sessions = entry.get("haystack_sessions") or []
        session_ids = entry.get("haystack_session_ids") or []
        for s_index, session in enumerate(sessions):
            sid = session_ids[s_index] if s_index < len(session_ids) else str(s_index)
            at = longmemeval_time(dates[s_index]) if s_index < len(dates) else None
            for t_index, turn in enumerate(session):
                text = (turn.get("content") or "").strip()
                if turn.get("has_answer"):
                    evidence_any = True
                if turn.get("role") != "user" or not text:
                    continue
                turn_id = f"{sid}:{t_index}"
                turns.append(Turn(turn_id, "", text, s_index,
                                  None if at is None else at + t_index))
                if turn.get("has_answer"):
                    evidence_user.add(turn_id)
        abstain = qid.endswith("_abs")
        question = Question(qid, qid, entry["question"], str(entry.get("answer", "")),
                            evidence_user, entry.get("question_type"), abstain=abstain,
                            unanswerable=(not abstain and evidence_any and not evidence_user))
        identities.append(Identity(qid, turns, [question], "longmemeval", sha))
    return identities


def longmemeval_time(text):
    """'2023/05/20 (Sat) 02:21' -> epoch."""
    match = re.match(r"(\d{4})/(\d{2})/(\d{2})\D+(\d{2}):(\d{2})", text or "")
    if not match:
        return None
    y, mo, d, h, mi = (int(g) for g in match.groups())
    return datetime.datetime(y, mo, d, h, mi).timestamp()


__all__ = ["load_locomo", "load_longmemeval", "Identity", "Turn", "Question", "bench_dir"]
