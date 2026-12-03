"""One tokenizer and per-identity term statistics.

Two readers need to agree on what a "word" is: the reranker's query/memory
overlap features (`features.py`) and the detector that reads a reply for which
injected memories it used (`used.py`). Each tokenizing its own way would let
the learner train on overlaps the detector never saw, so both call `tokens()`
here.

A token is casefolded. A compound that a person types as one thing --
`release/next`, `02:00`, `v2.33.2`, `INC-48213`, `user_id` -- is kept whole AND
split into its parts, so an exact identifier matches exactly and its pieces
still match prose. Plurals are stripped lightly and number words become digits
("three" and "3" are the same answer). The same function runs on both sides of
every comparison, so its crudeness costs nothing in consistency.

`TermStats` keeps document frequencies over one identity's live memories, for
IDF weights: a token most memories contain says nothing about which one was
used. Built once per process from the database, then extended as rows with
higher ids appear; a superseded or revoked row is not subtracted (the weights
are approximate by design and rebuilt when the store has grown by half).
"""

import functools
import math
import re
import threading

#: Words that carry no information about which memory a text is about.
STOP = frozenset("""
a about above after again against all also am an and any are aren as at be because been
before being below between both but by can cannot could couldn did didn do does doesn doing
don down during each else even ever every few for from further get gets getting got had hadn
has hasn have haven having he her here hers herself him himself his how i if in into is isn
it its itself just let lets like ll made make many may me might more most much must my
myself need no nor not now of off oh ok okay on once one only or other our ours ourselves out
over own please re really s same say said says shall she should shouldn so some such t than
thank thanks that the their theirs them themselves then there these they this those though
through to too under until up upon us ve very was wasn way we well were weren what when
where which while who whom why will with won would wouldn yeah yes yet you your yours
yourself yourselves tell told know think remember thing things going go goes went gone
really actually maybe sure good great nice lot lots kind sort pretty quite still
""".split())

NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
    "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15", "sixteen": "16",
    "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80",
    "ninety": "90", "hundred": "100", "thousand": "1000",
}

#: A token, with the joiners that make a compound one thing: v2.33.2, 02:00,
#: release/next, INC-48213, user_id. A trailing joiner is not part of it.
TOKEN = re.compile(r"\w+(?:[./:\-_'’]\w+)*", re.UNICODE)
PARTS = re.compile(r"[^\W_]+", re.UNICODE)


def stem(word):
    """Light plural strip. Consistent rather than correct: both sides of every
    comparison go through it."""
    if len(word) <= 3 or not word.isalpha():
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "shes", "ches", "xes", "zes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


@functools.lru_cache(maxsize=1 << 17)
def normal(word):
    """A word's comparable form. Cached: the read path tokenizes forty
    candidate texts per request, and the same words recur across them."""
    word = word.casefold().replace("’", "'")
    if word.endswith("'s"):
        word = word[:-2]
    word = NUMBER_WORDS.get(word, word)
    return stem(word)


def tokens(text):
    """Every token of `text`, in order: each compound whole, then its parts.
    Stop words are kept here; callers that want content words use `content()`."""
    out = []
    for match in TOKEN.finditer(text or ""):
        raw = match.group(0)
        parts = PARTS.findall(raw)
        if len(parts) > 1:
            out.append(raw.casefold().replace("’", "'"))
            out.extend(normal(part) for part in parts)
        else:
            out.append(normal(raw))
    return out


def content(text):
    """The set of content tokens: stop words and one-letter tokens removed
    (digits are kept whatever their length: '7' is an answer)."""
    return {t for t in tokens(text)
            if t not in STOP and (len(t) > 1 or t.isdigit())}


class TermStats:
    """Document frequencies over one identity's live memories."""

    def __init__(self):
        self.df = {}
        self.docs = 0
        self.last_id = 0
        self.built_at_docs = 0
        self.lock = threading.Lock()

    def add_text(self, text):
        for term in content(text):
            self.df[term] = self.df.get(term, 0) + 1
        self.docs += 1

    def refresh(self, db, user_id):
        """Take in live rows newer than the last one seen. Rebuild from scratch
        once the store has grown by half since the last build, so supersessions
        and revocations stop counting eventually."""
        with self.lock:
            if self.built_at_docs and self.docs > 1.5 * self.built_at_docs + 100:
                self.df, self.docs, self.last_id = {}, 0, 0
            rows = db.execute(
                "SELECT id, text FROM memories WHERE user_id=? AND status='live' AND id>? "
                "ORDER BY id", (user_id, self.last_id)).fetchall()
            for row in rows:
                self.add_text(row["text"])
                self.last_id = max(self.last_id, row["id"])
            if not self.built_at_docs or self.docs > 1.5 * self.built_at_docs + 100:
                self.built_at_docs = self.docs

    def idf(self, term):
        """Smoothed inverse document frequency. An unseen term is as rare as
        a term in one document."""
        df = self.df.get(term, 0)
        return math.log((self.docs + 1.0) / (df + 0.5))

    def max_idf(self):
        return math.log((self.docs + 1.0) / 0.5)

    def distinctive(self, text, min_ratio=0.35):
        """Content tokens of `text` rare enough in this store to identify it.

        A token is distinctive when its IDF is at least `min_ratio` of the
        largest possible IDF -- in a store of 600 rows, roughly a token in
        fewer than about 60 of them. A store too small for frequencies to mean
        anything (under 30 rows) falls back to the shape of the token: long, a
        digit, or written with a capital mid-sentence.
        """
        terms = content(text)
        if self.docs < 30:
            capitals = {normal(w) for w in re.findall(r"(?<=\w[ ,;:])([A-Z][a-z]+)", text or "")}
            return {t for t in terms if len(t) >= 5 or any(c.isdigit() for c in t)
                    or t in capitals}
        floor = min_ratio * self.max_idf()
        return {t for t in terms if self.idf(t) >= floor}


class TermIndex:
    """Process-wide `TermStats` per (database file, identity)."""

    def __init__(self):
        self.stats = {}
        self.lock = threading.Lock()

    def get(self, store, user_id):
        key = (store.database, user_id)
        with self.lock:
            stats = self.stats.get(key)
            if stats is None:
                stats = self.stats[key] = TermStats()
        stats.refresh(store.db, user_id)
        return stats

    def forget(self, store, user_id=None):
        with self.lock:
            for key in [k for k in self.stats
                        if k[0] == store.database and (user_id is None or k[1] == user_id)]:
                del self.stats[key]


INDEX = TermIndex()


def stats_for(store, user_id):
    return INDEX.get(store, user_id)


__all__ = ["tokens", "content", "stem", "TermStats", "stats_for", "STOP"]
