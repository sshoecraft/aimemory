"""Long messages against the keyword index: bounded cost, the rarest terms.

An FTS query ORs its terms. Searched with every distinct word of a long
message, its cost grows with the message (361 ms for 1,500 words against 10k
memories, tests/audit/fts_long.py); only the rarest 32 are searched now
(6.5 ms). And it scores every memory holding any of them, so common words
are left out once together they are held by too many memories
(tests/audit/fts_common.py)."""

import random
import time

from aimemory import Cue, Store, rankers
from aimemory.rankers import MAX_QUERY_TERMS, Fts5Ranker, searchable
from aimemory.store import keywords

COMMON = ["status", "report", "update", "meeting", "project", "team", "review", "plan",
          "deploy", "service", "change", "issue", "ticket", "build", "release", "branch"]


def filled(db_path, n=3000, seed=0):
    rng = random.Random(seed)
    store = Store(db_path)
    for i in range(n):
        words = rng.sample(COMMON, 6) + [f"word{rng.randrange(4000)}" for _ in range(6)]
        store.add("u", " ".join(words) + f" item{i}.", kind="fact")
    return store, rng


def test_keywords_are_unicode_words_once_each():
    assert keywords("Café menus: café, CAFÉ and the cafe's crème brûlée") == \
        ["café", "menus", "cafe", "crème", "brûlée"]
    assert keywords("user_id=42 INC-48213") == ["user", "inc", "48213"]


def test_a_long_message_searches_only_its_rarest_terms(db_path):
    store, rng = filled(db_path)
    message = " ".join(rng.choice(COMMON) if rng.random() < 0.6 else f"word{rng.randrange(4000)}"
                       for _ in range(1500)) + " item1234"
    terms = keywords(message)
    assert len(terms) > MAX_QUERY_TERMS
    kept = searchable(store, "u", terms)
    assert len(kept) == MAX_QUERY_TERMS
    assert "item1234" in kept                      # held by one memory: the rarest
    assert not set(kept) & set(COMMON)             # held by thousands: never kept
    start = time.perf_counter()
    found = Fts5Ranker().rank(store, "u", Cue(text=message, limit=40))
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"{elapsed:.2f} s"
    assert found and all(set(keywords(m.text)) & set(kept) for m in found)


def test_a_short_message_searches_every_term(db_path):
    store, _ = filled(db_path, n=200)
    message = "deploy the release branch for item7"
    assert len(keywords(message)) <= MAX_QUERY_TERMS
    assert searchable(store, "u", keywords(message)) == keywords(message)
    found = Fts5Ranker().rank(store, "u", Cue(text=message, limit=40))
    assert found and any("item7." in m.text for m in found)


def test_common_words_are_left_out_once_they_cost_too_much(db_path, monkeypatch):
    store, _ = filled(db_path, n=3000)
    message = "deploy the release branch for item7"
    # Each common word is in about 1,100 of the 3,000 memories; item7 in one.
    assert searchable(store, "u", keywords(message)) == keywords(message)
    monkeypatch.setattr(rankers, "MAX_POSTINGS", 1500)
    kept = searchable(store, "u", keywords(message))
    assert "item7" in kept and len(kept) == 2       # the rarest, plus one common word
    assert kept == [w for w in keywords(message) if w in kept]      # message order
    found = Fts5Ranker().rank(store, "u", Cue(text=message, limit=40))
    assert any("item7." in m.text for m in found)
    monkeypatch.setattr(rankers, "MAX_POSTINGS", 10)
    assert searchable(store, "u", keywords(message)) == ["item7"]


def page(rows, news):
    """A generated status page: standing lines plus this turn's news lines."""
    standing = [f"Standing rule {i}: keep the inventory under {i * 10} items and report "
                f"anything unusual to the quartermaster at once." for i in range(rows)]
    return "\n".join(standing[:rows // 2] + news + standing[rows // 2:])


def test_a_short_message_is_searched_as_it_is(plain):
    from aimemory.recall import query_text
    message = "Which branch do we release from?"
    assert query_text(plain.store, plain.identity, message) == message


def test_a_long_page_is_searched_by_what_changed_on_it(plain):
    from aimemory.recall import query_text
    first = page(40, ["News: the north gate opened at dawn."])
    plain.ingest([("user", first)])
    second = page(40, ["News: a courier from Dunmore asks for the harbor master."])
    query = query_text(plain.store, plain.identity, second)
    assert query == "News: a courier from Dunmore asks for the harbor master."


def test_a_long_message_with_nothing_new_is_searched_from_the_top(plain):
    from aimemory.recall import QUERY_WINDOW_CHARS, query_text
    text = page(60, [])
    plain.ingest([("user", text)])
    query = query_text(plain.store, plain.identity, text)
    assert query and text.startswith(query.splitlines()[0])
    assert len(query) <= QUERY_WINDOW_CHARS


def test_conversation_begin_searches_a_long_page_by_its_news(plain):
    first = page(40, ["News: the north gate opened at dawn."])
    plain.ingest([("user", first)])
    conv = plain.conversation()
    turn = conv.begin([{"role": "user", "content": page(
        40, ["News: a courier from Dunmore asks for the harbor master."])}])
    query = plain.store.db.execute("SELECT query FROM requests WHERE request_id=?",
                                   (turn.request_id,)).fetchone()["query"]
    assert query == "News: a courier from Dunmore asks for the harbor master."
