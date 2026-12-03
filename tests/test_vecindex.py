"""The in-memory vector index (vecindex.py): the same answers as reading every
vector, kept current as memories arrive, leave 'live', or are re-embedded."""

import hashlib

import numpy as np

from aimemory import Store, embed, vecindex
from aimemory.rankers import VectorRanker
from aimemory.store import Cue


class HashEmbedder(embed.Embedder):
    """Deterministic vectors from the text's hash: the same text always gets
    the same vector, different texts nearly orthogonal ones."""

    def __init__(self, name="hash", dim=32):
        self.name = name
        self.dim = dim

    def vector(self, text):
        seed = int.from_bytes(hashlib.sha1(text.encode()).digest()[:8], "little")
        return np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)

    def embed_documents(self, texts):
        return [self.vector(t) for t in texts]

    def embed_query(self, text):
        return self.vector(text)


def brute_force(store, user_id, query, limit, project=None):
    """What VectorRanker did before it held anything: every live vector."""
    sql = ("SELECT m.id, v.vector, v.dim FROM vectors v JOIN memories m ON m.id=v.memory_id "
           "WHERE m.user_id=? AND m.status='live'")
    params = [user_id]
    if project:
        sql += " AND (m.project=? OR m.scope='user')"
        params.append(project)
    rows = store.db.execute(sql, params).fetchall()
    matrix = np.vstack([embed.unpack(r["vector"], r["dim"]) for r in rows])
    order, scores = embed.cosine_ranking(matrix, query)
    return [rows[int(i)]["id"] for i in order[:limit]], [float(s) for s in scores[:limit]]


def ranked(store, user_id, query_text, limit=10, project=None):
    cue = Cue(text=query_text, vector=store.embedder.embed_query(query_text), limit=limit)
    return VectorRanker().rank(store, user_id, cue, project=project)


def test_same_order_and_scores_as_reading_every_vector(tmp_path):
    store = Store(str(tmp_path / "m.db"), embedder=HashEmbedder())
    for i in range(300):
        store.add("u", f"memory number {i} about topic {i % 17}")
        store.add("other", f"someone else's line {i}")
    for text in ("topic 3", "memory number 41", "nothing like it"):
        query = store.embedder.embed_query(text)
        expected_ids, expected_scores = brute_force(store, "u", query, 25)
        got = ranked(store, "u", text, limit=25)
        assert [m.id for m in got] == expected_ids
        assert [m.cosine for m in got] == expected_scores
        assert [m.vec_rank for m in got] == list(range(25))
        assert all(m.user_id == "u" for m in got)
    store.close()


def test_new_memories_are_found_without_a_rebuild(tmp_path):
    store = Store(str(tmp_path / "m.db"), embedder=HashEmbedder())
    for i in range(50):
        store.add("u", f"line {i}")
    ranked(store, "u", "line 3")
    index = vecindex.index_for(store, "u")
    held = index.count
    new_id, _ = store.add("u", "a brand new line about harbors")
    got = ranked(store, "u", "a brand new line about harbors", limit=1)
    assert got[0].id == new_id and got[0].cosine > 0.999
    assert vecindex.index_for(store, "u") is index and index.count == held + 1
    store.close()


def test_a_row_that_leaves_live_is_never_returned_and_is_masked(tmp_path):
    store = Store(str(tmp_path / "m.db"), embedder=HashEmbedder())
    for i in range(40):
        store.add("u", f"line {i}")
    old_id, _ = store.add("u", "the gate code is 4417", key="gate")
    ranked(store, "u", "the gate code is 4417")
    new_id, superseded = store.add("u", "the gate code is 9902", key="gate")
    assert superseded == old_id
    got = ranked(store, "u", "the gate code is 4417", limit=41)
    ids = [m.id for m in got]
    assert old_id not in ids and new_id in ids and len(ids) == 41
    index = vecindex.index_for(store, "u")
    assert old_id not in index.position and index.dead == 1
    # Revoked, from another connection: the held matrix still has it.
    other = Store(store.database, embedder=store.embedder)
    other.set_status("u", new_id, "revoked")
    other.close()
    assert new_id not in [m.id for m in ranked(store, "u", "the gate code is 9902", limit=41)]
    store.close()


def test_rows_of_another_model_are_left_out_and_said_once(tmp_path, capsys):
    path = str(tmp_path / "m.db")
    first = Store(path, embedder=HashEmbedder("model-a"))
    for i in range(10):
        first.add("u", f"old line {i}")
    first.close()
    store = Store(path, embedder=HashEmbedder("model-b"))
    fresh_id, _ = store.add("u", "a line embedded by model b")
    got = ranked(store, "u", "old line 3", limit=20)
    assert [m.id for m in got] == [fresh_id]
    ranked(store, "u", "old line 4", limit=20)
    warning = capsys.readouterr().err
    assert warning.count("another embedding model") == 1 and "10 vectors" in warning
    store.close()


def test_reembed_brings_other_model_rows_back_and_moves_the_generation(tmp_path):
    path = str(tmp_path / "m.db")
    first = Store(path, embedder=HashEmbedder("model-a"))
    ids = [first.add("u", f"old line {i}")[0] for i in range(10)]
    first.close()
    store = Store(path, embedder=HashEmbedder("model-b"))
    assert ranked(store, "u", "old line 3") == []
    generation = store.vector_generation()
    assert store.reembed() == 10
    assert store.vector_generation() > generation
    got = ranked(store, "u", "old line 3", limit=1)
    assert got[0].id == ids[3] and got[0].cosine > 0.999
    assert store.reembed() == 0          # nothing left to re-embed
    assert store.reembed(everything=True) == 10
    store.close()


def test_reembed_gives_a_vector_to_rows_written_without_one(tmp_path):
    path = str(tmp_path / "m.db")
    bare = Store(path)
    memory_id, _ = bare.add("u", "written while no embedder was available")
    bare.close()
    store = Store(path, embedder=HashEmbedder())
    assert store.reembed(user_id="u") == 1
    assert ranked(store, "u", "written while no embedder was available")[0].id == memory_id
    store.close()


def test_project_filter_matches_the_old_query(tmp_path):
    store = Store(str(tmp_path / "m.db"), embedder=HashEmbedder())
    for i in range(60):
        store.add("u", f"line {i}", project=("alpha", "beta", "")[i % 3],
                  scope="user" if i % 5 == 0 else "project")
    query = store.embedder.embed_query("line 7")
    expected, _ = brute_force(store, "u", query, 15, project="alpha")
    assert [m.id for m in ranked(store, "u", "line 7", limit=15, project="alpha")] == expected
    expected, _ = brute_force(store, "u", query, 15, project="nowhere")
    assert [m.id for m in ranked(store, "u", "line 7", limit=15, project="nowhere")] == expected
    store.close()


def test_in_memory_stores_do_not_share_an_index():
    one = Store(":memory:", embedder=HashEmbedder())
    two = Store(":memory:", embedder=HashEmbedder())
    a, _ = one.add("u", "only in the first store")
    b, _ = two.add("u", "only in the second store")
    assert [m.id for m in ranked(one, "u", "only in the second store")] == [a]
    assert [m.id for m in ranked(two, "u", "only in the first store")] == [b]
    one.close()
    two.close()


def test_closing_a_store_drops_its_index(tmp_path):
    store = Store(str(tmp_path / "m.db"), embedder=HashEmbedder())
    store.add("u", "a line")
    ranked(store, "u", "a line")
    key = (str(tmp_path / "m.db"), "u", "hash")
    assert key in vecindex.INDEX.indexes
    store.close()
    assert key not in vecindex.INDEX.indexes
