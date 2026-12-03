"""Outcomes and the record they join: what an episode logs, what an outcome
does (and no longer does), decay, and the old counting stage's leftovers."""

import sqlite3

from aimemory import MemorySystem
from aimemory.store import decay


def test_decay_halves_at_the_half_life():
    assert decay(0, 30) == 1.0
    assert abs(decay(30 * 86400, 30) - 0.5) < 1e-9
    assert abs(decay(60 * 86400, 30) - 0.25) < 1e-9


def test_context_with_episode_records_injections_and_the_outcome(plain):
    plain.ingest([("user", "The deploy script lives in tools/deploy.sh on the bastion.")])
    block = plain.context("where is the deploy script", episode="ep1")
    assert block is not None and block.request_id and block.episode == "ep1"
    rows = plain.store.db.execute("SELECT memory_id FROM injections WHERE episode_id='ep1'"
                                  ).fetchall()
    assert len(rows) == len(block.memories) == 1
    plain.outcome("ep1", "success", evidence="deployed")
    stats = plain.stats()
    assert stats["outcomes"] == 1
    assert stats["learning"]["stage"] == "similarity"
    # An outcome is logged, never turned into per-memory labels.
    assert stats["learning"]["labelled_requests"] == 0


def test_an_outcome_can_be_given_by_request_id(plain):
    plain.ingest([("user", "The staging cluster name is orion-staging-2.")])
    block = plain.context("what is the staging cluster name", episode="ep2")
    plain.outcome(None, "failure", request_id=block.request_id)
    row = plain.store.db.execute("SELECT episode_id, result FROM outcomes").fetchone()
    assert (row["episode_id"], row["result"]) == ("ep2", "failure")


def test_old_suspect_flags_are_cleared_and_never_filter(db_path, config):
    first = MemorySystem.open(db_path, identity="tester", with_embedder=False,
                              config=config, background=False)
    first.ingest([("user", "The staging cluster name is orion-staging-2.")])
    memory_id = first.all()[0].id
    first.close()
    # A file the old counting stage flagged.
    db = sqlite3.connect(db_path)
    db.execute("UPDATE memories SET suspect=1 WHERE id=?", (memory_id,))
    db.execute("PRAGMA user_version=0")
    db.commit()
    db.close()
    reopened = MemorySystem.open(db_path, identity="tester", with_embedder=False,
                                 config=config, background=False)
    assert reopened.suspects() == []
    # And a flag, if one were set, keeps nothing out of the block.
    reopened.store.db.execute("UPDATE memories SET suspect=1 WHERE id=?", (memory_id,))
    reopened.store.db.commit()
    block = reopened.context("what is the staging cluster name")
    assert block is not None and [m.id for m in block.memories] == [memory_id]
    reopened.close()
