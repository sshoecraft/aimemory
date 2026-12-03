"""One store per identity, built once and copied for each run.

The store is built with the real `aimemory.Store.add`, as capture would store
the turns (`speaker: text`), and the map from memory id to the turn ids it
holds is kept beside it: `Store.add` stores identical text once, so one memory
can carry several evidence turns (tools/benchmark.py lost the second turn's
id when that happened).

Variants:
    legacy   exactly tools/benchmark.py: kind "turn", the time of building as
             every row's time, sessions in string order -- reproduces its numbers
    dated    kind "utterance" (what capture writes), each row's time the time
             its turn was said, sessions in order -- what the learning runs use
"""

import json
import os
import shutil
import tempfile

from aimemory import Store

#: Bumped when what a built store contains changes, so a cached one is rebuilt.
BUILD_VERSION = 3


class Built:
    def __init__(self, identity, path, memory_turns):
        self.identity = identity
        self.path = path
        self.memory_turns = {int(k): set(v) for k, v in memory_turns.items()}
        self.turn_memory = {}
        for memory_id, turn_ids in self.memory_turns.items():
            for turn_id in turn_ids:
                self.turn_memory[turn_id] = memory_id

    def turns_of(self, memory_ids):
        out = set()
        for memory_id in memory_ids:
            out |= self.memory_turns.get(memory_id, set())
        return out

    def working_copy(self, directory=None):
        """A private copy of the store file for a run that writes to it."""
        directory = directory or tempfile.mkdtemp(prefix="aimbench-")
        target = os.path.join(directory, os.path.basename(self.path))
        shutil.copyfile(self.path, target)
        return target


def store_path(base, identity, variant):
    directory = os.path.join(base, "stores", identity.dataset, variant)
    os.makedirs(directory, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in identity.name)
    return os.path.join(directory, f"{safe}.db")


def cached(path, sha, embedder):
    """The manifest's memory -> turns map if the store at `path` is current."""
    manifest_path = path + ".json"
    if os.path.exists(path) and os.path.exists(manifest_path):
        with open(manifest_path) as handle:
            manifest = json.load(handle)
        if manifest.get("sha") == sha and manifest.get("version") == BUILD_VERSION \
                and manifest.get("embedder") == embedder.name:
            return manifest["memory_turns"]
    return None


def fill(store, identity, variant):
    """Add one identity's turns; returns its memory id -> [turn ids]."""
    memory_turns = {}
    times = {}
    kind = "turn" if variant == "legacy" else "utterance"
    for turn in identity.turns:
        memory_id, _ = store.add(identity.name, turn.stored_text(), kind=kind, source=turn.id)
        memory_turns.setdefault(memory_id, []).append(turn.id)
        if turn.at is not None:
            first, last = times.get(memory_id, (turn.at, turn.at))
            times[memory_id] = (min(first, turn.at), max(last, turn.at))
    if variant != "legacy":
        store.db.executemany(
            "UPDATE memories SET created_at=?, last_seen_at=?, valid_from=? WHERE id=?",
            [(first, last, first, memory_id) for memory_id, (first, last) in times.items()])
        store.db.commit()
    return memory_turns


def fresh(path):
    for suffix in ("", "-wal", "-shm", ".json"):
        if os.path.exists(path + suffix):
            os.unlink(path + suffix)


def finish(store, path, manifest):
    store.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    store.close()
    with open(path + ".json", "w") as handle:
        json.dump(manifest, handle)


def build(identity, embedder, base, variant="dated", rebuild=False):
    path = store_path(base, identity, variant)
    memory_turns = None if rebuild else cached(path, identity.sha, embedder)
    if memory_turns is not None:
        return Built(identity.name, path, memory_turns)
    fresh(path)
    embedder.warm(documents=[t.stored_text() for t in identity.turns])
    store = Store(path, embedder=embedder)
    memory_turns = fill(store, identity, variant)
    finish(store, path, {"sha": identity.sha, "version": BUILD_VERSION, "variant": variant,
                         "embedder": embedder.name, "turns": len(identity.turns),
                         "memory_turns": memory_turns})
    return Built(identity.name, path, memory_turns)


def build_deployment(identities, embedder, base, variant="dated", rebuild=False):
    """One store holding every identity, as one deployment serving several
    users would: each identity sees only its own memories, and whatever is
    kept per database (a deployment-wide reranker) is shared. Memory ids are
    unique across the file, so one map serves them all."""
    names = "+".join(i.name for i in identities)
    sha = "|".join(i.sha for i in identities) + "|" + names
    directory = os.path.join(base, "stores", identities[0].dataset, variant)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"deployment-{len(identities)}.db")
    memory_turns = None if rebuild else cached(path, sha, embedder)
    if memory_turns is not None:
        return Built(names, path, memory_turns)
    fresh(path)
    embedder.warm(documents=[t.stored_text() for i in identities for t in i.turns])
    store = Store(path, embedder=embedder)
    memory_turns = {}
    for identity in identities:
        memory_turns.update(fill(store, identity, variant))
    finish(store, path, {"sha": sha, "version": BUILD_VERSION, "variant": variant,
                         "embedder": embedder.name, "identities": names,
                         "memory_turns": memory_turns})
    return Built(names, path, memory_turns)


__all__ = ["build", "build_deployment", "Built", "BUILD_VERSION"]
