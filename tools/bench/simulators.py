"""Feedback that stands in for a real model reading the block.

    clean          every shown memory labelled exactly: used iff it holds an
                   evidence turn. The upper bound of what labels can say.
    click(η, ε)    the position-based click model of unbiased learning-to-rank
                   research: a memory rendered at position k (1-based, in the
                   block's own oldest-first order) is examined with
                   probability (1/k)^η; an examined memory is "used" with
                   probability 1-ε if it holds evidence and ε if not. Every
                   shown memory gets a label, examined or not -- that is the
                   bias the position columns absorb.
    lexical        the real detector (`aimemory.used.detect`) run on the
                   question's GOLD ANSWER as if it were the reply, with the
                   question as the request text. No model is called. Weak where
                   answers come from outside the turn's words (LoCoMo's dates
                   come from session headers, not from what was said).

Simulated gains are known to overstate real ones; the real test is an app's
own traffic, with the labels its replies give.
"""

import random
import zlib


class Clean:
    name = "clean"

    def feedback(self, shown, positions, relevant, rng):
        """(used ids, unused ids) for the shown memory ids."""
        used = [m for m in shown if m in relevant]
        return used, [m for m in shown if m not in relevant]


class Click:
    def __init__(self, eta=0.5, eps=0.1):
        self.eta = eta
        self.eps = eps
        self.name = f"click(eta={eta},eps={eps})"

    def feedback(self, shown, positions, relevant, rng):
        used, unused = [], []
        for memory_id in shown:
            k = positions.get(memory_id, 0) + 1
            examined = rng.random() < (1.0 / k) ** self.eta
            attractive = rng.random() < ((1.0 - self.eps) if memory_id in relevant else self.eps)
            (used if (examined and attractive) else unused).append(memory_id)
        return used, unused


class Lexical:
    """Marker: the label comes from the production detector reading the gold
    answer. The runner calls `MemorySystem.reply` with it."""

    name = "lexical"


def named(name):
    if name == "clean":
        return Clean()
    if name == "lexical":
        return Lexical()
    if name.startswith("click"):
        eta, eps = 0.5, 0.1
        if "(" in name:
            for part in name[name.index("(") + 1:name.rindex(")")].split(","):
                key, _, value = part.partition("=")
                if key.strip() == "eta":
                    eta = float(value)
                elif key.strip() == "eps":
                    eps = float(value)
        return Click(eta, eps)
    raise ValueError(f"unknown simulator {name!r}")


def seeded(seed, *parts):
    """A generator fixed by its arguments across processes (str hashes are
    randomized per process, so `hash` cannot be used here)."""
    return random.Random(zlib.crc32(repr((seed,) + tuple(parts)).encode()))


__all__ = ["Clean", "Click", "Lexical", "named", "seeded"]
