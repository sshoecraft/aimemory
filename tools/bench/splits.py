"""Train/test splits that keep the test honest.

LoCoMo reuses evidence: 395 turns are evidence for two questions, 206 for
three, some for up to nine. Split questions at random and the learner sees a
test question's evidence turn labelled "used" during training -- it is then
graded on memorising that row, not on learning anything that transfers. So:

    group_split   union-find over shared evidence: questions that share any
                  evidence turn are one group, and a group is wholly on one
                  side. No evidence turn is on both sides. (conv-49 has one
                  group of 98 questions.) The main criterion is measured here.
    repeat_split  the same questions on both sides: memorisation, reported
                  apart and never counted toward the criterion.
    loco_split    whole identities left out: cold transfer of weights learned
                  on other identities.
"""

import random


def groups(questions):
    """Lists of questions joined by shared evidence turns."""
    parent = list(range(len(questions)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for index, question in enumerate(questions):
        for turn in question.evidence:
            if turn in owner:
                a, b = find(index), find(owner[turn])
                if a != b:
                    parent[a] = b
            else:
                owner[turn] = index
    out = {}
    for index, question in enumerate(questions):
        out.setdefault(find(index), []).append(question)
    return list(out.values())


def group_split(questions, seed, test_fraction=0.5):
    """(train, test). Groups are shuffled with `seed` and given to the test
    side until it holds `test_fraction` of the questions. Questions with no
    evidence go to training (they cannot be scored)."""
    scorable = [q for q in questions if q.evidence]
    unscorable = [q for q in questions if not q.evidence]
    rng = random.Random(seed)
    parts = groups(scorable)
    rng.shuffle(parts)
    target = test_fraction * len(scorable)
    train, test = [], []
    for part in parts:
        if len(test) + len(part) / 2.0 <= target:
            test.extend(part)
        else:
            train.extend(part)
    train.extend(unscorable)
    rng.shuffle(train)
    return train, test


def repeat_split(questions, seed):
    train = list(questions)
    random.Random(seed).shuffle(train)
    return train, [q for q in questions if q.evidence]


def loco_split(identities, held_out):
    """(train identities, test identities): `held_out` names go to test."""
    held = set(held_out)
    return ([i for i in identities if i.name not in held],
            [i for i in identities if i.name in held])


def overlap(train, test):
    """Evidence turns on both sides (must be 0 for a group split)."""
    seen = set()
    for question in train:
        seen |= question.evidence
    return sum(1 for question in test for turn in question.evidence if turn in seen)


__all__ = ["groups", "group_split", "repeat_split", "loco_split", "overlap"]
