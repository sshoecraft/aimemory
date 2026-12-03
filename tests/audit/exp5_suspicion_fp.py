"""Neutral memories (failure prob == base rate) under the suspect rule, re-tested
after every unit as learn_job does. What fraction ever gets flagged?
(Decay ignored: equivalent to all units inside a few days.)"""
import math, random

def run(p_fail, units, memories=2000, min_scored=10, seed=0):
    rng = random.Random(seed)
    flagged = 0
    for _ in range(memories):
        losses = 0
        for n in range(1, units + 1):
            losses += rng.random() < p_fail
            if n >= min_scored:
                if losses - n * p_fail >= 2.0 * math.sqrt(n * p_fail * (1 - p_fail)):
                    flagged += 1
                    break
    return flagged / memories

for p in (0.2, 0.3, 0.5):
    print(f"base failure {p}: ever-suspect after 10 units {run(p, 10):.3f}, "
          f"30 units {run(p, 30):.3f}, 100 units {run(p, 100):.3f}, 300 units {run(p, 300):.3f}")
