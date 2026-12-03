---
name: trap-offline-gate-fit-overstates-online
description: aimemory relevance gate: offline bench fit predicted 0.16pt recall cost; end-to-end online it cost 0.6-3.1pt on LoCoMo, -3..-35 on LongMemEval transf…
metadata:
  type: project
tags: [aimemory, learning, bench, gate]
---

**Trap.** `tools/bench gate` fits a logistic model offline on lexical labels for every injected request, with in-sample threshold quantiles. At a 2% label-quantile budget it predicted 0.16 points of block-recall cost for off-topic injection falling from 56% to 15%.

Run end to end (`tools/criterion.sh` with the gate on), where it trains online from the loop's own labels:

- LoCoMo recall cost was 0.6-3.1 points (lexical +9.40 -> +6.31).
- Carried to LongMemEval, LoCoMo-learned gates cost 3-35 points.

**Causes:**

- Online labels exist only where the detector did not abstain, and only for served requests.
- The features (cosines, keyword overlaps) are on a corpus-specific scale.

**Lesson.** Never ship a learned component on its offline number. Run the full online loop plus cold transfer before turning anything on by default. The gate stays in the code as `Config.gate = False`.

**Untried directions** if revisited:

- per-store relative features (cosine quantiles within the store)
- a gate that only lowers the number of memories rather than blocking
