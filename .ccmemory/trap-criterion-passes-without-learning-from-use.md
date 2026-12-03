---
name: trap-criterion-passes-without-learning-from-use
description: aimemory reranker: the +7/+9 LoCoMo criterion gain is a generic learned ranking; learning from a conversation's own traffic adds nothing and usage-hi…
metadata:
  type: project
tags: [aimemory, learning, bench, reranker]
---

**Trap.** The main criterion compares the learned reranker against untuned similarity order. A one-time re-weighting of the retrieval features (mostly keyword overlap) passes it. Passing says nothing about learning from a deployment's own use.

**Measured** with `tools/control.sh` (`online --deployment --learn-half N`, `--ablate stats,lexical`, then `tools/bench control`), seeds 5-9:

- A reranker learned only from OTHER conversations gains the same as one learned from the conversation's own requests, on the same amount of data. Own minus other: click -0.01 [-0.71, +0.68], lexical -0.63 [-1.11, -0.13].
- Zeroing the per-memory usage-history features (`stats` group) IMPROVES held-out block recall by 0.76-0.98 points. Popularity from earlier questions pulls memories into blocks for new questions.
- Zeroing keyword-overlap features costs 6.8-8.7 points. That is where the gain lives.

**Lesson.** Before calling any aimemory component "learning from use", run the own-vs-transfer control. Do not cite the criterion delta as evidence of learning from use.

**Gaps that remain:**

- The group split cannot credit per-memory history for a new question whose evidence was already used for another question. No split measures that case.
- All labels are simulated. `tools/bench replies --endpoint URL --model M` measures the detector on real replies. A stub that repeats a block line got precision 0.14, so echo is the risk.
