---
name: trap-locomo-neighbour-features-dont-transfer
description: aimemory reranker: features from a memory's time-neighbours learned on LoCoMo (both speakers stored) hurt LongMemEval/user-only capture; check cold t…
metadata:
  type: project
tags: [aimemory, learning, bench, transfer]
---

**Trap.** The bench stores both LoCoMo speakers, so the turn before a short reply is the question it answers. Features reading the query's cosine with a memory's neighbour in time (`ctx_prev`, `ctx_next`, `ctx_max2`, `ctx_gain`) were learned strongly and passed the LoCoMo criterion.

aimemory captures user turns only, which is LongMemEval's shape. Carried there, 4 of 5 reply-read models lost 1.5-2.8 points of block recall. Zeroing those columns turned every model into a gain, and `ctx_prev` was most of it. They were removed in `FEATURE_VERSION` 4. LoCoMo cost: lexical +11.4 -> +9.4, click +8.3 -> +7.1, both still passing.

**Lesson.** A feature that encodes the bench's data layout rather than aimemory's capture shape will pass the in-domain gate and fail transfer. Always run `tools/criterion.sh`, which includes LongMemEval cold transfer of every saved model, before calling learning done. Use `tools/bench longmemeval --models ... --drop-each GROUP,feature_name` to find the culprit columns in about a minute.
