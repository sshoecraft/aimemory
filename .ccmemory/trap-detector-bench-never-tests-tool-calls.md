---
name: trap-detector-bench-never-tests-tool-calls
description: aimemory's reply-detector precision (0.70-0.76) is from LoCoMo chat with no tool calls; on tool-heavy agent traffic its label quality is unmeasured,…
metadata:
  type: project
---

The reply detector's published precision (0.758 on gold answers, 0.70 on a 31B model's replies) was measured on LoCoMo, which has almost no tool calls, so the tool-argument path in `used.detect` was never exercised by any bench.

On the smallcaps trader's live traffic (replies are mostly tool calls), all 28 hand-checked "used" labels were false, and every one came from the strong tool-argument match. 22 matched strings the request already held: the ticker the agent was acting on, order-condition text it repeats on every call, quantities. The other 6 matched generic strings ("1 min", "2000", "0.06"). The reranker had been promoted twice on those labels.

**Why it matters:** "the bench says precision ~0.75" does not carry over to agent deployments. A reranker trained on bad labels still passes promotion, because promotion is judged by the same labels.

**How to apply:** before trusting any learning numbers from a deployment, hand-check its labels against the actual replies. The probe that does this for the trader is /src/smallcaps/tests/label_audit.py (run inside the smallcaps-memory container). Any change to `used.detect` should be re-run on real tool-call traffic, not only on `tools/bench detector`. Related: [[reference-trader-memory-db-read-inside-container]].
