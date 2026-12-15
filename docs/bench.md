# The bench

`tools/bench` measures retrieval and learning on public conversation
benchmarks, through the shipped read path (`recall.gather`, `recall.choose`)
and the shipped learning path (`MemorySystem.reply`, `feedback`, `retrain`),
on stores built with the real `Store.add`. Everything runs on CPU; vectors
are cached under `AIMEM_BENCH_DIR` (default `~/.cache/aimemory/bench`).

Result files go to `<bench dir>/results/` (or `--results DIR`). Each row is
one scored question; besides its scores it carries:

- `static-<variant>-<time>.jsonl`: profile and floor; no seed or dataset hash.
- `ceiling-<time>.jsonl`: depth (a row per depth); no seed or dataset hash.
- `detector-<time>.jsonl`: the chosen detector settings (a row per reply
  mode: answer, echo, null).
- `online-<split>[-deployment][-half<N>]-s<first seed>-<time>.jsonl`: seed,
  split, simulator, the run's configuration and the dataset hash. With
  `--deployment`, the promoted reranker goes to `models/<simulator>-seed<N>.npz`
  and its relevance gate, if one was promoted, to `models/gates/`.
- `replies` writes outside `results/`: its cache to
  `<bench dir>/replies/<model>.jsonl` and its report to
  `<bench dir>/replies/<model>-report.json`.

`leak`, `longmemeval`, `regimes`, `gate`, `lab`, `report` and `control` print
their results and write no file.

This page says what each command measures, the gates its numbers are judged
against (written before the learner existed), and the measurements that
decided how the learner is built.

## Datasets

- **LoCoMo** (`snap-research/locomo`, `locomo10.json`): ten long two-person
  conversations, each an identity. A question's evidence is the dialogue
  turns needed to answer it. Stored as capture stores them (`speaker: text`,
  kind `utterance`, each row dated when it was said).
- **LongMemEval** (`xiaowu0162/longmemeval-cleaned`, `longmemeval_s_cleaned.json`):
  500 questions, each with its own haystack of sessions, so nothing can be
  learned per identity there. It measures whether weights learned on one
  deployment hurt another. aimemory stores user turns only: a question whose
  evidence is only in assistant turns is unanswerable by design and reported
  apart; abstention questions (`_abs`) count only toward leakage.

## What is measured

- **Block recall**: the fraction of a question's evidence turns inside the
  injected block -- what the model could actually read. The main metric.
  The block is rendered oldest-first, so the model never sees rank order: a
  reranker helps only by changing WHICH memories make the cut (8 slots, 1200
  tokens).
- recall@k over the ranked candidates (for comparison with
  `tools/benchmark.py`), candidate recall@40 (what no reranker of the top 40
  can exceed), how often the cut binds.
- Comparisons are paired per question: the bootstrap resamples per-question
  deltas (learned minus static); "better / worse" counts questions.

## Splits

LoCoMo reuses evidence: hundreds of turns are evidence for several questions.
Split at random and a learner is graded on memorising a turn it was told was
used. `group_split` joins questions that share any evidence turn (union-find)
and puts each group wholly on one side, so no evidence turn is on both sides.
All learning numbers below are on held-out groups.

## Label sources

A real deployment labels a request from the model's reply (`used.detect`) or
from the app (`feedback`). The bench stands in for both:

- `lexical`: the shipped detector run on the question's gold answer as if it
  were the reply, with the question as the request text.
- `click(eta=0.5, eps=0.1)`: the position-based click model of unbiased
  learning-to-rank research. A memory rendered at position k is examined
  with probability (1/k)^eta; an examined memory is "used" with probability
  0.9 if it holds evidence and 0.1 if not; every shown memory gets a label.
  About half its "used" labels are false at LoCoMo's evidence density.
- `clean`: evidence membership, exact. Upper bound only.

Simulated gains are known to overstate real ones.

## Commands

| Command | Measures |
|---|---|
| `static` | similarity order: block recall, recall@k, candidate recall@40, cut binding, evidence below the floor, off-topic leakage |
| `ceiling` | the pairwise model fitted on clean labels for every candidate, in-sample and on held-out groups: what a perfect label source allows |
| `regimes` | the same model fitted offline on each label source, labels only where they would exist online (what was shown), per identity or pooled over identities, across L2 strengths and dropped feature groups |
| `detector` | the detector's precision, recall and coverage against evidence; thresholds tuned on six conversations, reported on four held out; an echo control and a null control (another question's answer) |
| `online` | the real loop: stream the training groups' questions (plus 20% questions from other conversations, which have no evidence here) through `context`, label each request, let the reranker retrain and promote itself; score held-out groups with the final policy. `--deployment` puts every identity in one store with one reranker |
| `leak` | injection rate on ten off-topic probes and 200 cross-conversation questions per identity, for similarity order and each saved reranker |
| `longmemeval` | static block recall on LongMemEval, and with each reranker saved by `online --deployment` |
| `lab` | a candidate feature group (`context`, `cluster`, `session`, computed in the bench) added to the clean-label ceiling fit, in-sample and on held-out groups: whether it raises the ceiling before it goes into `features.py` |
| `gate` | a request-level relevance gate against raising the fixed floor, on held-out groups: block recall lost, off-topic and cross-conversation injection; `--cross-encoder` adds a cross-encoder reference |
| `replies` | a real model (`--endpoint URL --model M`) asked each held-out question with no memory, with the block, and with exactly the evidence: token F1, and the detector's labels on its replies |
| `control` | pairs `online --deployment` runs: `--learn-half` runs for own use against transfer, `--ablate` runs for each zeroed feature group |
| `report` | combines result files: the paired delta, its bootstrap interval, per category |

## Gates (pre-registered)

- **Ceiling**: stop the reranker if the oracle reorder gains under +8 points
  of block recall over similarity order on held-out groups, or candidate
  recall@40 exceeds static block recall by under 8. Stop the reply-read
  signal if the detector's precision is under 0.75 at coverage of at least
  0.4 on categories 1, 3 and 4 of the held-out conversations, or the null
  control exceeds 5%.
- **Main criterion**: learned minus static block recall at least +5.0 points
  on the LoCoMo group split, under `lexical` and under
  `click(eta=0.5, eps=0.1)`, mean of 5 seeds, paired-bootstrap 95% lower
  bound above +2; off-topic leakage no more than 2 points worse; LongMemEval
  cold transfer no more than 1 point below static. Gains only on a repeat
  split (the same questions trained and tested) do not count.

## What the measurements decided

### Similarity order (the baseline)

`static --legacy` reproduces `tools/benchmark.py` exactly: recall@10 62.7%
hybrid, 61.9% keyword-only; 56% of off-topic probes inject something. Two
fixes landed before any learning, so the learner is not credited for them:
a memory too long for the remaining budget is skipped instead of ending the
block, and a memory found only by keyword search gets its real cosine
instead of 0 (the floor used to discard every one). Static block recall
60.3% -> 61.4%, candidate recall@40 73.0% -> 81.5%; leakage unchanged.

### The trust region is the whole over-fetch

With clean labels the reranker's held-out ceiling is +11.2 points over the
top 40 (in-sample +12.9), but at most +4.2 over the top 12 that the plan
first proposed: the cut binds on nearly every LoCoMo request, and the top
12 hold little evidence the top 8 miss. `rerank_depth` is 32.

### Features: context in time

The query's cosine with the memories said just before and after each
candidate (a short reply means something only beside what it answers), and
how candidates cluster in time, raised the held-out ceiling from +6.9 to
+11.3 points (`lab`).

### ...but not the neighbour's cosine: it does not transfer

The first models to pass the LoCoMo criterion failed cold transfer: four of
five reply-read (`lexical`) models lost 1.5-2.8 points of LongMemEval block
recall against similarity order, in multi-session and temporal questions.
`longmemeval --drop-each` zeroes one feature group of a saved model at a
time. Zeroing the neighbour columns (`ctx_prev`, `ctx_next`, `ctx_max2`,
`ctx_gain`) turned all five into gains (+0.17 to +0.74); `ctx_prev` alone
carried most of it; no other group moved the loss.

The bench stores both LoCoMo speakers, so the turn before a short reply is
usually the question it answers, and the model learns that strongly.
aimemory captures the user's turns only -- LongMemEval's shape -- so in use
the turn before a memory is the user's own previous message, and promoting
it pushes out evidence said elsewhere. The four columns were removed
(`FEATURE_VERSION` 4). Cost on LoCoMo, same seeds: click +8.31 -> +7.11,
lexical +11.39 -> +9.40; LongMemEval: every model within 0.31 points of
similarity order or above it. The clustering and stretch columns stay:
zeroing them made LongMemEval no better or worse.

This is how the decision was made, not a run to repeat: the `ctx_*` columns
no longer exist, so `--drop-each` cannot name them, and models saved with
the old feature layout refuse to load. `--drop-each` still zeroes any group
in `bench/regimes.py` `DROP`, or one feature by name, of a current model.

### The main criterion

`tools/criterion.sh [RESULTS_DIR]` runs it end to end on the code as it
stands: `online --deployment`, seeds 5-9, both label sources; `leak` and
`longmemeval` with every reranker those runs saved; `report`. Results and
logs go to `RESULTS_DIR` (default `<bench dir>/results-criterion`).
`tools/control.sh` (below) works the same way, into `results-control`. Both
run `.venv/bin/python3` from the repository root; set `PYTHON` to use another
interpreter. With `FEATURE_VERSION` 4
(4,954 held-out question-runs per label source):

| | click(eta=0.5, eps=0.1) | lexical |
|---|---|---|
| block recall, similarity order | 61.12% | 61.12% |
| block recall, learned | 68.23% | 70.52% |
| delta [95% bootstrap] | +7.11 [+6.21, +8.00] | +9.40 [+8.46, +10.34] |
| questions better / worse | 578 / 173 | 663 / 161 |
| LongMemEval delta, worst of 5 models | -0.31 | -0.30 |

Off-topic probes (56.0% inject something) and cross-conversation questions
(89.1%) are the same for every saved reranker as for similarity order: a
reranker reorders what retrieval found and cannot add a candidate. The
relevance floor decides leakage, and the learner does not touch it.

### What the reranker learns: a ranking, not this deployment's use

The criterion compares against untuned similarity order, so a one-time
re-weighting of the retrieval features passes it without learning anything
from a deployment's own traffic. `tools/control.sh` separates the two
(`tools/bench/control.py`; seeds 5-9, both label sources, 4,954 held-out
question-runs each):

- **Own use.** `online --deployment --learn-half N` learns from every other
  conversation and scores all ten, so each conversation is scored once by a
  reranker that learned from its own requests and once by one that never
  saw them, on the same amount of training data.
- **Usage history.** The final reranker re-served from the run's own store
  with the `stats` weights zeroed (`used_rate`, `labelled_log`,
  `shown_log`, `unused_log`, `missed_log`: the only inputs about a
  particular memory's past rather than the request in front of it), and as
  a positive control with the `lexical` weights zeroed.

| | click | lexical |
|---|---|---|
| own conversation's traffic, gain over similarity order | +5.13 | +8.61 |
| other conversations' traffic only | +5.14 | +9.24 |
| own minus other [95%] | -0.01 [-0.71, +0.68] | -0.63 [-1.11, -0.13] |
| full run (all ten) minus other-only | +1.97 [+1.25, +2.68] | +0.16 [-0.24, +0.58] |
| full run: with usage history minus without [95%] | -0.98 [-1.37, -0.61] | -0.76 [-1.10, -0.42] |
| full run: with keyword features minus without | +6.75 | +8.70 |

Learning from a conversation's own requests adds nothing a reranker learned
on other conversations does not already give it; with reply-read labels it
is slightly worse. The full run's extra gain over half the conversations,
under click labels only, is data volume: three of ten click half-runs never
promoted a model. The per-memory usage history COSTS 0.8-1.0 points on held-out
questions: a memory used for earlier questions is pulled into blocks for new
ones whose evidence is elsewhere. What the loop produces is one linear
ranking over request and memory features, mostly keyword overlap, that any
LoCoMo-like corpus teaches.

The group split keeps every evidence turn on one side, so it cannot credit
the one thing per-memory history could earn: a new question whose answer is
a memory already used for a different one. Neither split measures that --
`repeat` tests the very questions it trained on -- and every label here is
simulated.

### Does memory make answers better? (`replies`, a real model)

Gemma 4 31B (INT8, local vLLM, thinking on), the four conversations the
detector was not tuned on, 826 questions asked three ways, scored by token
F1 against the gold answer:

| | n | no memory | aimemory's block | gold evidence only |
|---|---|---|---|---|
| all | 826 | 0.7 | 38.3 | 54.1 |
| block holds no evidence | 263 | 0.4 | 8.0 | 49.7 |
| block holds some | 95 | 0.0 | 38.4 | 54.9 |
| block holds all of it | 468 | 1.0 | 55.2 | 56.4 |

Block minus none +37.5 [+34.7, +40.5] (425 questions better, 4 worse);
gold minus block +15.8 [+13.2, +18.5]. The block delivers about 70% of what
perfect evidence would. What it leaves is retrieval misses: a third of
questions get a block with none of their evidence. Where retrieval found
everything, the other memories in the block cost about a point against
the evidence alone. Truncated replies (thinking past 8192 tokens) score 0: 45
no-memory, 30 block, 13 gold. On the ten off-topic probes asked against
each conversation's block, 9 of 21 answers were unchanged and 5 moved
substantially (F1 under 0.5 against the answer without the block).

The detector on these real replies: precision 0.701 at coverage 0.483 on
categories 1/3/4, against 0.758 / 0.497 reading the gold answer for the
same requests; 0 of 1,280 memories shown for questions from other
conversations labelled used; non-evidence memories labelled used 1.5-2%
by length, as with the gold answer. The `lexical` simulation was a fair
stand-in for this model's replies. The failure a reply that restates
the block would cause (a stub that echoes one block line: precision 0.14)
did not appear.

### The relevance gate: cheap offline, costly online, does not transfer

`gate` fits a logistic p(the block holds something used) on request-level
features over held-out LoCoMo groups (3 seeds), against raising the fixed
floor until the same recall is lost:

| Arm, threshold rule | Block recall lost | Off-topic inject | Cross-conversation inject |
|---|---|---|---|
| floor raised, 1 point of recall | 1.33 | 9.3% | 18.7% |
| gate on lexical labels, 1 point of recall | 1.65 | 6.0% | 17.0% |
| floor raised, 0.5 point | 0.76 | 12.0% | 24.4% |
| gate on lexical labels, 0.5 point | 0.86 | 7.7% | 25.0% |
| gate, label quantile 1% (deployable) | 0.07 | 19.7% | 62.3% |
| gate, label quantile 2% (deployable) | 0.16 | 14.7% | 43.3% |
| gate, label quantile 5% (deployable) | 1.90 | 5.0% | 15.2% |
| cross-encoder ms-marco-MiniLM-L-6, 0.5 point (reference) | 0.63 | 2.0% | 11.3% |

"Deployable" sets the threshold from labels alone: block below the score
under which that share of the requests whose reply used something fall. A
deployment never sees recall, so this is the rule `gate.py` ships.

Run end to end (`AIMEM_GATE=1 tools/criterion.sh`: the environment variable
is the only switch, neither the script nor the bench has a flag for it;
label quantile 2%, the default `AIMEM_GATE_BUDGET`; trained online beside
the reranker), it failed its own condition and the main criterion's transfer
clause:

| | click | lexical |
|---|---|---|
| LoCoMo delta over similarity order, gate off | +7.11 | +9.40 |
| LoCoMo delta, gate on | +6.47 [+5.59, +7.36] | +6.31 [+5.27, +7.34] |
| off-topic probes injecting, 5 seeds | 20-29% | 1-12% |
| LongMemEval delta, 5 saved pairs | -2.9 to -17.5 | -10.8 to -34.8 |

Online labels are fewer and different from the offline fit's (an
abstaining reply labels nothing, and the gate sees only what was served),
and the features are cosines and keyword overlaps whose scale is the
corpus's: a threshold learned on LoCoMo's conversations blocked most
LongMemEval questions. The gate ships off (`Config.gate`).

### What labels cost

Offline, on held-out groups, the model fitted on labels only where they
would exist online (L2 1, all features then present; 3 group-split seeds):

| Labels | Per identity | Pooled over 10 identities |
|---|---|---|
| clean, every candidate | +10.2 | +11.4 |
| clean, shown only | +7.5 | +10.4 |
| lexical, shown only | +5.4 | +8.8 |
| click, shown only | -7.1 | +5.9 |

Labelling only what was shown costs 2.6 points; the detector's labels cost
about 2 more. Click labels fitted per identity made retrieval WORSE than
similarity order.

### Why click labels hurt: regularization, not position

The first hypothesis was position bias leaking through age: the block is
shown oldest-first, so a memory's position is a monotone function of its age
within the request. Dropping the time features left per-identity click at
-6.3: falsified. The cause is fitting noise. A hundred-odd labelled requests,
half of whose "used" labels are false, fitted to fifty weights with an L2
prior worth one request, produce a direction that is mostly noise -- and a
noisy reordering of the top 40 brings in what similarity order rightly left
out. Held-out delta against L2 (rank features present):

| L2 | Per identity: click / lexical | Pooled: click / lexical |
|---|---|---|
| 1 | -7.1 / +5.4 | +5.9 / +8.8 |
| 10 | -1.2 / +8.4 | +6.7 / +10.2 |
| 30 | +2.6 / +9.4 | +7.4 / +10.4 |
| 100 | +5.3 / +9.5 | -- |

The strong-L2 limit of the pairwise model is the mean difference between
used and unused feature rows: a robust direction that noisy labels move
little.

### Rank transforms are not features

Dropping `rank_inv`, `rank_log`, `vec_rank_inv` and `rrf_rel` raised both
label sources (pooled, L2 3: click +5.9 -> +6.8, lexical +9.6 -> +10.0).
Almost every label is on a shown memory, so on ranks 0-7; a rank transform
is fitted there and applied at ranks 8-39 where it never was, and what it
learns on the shown ranks is similarity order itself. Other groups, dropped
one at a time, moved under a point; the lexical-overlap group cost 1.4
(lexical labels) when dropped, context 0.7 (click).

### L2 300, and one model per database

Without the rank transforms, held-out delta (click / lexical):

| L2 | Per identity | Pooled |
|---|---|---|
| 30 | -- | +7.7 / +10.5 |
| 100 | +5.7 / +9.6 | +8.5 / +10.9 |
| 300 | +7.0 / +9.2 | +8.8 / +10.8 |
| 1000 | +7.5 / +9.0 | +8.8 / +10.2 |
| 3000 | +7.7 / +9.0 | +8.8 / -- |

A plateau from 100 to 3000; 300 is its middle (`rerank_l2`). Pooled beats
per identity by 1.6-1.9 points at 300, and serves an identity from its first
request, so the default `rerank_scope` is `database`: one model per database
file, trained on every identity's labels. L2 and the feature set were chosen
on group-split seeds 0-2; the main criterion is measured on seeds 5-9.

### The detector

Thresholds tuned on conv-26, -30, -41, -42, -43, -44 and frozen
(`MIN_DISTINCTIVE` 3, `MIN_CREDIT` 1.5, `MIN_COVERAGE` 0.25). On the four
held-out conversations, categories 1/3/4: precision 0.758, recall 0.439,
coverage 0.497; null control 0.5% of memories marked used. Gate passed. The
values before (2, 1.0, 0.34) reached coverage 0.707 at precision 0.723 and
failed it. Per category, held out (precision / coverage): 1, facts gathered
across turns, 0.725 / 0.395; 2, "when" questions, 0.800 / 0.041 (the answers
are dates, which come from session headers rather than anything said); 3,
inference ("would she likely..."), 0.333 / 0.111; 4, single facts,
0.780 / 0.556.

### Promotion: the request is the unit, and there is no cut-set check

A held-out sign test that counted (used, unused) PAIRS promoted a model
fitted to coin-flip labels: the six pairs sharing one used memory are not
six trials. The check counts requests -- per request, whether the candidate
orders more of its pairs correctly than similarity order -- over contiguous
time folds so that every labelled request is held out once. False
promotions on pure noise: 1 in 330 retrains.

A second check compared used labels over each policy's top cut. Labels
exist only for what was shown, so a candidate that brings anything up from
below the cut scores it unused; the check could be won only through the
rare explored memory, and it rejected models with clear held-out wins (21
requests fixed against 7 broken) on 0 wins against 10 losses. It is gone.
