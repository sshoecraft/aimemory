#!/usr/bin/env bash
# The main criterion of docs/bench.md, end to end on the code as it stands:
#
#   1. online --deployment on the LoCoMo group split, seeds 5-9, under both
#      label sources (lexical, click(eta=0.5,eps=0.1)); seed 5 first, alone,
#      so it builds the shared store, then 6-9 in parallel
#   2. leak: off-topic probes and cross-conversation questions, similarity
#      order against every reranker step 1 saved
#   3. longmemeval: cold transfer of every saved reranker
#   4. report: the paired delta and its bootstrap interval over all seeds
#
#     tools/criterion.sh [RESULTS_DIR]
#
# RESULTS_DIR defaults to <bench dir>/results-criterion; logs and result
# files for every step land there.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python3}
OUT=${1:-${AIMEM_BENCH_DIR:-$HOME/.cache/aimemory/bench}/results-criterion}
mkdir -p "$OUT"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$OMP_NUM_THREADS

online() {
    "$PY" tools/bench --results "$OUT" online --deployment --first-seed "$1" --seeds 1 \
        > "$OUT/online-seed$1.log" 2>&1
}

echo "[criterion] seed 5 (builds the shared store); LongMemEval store build alongside"
"$PY" tools/bench --results "$OUT" longmemeval --models "$OUT/none-*.npz" \
    > "$OUT/longmemeval-build.log" 2>&1 &
build=$!
online 5
pids=()
for seed in 6 7 8 9; do
    online "$seed" &
    pids+=($!)
done
echo "[criterion] seeds 6-9 running"
for pid in "${pids[@]}"; do wait "$pid"; done
wait "$build"

echo "[criterion] leak"
"$PY" tools/bench --results "$OUT" leak > "$OUT/leak.log" 2>&1
echo "[criterion] longmemeval"
"$PY" tools/bench --results "$OUT" longmemeval > "$OUT/longmemeval.log" 2>&1
echo "[criterion] report"
"$PY" tools/bench report "$OUT"/online-group-deployment-*.jsonl > "$OUT/report.log" 2>&1

grep -h "criterion \[" "$OUT/report.log"
grep -h "injected something" "$OUT/leak.log"
grep -hE "static block recall|PASS|FAIL" "$OUT/longmemeval.log"
