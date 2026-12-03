#!/usr/bin/env bash
# Does the reranker learn from use, or is it a better fixed ranking?
# (tools/bench/control.py says what is compared.) For seeds 5-9, under both
# label sources, in parallel:
#
#   full     online --deployment, as tools/criterion.sh runs it
#   half 0   learning from every other identity only, scoring all of them
#   half 1   learning from the other half
#
# each also re-serving its final reranker with the usage-history ("stats")
# and keyword-overlap ("lexical") weights zeroed; then `control` over all.
#
#     tools/control.sh [RESULTS_DIR]
#
# RESULTS_DIR defaults to <bench dir>/results-control.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python3}
OUT=${1:-${AIMEM_BENCH_DIR:-$HOME/.cache/aimemory/bench}/results-control}
mkdir -p "$OUT"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$OMP_NUM_THREADS

run() {
    local seed=$1 mode=$2
    local half=()
    if [ "$mode" != full ]; then half=(--learn-half "$mode"); fi
    "$PY" tools/bench --results "$OUT" online --deployment --first-seed "$seed" --seeds 1 \
        --ablate stats,lexical "${half[@]}" > "$OUT/online-$mode-seed$seed.log" 2>&1
}

pids=()
for seed in 5 6 7 8 9; do
    for mode in full 0 1; do
        run "$seed" "$mode" &
        pids+=($!)
    done
done
echo "[control] ${#pids[@]} runs started"
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [ "$status" -ne 0 ]; then
    echo "[control] a run failed; see $OUT/online-*.log" >&2
    exit 1
fi
"$PY" tools/bench control "$OUT"/online-group-deployment-*.jsonl | tee "$OUT/control.log"
