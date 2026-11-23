#!/usr/bin/env bash
# Resampling micro-benchmarks on fixed weights (uniform/peaked/skewed).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
NS=${NS:-"1000 10000 100000 1000000"}
REPS=${REPS:-21}
OUT=${OUT:-results/resample.csv}
mkdir -p results
for N in $NS; do
  for p in $THREAD_LIST; do
    OMP_NUM_THREADS=$p ./build/bench_resample --N $N --dist all --reps $REPS --warmup 3 --out $OUT
  done
done
echo "done -> $OUT"
