#!/usr/bin/env bash
# Resampling micro-benchmarks on fixed weights (uniform/peaked/skewed).
# Tunable: NS, REPS, THREAD_LIST, OUT, and for the load-balance experiment (E8):
#   DISTS=all | comma list of uniform,peaked,skewed,gap   (all = the original three)
#   SET=all | balance       (balance: only the L2 / L3 / L3d / L4 lookups)
#   CHUNKS=16               (comma list of L3d chunks per thread, e.g. 4,16,64)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
NS=${NS:-"1000 10000 100000 1000000"}
REPS=${REPS:-21}
OUT=${OUT:-results/resample.csv}
DISTS=${DISTS:-all}
SET=${SET:-all}
CHUNKS=${CHUNKS:-16}
mkdir -p results
for N in $NS; do
  for p in $THREAD_LIST; do
    OMP_NUM_THREADS=$p ./build/bench_resample --N $N --dist "$DISTS" --set "$SET" \
      --chunks "$CHUNKS" --reps $REPS --warmup 3 --out $OUT
  done
done
echo "done -> $OUT"
