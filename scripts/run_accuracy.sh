#!/usr/bin/env bash
# Tracking accuracy (RMSE) over many seeds: multinomial vs systematic.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
NS=${NS:-"1000 10000 100000"}
SEEDS=${SEEDS:-20}
T=${T:-100}
OUT=${OUT:-results/accuracy.csv}
mkdir -p results
for N in $NS; do
  for method in multinomial systematic; do
    OMP_NUM_THREADS=$PHYS_CORES ./build/pf_main --mode omp --method $method --N $N --T $T \
      --seed 1 --seeds $SEEDS --policy ess --out $OUT \
      --trace results/trace_cv_${method}_N${N}.csv
  done
done
echo "done -> $OUT"
