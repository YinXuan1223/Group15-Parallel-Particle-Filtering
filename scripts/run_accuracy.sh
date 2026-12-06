#!/usr/bin/env bash
# Tracking accuracy (RMSE) over many seeds: multinomial vs systematic,
# for each ground-truth shape (cv = constant velocity, u, heart).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
NS=${NS:-"1000 10000 100000"}
SEEDS=${SEEDS:-20}
T=${T:-100}
TRAJS=${TRAJS:-"cv u heart"}
OUT=${OUT:-results/accuracy.csv}
mkdir -p results
for traj in $TRAJS; do
  for N in $NS; do
    for method in multinomial systematic; do
      OMP_NUM_THREADS=$PHYS_CORES ./build/pf_main --mode omp --method $method --N $N --T $T \
        --traj $traj --seed 1 --seeds $SEEDS --policy ess --out $OUT \
        --trace results/trace_${traj}_${method}_N${N}.csv
    done
  done
done
echo "done -> $OUT"
