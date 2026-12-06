#!/usr/bin/env bash
# End-to-end scaling: N x threads x method x lookup x scan x policy.
# Tunable: NS, T, REPS, WARMUP, POLICIES, THREAD_LIST, TRAJ (cv|u|heart), OUT
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
BIN=./build/pf_main
NS=${NS:-"1000 10000 100000 1000000"}
T=${T:-100}
REPS=${REPS:-5}
WARMUP=${WARMUP:-1}
POLICIES=${POLICIES:-"always ess"}
TRAJ=${TRAJ:-cv}
OUT=${OUT:-results/e2e.csv}
mkdir -p results
lscpu > results/machine_info.txt 2>/dev/null || true

for policy in $POLICIES; do
  for N in $NS; do
    for method in multinomial systematic; do
      common="--N $N --T $T --reps $REPS --warmup $WARMUP --policy $policy --method $method --traj $TRAJ --out $OUT"
      # sequential reference of the SAME method (systematic -> L2 merge walk)
      $BIN --mode seq $common
      if [[ $method == multinomial ]]; then lookups="L1"; else lookups="L1 L2 L3"; fi
      for p in $THREAD_LIST; do
        for scan in seq par; do
          for lk in $lookups; do
            OMP_NUM_THREADS=$p $BIN --mode omp --scan $scan --lookup $lk $common
          done
        done
      done
    done
  done
done
echo "done -> $OUT"
