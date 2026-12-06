#!/usr/bin/env bash
# End-to-end scaling: N x threads x method x lookup x scan x policy.
# Tunable: NS, T, REPS, WARMUP, POLICIES, THREAD_LIST, TRAJ (cv|u|heart), OUT
# Splitting a sweep into smaller jobs (e.g. under a Slurm time limit):
#   METHODS="multinomial systematic"  SCANS="seq par"  SYS_LOOKUPS="L1 L2 L3"
#   RUN_SEQ=1   (0 = skip the sequential baseline, when another job already ran it)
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
METHODS=${METHODS:-"multinomial systematic"}
SCANS=${SCANS:-"seq par"}
SYS_LOOKUPS=${SYS_LOOKUPS:-"L1 L2 L3"}
RUN_SEQ=${RUN_SEQ:-1}
mkdir -p results
lscpu > results/machine_info.txt 2>/dev/null || true

for policy in $POLICIES; do
  for N in $NS; do
    for method in $METHODS; do
      common="--N $N --T $T --reps $REPS --warmup $WARMUP --policy $policy --method $method --traj $TRAJ --out $OUT"
      # sequential reference of the SAME method (systematic -> L2 merge walk)
      if [[ $RUN_SEQ == 1 ]]; then $BIN --mode seq $common; fi
      if [[ $method == multinomial ]]; then lookups="L1"; else lookups=$SYS_LOOKUPS; fi
      for p in $THREAD_LIST; do
        for scan in $SCANS; do
          for lk in $lookups; do
            OMP_NUM_THREADS=$p $BIN --mode omp --scan $scan --lookup $lk $common
          done
        done
      done
    done
  done
done
echo "done -> $OUT"
