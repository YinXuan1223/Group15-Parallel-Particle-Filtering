#!/usr/bin/env bash
# Step-by-step acceleration of the particle filter at a fixed N (default 1e5).
# Every step changes ONE thing relative to the step before it (see README.md).
#
# Tunable: N, T, REPS, WARMUP, THREADS, POLICY, TRAJ, OUT, STEPS (subset, e.g. "S0 S1")
#   THREAD_LIST="1 2 4 ..."  run every parallel step at each of these thread counts
#   (thread-scaling job); the fully sequential step S0 still runs once.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_PROC_BIND=${OMP_PROC_BIND:-close}
export OMP_PLACES=${OMP_PLACES:-cores}
BIN=./build/pf_present
N=${N:-1e5}
T=${T:-100}
REPS=${REPS:-20}
WARMUP=${WARMUP:-2}
THREADS=${THREADS:-12}
THREAD_LIST=${THREAD_LIST:-$THREADS}
POLICY=${POLICY:-always}
TRAJ=${TRAJ:-cv}
OUT=${OUT:-results/steps.csv}
mkdir -p results
[[ -x $BIN || -x $BIN.exe ]] || { echo "build first: make (in presentation_exp/)" >&2; exit 1; }

# Main line S0 -> S7: systematic resampling throughout, one more stage made
# parallel per step, in pipeline order. S0 (all sequential, systematic + L2) is
# the best sequential version, so every speedup is against a fair baseline.
# Branches B* are the alternatives at the lookup step; each changes only the
# lookup (and, for multinomial, the samples) relative to S5:
#   B6-L1  systematic + L1: parallel binary search, O(N log N) work
#   B6-M   multinomial + L1: unsorted samples, L1 is the only option
#   B7-M   B6-M + parallel gather: gather on random vs sorted (S7) ancestors
# The L2 alternative (serial merge walk, O(N)) is S5 itself.
#
# step | method | lookup | parallel stages | description
P1="predict"
P2="$P1,weight"
P3="$P2,normalize"
P4="$P3,scan"
P5="$P4,sample"
STEP_TABLE=(
  "S0    |systematic |L2|none             |all sequential (systematic + L2)"
  "S1    |systematic |L2|$P1              |+ parallel predict (parallel for)"
  "S2    |systematic |L2|$P2              |+ parallel weight (parallel for)"
  "S3    |systematic |L2|$P3              |+ parallel normalize (reductions)"
  "S4    |systematic |L2|$P4              |+ parallel prefix-sum CDF"
  "S5    |systematic |L2|$P5              |+ parallel systematic samples (lookup: L2 serial)"
  "B6-L1 |systematic |L1|$P5,lookup       |lookup alternative: L1 parallel binary search"
  "B6-M  |multinomial|L1|$P5,lookup       |lookup alternative: multinomial + L1"
  "S6    |systematic |L3|$P5,lookup       |+ L3 parallel merge walk"
  "S7    |systematic |L3|$P5,lookup,gather|+ parallel gather (final)"
  "B7-M  |multinomial|L1|$P5,lookup,gather|multinomial + L1 + parallel gather"
)

trim() { local s=$1; s=${s#"${s%%[![:space:]]*}"}; echo "${s%"${s##*[![:space:]]}"}"; }
want() { [[ -z ${STEPS:-} || " $STEPS " == *" $1 "* ]]; }

echo "[steps] N=$N T=$T reps=$REPS warmup=$WARMUP threads={ $THREAD_LIST } policy=$POLICY traj=$TRAJ -> $OUT" >&2
for row in "${STEP_TABLE[@]}"; do
  IFS='|' read -r step method lookup par desc <<< "$row"
  step=$(trim "$step"); method=$(trim "$method"); lookup=$(trim "$lookup"); par=$(trim "$par")
  want "$step" || continue
  if [[ $par == none ]]; then plist=1; else plist=$THREAD_LIST; fi
  for p in $plist; do
    OMP_NUM_THREADS=$p $BIN --step "$step" --desc "$(trim "$desc")" --par "$par" \
      --method "$method" --lookup "$lookup" --policy "$POLICY" --traj "$TRAJ" \
      --N "$N" --T "$T" --reps "$REPS" --warmup "$WARMUP" --threads "$p" --out "$OUT"
  done
done
echo "done -> $OUT   (next: python3 plot_steps.py)" >&2
