#!/usr/bin/env bash
# Step-by-step acceleration of the particle filter at a fixed N (default 1e5).
# Every step changes ONE thing relative to the step before it (see README.md).
#
# Tunable: N, T, REPS, WARMUP, THREADS, POLICY, TRAJ, OUT, STEPS (subset, e.g. "S0 S1a")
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
POLICY=${POLICY:-always}
TRAJ=${TRAJ:-cv}
OUT=${OUT:-results/steps.csv}
mkdir -p results
[[ -x $BIN || -x $BIN.exe ]] || { echo "build first: make (in presentation_exp/)" >&2; exit 1; }

# step | method | lookup | parallel stages | description
P1="predict"
P2="$P1,weight"
P3="$P2,normalize"
P4="$P3,scan"
P5="$P4,sample,gather"
STEP_TABLE=(
  "S0  |multinomial|L1|none          |all sequential (textbook SIR)"
  "S1a |multinomial|L1|$P1           |+ parallel predict"
  "S1b |multinomial|L1|$P2           |+ parallel weight"
  "S1c |multinomial|L1|$P3           |+ parallel normalize (reductions)"
  "S2  |multinomial|L1|$P4           |+ parallel prefix-sum CDF"
  "S3a |multinomial|L1|$P5           |+ parallel sample & gather (lookup still serial)"
  "S3b |multinomial|L1|$P5,lookup    |multinomial + L1 parallel binary search"
  "S3c |systematic |L1|$P5,lookup    |systematic + L1 parallel binary search"
  "S3d |systematic |L2|$P5           |systematic + L2 serial merge walk"
  "S3e |systematic |L3|$P5,lookup    |systematic + L3 parallel merge walk"
  "R0  |systematic |L2|none          |reference: all sequential systematic + L2"
)

trim() { local s=$1; s=${s#"${s%%[![:space:]]*}"}; echo "${s%"${s##*[![:space:]]}"}"; }
want() { [[ -z ${STEPS:-} || " $STEPS " == *" $1 "* ]]; }

echo "[steps] N=$N T=$T reps=$REPS warmup=$WARMUP threads=$THREADS policy=$POLICY traj=$TRAJ -> $OUT" >&2
for row in "${STEP_TABLE[@]}"; do
  IFS='|' read -r step method lookup par desc <<< "$row"
  step=$(trim "$step"); method=$(trim "$method"); lookup=$(trim "$lookup"); par=$(trim "$par")
  want "$step" || continue
  OMP_NUM_THREADS=$THREADS $BIN --step "$step" --desc "$(trim "$desc")" --par "$par" \
    --method "$method" --lookup "$lookup" --policy "$POLICY" --traj "$TRAJ" \
    --N "$N" --T "$T" --reps "$REPS" --warmup "$WARMUP" --threads "$THREADS" --out "$OUT"
done
echo "done -> $OUT   (next: python3 plot_steps.py)" >&2
