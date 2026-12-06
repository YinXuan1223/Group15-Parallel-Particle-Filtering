#!/usr/bin/env bash
# Submit the step-by-step presentation experiment for N = 1e4, 1e5, 1e6
# (one CSV per job), to pick the N whose steps show the clearest story, plus
# the thread-scaling run of the final version (S7) at the main-line N
# (MAIN_N, default 1e5).
#
# Usage (from any login shell, tcsh included), inside presentation_exp/:
#   run -c 12 -- make EXTRA="-march=native"     # build once on a compute node
#   bash submit_steps.sh                         # submit what is missing
#   bash submit_steps.sh --dry-run               # only print what would be submitted
# Afterwards (accuracy.csv comes from the main experiment's accuracy job):
#   python3 plot_steps.py --csv results/steps_N*.csv --scaling results/scaling_N1e5.csv \
#       --accuracy ../results/accuracy.csv --acc-N 1e5
#
# A job counts as done when its CSV has data; a job with the same name that is
# still queued or running is skipped. To redo a job (e.g. after TIMEOUT),
# delete its CSV and run this script again. Extra env vars pass through to
# run_steps.sh, e.g.  THREADS=6 bash submit_steps.sh  (then also change TAG).
#
# Time budget (QoS: 30 min per job). Sequential cost is ~87 ns per particle per
# step; every step uses the cheap L2/L3 lookup except the multinomial branches,
# whose L1 lookup is parallel. One job per N:
#   1e4 : T=100, REPS=20  -> about 1 min
#   1e5 : T=100, REPS=20  -> about 3 min
#   1e6 : T=100, REPS=5   -> about 6-10 min
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
dry=0
[[ ${1:-} == --dry-run ]] && dry=1
[[ $dry == 1 || -x build/pf_present ]] || {
  echo "build first:  run -c 12 -- make EXTRA=\"-march=native\"" >&2; exit 1; }
TAG=${TAG:-}   # optional suffix for the CSV names, e.g. TAG=_p6

sent=0 skipped=0 failed=0
submit() {  # submit <out.csv> [VAR=value ...]
  local out=$1; shift
  local name; name="pf-present-$(basename "$out" .csv)"
  if [[ -s $out ]]; then
    echo "  done     $out"; skipped=$((skipped + 1)); return 0; fi
  if [[ -n $(squeue -h -u "${USER:-$(id -un)}" -n "$name" 2>/dev/null) ]]; then
    echo "  queued   $out"; skipped=$((skipped + 1)); return 0; fi
  if (( dry )); then
    echo "  would send $out  $*"; return 0; fi
  local id
  if id=$(env "$@" OUT="$out" sbatch --parsable --job-name="$name" slurm_job.sh 2>&1); then
    echo "  sent     $out  job=$id  $*"; sent=$((sent + 1))
  else
    echo "  FAILED   $out: $id" >&2; failed=$((failed + 1))
  fi
}

submit "results/steps_N1e4${TAG}.csv"  N=1e4 T=100 REPS=20 WARMUP=2
submit "results/steps_N1e5${TAG}.csv"  N=1e5 T=100 REPS=20 WARMUP=2
submit "results/steps_N1e6${TAG}.csv"  N=1e6 T=100 REPS=5 WARMUP=1

# Backup slide: thread scaling of the final version (S7) at the main-line N,
# with S0 (sequential, run once) as the reference. About 2 min.
MAIN_N=${MAIN_N:-1e5}
submit "results/scaling_N${MAIN_N}${TAG}.csv" N="$MAIN_N" T=100 REPS=10 WARMUP=1 \
  STEPS="S0 S7" THREAD_LIST="1 2 3 4 6 8 10 12"

echo "sent=$sent  already done/queued=$skipped  failed=$failed"
if (( failed )); then
  echo "(a QoS job-count limit? wait for the running jobs, then run this script again)" >&2
  exit 1
fi
echo "check:  squeue -u \$USER     when all are done:  python3 plot_steps.py --csv results/steps_N*${TAG}.csv"
