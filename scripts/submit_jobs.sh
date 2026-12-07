#!/usr/bin/env bash
# Submit the whole experiment plan (docs/experiment_plan.md) as Slurm jobs that
# each finish well inside the course QoS limit of 30 minutes per job (estimates
# use the measured sequential cost of ~87 ns per particle per step).
#
# The QoS also caps how many jobs one user may have submitted at a time. When
# sbatch refuses a job for that reason, this script stops submitting and the
# remaining jobs wait for the next round.
#
# Usage, from any login shell (tcsh included):
#   bash scripts/submit_jobs.sh                    # one round: submit as many as allowed
#   bash scripts/submit_jobs.sh --loop             # keep submitting every 2 min until all are done
#   bash scripts/submit_jobs.sh --loop 300 scaling # custom interval; only some groups
# Groups: scaling resample accuracy (default: these three), and balance (E8, opt-in:
#   bash scripts/submit_jobs.sh --loop balance). Long-running, detached (tcsh):
#   nohup bash scripts/submit_jobs.sh --loop >& results/submit.log &
#
# Every job writes its own CSV. A job counts as done when its CSV has data and it
# is no longer queued, so running this again only submits what is missing.
# To redo a job (e.g. after TIMEOUT), delete its CSV first.
# Afterwards: bash scripts/merge_results.sh  ->  results/e2e.csv, results/resample.csv
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
[[ -x build/pf_main && -x build/bench_resample ]] || {
  echo "build first:  run -c 12 -- make EXTRA=\"-march=native\"" >&2; exit 1; }

loop=0 interval=120
if [[ ${1:-} == --loop ]]; then
  loop=1; shift
  if [[ ${1:-} =~ ^[0-9]+$ ]]; then interval=$1; shift; fi
fi
groups=" ${*:-scaling resample accuracy} "
errf=$(mktemp)
trap 'rm -f "$errf"' EXIT

submit() {  # submit <group> <out.csv> <scaling|resample|accuracy> [VAR=value ...]
  local group=$1 out=$2 target=$3; shift 3
  [[ $groups == *" $group "* ]] || return 0
  local name; name="pf-$(basename "$out" .csv)"
  if [[ -n $(squeue -h -u "$USER" -n "$name" 2>/dev/null) ]]; then
    active=$((active + 1)); return 0; fi
  if [[ -s $out ]]; then done_n=$((done_n + 1)); return 0; fi
  if (( limited )); then waiting=$((waiting + 1)); return 0; fi
  local id
  if id=$(env "$@" OUT="$out" sbatch --parsable --job-name="$name" scripts/slurm_job.sh "$target" 2>"$errf"); then
    echo "  sent  $out  job=$id  $*"
    active=$((active + 1)); sent=$((sent + 1))
  elif grep -qiE "limit|QOSMax|AssocMax" "$errf"; then
    echo "  limit reached: $(head -1 "$errf")"
    limited=1; waiting=$((waiting + 1))
  else
    echo "sbatch failed for $out:" >&2; cat "$errf" >&2; exit 1
  fi
}

# Jobs in priority order: the N range from the proposal first, the largest N last.
round() {
  active=0 done_n=0 waiting=0 sent=0 limited=0
  submit scaling results/e2e_small.csv scaling NS="1000 3000 10000 30000" REPS=20   # ~10 min
  submit scaling results/e2e_1e5.csv scaling NS=100000 REPS=10                      # ~8 min
  submit scaling results/e2e_2e5.csv scaling NS=200000 REPS=10                      # ~15 min
  submit scaling results/e2e_5e5_always.csv scaling NS=500000 REPS=5 POLICIES=always  # ~12 min
  submit scaling results/e2e_5e5_ess.csv    scaling NS=500000 REPS=5 POLICIES=ess     # ~9 min
  local pol m
  for pol in always ess; do                     # N=1e6: systematic/always ~18 min
    for m in multinomial systematic; do
      submit scaling "results/e2e_1e6_${pol}_${m}.csv" scaling NS=1000000 REPS=5 POLICIES=$pol METHODS=$m
    done
  done
  submit accuracy results/accuracy.csv accuracy NS="1000 10000 100000 1000000" TRAJS=cv  # ~5 min
  submit resample results/resample_small.csv resample NS="1000 3000 10000 30000 100000 300000"
  submit resample results/resample_1e6.csv   resample NS=1000000
  # N=3e6 and 1e7: fixed schedule only. Systematic is split by scan (~19 min each);
  # the parallel-scan half skips the sequential baseline the other half already runs.
  # 1e7 uses T=30 so one run costs the same as 3e6 x T=100 (speedup does not depend on T).
  local spec tag N T
  for spec in "3e6 3000000 100" "1e7 10000000 30"; do
    read -r tag N T <<< "$spec"
    local common=(NS=$N T=$T REPS=3 POLICIES=always)
    submit scaling "results/e2e_${tag}_multinomial.csv"        scaling "${common[@]}" METHODS=multinomial
    submit scaling "results/e2e_${tag}_systematic_scanseq.csv" scaling "${common[@]}" METHODS=systematic SCANS=seq
    submit scaling "results/e2e_${tag}_systematic_scanpar.csv" scaling "${common[@]}" METHODS=systematic SCANS=par RUN_SEQ=0
  done
  submit resample results/resample_3e6.csv   resample NS=3000000 REPS=11
  submit resample results/resample_1e7_a.csv resample NS=10000000 REPS=7 THREAD_LIST="1 2 3 4"
  submit resample results/resample_1e7_b.csv resample NS=10000000 REPS=7 THREAD_LIST="6 8 10 12"
  # E8 (opt-in group "balance"): load-balanced lookups L3d / L4 vs L3. Written to
  # results/balance_*.csv, which merge_results.sh does not touch; plot with
  # scripts/plot_balance.py.
  local bal=(DISTS=uniform,peaked,skewed,gap SET=balance CHUNKS=4,16,64)
  submit balance results/balance_resample_small.csv resample "${bal[@]}" \
    NS="1000 3000 10000 30000 100000 300000" REPS=21                                  # ~2 min
  submit balance results/balance_resample_large.csv resample "${bal[@]}" \
    NS="1000000 3000000 10000000" REPS=11                                             # ~3 min
  local e2e=(METHODS=systematic SCANS=par SYS_LOOKUPS="L3 L3d L4" POLICIES=always REPS=5)
  submit balance results/balance_e2e_cv.csv    scaling "${e2e[@]}" NS="100000 1000000" TRAJ=cv     # ~10 min
  submit balance results/balance_e2e_heart.csv scaling "${e2e[@]}" NS="100000 1000000" TRAJ=heart  # ~10 min
  echo "[$(date +%H:%M:%S)] done=$done_n  queued/running=$active (sent now: $sent)  not yet submitted=$waiting"
}

while true; do
  round
  (( active + waiting == 0 )) && break
  (( loop )) || { echo "run again later (or use --loop) to submit the rest"; exit 0; }
  sleep "$interval"
done

echo "all jobs finished. Jobs that did not complete normally today:"
sacct -n -X -u "$USER" -S today --format=JobID,JobName%40,State,Elapsed 2>/dev/null \
  | awk '$2 ~ /^pf-/ && $3 != "COMPLETED"' || true
echo "(delete the CSV of any TIMEOUT/FAILED job above and run this script again)"
echo "next: bash scripts/merge_results.sh && python3 scripts/plot.py"
