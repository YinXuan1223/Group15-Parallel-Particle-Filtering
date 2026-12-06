#!/usr/bin/env bash
# Slurm job for the course cluster (partition class_nodes; GTX 1060 nodes are
# KVM guests on an i5-10500 host: 12 vCPUs = 6 physical cores x 2 HT).
#
# Usage:  [VAR=value ...] sbatch scripts/slurm_job.sh <scaling|resample|accuracy|all>
# sbatch exports the submitting shell's environment, so the run_*.sh knobs
# (NS, T, REPS, WARMUP, POLICIES, THREAD_LIST, TRAJ, OUT, ...) pass straight through:
#   NS="1000 3000" REPS=20 OUT=results/e2e_small.csv sbatch scripts/slurm_job.sh scaling
#
# Build once beforehand on a compute node:  run -c 12 -- make EXTRA="-march=native"
#
# -c 12 takes every vCPU of the node, so no other job shares its cores, L3 or
# memory bandwidth (each node has 2 GPUs, so with fewer CPUs a second job could
# land on it). The GPU type pins all jobs to identical i5-10500 nodes.
#SBATCH -A pp
#SBATCH -p class_nodes
#SBATCH --gres=gpu:nvidia_geforce_gtx_1060_6gb:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 12
#SBATCH --time=00:30:00
#SBATCH --job-name=pf-bench
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

what=${1:-all}
# Include 3 and 6 (the physical core count) so the HT knee is visible.
export THREAD_LIST=${THREAD_LIST:-"1 2 3 4 6 8 10 12"}
echo "[job] host=$(hostname) start=$(date -Is) what=$what THREAD_LIST={ $THREAD_LIST }" >&2

[[ -x build/pf_main ]] || { echo "build/pf_main missing: run 'run -c 12 -- make' first" >&2; exit 1; }

case $what in
  scaling)  bash scripts/run_scaling.sh ;;
  resample) bash scripts/run_resample_bench.sh ;;
  accuracy) bash scripts/run_accuracy.sh ;;
  all)      bash scripts/run_scaling.sh
            bash scripts/run_resample_bench.sh
            bash scripts/run_accuracy.sh ;;
  *)        echo "unknown target '$what' (scaling|resample|accuracy|all)" >&2; exit 1 ;;
esac
echo "[job] end=$(date -Is)" >&2
