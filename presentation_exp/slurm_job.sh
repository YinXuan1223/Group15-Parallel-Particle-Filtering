#!/usr/bin/env bash
# Slurm job for the presentation experiment (same node type as scripts/slurm_job.sh).
#   cd presentation_exp
#   run -c 12 -- make EXTRA="-march=native"      # build once on a compute node
#   sbatch slurm_job.sh                           # ~3 min with the defaults
# Knobs of run_steps.sh pass through: THREADS=6 OUT=results/steps_p6.csv sbatch slurm_job.sh
#SBATCH -A pp
#SBATCH -p class_nodes
#SBATCH --gres=gpu:nvidia_geforce_gtx_1060_6gb:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 12
#SBATCH --time=00:30:00
#SBATCH --job-name=pf-present
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
echo "[job] host=$(hostname) start=$(date -Is)" >&2
lscpu > results/machine_info.txt 2>/dev/null || true
bash run_steps.sh
echo "[job] end=$(date -Is)" >&2
