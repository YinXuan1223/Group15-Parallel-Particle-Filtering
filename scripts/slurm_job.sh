#!/usr/bin/env bash
# Template for servers that use Slurm. Adjust partition / cpus to your cluster.
#SBATCH --job-name=pf-bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
make -s
OMP_NUM_THREADS=4 ./build/test_correctness
bash scripts/run_scaling.sh
bash scripts/run_resample_bench.sh
bash scripts/run_accuracy.sh
