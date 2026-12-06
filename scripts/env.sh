#!/usr/bin/env bash
# Common environment for all experiments: thread pinning + thread list.
export OMP_PROC_BIND=${OMP_PROC_BIND:-close}
export OMP_PLACES=${OMP_PLACES:-cores}

if [[ -z "${PHYS_CORES:-}" ]]; then
  # `|| true`: without lscpu (e.g. Git Bash) the pipeline fails under pipefail.
  cores=$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l || true)
  allowed=$(nproc)                       # respects cgroup / Slurm limits
  [[ "$cores" -ge 1 ]] || cores=$allowed
  PHYS_CORES=$(( cores < allowed ? cores : allowed ))
fi
if [[ -z "${THREAD_LIST:-}" ]]; then      # 1 2 4 ... up to the physical core count
  THREAD_LIST=""; p=1
  while (( p < PHYS_CORES )); do THREAD_LIST+="$p "; p=$((p * 2)); done
  THREAD_LIST+="$PHYS_CORES"
fi
export PHYS_CORES THREAD_LIST
echo "[env] host=$(hostname) physical_cores=$PHYS_CORES threads={ $THREAD_LIST }" \
     "OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES" >&2
