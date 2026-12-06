#!/usr/bin/env bash
# Merge the per-job CSVs written by scripts/submit_jobs.sh into the files plot.py reads:
#   results/e2e_*.csv       -> results/e2e.csv
#   results/resample_*.csv  -> results/resample.csv
# Usage: bash scripts/merge_results.sh   (then: python3 scripts/plot.py)
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob

merge() {  # merge <dest> <files...>
  local dest=$1; shift
  local files=() f
  for f in "$@"; do [[ -s $f && $f != "$dest" ]] && files+=("$f"); done
  if (( ${#files[@]} == 0 )); then echo "no input for $dest"; return; fi
  { head -1 "${files[0]}"; for f in "${files[@]}"; do tail -n +2 "$f"; done; } > "$dest"
  echo "$dest: $(( $(wc -l < "$dest") - 1 )) rows from ${#files[@]} files"
  for f in "${files[@]}"; do echo "    $(( $(wc -l < "$f") - 1 ))  $f"; done
}

merge results/e2e.csv results/e2e_*.csv
merge results/resample.csv results/resample_*.csv
