#!/usr/bin/env bash
# Usage: run_mriqc.sh [NNC003 ...]   (no arguments: every subject). The group report is refreshed after.
set -euo pipefail
source "$(dirname "$0")/config.sh"

out="$DERIV/mriqc"
subs=()
for s in "$@"; do subs+=("${s#sub-}"); done
# Per-subject work dir when invoked for one subject so concurrent process_subject.sh runs don't collide.
work_dir="$WORK/mriqc"
((${#subs[@]} == 1)) && work_dir="$WORK/mriqc/sub-${subs[0]}"
common=(--nprocs "$TOTAL_THREADS" --omp-nthreads $((TOTAL_THREADS < 4 ? TOTAL_THREADS : 4)) --mem-gb $((TOTAL_MEM_MB / 1000))
    -w "$work_dir" --no-sub --notrack)

run() {
    "${MRIQC[@]}" "$BIDS" "$out" "$@"
}

if ((${#subs[@]})); then
    run participant --participant-label "${subs[@]}" "${common[@]}"
else
    run participant "${common[@]}"
fi
run group "${common[@]}"
