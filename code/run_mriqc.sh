#!/usr/bin/env bash
# Usage: run_mriqc.sh [NNC003 ...]   (no arguments: every subject). The group report is refreshed after.
set -euo pipefail
source "$(dirname "$0")/config.sh"

out="$DERIV/mriqc"
common=(--nprocs "$TOTAL_THREADS" --omp-nthreads $((TOTAL_THREADS < 4 ? TOTAL_THREADS : 4)) --mem-gb $((TOTAL_MEM_MB / 1000))
    -w "$WORK/mriqc" --no-sub --notrack)

run() {
    apptainer run --cleanenv "${BINDS[@]}" "$MRIQC_SIF" "$BIDS" "$out" "$@"
}

if (($#)); then
    run participant --participant-label "$@" "${common[@]}"
else
    run participant "${common[@]}"
fi
run group "${common[@]}"
