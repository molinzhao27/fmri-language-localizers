#!/usr/bin/env bash
# Usage: run_fmriprep.sh [--fast] SUB01 [SUB02 ...]
#   --fast  skip FreeSurfer surface reconstruction (about 1 h per subject instead of 3-5 h).
#           Volumetric outputs are still produced; there are no cortical surfaces.
# Subjects given together run in parallel, sharing the machine's threads and memory.
# Exits non-zero if any subject fails.
set -euo pipefail
source "$(dirname "$0")/config.sh"

# The validator bundled with fMRIPrep rejects the free-text PilotDataNote key in the pilot's auditory
# localizer events.json files; the current validator (deno jsr:@bids/validator) passes the dataset.
extra=()
if [[ "${1:-}" == --fast ]]; then
    extra+=(--fast)
    shift
fi
(($#)) || { echo "give at least one subject label, e.g. SUB01" >&2; exit 1; }

# Split available CPU threads and RAM evenly across parallel subjects
n=$#
threads=$((TOTAL_THREADS / n)); ((threads >= 1)) || threads=1
mem=$((TOTAL_MEM_MB / n))
# Threads per step. Keep it fixed when resuming a run: it is part of the cached steps' inputs,
# so changing it makes fMRIPrep recompute them. TOTAL_THREADS can change freely.
omp=${OMP_THREADS:-$((threads < 4 ? threads : 4))}

pids=() logs=()
for raw_sub in "$@"; do
    sub=${raw_sub#sub-}
    log="$LOGS/fmriprep_sub-${sub}_$(date +%Y%m%d-%H%M%S).log"
    echo "sub-$sub: session-specific preprocessing, log $log"
    python3 "$CODE/preprocess.py" run "$sub" "${extra[@]}" --license "$FS_LICENSE_IN_IMAGE" \
        --threads "$threads" --omp "$omp" --mem "$mem" -- "${FMRIPREP[@]}" >"$log" 2>&1 &
    pids+=($!) logs+=("$log")
done

failed=0
for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}" || ! grep -q "fMRIPrep finished successfully" "${logs[$i]}"; then
        echo "FAILED: see ${logs[$i]}" >&2
        failed=1
    fi
done
((failed == 0)) && echo "done; reports in $DERIV/fmriprep/sub-*.html"
exit $failed
