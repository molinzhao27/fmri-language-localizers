#!/usr/bin/env bash
# Usage: run_fmriprep.sh [--fast] NNC003 [NNC001 ...]
#   --fast  skip FreeSurfer surface reconstruction (about 1 h per subject instead of 3-5 h).
#           Volumetric outputs are still produced; there are no cortical surfaces.
# Subjects given together run in parallel, sharing the machine's threads and memory.
# Exits non-zero if any subject fails.
set -euo pipefail
source "$(dirname "$0")/config.sh"

# The validator bundled with fMRIPrep rejects the free-text PilotDataNote key in the pilot's auditory
# localizer events.json files; the current validator (deno jsr:@bids/validator) passes the dataset.
extra=(--skip-bids-validation)
if [[ "${1:-}" == --fast ]]; then
    extra+=(--fs-no-reconall)
    shift
fi
(($#)) || { echo "give at least one subject label, e.g. NNC003" >&2; exit 1; }

n=$#
threads=$((TOTAL_THREADS / n)); ((threads >= 1)) || threads=1
mem=$((TOTAL_MEM_MB / n))
# Threads per step. Keep it fixed when resuming a run: it is part of the cached steps' inputs,
# so changing it makes fMRIPrep recompute them. TOTAL_THREADS can change freely.
omp=${OMP_THREADS:-$((threads < 4 ? threads : 4))}

pids=() logs=()
for sub in "$@"; do
    log="$LOGS/fmriprep_sub-${sub}_$(date +%Y%m%d-%H%M%S).log"
    # Fieldmaps count only when they are linked to the BOLD runs. Unlinked ones (NNC004/NNC005: one
    # acquired AP, the other left-right) are still picked up by fMRIPrep, which then applies neither
    # them nor the fieldmap-less correction, so they have to be ignored explicitly.
    sdc=()
    if ! grep -qsE '"(IntendedFor|B0FieldIdentifier)"' "$BIDS/sub-$sub"/fmap/*.json "$BIDS/sub-$sub"/ses-*/fmap/*.json; then
        sdc=(--ignore fieldmaps)
    fi
    echo "sub-$sub: $threads threads ($omp per step), $mem MB, log $log${sdc:+ (no linked fieldmaps: fieldmap-less correction)}"
    apptainer run --cleanenv "${BINDS[@]}" -B "$FS_LICENSE":/opt/freesurfer/license.txt \
        "$FMRIPREP_SIF" "$BIDS" "$DERIV/fmriprep" participant \
        --participant-label "$sub" \
        --fs-license-file /opt/freesurfer/license.txt \
        --output-spaces T1w MNI152NLin2009cAsym:res-2 fsnative \
        --use-syn-sdc warn "${sdc[@]}" \
        --nprocs "$threads" --omp-nthreads "$omp" --mem-mb "$mem" \
        -w "$WORK/fmriprep" --notrack --stop-on-first-crash \
        "${extra[@]}" >"$log" 2>&1 &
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
