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
for raw_sub in "$@"; do
    sub=${raw_sub#sub-}
    log="$LOGS/fmriprep_sub-${sub}_$(date +%Y%m%d-%H%M%S).log"
    # Fieldmaps count only when they are linked to the BOLD runs. Unlinked ones (NNC004/NNC005: one
    # acquired AP, the other left-right) are still picked up by fMRIPrep, which then applies neither
    # them nor the fieldmap-less correction, so they have to be ignored explicitly.
    linked_fmaps=0
    unlinked_dirs=()
    for fmap_dir in "$BIDS/sub-$sub/fmap" "$BIDS/sub-$sub"/ses-*/fmap; do
        [[ -d "$fmap_dir" ]] || continue
        compgen -G "$fmap_dir/*.json" >/dev/null || continue
        if grep -qsE '"(IntendedFor|B0FieldIdentifier)"' "$fmap_dir"/*.json; then
            linked_fmaps=1
        else
            unlinked_dirs+=("$fmap_dir")
        fi
    done
    sdc=()
    if ((linked_fmaps == 0)); then
        sdc=(--ignore fieldmaps)
    elif ((${#unlinked_dirs[@]} > 0)); then
        echo "WARNING sub-$sub: unlinked fieldmaps in ${unlinked_dirs[*]} alongside linked fieldmaps in another session; remove or .bidsignore the unlinked pair so fMRIPrep uses SyN on that session" >&2
    fi
    echo "sub-$sub: $threads threads ($omp per step), $mem MB, log $log${sdc:+ (no linked fieldmaps: fieldmap-less correction)}"
    "${FMRIPREP[@]}" "$BIDS" "$DERIV/fmriprep" participant \
        --participant-label "$sub" \
        --fs-license-file "$FS_LICENSE_IN_IMAGE" \
        --output-spaces T1w MNI152NLin2009cAsym:res-2 fsnative \
        --use-syn-sdc warn "${sdc[@]}" \
        --nprocs "$threads" --omp-nthreads "$omp" --mem-mb "$mem" \
        -w "$WORK/fmriprep/sub-$sub" --notrack --stop-on-first-crash \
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
