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
raw_subs=()
while (($# > 0)); do
    case "$1" in
        --fast)
            extra=(--fast)
            shift
            ;;
        --)
            shift
            while (($# > 0)); do
                raw_subs+=("$1")
                shift
            done
            ;;
        -*)
            echo "ERROR: unknown option '$1'" >&2
            sed -n '2,6p' "$0" >&2
            exit 1
            ;;
        *)
            raw_subs+=("$1")
            shift
            ;;
    esac
done
((${#raw_subs[@]})) || { echo "give at least one subject label, e.g. SUB01" >&2; exit 1; }

subs=()
for raw_sub in "${raw_subs[@]}"; do
    sub=${raw_sub#sub-}
    if [[ ! "$sub" =~ ^[A-Za-z0-9]+$ ]]; then
        echo "ERROR: invalid subject label '$raw_sub' (expected alphanumeric, e.g. SUB01)" >&2
        exit 1
    fi
    subs+=("$sub")
done

# Split available CPU threads and RAM evenly across parallel subjects
n=${#subs[@]}
threads=$((TOTAL_THREADS / n)); ((threads >= 1)) || threads=1
mem=$((TOTAL_MEM_MB / n))
if ((mem < 6000)); then
    if ((n > 1)); then
        echo "ERROR: per-subject memory (${mem} MB = ${TOTAL_MEM_MB} MB / ${n} subjects) is below 6000 MB; run fewer subjects in parallel or increase TOTAL_MEM_MB." >&2
        exit 1
    fi
    echo "WARNING: per-subject memory (${mem} MB) is below the recommended 6000 MB minimum." >&2
fi
# Threads per step. Keep it fixed when resuming a run: it is part of the cached steps' inputs,
# so changing it makes fMRIPrep recompute them. TOTAL_THREADS can change freely.
omp=${OMP_THREADS:-$((threads < 4 ? threads : 4))}

pids=() logs=()

cleanup_children() {
    local sig=$1 rc=$2 pid stopping=()
    trap '' INT TERM HUP
    echo "Received SIG${sig}; terminating ${#pids[@]} fMRIPrep worker(s)..." >&2
    # preprocess.py needs up to 20 seconds to end fMRIPrep and then puts the earlier outputs back
    for pid in ${pids[@]+"${pids[@]}"}; do
        stop_tree "$pid" 40 &
        stopping+=("$!")
    done
    wait ${stopping[@]+"${stopping[@]}"} ${pids[@]+"${pids[@]}"} 2>/dev/null || true
    exit "$rc"
}
trap 'cleanup_children INT 130' INT
trap 'cleanup_children TERM 143' TERM
trap 'cleanup_children HUP 129' HUP

for sub in "${subs[@]}"; do
    log="$LOGS/fmriprep_sub-${sub}_$(date +%Y%m%d-%H%M%S).log"
    echo "sub-$sub: session-specific preprocessing, log $log"
    python3 "$CODE/preprocess.py" run "$sub" ${extra[@]+"${extra[@]}"} --license "$FS_LICENSE_IN_IMAGE" \
        --threads "$threads" --omp "$omp" --mem "$mem" -- "${FMRIPREP[@]}" >"$log" 2>&1 &
    pids+=($!) logs+=("$log")
done

failed=0
for ((i = 0; i < ${#pids[@]}; i++)); do
    if ! wait "${pids[$i]}" || ! grep -q "fMRIPrep finished successfully" "${logs[$i]}"; then
        echo "FAILED: see ${logs[$i]}" >&2
        failed=1
    fi
    grep -E "^(NOTE|ERROR):" "${logs[$i]}" || true  # what was kept, moved or refused
done
((failed == 0)) && echo "done; reports in $DERIV/fmriprep/sub-*.html"
exit $failed
