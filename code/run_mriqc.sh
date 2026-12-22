#!/usr/bin/env bash
# Run MRIQC on task runs, resting-state runs individually, and refresh the group report.
# Usage: run_mriqc.sh [SUB01 ...]   (no arguments: every subject). The group report is refreshed after.
set -euo pipefail
shopt -s nullglob
source "$(dirname "$0")/config.sh"

out="$DERIV/mriqc"
mkdir -p "$out"
subs=()
for s in "$@"; do
    sub="${s#sub-}"
    if [[ ! "$sub" =~ ^[A-Za-z0-9]+$ ]]; then
        echo "ERROR: invalid subject label '$s' (expected alphanumeric, e.g. SUB01)" >&2
        exit 1
    fi
    subs+=("$sub")
done
# Per-subject work dir when invoked for one subject so concurrent process_subject.sh runs don't collide.
work_dir="$WORK/mriqc"
((${#subs[@]} == 1)) && work_dir="$WORK/mriqc/sub-${subs[0]}"
nprocs=$((TOTAL_THREADS >= 1 ? TOTAL_THREADS : 1))
omp_nthreads=$((nprocs < 4 ? nprocs : 4))
rest_nprocs=$((nprocs < 2 ? nprocs : 2))
mem_gb=$((TOTAL_MEM_MB / 1000))
((mem_gb >= 1)) || mem_gb=1
common=(--nprocs "$nprocs" --omp-nthreads "$omp_nthreads" --mem-gb "$mem_gb"
    -w "$work_dir" --no-sub --notrack)

run() {
    "${MRIQC[@]}" "$BIDS" "$out" "$@"
}

# Run long high-resolution rest scans separately to limit peak memory.
if ((! ${#subs[@]})); then
    for d in "$BIDS"/sub-*/; do
        s=$(basename "$d")
        subs+=("${s#sub-}")
    done
fi
((${#subs[@]})) || { echo "ERROR: no subjects found in $BIDS" >&2; exit 1; }

for sub in ${subs[@]+"${subs[@]}"}; do
    [[ -d "$BIDS/sub-$sub" ]] || { echo "ERROR: no $BIDS/sub-$sub" >&2; exit 1; }
    tasks=()
    rest=()
    while IFS= read -r file; do
        [[ -n "$file" ]] || continue
        if [[ "$file" == *_task-hcprest_* ]]; then
            rest+=("$file")
        else
            t=${file##*_task-}; tasks+=("${t%%_*}")
        fi
    done < <(find "$BIDS/sub-$sub/" -name '*_bold.nii.gz' | sort)
    if ((${#tasks[@]})); then
        mkdir -p "$work_dir"
        filter="$work_dir/tasks-$sub.json"
        python3 -c 'import json,sys; print(json.dumps({"bold":{"task":sorted(set(sys.argv[1:]))}}))' ${tasks[@]+"${tasks[@]}"} > "$filter"
        run participant --participant-label "$sub" --bids-filter-file "$filter" "${common[@]}"
    else
        run participant --participant-label "$sub" -m T1w T2w "${common[@]}"
    fi
    # Process each hcprest run alone with Nipype's Linear plugin to stay within RAM
    for file in ${rest[@]+"${rest[@]}"}; do
        dest="$WORK/mriqc/$(basename "$file" _bold.nii.gz)"
        mkdir -p "$dest"
        python3 - "$file" "$dest/filter.json" <<'PY'
import json, re, sys
from pathlib import Path
fields = {"task": "hcprest"}
for key, name in [
    ("ses", "session"),
    ("run", "run"),
    ("dir", "direction"),
    ("acq", "acquisition"),
    ("echo", "echo"),
    ("part", "part"),
]:
    m = re.search(rf"_{key}-([a-zA-Z0-9]+)_", Path(sys.argv[1]).name)
    if m:
        fields[name] = int(m[1]) if key in ("run", "echo") and m[1].isdigit() else m[1]
Path(sys.argv[2]).write_text(json.dumps({"bold": fields}))
PY
        # Nipype can otherwise overlap GCOR and functional IQMs and exceed 30 GiB.
        printf 'plugin: Linear\n' > "$dest/linear.yml"
        run participant --participant-label "$sub" -m bold --bids-filter-file "$dest/filter.json" \
            --use-plugin "$dest/linear.yml" \
            --nprocs "$rest_nprocs" --omp-nthreads "$rest_nprocs" --mem-gb "$mem_gb" -w "$dest" --no-sub --notrack
    done
done
if command -v flock >/dev/null 2>&1; then
    flock "$LOGS/cohort.lock" "${MRIQC[@]}" "$BIDS" "$out" group "${common[@]}"
else
    run group "${common[@]}"
fi
