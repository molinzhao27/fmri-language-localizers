#!/usr/bin/env bash
# Run MRIQC on task runs, resting-state runs individually, and refresh the group report.
# Usage: run_mriqc.sh [SUB01 ...]   (no arguments: every subject). The group report is refreshed after.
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

# Run long high-resolution rest scans separately to limit peak memory.
if ((! ${#subs[@]})); then
    for d in "$BIDS"/sub-*/; do s=$(basename "$d"); subs+=("${s#sub-}"); done
fi
for sub in "${subs[@]}"; do
    tasks=()
    rest=()
    while IFS= read -r file; do
        if [[ "$file" == *_task-hcprest_* ]]; then
            rest+=("$file")
        else
            t=${file##*_task-}; tasks+=("${t%%_*}")
        fi
    done < <(find "$BIDS/sub-$sub" -name '*_bold.nii.gz' | sort)
    if ((${#tasks[@]})); then
        mkdir -p "$work_dir"
        filter="$work_dir/tasks-$sub.json"
        python3 -c 'import json,sys; print(json.dumps({"bold":{"task":sorted(set(sys.argv[1:]))}}))' "${tasks[@]}" > "$filter"
        run participant --participant-label "$sub" --bids-filter-file "$filter" "${common[@]}"
    else
        run participant --participant-label "$sub" -m T1w T2w "${common[@]}"
    fi
    # Process each hcprest run alone with Nipype's Linear plugin to stay within RAM
    for file in "${rest[@]}"; do
        dest="$WORK/mriqc/$(basename "$file" _bold.nii.gz)"
        mkdir -p "$dest"
        python3 - "$file" "$dest/filter.json" <<'PY'
import json, re, sys
from pathlib import Path
fields = {"task": "hcprest"}
for key, name in [("ses","session"),("run","run"),("dir","direction"),("acq","acquisition")]:
    m = re.search(rf"_{key}-([a-zA-Z0-9]+)_", Path(sys.argv[1]).name)
    if m:
        fields[name] = int(m[1]) if key=="run" else m[1]
Path(sys.argv[2]).write_text(json.dumps({"bold":fields}))
PY
        # Nipype can otherwise overlap GCOR and functional IQMs and exceed 30 GiB.
        printf 'plugin: Linear\n' > "$dest/linear.yml"
        run participant --participant-label "$sub" -m bold --bids-filter-file "$dest/filter.json" \
            --use-plugin "$dest/linear.yml" \
            --nprocs 2 --omp-nthreads 2 --mem-gb $((TOTAL_MEM_MB/1000)) -w "$dest" --no-sub --notrack
    done
done
run group "${common[@]}"
