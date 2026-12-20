#!/usr/bin/env bash
# Process one subject end to end, from BIDS data to a report page:
#   scan quality (MRIQC) -> preprocessing (fMRIPrep) -> onset correction -> task GLMs -> sanity checks
#   -> maps on the cortical surface -> report.
#
# Usage, on the processing machine:
#   code/process_subject.sh SUB01            start in the background and return immediately
#   code/process_subject.sh --fast SUB01     same, skipping FreeSurfer surfaces (~1 h instead of ~4 h)
#   PROJECT=/mnt/bigd/patients code/process_subject.sh P001    use a different dataset folder
#   code/process_subject.sh --foreground SUB01   stay in the foreground and write to the terminal, for a job queue
#   code/process_subject.sh --lesion P001    stroke patients: segment the lesion (nnU-Net, step 1.5) and
#                                            give it to fMRIPrep as a registration cost-function mask
#   code/process_subject.sh --reuse-lesion P001  use the existing (or reviewed) lesion mask, no inference
#
# The subject must already be in $PROJECT/rawdata as BIDS (sub-<label>/ses-*/...).
# Progress: $PROJECT/logs/sub-<label>_pipeline.log. Result: $PROJECT/derivatives/reports/sub-<label>.html
# Re-running after a failure resumes: finished preprocessing steps are reused.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/config.sh"

fast=()
reuse=()
reuse_qc=()
lesion=()
want_lesion=0
want_reuse_lesion=0
while [[ "${1:-}" == --* ]]; do
    case $1 in
        --fast) fast=(--fast) ;;
        --reuse-preproc) reuse=(--reuse-preproc) ;;
        --reuse-qc) reuse_qc=(--reuse-qc) ;;
        --lesion) want_lesion=1; lesion=(--lesion) ;;
        --reuse-lesion) want_reuse_lesion=1; lesion=(--reuse-lesion) ;;
        --foreground) _PIPELINE_CHILD=1 ;;
        *) sed -n '2,17p' "$0" >&2; exit 1 ;;
    esac
    shift
done
if ((want_lesion && want_reuse_lesion)); then
    echo "ERROR: --lesion and --reuse-lesion cannot be combined" >&2
    exit 1
fi
if ((want_lesion && ${#reuse[@]})); then
    echo "ERROR: --lesion and --reuse-preproc cannot be combined (a new lesion mask requires re-running fMRIPrep)" >&2
    exit 1
fi
(($# == 1)) || { sed -n '2,17p' "$0" >&2; exit 1; }
sub=${1#sub-}
[[ $sub =~ ^[[:alnum:]]+$ ]] || { echo "ERROR: invalid subject label '$1' (expected alphanumeric, e.g. SUB01)" >&2; exit 1; }
[[ -d "$BIDS/sub-$sub" ]] || { echo "no $BIDS/sub-$sub" >&2; exit 1; }

log="$LOGS/sub-${sub}_pipeline.log"
pidfile="$LOGS/sub-${sub}_pipeline.pid"
lockfile="$LOGS/sub-${sub}_pipeline.lock"

if ! command -v flock >/dev/null 2>&1; then
    echo "ERROR: 'flock' is required for per-subject locking (util-linux on Linux; on macOS install via 'brew install flock' or run inside the Linux container)." >&2
    exit 1
fi

run_cohort() {
    if command -v flock >/dev/null 2>&1; then
        flock "$LOGS/cohort.lock" "$@"
    else
        "$@"
    fi
}

# Re-launch detached in the background unless --foreground was passed
if [[ "${_PIPELINE_CHILD:-}" != 1 ]]; then
    # Test the per-subject flock directly so a stale pidfile from an aborted run never blocks restarts.
    if ! flock -n "$lockfile" true; then
        active_pid=""
        [[ -f "$pidfile" ]] && active_pid="$(cat "$pidfile" 2>/dev/null || true)"
        echo "sub-$sub is already being processed${active_pid:+ (PID $active_pid)}; see $log" >&2
        exit 1
    fi
    _PIPELINE_CHILD=1 nohup "$0" ${fast[@]+"${fast[@]}"} ${reuse[@]+"${reuse[@]}"} \
        ${reuse_qc[@]+"${reuse_qc[@]}"} ${lesion[@]+"${lesion[@]}"} "$sub" >>"$log" 2>&1 </dev/null &
    echo "started sub-$sub in the background (PID $!)"
    echo "  progress: tail -f $log"
    echo "  report:   $DERIV/reports/sub-$sub.html (when finished)"
    exit 0
fi

step() { echo; echo "=== $(date '+%F %T') $*"; }
# Hold an exclusive per-subject lock and back up prior outputs for rollback on failure
exec 9>"$lockfile"
flock -n 9 || { echo "sub-$sub already processing" >&2; exit 1; }
echo "$$" >"$pidfile"
backup="$WORK/previous/sub-$sub/$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$backup"
managed=("events/sub-$sub" "firstlevel/sub-$sub" "validation/sub-$sub" "rest/sub-$sub"
         "surface/sub-$sub" "reports/sub-$sub.html")
started=()
active_lesion_info=""
# Query active lesion mask: 0 = active mask found, 1 = no active mask, >1 = unexpected error (abort).
check_active_lesion() {
    local out rc=0
    set +e
    out="$(python3 "$here/lesion_seg.py" active "$sub")"
    rc=$?
    set -e
    if ((rc == 0)); then
        active_lesion_info="$out"
        return 0
    elif ((rc == 1)); then
        active_lesion_info=""
        return 1
    else
        echo "ERROR: lesion_seg.py active $sub failed unexpectedly (exit $rc)" >&2
        exit "$rc"
    fi
}
prune_previous_backups() {
    local prev_dir="$WORK/previous/sub-$sub"
    [[ -d "$prev_dir" ]] || return 0
    local dirs=() d
    while IFS= read -r d; do
        [[ -n "$d" && -d "$d" ]] && dirs+=("$d")
    done < <(find "$prev_dir" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | LC_ALL=C sort)
    local count=${#dirs[@]}
    if ((count > 2)); then
        local i
        for ((i = 0; i < count - 2; i++)); do
            if [[ "${dirs[i]}" != "$backup" ]]; then
                rm -rf "${dirs[i]}" || echo "WARNING: failed to prune old backup ${dirs[i]}" >&2
            fi
        done
    fi
}
# Lesion outputs: back up only generated files. A human-edited desc-reviewed_mask.nii.gz is never moved.
lesion_dir="lesion/sub-$sub"
lesion_backed=0
lesion_generated() {
    [[ -d "$DERIV/$lesion_dir" ]] || return 0
    (cd "$DERIV" && find "$lesion_dir" -type f ! -name '*_desc-reviewed_mask.nii.gz')
}
backup_lesion() {
    local f
    ((lesion_backed)) && return 0
    while IFS= read -r f; do
        mkdir -p "$backup/$(dirname "$f")"
        cp -p "$DERIV/$f" "$backup/$f"
    done < <(lesion_generated)
    lesion_backed=1
}
restore_lesion() {
    local f
    while IFS= read -r f; do
        [[ -n "$f" ]] || continue
        mkdir -p "$backup/failed/$(dirname "$f")" || echo "WARNING: failed to create $backup/failed/$(dirname "$f")" >&2
        mv "$DERIV/$f" "$backup/failed/$f" || echo "WARNING: failed to move $DERIV/$f to $backup/failed/$f" >&2
    done < <(lesion_generated || true)
    if [[ -d "$backup/$lesion_dir" ]]; then
        while IFS= read -r f; do
            [[ -n "$f" ]] || continue
            mkdir -p "$DERIV/$(dirname "$f")" || echo "WARNING: failed to create $DERIV/$(dirname "$f")" >&2
            cp -p "$backup/$f" "$DERIV/$f" || echo "WARNING: failed to restore $backup/$f to $DERIV/$f" >&2
        done < <( (cd "$backup" && find "$lesion_dir" -type f) || true )
    fi
}
# On failure, restore backed-up subject outputs and rebuild cohort tables
finish() {
    local rc=$? item
    set +e
    trap - EXIT
    if ((rc)); then
        echo FAILED > "$LOGS/sub-${sub}_status" || true
        step "FAILED (exit $rc). Restoring previous subject outputs."
        if ((lesion_backed)); then
            restore_lesion || echo "WARNING: restore_lesion encountered errors" >&2
        fi
        for item in ${started[@]+"${started[@]}"}; do
            if [[ -e "$DERIV/$item" ]]; then
                mkdir -p "$backup/failed/$(dirname "$item")" || echo "WARNING: failed to create $backup/failed/$(dirname "$item")" >&2
                mv "$DERIV/$item" "$backup/failed/$item" || echo "WARNING: failed to move $DERIV/$item to $backup/failed/$item" >&2
            fi
            if [[ -e "$backup/$item" ]]; then
                mkdir -p "$DERIV/$(dirname "$item")" || echo "WARNING: failed to create $DERIV/$(dirname "$item")" >&2
                mv "$backup/$item" "$DERIV/$item" || echo "WARNING: failed to restore $backup/$item to $DERIV/$item" >&2
            fi
        done
        if ((${#started[@]})); then
            run_cohort python3 "$here/group_tables.py" || echo "WARNING: group_tables.py failed during rollback" >&2
            run_cohort python3 -c 'import sys;sys.path.insert(0,sys.argv[1]);import make_report;make_report.viewer_page()' "$here" \
                || echo "WARNING: make_report.viewer_page() failed during rollback" >&2
        fi
    fi
    rm -f "$pidfile" || true
    exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo RUNNING >"$LOGS/sub-${sub}_status"

python3 "$here/preprocess.py" plan "$sub" > "$LOGS/sub-${sub}_plan.json"
step "1/7 scan quality (MRIQC)"
qc_flags=()
status=DONE
if ((${#reuse_qc[@]})); then
    echo "Checking archived MRIQC at completion"
elif command -v apptainer >/dev/null 2>&1 || command -v mriqc >/dev/null 2>&1; then
    "$here/run_mriqc.sh" "$sub"
else
    echo "MRIQC unavailable here. Run the QC container and regenerate the report."
    qc_flags=(--skip-qc)
    status=INCOMPLETE_QC
fi

# Step 1.5: opt-in stroke lesion segmentation, before fMRIPrep so the mask reaches its registration.
if ((${#lesion[@]})); then
    step "1.5/7 lesion segmentation (nnU-Net, Truzman et al. 2026)"
    backup_lesion
    if [[ ${lesion[0]} == --lesion ]]; then
        "$here/run_lesion_seg.sh" "$sub"
    else
        if ! check_active_lesion; then
            echo "no lesion mask for sub-$sub" >&2
            exit 1
        fi
        image_python "$here/lesion_seg.py" metrics "$sub"
    fi
    python3 "$here/preprocess.py" plan "$sub" > "$LOGS/sub-${sub}_plan.json"
elif check_active_lesion; then
    echo "Using the existing lesion mask: $active_lesion_info"
    backup_lesion
    image_python "$here/lesion_seg.py" metrics "$sub"
fi

step "2/7 preprocessing and run inventory"
if ((!${#reuse[@]})); then "$here/run_fmriprep.sh" ${fast[@]+"${fast[@]}"} "$sub"; fi
python3 "$here/preprocess.py" verify "$sub" ${fast[@]+"${fast[@]}"}
if ((!${#fast[@]})) && check_active_lesion; then
    backup_lesion
    image_python "$here/lesion_seg.py" project "$sub"
fi
if ((${#fast[@]})); then
    archived_fast=()
    for d in "rest/sub-$sub" "surface/sub-$sub"; do
        [[ -e "$DERIV/$d" ]] && archived_fast+=("$d")
    done
    if ((${#archived_fast[@]})); then
        echo "WARNING: --fast skips surface and resting-state analysis; existing outputs (${archived_fast[*]}) will be archived to $backup and not regenerated." >&2
    fi
fi
for item in "${managed[@]}"; do
    if [[ -e "$DERIV/$item" ]]; then
        mkdir -p "$backup/$(dirname "$item")"
        mv "$DERIV/$item" "$backup/$item"
    fi
    started+=("$item")
done
# Preserve previous audit_* archives inside the fresh validation directory
if [[ -d "$backup/validation/sub-$sub" ]]; then
    mkdir -p "$DERIV/validation/sub-$sub"
    for archive in "$backup/validation/sub-$sub"/audit_*; do
        if [[ -d "$archive" ]]; then cp -a "$archive" "$DERIV/validation/sub-$sub/"; fi
    done
fi
image_python "$here/check_outputs.py" record "$sub" ${fast[@]+"${fast[@]}"}

step "3/7 events"
python3 "$here/shift_events.py" --subject "$sub"
image_python "$here/check_outputs.py" behavior "$sub"

step "4/7 task GLMs and resting-state analysis"
"$here/run_firstlevel.sh" "$sub"
if ((!${#fast[@]})); then
    "$here/run_surface_glm.sh" "$sub"
    "$here/run_resting_state.sh" "$sub"
fi

step "5/7 controls, calibration, visit replication and production blocks"
"$here/run_validate.sh" "$sub"
if ((!${#fast[@]})); then
    image_python "$here/surface_validation.py" "$sub"
    image_python "$here/block_check.py" "$sub"
    image_python "$here/regional_qc.py" "$sub"
fi

step "Block GLS, repeat runs and known-null simulations"
if ((${#fast[@]})); then
    image_python "$here/temporal.py" "$sub" --domain volume
else
    image_python "$here/temporal.py" "$sub"
    image_python "$here/temporal_compare.py" "$sub"
    image_python "$here/temporal_rest.py" "$sub"
fi
image_python "$here/temporal_simulation.py" "$sub"

step "6/7 surface panels and viewer"
if ((!${#fast[@]})); then "$here/run_surface_report.sh" "$sub"; fi

step "7/7 report and output verification"
run_cohort python3 "$here/make_report.py" "$sub"
image_python "$here/check_outputs.py" verify "$sub" ${fast[@]+"${fast[@]}"} ${qc_flags[@]+"${qc_flags[@]}"}
run_cohort python3 "$here/group_tables.py"
echo "$status" >"$LOGS/sub-${sub}_status"
prune_previous_backups
step "$status: $DERIV/reports/sub-$sub.html"
