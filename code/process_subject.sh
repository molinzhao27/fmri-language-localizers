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
# Last "===" line of the log and $PROJECT/logs/sub-<label>_status: DONE, DONE_REVIEW (complete, but a scientific
# control failed), INCOMPLETE_QC (no MRIQC here) or FAILED (the earlier results are back, or a WARNING says why not).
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
        *) sed -n '2,19p' "$0" >&2; exit 1 ;;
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
(($# == 1)) || { sed -n '2,19p' "$0" >&2; exit 1; }
sub=${1#sub-}
[[ $sub =~ ^[[:alnum:]]+$ ]] || { echo "ERROR: invalid subject label '$1' (expected alphanumeric, e.g. SUB01)" >&2; exit 1; }
[[ -d "$BIDS/sub-$sub" ]] || { echo "no $BIDS/sub-$sub" >&2; exit 1; }
# Without task runs, only the resting-state analysis applies.
has_tasks=0
[[ -n "$(find "$BIDS/sub-$sub/" -name '*_bold.nii.gz' ! -name '*_task-hcprest_*' | head -n 1)" ]] && has_tasks=1
if ((!has_tasks && ${#fast[@]})); then
    echo "ERROR: sub-$sub has only resting-state scans, which --fast skips. Run it without --fast." >&2
    exit 1
fi

log="$LOGS/sub-${sub}_pipeline.log"
pidfile="$LOGS/sub-${sub}_pipeline.pid"
lockfile="$LOGS/sub-${sub}_pipeline.lock"

if ! command -v flock >/dev/null 2>&1; then
    echo "ERROR: 'flock' is required for per-subject locking (util-linux on Linux; on macOS install via 'brew install flock' or run inside the Linux container)." >&2
    exit 1
fi

# Run a step in the background and wait for it, because bash only acts on a signal once the command in the
# foreground has ended, which can take hours. set -m gives the step a process group of its own.
in_step=0
run_step() {
    local rc=0
    in_step=1
    set -m
    "$@" </dev/null &
    set +m
    wait "$!" || rc=$?
    in_step=0
    return "$rc"
}
on_signal() {
    trap '' INT TERM HUP
    echo "Received SIG$1; stopping the current step"
    if ((in_step)); then stop_tree "${!:-}" 60; fi  # longer than run_fmriprep.sh waits for preprocess.py
    exit "$2"
}
run_cohort() {
    if command -v flock >/dev/null 2>&1; then
        flock "$LOGS/cohort.lock" "$@"
    else
        "$@"
    fi
}
already_running() {
    echo "sub-$sub is already being processed (PID $(cat "$pidfile" 2>/dev/null || echo unknown)); see $log" >&2
    echo "If that process is gone, a step of a killed run is still working: lsof $lockfile" >&2
    exit 1
}

# Re-launch detached in the background unless --foreground was passed
if [[ "${_PIPELINE_CHILD:-}" != 1 ]]; then
    # Test the per-subject flock directly so a stale pidfile from an aborted run never blocks restarts.
    flock -n "$lockfile" true || already_running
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
flock -n 9 || already_running
echo "$$" >"$pidfile"
archives="$(python3 "$here/preprocess.py" aside-folder "$sub")"
# This run's archive. Until the run has ended it contains .unfinished, which says "moved" once all of $managed is in
# the archive, and .lesion once it has a copy of the lesion outputs.
backup=""
managed=("events/sub-$sub" "firstlevel/sub-$sub" "validation/sub-$sub" "rest/sub-$sub"
         "surface/sub-$sub" "reports/sub-$sub.html")
rolled_back=0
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
filled() { [[ -d "$1" && -n "$(ls -A "$1")" ]]; }
prune_previous_backups() {
    local dirs=() d
    while IFS= read -r d; do
        [[ -n "$d" && -d "$d" ]] && dirs+=("$d")
    done < <(find "$archives" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | LC_ALL=C sort)
    local count=${#dirs[@]} i name only_copy=""
    # --fast sets the full resting-state and surface results aside without making new ones.
    for name in rest surface; do
        filled "$DERIV/$name/sub-$sub" && continue
        for ((i = count - 1; i >= 0; i--)); do
            if filled "${dirs[i]}/$name/sub-$sub"; then only_copy+="|${dirs[i]}|"; break; fi
        done
    done
    if ((count > 2)); then
        for ((i = 0; i < count - 2; i++)); do
            if [[ "$only_copy" == *"|${dirs[i]}|"* ]]; then
                echo "NOTE: keeping ${dirs[i]}, the only copy of this subject's full resting-state or surface results"
            elif [[ "${dirs[i]}" != "$backup" ]]; then
                rm -rf "${dirs[i]}" || echo "WARNING: failed to prune old backup ${dirs[i]}" >&2
            fi
        done
    fi
}
# Lesion outputs: back up only generated files. A human-edited desc-reviewed_mask.nii.gz is never moved.
lesion_dir="lesion/sub-$sub"
lesion_generated() {
    [[ -d "$DERIV/$lesion_dir" ]] || return 0
    (cd "$DERIV" && find "$lesion_dir" -type f ! -name '*_desc-reviewed_mask.nii.gz')
}
backup_lesion() {
    local f
    mkdir -p "$backup/$lesion_dir"
    while IFS= read -r f; do
        mkdir -p "$backup/$(dirname "$f")"
        cp -p "$DERIV/$f" "$backup/$f"
    done < <(lesion_generated)
    touch "$backup/.lesion"  # the copy is complete
}
# Move an output of a failed run to failed/, or else delete it: the earlier results have to come back.
put_away() {
    [[ -e "$DERIV/$1" ]] || return 0
    rm -rf "${backup:?}/failed/$1"
    { mkdir -p "$backup/failed/$(dirname "$1")" && mv "$DERIV/$1" "$backup/failed/$1"; } || rm -rf "${DERIV:?}/$1"
}
restore_lesion() {
    local f failed=0
    while IFS= read -r f; do
        put_away "$f" || failed=1
    done < <(lesion_generated)
    while IFS= read -r f; do  # linked, because a full disk has no room for a copy
        mkdir -p "$DERIV/$(dirname "$f")"
        ln "$backup/$f" "$DERIV/$f" 2>/dev/null || cp -p "$backup/$f" "$DERIV/$f" || failed=1
    done < <(cd "$backup" && find "$lesion_dir" -type f)
    return "$failed"
}
# Put back what the run of archive $backup had replaced. This goes only by the files that are there: the run, or this
# function itself, may have been killed at any point.
restore_outputs() {
    local item failed=0
    # If this run's fMRIPrep finished, its outputs stay, and so does the lesion mask they were made with.
    if [[ -e "$backup/.lesion" && -z "$(find "$DERIV/fmriprep/sub-$sub/.preprocessing_manifest.json" \
        -newer "$backup/.lesion" 2>/dev/null)" ]]; then
        if restore_lesion; then rm -rf "${backup:?}"/{.lesion,lesion}; else failed=1; fi
    fi
    if [[ -s "$backup/.unfinished" ]]; then  # all earlier outputs are in the archive, so any others are new
        rolled_back=1
        for item in "${managed[@]}"; do put_away "$item" || return 1; done
        : >"$backup/.unfinished"
    fi
    for item in "${managed[@]}"; do
        [[ -e "$backup/$item" ]] || continue
        rolled_back=1
        { put_away "$item" && mv "$backup/$item" "$DERIV/$item"; } || failed=1
    done
    return "$failed"
}
# Bring back the earlier results after this run failed, or an earlier one was killed. preprocess.py does so for its own.
undo() {
    local marker failed=0
    python3 "$here/preprocess.py" restore "$sub" || failed=1
    for marker in "$archives"/*/.unfinished; do
        [[ -e "$marker" ]] || continue
        backup="$(dirname "$marker")"
        if restore_outputs; then rm -f "$marker" "$backup/.lesion"; else failed=1; fi
        drop_empty
    done
    return "$failed"
}
# An archive without anything in it (the run failed early) must not push out an older one.
drop_empty() { find "$backup" -depth -type d -empty -delete 2>/dev/null || true; }
# On failure, restore backed-up subject outputs and rebuild cohort tables
finish() {
    local rc=$?
    set +e
    trap - EXIT
    trap '' INT TERM HUP  # nothing may interrupt putting the earlier outputs back
    if ((rc)); then
        step "FAILED (exit $rc). Restoring previous subject outputs."
        undo || echo "WARNING: not all earlier results are back in place, see above. The next start tries again." >&2
        if ((rolled_back)); then
            run_cohort python3 "$here/group_tables.py" || echo "WARNING: group_tables.py failed during rollback" >&2
            run_cohort python3 -c 'import sys;sys.path.insert(0,sys.argv[1]);import make_report;make_report.viewer_page()' "$here" \
                || echo "WARNING: make_report.viewer_page() failed during rollback" >&2
        fi
        echo FAILED >"$LOGS/sub-${sub}_status"
    fi
    drop_empty
    rm -f "$pidfile"
    flock -u 9  # a process that a step left behind would keep it locked
    exit "$rc"
}
trap finish EXIT
trap 'on_signal INT 130' INT
trap 'on_signal TERM 143' TERM
trap 'on_signal HUP 129' HUP
echo RUNNING >"$LOGS/sub-${sub}_status"
flags=(${fast[@]+"${fast[@]}"} ${reuse[@]+"${reuse[@]}"} ${reuse_qc[@]+"${reuse_qc[@]}"} ${lesion[@]+"${lesion[@]}"})
step "START sub-$sub${flags[*]+ ${flags[*]}}"

if compgen -G "$archives/*/.unfinished" >/dev/null; then echo "NOTE: the last run was killed. It is undone first."; fi
undo
backup="$archives/$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$backup"
touch "$backup/.unfinished"

python3 "$here/preprocess.py" plan "$sub" > "$LOGS/sub-${sub}_plan.json"
# Refuse outputs that cannot be reused now, not after hours of work.
if ((${#reuse[@]})); then
    run_step python3 "$here/preprocess.py" verify "$sub" ${fast[@]+"${fast[@]}"} --expect-version "$FMRIPREP_VERSION"
fi
if ((${#reuse_qc[@]})); then run_step python3 "$here/preprocess.py" check-qc "$sub"; fi
step "1/7 scan quality (MRIQC)"
qc_flags=()
status=DONE
if ((${#reuse_qc[@]})); then
    echo "Using the existing MRIQC results"
elif command -v apptainer >/dev/null 2>&1 || command -v mriqc >/dev/null 2>&1; then
    run_step "$here/run_mriqc.sh" "$sub"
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
        run_step "$here/run_lesion_seg.sh" "$sub"
    else
        if ! check_active_lesion; then
            echo "no lesion mask for sub-$sub" >&2
            exit 1
        fi
        run_step image_python "$here/lesion_seg.py" metrics "$sub"
    fi
    python3 "$here/preprocess.py" plan "$sub" > "$LOGS/sub-${sub}_plan.json"
elif check_active_lesion; then
    echo "Using the existing lesion mask: $active_lesion_info"
    backup_lesion
    run_step image_python "$here/lesion_seg.py" metrics "$sub"
fi

step "2/7 preprocessing and run inventory"
if ((!${#reuse[@]})); then run_step "$here/run_fmriprep.sh" ${fast[@]+"${fast[@]}"} "$sub"; fi
run_step python3 "$here/preprocess.py" verify "$sub" ${fast[@]+"${fast[@]}"}
if ((!${#fast[@]})) && check_active_lesion; then
    run_step image_python "$here/lesion_seg.py" project "$sub"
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
    mkdir -p "$backup/$(dirname "$item")" "$backup/failed/$(dirname "$item")"  # a full disk may have no room later
    if [[ -e "$DERIV/$item" ]]; then mv "$DERIV/$item" "$backup/$item"; fi
done
echo moved >"$backup/.unfinished"
# Preserve previous audit_* archives inside the fresh validation directory
if [[ -d "$backup/validation/sub-$sub" ]]; then
    mkdir -p "$DERIV/validation/sub-$sub"
    for archive in "$backup/validation/sub-$sub"/audit_*; do
        if [[ -d "$archive" ]]; then cp -a "$archive" "$DERIV/validation/sub-$sub/"; fi
    done
fi
run_step image_python "$here/check_outputs.py" record "$sub" ${fast[@]+"${fast[@]}"}
((has_tasks)) || echo "sub-$sub has no task runs: the task analyses and their checks are skipped"

step "3/7 events"
if ((has_tasks)); then
    run_step python3 "$here/shift_events.py" --subject "$sub"
    run_step image_python "$here/check_outputs.py" behavior "$sub"
fi

step "4/7 task GLMs and resting-state analysis"
if ((has_tasks)); then run_step "$here/run_firstlevel.sh" "$sub"; fi
if ((has_tasks && !${#fast[@]})); then run_step "$here/run_surface_glm.sh" "$sub"; fi
if ((!${#fast[@]})); then run_step "$here/run_resting_state.sh" "$sub"; fi

step "5/7 controls, calibration, visit replication and production blocks"
if ((has_tasks)); then
    run_step "$here/run_validate.sh" "$sub"
    if ((!${#fast[@]})); then
        run_step image_python "$here/surface_validation.py" "$sub"
        run_step image_python "$here/block_check.py" "$sub"
        run_step image_python "$here/regional_qc.py" "$sub"
    fi
    step "Block GLS, repeat runs and known-null simulations"
    if ((${#fast[@]})); then
        run_step image_python "$here/temporal.py" "$sub" --domain volume
    else
        run_step image_python "$here/temporal.py" "$sub"
        run_step image_python "$here/temporal_compare.py" "$sub"
        run_step image_python "$here/temporal_rest.py" "$sub"
    fi
    run_step image_python "$here/temporal_simulation.py" "$sub"
fi

step "6/7 surface panels and viewer"
if ((!${#fast[@]})); then run_step "$here/run_surface_report.sh" "$sub"; fi

step "7/7 report and output verification"
run_step run_cohort python3 "$here/make_report.py" "$sub"
verify_rc=0
run_step image_python "$here/check_outputs.py" verify "$sub" ${fast[@]+"${fast[@]}"} ${qc_flags[@]+"${qc_flags[@]}"} \
    || verify_rc=$?
if ((verify_rc == 3)); then
    # The outputs are complete and consistent, but a scientific control failed: someone has to look at them.
    [[ $status == DONE ]] || echo "Also $status: the scan quality was not checked"
    status=DONE_REVIEW
elif ((verify_rc)); then
    exit "$verify_rc"
fi
run_step run_cohort python3 "$here/group_tables.py"
trap '' INT TERM HUP  # the run is complete, and being stopped now would not undo it
echo "$status" >"$LOGS/sub-${sub}_status"
rm "$backup/.unfinished"
rm -f "$backup/.lesion"
prune_previous_backups
step "$status: $DERIV/reports/sub-$sub.html"
