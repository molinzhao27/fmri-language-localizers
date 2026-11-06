#!/usr/bin/env bash
# Process one subject end to end, from BIDS data to a report page:
#   scan quality (MRIQC) -> preprocessing (fMRIPrep) -> onset correction -> task GLMs -> sanity checks
#   -> candidate array sites -> maps on the cortical surface -> report.
#
# Usage, on the processing machine:
#   code/process_subject.sh NNC004            start in the background and return immediately
#   code/process_subject.sh --fast NNC004     same, skipping FreeSurfer surfaces (~1 h instead of ~4 h)
#   PROJECT=/mnt/bigd/patients code/process_subject.sh P001    use a different dataset folder
#
# The subject must already be in $PROJECT/rawdata as BIDS (sub-<label>/ses-*/...).
# Progress: $PROJECT/logs/sub-<label>_pipeline.log. Result: $PROJECT/derivatives/reports/sub-<label>.html
# Re-running after a failure resumes: finished preprocessing steps are reused.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/config.sh"

fast=()
if [[ "${1:-}" == --fast ]]; then fast=(--fast); shift; fi
(($# == 1)) || { sed -n '2,13p' "$0" >&2; exit 1; }
sub=${1#sub-}
[[ -d "$BIDS/sub-$sub" ]] || { echo "no $BIDS/sub-$sub" >&2; exit 1; }

log="$LOGS/sub-${sub}_pipeline.log"
pidfile="$LOGS/sub-${sub}_pipeline.pid"
if [[ "${_PIPELINE_CHILD:-}" != 1 ]]; then
    # A process-name search would also match tmux/ssh command lines, so track the PID instead.
    if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
        echo "sub-$sub is already being processed (PID $(cat "$pidfile")); see $log" >&2; exit 1
    fi
    _PIPELINE_CHILD=1 nohup "$0" "${fast[@]}" "$sub" >>"$log" 2>&1 </dev/null &
    echo $! >"$pidfile"
    echo "started sub-$sub in the background"
    echo "  progress: tail -f $log"
    echo "  report:   $DERIV/reports/sub-$sub.html (when finished)"
    exit 0
fi

step() { echo; echo "=== $(date '+%F %T') $*"; }
trap 'step "FAILED (exit $?) - see the step log above"; echo FAILED >"$LOGS/sub-${sub}_status"' ERR
echo RUNNING >"$LOGS/sub-${sub}_status"

step "1/8 scan quality (MRIQC)"
"$here/run_mriqc.sh" "$sub"

step "2/8 preprocessing (fMRIPrep)"
"$here/run_fmriprep.sh" "${fast[@]}" "$sub"

step "3/8 events (trigger offset, trimming)"
python3 "$here/shift_events.py" --subject "$sub"

step "4/8 task GLMs"
"$here/run_firstlevel.sh" "$sub"

step "5/8 sanity checks (positive controls, null, timing)"
"$here/run_validate.sh" "$sub"

step "6/8 candidate array sites (left precentral)"
# Needs FreeSurfer surfaces (not with --fast) and the production task; the report omits it otherwise.
"$here/run_target.sh" "$sub" || echo "array-site step skipped or failed; continuing to the report"

step "7/8 maps on the cortical surface (report panels, 3D viewer)"
# Needs FreeSurfer surfaces (not with --fast); the report falls back to slices without them.
"$here/run_surface_report.sh" "$sub" || echo "surface step skipped or failed; continuing to the report"

step "8/8 report"
python3 "$here/make_report.py" "$sub"

echo DONE >"$LOGS/sub-${sub}_status"
step "DONE: $DERIV/reports/sub-$sub.html"
