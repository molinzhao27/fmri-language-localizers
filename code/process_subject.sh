#!/usr/bin/env bash
# Process one subject end to end, from BIDS data to a report page:
#   scan quality (MRIQC) -> preprocessing (fMRIPrep) -> onset correction -> task GLMs -> sanity checks
#   -> maps on the cortical surface -> report.
#
# Usage, on the processing machine:
#   code/process_subject.sh NNC004            start in the background and return immediately
#   code/process_subject.sh --fast NNC004     same, skipping FreeSurfer surfaces (~1 h instead of ~4 h)
#   PROJECT=/mnt/bigd/patients code/process_subject.sh P001    use a different dataset folder
#   code/process_subject.sh --foreground NNC004   stay in the foreground and write to the terminal, for a job queue
#
# The subject must already be in $PROJECT/rawdata as BIDS (sub-<label>/ses-*/...).
# Progress: $PROJECT/logs/sub-<label>_pipeline.log. Result: $PROJECT/derivatives/reports/sub-<label>.html
# Re-running after a failure resumes: finished preprocessing steps are reused.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/config.sh"

fast=()
while [[ "${1:-}" == --* ]]; do
    case $1 in
        --fast) fast=(--fast) ;;
        --foreground) _PIPELINE_CHILD=1 ;;
        *) sed -n '2,14p' "$0" >&2; exit 1 ;;
    esac
    shift
done
(($# == 1)) || { sed -n '2,14p' "$0" >&2; exit 1; }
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

step "1/7 scan quality (MRIQC)"
if command -v apptainer >/dev/null 2>&1 || command -v mriqc >/dev/null 2>&1; then
    "$here/run_mriqc.sh" "$sub"
else
    # Inside the fMRIPrep container there is no MRIQC; its metrics appear in the report once
    # run_mriqc.sh has run in the MRIQC container and make_report.py is run again.
    echo "skipped here: run code/run_mriqc.sh $sub in the MRIQC container, then code/make_report.py $sub"
fi

step "2/7 preprocessing (fMRIPrep)"
"$here/run_fmriprep.sh" "${fast[@]}" "$sub"

step "3/7 events (trigger offset, trimming)"
python3 "$here/shift_events.py" --subject "$sub"

step "4/7 task GLMs (volume, then on the cortical surface)"
"$here/run_firstlevel.sh" "$sub"
# Needs fMRIPrep's fsnative output (not with --fast); the report shows two map versions without it.
"$here/run_surface_glm.sh" "$sub" || echo "surface GLM skipped or failed; continuing"

step "5/7 sanity checks (positive controls, null, timing)"
"$here/run_validate.sh" "$sub"

step "6/7 maps on the cortical surface (report panels, 3D viewer)"
# Needs FreeSurfer surfaces (not with --fast); the report falls back to slices without them.
"$here/run_surface_report.sh" "$sub" || echo "surface step skipped or failed; continuing to the report"

step "7/7 report"
python3 "$here/make_report.py" "$sub"

echo DONE >"$LOGS/sub-${sub}_status"
step "DONE: $DERIV/reports/sub-$sub.html"
