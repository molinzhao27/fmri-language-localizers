#!/usr/bin/env bash
# Usage: run_surface_report.sh [NNC001 ...]   main maps on each subject's pial surface: report panels and a 3D viewer (see surface_report.py)
set -euo pipefail
source "$(dirname "$0")/config.sh"

export APPTAINERENV_OMP_NUM_THREADS=4 APPTAINERENV_OPENBLAS_NUM_THREADS=4 APPTAINERENV_MKL_NUM_THREADS=4
export APPTAINERENV_PYTHONPATH="$CODE"
apptainer exec --cleanenv "${BINDS[@]}" "$FMRIPREP_SIF" python "$CODE/surface_report.py" "$@"
