#!/usr/bin/env bash
# Usage: run_figures.sh [NNC001 ...]   each task's main maps on the subjects' cortical surfaces (see surface_figures.py)
set -euo pipefail
source "$(dirname "$0")/config.sh"

export APPTAINERENV_OMP_NUM_THREADS=4 APPTAINERENV_OPENBLAS_NUM_THREADS=4 APPTAINERENV_MKL_NUM_THREADS=4
export APPTAINERENV_PYTHONPATH="$CODE"
apptainer exec --cleanenv "${BINDS[@]}" "$FMRIPREP_SIF" python "$CODE/surface_figures.py" "$@"
