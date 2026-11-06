#!/usr/bin/env bash
# Usage: run_surface_glm.sh [NNC001 ...]   (runs inside the fMRIPrep image, which ships nilearn)
set -euo pipefail
source "$(dirname "$0")/config.sh"

export APPTAINERENV_OMP_NUM_THREADS=4 APPTAINERENV_OPENBLAS_NUM_THREADS=4 APPTAINERENV_MKL_NUM_THREADS=4
export APPTAINERENV_PYTHONPATH="$CODE"
apptainer exec --cleanenv "${BINDS[@]}" "$FMRIPREP_SIF" python "$CODE/surface_glm.py" "$@"
