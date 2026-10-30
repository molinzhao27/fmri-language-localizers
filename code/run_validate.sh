#!/usr/bin/env bash
# Usage: run_validate.sh [NNC001 ...]   positive controls, null test and timing test (see validate.py)
set -euo pipefail
source "$(dirname "$0")/config.sh"

export APPTAINERENV_OMP_NUM_THREADS=4 APPTAINERENV_OPENBLAS_NUM_THREADS=4 APPTAINERENV_MKL_NUM_THREADS=4
export APPTAINERENV_PYTHONPATH="$CODE"
apptainer exec --cleanenv "${BINDS[@]}" "$FMRIPREP_SIF" python "$CODE/validate.py" "$@"
