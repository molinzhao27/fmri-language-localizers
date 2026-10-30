#!/usr/bin/env bash
# Usage: run_target.sh NNC003 [...]   candidate Utah array sites on left precentral cortex (see target.py)
set -euo pipefail
source "$(dirname "$0")/config.sh"

export APPTAINERENV_OMP_NUM_THREADS=4 APPTAINERENV_OPENBLAS_NUM_THREADS=4 APPTAINERENV_MKL_NUM_THREADS=4
export APPTAINERENV_PYTHONPATH="$CODE" APPTAINERENV_ATLAS_DIR="$SOFTWARE/atlases"
apptainer exec --cleanenv "${BINDS[@]}" -B "$SOFTWARE/atlases" "$FMRIPREP_SIF" python "$CODE/target.py" "$@"
