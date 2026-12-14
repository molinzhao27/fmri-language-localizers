#!/usr/bin/env bash
# Usage: run_resting_state.sh [NNC004 ...]   (runs inside the fMRIPrep image, which ships nibabel/scipy/pandas)
set -euo pipefail
source "$(dirname "$0")/config.sh"

image_python "$CODE/resting_state.py" "$@"
