#!/usr/bin/env bash
# Usage: run_surface_glm.sh [NNC001 ...]   (runs inside the fMRIPrep image, which ships nilearn)
set -euo pipefail
source "$(dirname "$0")/config.sh"

image_python "$CODE/surface_glm.py" "$@"
