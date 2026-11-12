#!/usr/bin/env bash
# Usage: run_firstlevel.sh [--check-design] [NNC001 ...]   (runs inside the fMRIPrep image, which ships nilearn)
set -euo pipefail
source "$(dirname "$0")/config.sh"

image_python "$CODE/firstlevel.py" "$@"
