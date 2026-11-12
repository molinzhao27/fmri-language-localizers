#!/usr/bin/env bash
# Usage: run_figures.sh [NNC001 ...]   each task's main maps on the subjects' cortical surfaces (see surface_figures.py)
set -euo pipefail
source "$(dirname "$0")/config.sh"

image_python "$CODE/surface_figures.py" "$@"
