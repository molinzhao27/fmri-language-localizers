#!/usr/bin/env bash
# Usage: run_surface_report.sh [NNC001 ...]   main maps on each subject's pial surface: report panels and a 3D viewer (see surface_report.py)
set -euo pipefail
source "$(dirname "$0")/config.sh"

image_python "$CODE/surface_report.py" "$@"
