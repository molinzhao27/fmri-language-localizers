#!/usr/bin/env bash
# Usage: run_validate.sh [SUB01 ...]   positive controls, null test and timing test (see validate.py)
set -euo pipefail
source "$(dirname "$0")/config.sh"

image_python "$CODE/validate.py" "$@"
