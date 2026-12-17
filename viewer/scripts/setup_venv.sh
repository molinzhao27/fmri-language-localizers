#!/usr/bin/env bash
# Create the local Python venv for the viewer engine with pinned scientific packages.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
# Tested together on Python 3.13. Surface Nets and landmark detection use SciPy.
PACKAGES=("numpy==2.5.5" "scipy==1.18.1" "nibabel==5.5.0" "pillow==13.0.0")

# Prefer uv when available; fall back to standard venv/pip.
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    if command -v uv >/dev/null 2>&1; then
        uv venv --python "${PYTHON_BIN:-3.13}" "${VENV_DIR}"
    else
        "${PYTHON_BIN:-python3}" -m venv "${VENV_DIR}"
    fi
fi
PYTHON="${VENV_DIR}/bin/python"
"${PYTHON}" -c 'import sys; sys.exit("Python 3.12+ is required for the pinned NumPy and SciPy packages") if sys.version_info < (3,12) else None'
if command -v uv >/dev/null 2>&1; then
    uv pip install --python "${PYTHON}" "${PACKAGES[@]}"
else
    "${PYTHON}" -m pip install "${PACKAGES[@]}"
fi
# Smoke-test the installed imports.
"${PYTHON}" -c 'import numpy, scipy, nibabel, PIL'
echo "Python environment ready at ${PYTHON}"
