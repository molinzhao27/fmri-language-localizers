#!/usr/bin/env bash
# Create the local Python venv for the viewer engine with pinned scientific packages.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
# Tested together on Python 3.13. Surface Nets and landmark detection use SciPy.
PACKAGES=("numpy==2.5.5" "scipy==1.18.1" "nibabel==5.5.0" "pillow==13.0.0")

check_python_ge_312() {
    "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1
}

validate_requested_python() {
    local spec="$1"
    if command -v "$spec" >/dev/null 2>&1; then
        if ! check_python_ge_312 "$spec"; then
            local ver
            ver="$("$spec" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))' 2>/dev/null || echo "unknown")"
            echo "ERROR: $spec is Python $ver; Python 3.12+ is required for the pinned NumPy and SciPy packages." >&2
            exit 1
        fi
        return 0
    fi
    if command -v uv >/dev/null 2>&1; then
        if [[ "$spec" =~ ^([0-9]+)\.([0-9]+) ]]; then
            local major="${BASH_REMATCH[1]}" minor="${BASH_REMATCH[2]}"
            if ((major < 3 || (major == 3 && minor < 12))); then
                echo "ERROR: PYTHON_BIN=$spec is below Python 3.12; Python 3.12+ is required for the pinned NumPy and SciPy packages." >&2
                exit 1
            fi
            return 0
        fi
        local resolved
        resolved="$(uv python find "$spec" 2>/dev/null || true)"
        if [[ -n "$resolved" ]] && ! check_python_ge_312 "$resolved"; then
            echo "ERROR: resolved interpreter for PYTHON_BIN=$spec ($resolved) is below Python 3.12." >&2
            exit 1
        fi
        return 0
    fi
    echo "ERROR: Python interpreter '$spec' not found. Set PYTHON_BIN to a Python 3.12+ executable." >&2
    exit 1
}

# Validate an explicitly supplied PYTHON_BIN before touching .venv.
if [[ -n "${PYTHON_BIN:-}" ]]; then
    validate_requested_python "$PYTHON_BIN"
fi

need_create=0
clear_flag=()
if [[ -x "${VENV_DIR}/bin/python" ]] && check_python_ge_312 "${VENV_DIR}/bin/python"; then
    need_create=0
else
    need_create=1
    if [[ -e "${VENV_DIR}" || -L "${VENV_DIR}" ]]; then
        echo "Existing ${VENV_DIR} is missing, broken, or below Python 3.12; recreating cleanly..." >&2
        if [[ -L "${VENV_DIR}" || ! -d "${VENV_DIR}" ]]; then
            rm -f "${VENV_DIR}"
        else
            clear_flag=(--clear)
        fi
    fi
fi

# Prefer uv when available; fall back to standard venv/pip.
if ((need_create)); then
    if command -v uv >/dev/null 2>&1; then
        req_py="${PYTHON_BIN:-3.13}"
        validate_requested_python "$req_py"
        uv venv ${clear_flag[@]+"${clear_flag[@]}"} --python "$req_py" "${VENV_DIR}"
    else
        req_py="${PYTHON_BIN:-python3}"
        validate_requested_python "$req_py"
        "$req_py" -m venv ${clear_flag[@]+"${clear_flag[@]}"} "${VENV_DIR}"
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
