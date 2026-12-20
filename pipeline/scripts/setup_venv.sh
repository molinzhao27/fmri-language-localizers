#!/usr/bin/env bash
# Create the local Python venv for the fMRIPipeline engine (Python 3.12+; stdlib-first with optional nibabel).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"

check_python_ge_312() {
    "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1
}

validate_requested_python() {
    local spec="$1"
    if command -v "$spec" >/dev/null 2>&1; then
        if ! check_python_ge_312 "$spec"; then
            local ver
            ver="$("$spec" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))' 2>/dev/null || echo "unknown")"
            echo "ERROR: $spec is Python $ver; Python 3.12+ is required." >&2
            exit 1
        fi
        return 0
    fi
    if command -v uv >/dev/null 2>&1; then
        if [[ "$spec" =~ ^([0-9]+)\.([0-9]+) ]]; then
            local major="${BASH_REMATCH[1]}" minor="${BASH_REMATCH[2]}"
            if ((major < 3 || (major == 3 && minor < 12))); then
                echo "ERROR: PYTHON_BIN=$spec is below Python 3.12; Python 3.12+ is required." >&2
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
"${PYTHON}" -c 'import sys; sys.exit("Python 3.12+ is required") if sys.version_info < (3, 12) else None'

# The pipeline engine uses Python stdlib only; optionally install nibabel for NIfTI header checks when online.
if [[ "${INSTALL_OPTIONAL_NIBABEL:-0}" == "1" ]]; then
    if command -v uv >/dev/null 2>&1; then
        uv pip install --python "${PYTHON}" nibabel || echo "Warning: optional nibabel install skipped (offline)." >&2
    else
        "${PYTHON}" -m pip install nibabel || echo "Warning: optional nibabel install skipped (offline)." >&2
    fi
fi

ver="$("${PYTHON}" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')"
echo "fMRIPipeline Python environment ready at ${PYTHON} (Python ${ver})"
