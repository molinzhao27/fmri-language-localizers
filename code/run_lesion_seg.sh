#!/usr/bin/env bash
# Usage: run_lesion_seg.sh SUB01 [lesion_seg.py run options, e.g. --device cpu, --no-brain-mask, --acute --dwi D --adc A]
# Stroke lesion segmentation (Truzman et al. 2026 nnU-Net replica) in the pinned nnU-Net image.
# Passes --nv when nvidia-smi works and the device is not cpu; fails fast if --device cuda is requested
# without a working nvidia-smi. Without Apptainer, the script is taken to be running inside that
# environment already. See docs/lesion_segmentation.md.
set -euo pipefail
source "$(dirname "$0")/config.sh"

(($#)) || { sed -n '2,6p' "$0" >&2; exit 1; }
sub=${1#sub-}
shift
device=auto
ext_inputs=()
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    case "${args[i]}" in
        --device)
            device=${args[i + 1]:-auto}
            i=$((i + 1))
            ;;
        --device=*)
            device=${args[i]#--device=}
            ;;
        --t1w|--dwi|--adc)
            if ((i + 1 < ${#args[@]})); then
                ext_inputs+=("${args[i + 1]}")
                i=$((i + 1))
            fi
            ;;
        --t1w=*|--dwi=*|--adc=*)
            ext_inputs+=("${args[i]#*=}")
            ;;
    esac
done

if [[ $device == cuda ]] && ! nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: --device cuda requested, but nvidia-smi failed or is unavailable" >&2
    exit 1
fi

resolve_realpath() {
    local p=$1
    if command -v python3 >/dev/null 2>&1; then
        python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$p"
    elif [[ -e "$p" ]] && command -v realpath >/dev/null 2>&1; then
        realpath "$p"
    elif [[ -d "$p" ]]; then
        (cd -P "$p" 2>/dev/null && pwd -P)
    else
        local d
        d=$(dirname "$p")
        if [[ -d "$d" ]]; then
            printf '%s/%s\n' "$(cd -P "$d" 2>/dev/null && pwd -P)" "$(basename "$p")"
        else
            printf '%s\n' "$p"
        fi
    fi
}

threads=$((TOTAL_THREADS < 12 ? TOTAL_THREADS : 12))
cmd=(python "$CODE/lesion_seg.py" run "$sub" --threads "$threads" ${args[@]+"${args[@]}"})

if command -v apptainer >/dev/null 2>&1; then
    [[ -f "$LESION_SIF" ]] || { echo "missing $LESION_SIF; run code/pull_containers.sh --lesion" >&2; exit 1; }
    gpu=()
    if [[ $device != cpu ]] && nvidia-smi >/dev/null 2>&1; then
        gpu=(--nv)
    fi

    ro_dirs=()
    add_ro_dir() {
        local d=$1 existing
        [[ -n "$d" && -d "$d" ]] || return 0
        d=$(resolve_realpath "$d")
        # Never shadow writable pipeline directories already bound RW in BINDS.
        case "$d" in
            "$DERIV"|"$DERIV"/*|"$WORK"|"$WORK"/*|"$LOGS"|"$LOGS"/*|"$SOFTWARE/cache"|"$SOFTWARE/cache"/*)
                return 0
                ;;
        esac
        for existing in ${ro_dirs[@]+"${ro_dirs[@]}"}; do
            if [[ "$existing" == "$d" || "$d" == "$existing"/* ]]; then
                return 0
            fi
        done
        ro_dirs+=("$d")
    }

    real_results=$(resolve_realpath "$NNUNET_RESULTS")
    real_synthstrip=$(resolve_realpath "$SYNTHSTRIP_MODEL")
    add_ro_dir "$(dirname "$real_synthstrip")"
    if [[ -d "$real_results" ]]; then
        add_ro_dir "$real_results"
    else
        add_ro_dir "$(dirname "$real_results")"
    fi
    for inp in ${ext_inputs[@]+"${ext_inputs[@]}"}; do
        add_ro_dir "$(dirname "$inp")"
        add_ro_dir "$(dirname "$(resolve_realpath "$inp")")"
    done

    binds=("${BINDS[@]}")
    for d in ${ro_dirs[@]+"${ro_dirs[@]}"}; do
        binds+=(-B "$d:$d:ro")
    done

    APPTAINERENV_PYTHONPATH="$CODE" \
        APPTAINERENV_NNUNET_RESULTS="$real_results" \
        APPTAINERENV_SYNTHSTRIP_MODEL="$real_synthstrip" \
        APPTAINERENV_SOFTWARE="$SOFTWARE" \
        apptainer exec --cleanenv ${gpu[@]+"${gpu[@]}"} "${binds[@]}" "$LESION_SIF" "${cmd[@]}"
else
    NNUNET_RESULTS="$NNUNET_RESULTS" SYNTHSTRIP_MODEL="$SYNTHSTRIP_MODEL" SOFTWARE="$SOFTWARE" \
        PYTHONPATH="$CODE" "${cmd[@]}"
fi
