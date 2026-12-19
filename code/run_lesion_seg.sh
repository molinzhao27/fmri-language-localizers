#!/usr/bin/env bash
# Usage: run_lesion_seg.sh SUB01 [lesion_seg.py run options, e.g. --device cpu, --acute --dwi D --adc A]
# Stroke lesion segmentation (Truzman et al. 2026 nnU-Net replica) in the pinned nnU-Net image.
# Passes --nv when nvidia-smi works and the device is not cpu. Without Apptainer, the script is taken to
# be running inside that environment already. See docs/lesion_segmentation.md.
set -euo pipefail
source "$(dirname "$0")/config.sh"

(($#)) || { sed -n '2,5p' "$0" >&2; exit 1; }
sub=${1#sub-}
shift
device=auto
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    [[ ${args[i]} == --device ]] && device=${args[i + 1]:-auto}
    [[ ${args[i]} == --device=* ]] && device=${args[i]#--device=}
done
threads=$((TOTAL_THREADS < 12 ? TOTAL_THREADS : 12))
cmd=(python "$CODE/lesion_seg.py" run "$sub" --threads "$threads" "${args[@]}")

if command -v apptainer >/dev/null 2>&1; then
    [[ -f "$LESION_SIF" ]] || { echo "missing $LESION_SIF; run code/pull_containers.sh --lesion" >&2; exit 1; }
    gpu=()
    if [[ $device != cpu ]] && nvidia-smi >/dev/null 2>&1; then gpu=(--nv); fi
    binds=("${BINDS[@]}" -B "$(dirname "$NNUNET_RESULTS")" -B "$(dirname "$SYNTHSTRIP_MODEL")")
    APPTAINERENV_PYTHONPATH="$CODE" APPTAINERENV_NNUNET_RESULTS="$NNUNET_RESULTS" \
        APPTAINERENV_SYNTHSTRIP_MODEL="$SYNTHSTRIP_MODEL" APPTAINERENV_SOFTWARE="$SOFTWARE" \
        apptainer exec --cleanenv "${gpu[@]}" "${binds[@]}" "$LESION_SIF" "${cmd[@]}"
else
    NNUNET_RESULTS="$NNUNET_RESULTS" SYNTHSTRIP_MODEL="$SYNTHSTRIP_MODEL" SOFTWARE="$SOFTWARE" \
        PYTHONPATH="$CODE" "${cmd[@]}"
fi
