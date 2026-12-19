#!/usr/bin/env bash
# Build the pinned fMRIPrep and MRIQC Apptainer images into $CONTAINERS if missing.
# Usage: pull_containers.sh [--lesion]
#   --lesion  also build the optional nnU-Net lesion segmentation image from code/nnunet_lesion.def
#             and check the downloaded weights in $NNUNET_RESULTS and $SYNTHSTRIP_MODEL
#             (see docs/lesion_segmentation.md for the OneDrive download and SHA-256 check).
set -euo pipefail
source "$(dirname "$0")/config.sh"

lesion=0
case ${1:-} in
    --lesion) lesion=1 ;;
    "") ;;
    *) sed -n '2,6p' "$0" >&2; exit 1 ;;
esac

[[ -f "$FMRIPREP_SIF" ]] || apptainer build "$FMRIPREP_SIF" "docker://nipreps/fmriprep:$FMRIPREP_VERSION"
[[ -f "$MRIQC_SIF" ]] || apptainer build "$MRIQC_SIF" "docker://nipreps/mriqc:$MRIQC_VERSION"
if ((lesion)); then
    # Building from a definition file needs root or a configured --fakeroot.
    [[ -f "$LESION_SIF" ]] || apptainer build --fakeroot "$LESION_SIF" "$CODE/nnunet_lesion.def"
    set +e
    APPTAINERENV_NNUNET_RESULTS="$NNUNET_RESULTS" APPTAINERENV_SYNTHSTRIP_MODEL="$SYNTHSTRIP_MODEL" \
        apptainer exec --cleanenv "${BINDS[@]}" -B "$(dirname "$NNUNET_RESULTS")" \
        -B "$(dirname "$SYNTHSTRIP_MODEL")" "$LESION_SIF" python "$CODE/lesion_seg.py" check-models
    rc=$?
    set -e
    if ((rc == 1)); then
        echo "Weights incomplete: download the authors' results/ folder and synthstrip.1.pt (docs/lesion_segmentation.md)" >&2
    elif ((rc != 0)); then
        echo "Lesion image check failed (exit $rc)" >&2
        exit "$rc"
    fi
fi
ls -lh "$CONTAINERS"
