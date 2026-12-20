#!/usr/bin/env bash
# Build the pinned fMRIPrep and MRIQC Apptainer images into $CONTAINERS if missing.
# Usage: pull_containers.sh [--lesion] [--force]
#   --lesion  also build the optional nnU-Net lesion segmentation image from code/nnunet_lesion.def
#             (automatically rebuilt when nnunet_lesion.def is newer than the .sif) and check the
#             downloaded weights in $NNUNET_RESULTS and $SYNTHSTRIP_MODEL
#             (see docs/lesion_segmentation.md for the OneDrive download and SHA-256 check).
#   --force   rebuild existing container images even when already present.
set -euo pipefail
source "$(dirname "$0")/config.sh"

lesion=0
force=0
while (($# > 0)); do
    case "$1" in
        --lesion) lesion=1; shift ;;
        --force)  force=1; shift ;;
        -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
        *) sed -n '2,8p' "$0" >&2; exit 1 ;;
    esac
done

mkdir -p "$CONTAINERS"

active_tmp=""
cleanup_tmp() {
    local rc=$?
    trap - EXIT INT TERM
    if [[ -n "$active_tmp" ]]; then
        rm -f "$active_tmp" || true
    fi
    exit "$rc"
}
trap cleanup_tmp EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

build_atomic() {
    local flags=()
    while [[ "${1:-}" == -* ]]; do
        flags+=("$1")
        shift
    done
    local target=$1 spec=$2
    local tmp="${target}.tmp.$$"
    rm -f "$tmp"
    active_tmp="$tmp"
    apptainer build ${flags[@]+"${flags[@]}"} "$tmp" "$spec"
    mv -f "$tmp" "$target"
    active_tmp=""
}

if ((force)) || [[ ! -f "$FMRIPREP_SIF" ]]; then
    build_atomic "$FMRIPREP_SIF" "docker://nipreps/fmriprep:$FMRIPREP_VERSION"
fi
if ((force)) || [[ ! -f "$MRIQC_SIF" ]]; then
    build_atomic "$MRIQC_SIF" "docker://nipreps/mriqc:$MRIQC_VERSION"
fi
if ((lesion)); then
    # Building from a definition file needs root or a configured --fakeroot.
    if ((force)) || [[ ! -f "$LESION_SIF" ]] || [[ "$CODE/nnunet_lesion.def" -nt "$LESION_SIF" ]]; then
        build_atomic --fakeroot "$LESION_SIF" "$CODE/nnunet_lesion.def"
    fi
    model_binds=()
    results_parent="$(dirname "$NNUNET_RESULTS")"
    synthstrip_parent="$(dirname "$SYNTHSTRIP_MODEL")"
    if [[ -d "$results_parent" ]]; then
        model_binds+=(-B "$results_parent")
    fi
    if [[ -d "$synthstrip_parent" && "$synthstrip_parent" != "$results_parent" ]]; then
        model_binds+=(-B "$synthstrip_parent")
    fi
    set +e
    APPTAINERENV_NNUNET_RESULTS="$NNUNET_RESULTS" APPTAINERENV_SYNTHSTRIP_MODEL="$SYNTHSTRIP_MODEL" \
        apptainer exec --cleanenv "${BINDS[@]}" ${model_binds[@]+"${model_binds[@]}"} \
        "$LESION_SIF" python "$CODE/lesion_seg.py" check-models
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
