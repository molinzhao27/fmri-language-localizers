#!/usr/bin/env bash
# Build the pinned fMRIPrep and MRIQC Apptainer images into $CONTAINERS if missing.
set -euo pipefail
source "$(dirname "$0")/config.sh"

[[ -f "$FMRIPREP_SIF" ]] || apptainer build "$FMRIPREP_SIF" "docker://nipreps/fmriprep:$FMRIPREP_VERSION"
[[ -f "$MRIQC_SIF" ]] || apptainer build "$MRIQC_SIF" "docker://nipreps/mriqc:$MRIQC_VERSION"
ls -lh "$CONTAINERS"
