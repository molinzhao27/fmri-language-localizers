# shellcheck shell=bash disable=SC2034  # sourced; the variables are used by the run_*.sh scripts
# Shared settings for the preprocessing scripts. Sourced, not executed.
#
# PROJECT holds one dataset (rawdata/ in BIDS, plus everything derived from it). Point it at a
# different folder to keep datasets apart, e.g. PROJECT=/mnt/bigd/patients code/process_subject.sh P001
# SOFTWARE holds the containers and caches shared by every dataset; nothing subject-specific goes there.

CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT=${PROJECT:-/mnt/bigd/fMRI}
SOFTWARE=${SOFTWARE:-/mnt/bigd/fMRI}
BIDS="$PROJECT/rawdata"
DERIV="$PROJECT/derivatives"
WORK="$PROJECT/work"
LOGS="$PROJECT/logs"
CONTAINERS="$SOFTWARE/containers"
# FreeSurfer license path (override FS_LICENSE if stored elsewhere)
FS_LICENSE=${FS_LICENSE:-$HOME/.freesurfer/license.txt}

FMRIPREP_VERSION=25.2.8
# Set only for exact replication of earlier GLM environments. Never used for preprocessing.
ANALYSIS_VERSION=${ANALYSIS_VERSION:-$FMRIPREP_VERSION}
MRIQC_VERSION=24.0.2
FMRIPREP_SIF="$CONTAINERS/fmriprep-$FMRIPREP_VERSION.sif"
MRIQC_SIF="$CONTAINERS/mriqc-$MRIQC_VERSION.sif"
ANALYSIS_SIF="$CONTAINERS/fmriprep-$ANALYSIS_VERSION.sif"
# Optional stroke lesion segmentation (code/lesion_seg.py, docs/lesion_segmentation.md). The image is
# built from code/nnunet_lesion.def; the weights come from the authors' OneDrive and are not in git.
LESION_SIF="$CONTAINERS/nnunet-lesion.sif"
NNUNET_RESULTS="${NNUNET_RESULTS:-$SOFTWARE/models/nnunet_lesion/results}"
SYNTHSTRIP_MODEL="${SYNTHSTRIP_MODEL:-$SOFTWARE/models/nnunet_lesion/synthstrip.1.pt}"

# The root disk on this machine is nearly full, so every cache lives on /mnt/bigd.
export APPTAINER_CACHEDIR="$SOFTWARE/cache/apptainer"
export APPTAINER_TMPDIR="$SOFTWARE/cache/tmp"
export APPTAINERENV_TEMPLATEFLOW_HOME="$SOFTWARE/cache/templateflow"
export APPTAINERENV_MPLCONFIGDIR="$SOFTWARE/cache/matplotlib"
export APPTAINERENV_PROJECT="$PROJECT"
BINDS=(-B "$PROJECT" -B "$SOFTWARE/cache" -B "$CODE")
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$APPTAINERENV_TEMPLATEFLOW_HOME" \
    "$APPTAINERENV_MPLCONFIGDIR" "$DERIV" "$WORK" "$LOGS"

# How the tools are started. Where Apptainer is installed (the PC), each step runs in an image.
# Elsewhere the script is taken to be running inside the fMRIPrep or MRIQC Docker container already
# and the tools are called directly.
if command -v apptainer >/dev/null 2>&1; then
    FMRIPREP=(apptainer run --cleanenv "${BINDS[@]}" -B "$FS_LICENSE":/opt/freesurfer/license.txt "$FMRIPREP_SIF")
    MRIQC=(apptainer run --cleanenv "${BINDS[@]}" "$MRIQC_SIF")
    FS_LICENSE_IN_IMAGE=/opt/freesurfer/license.txt
else
    FMRIPREP=(fmriprep)
    MRIQC=(mriqc)
    FS_LICENSE_IN_IMAGE=$FS_LICENSE
    export MPLCONFIGDIR="$APPTAINERENV_MPLCONFIGDIR"  # the images' own TemplateFlow copy is used as it is
fi

# Python in the fMRIPrep image (it ships nilearn), with code/ importable and 4 threads per process.
image_python() {
    if command -v apptainer >/dev/null 2>&1; then
        APPTAINERENV_OMP_NUM_THREADS=4 APPTAINERENV_OPENBLAS_NUM_THREADS=4 APPTAINERENV_MKL_NUM_THREADS=4 \
            APPTAINERENV_PYTHONPATH="$CODE" apptainer exec --cleanenv "${BINDS[@]}" "$ANALYSIS_SIF" python "$@"
    else
        OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH="$CODE" python "$@"
    fi
}

# Ryzen 7 9800X3D: 16 threads, 30 GB RAM. Override to share the machine between jobs,
# e.g. TOTAL_THREADS=4 TOTAL_MEM_MB=6000 code/run_mriqc.sh
TOTAL_THREADS=${TOTAL_THREADS:-16}
TOTAL_MEM_MB=${TOTAL_MEM_MB:-28000}
