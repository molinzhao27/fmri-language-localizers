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
FS_LICENSE="$HOME/.freesurfer/license.txt"

FMRIPREP_VERSION=25.2.7
MRIQC_VERSION=24.0.2
FMRIPREP_SIF="$CONTAINERS/fmriprep-$FMRIPREP_VERSION.sif"
MRIQC_SIF="$CONTAINERS/mriqc-$MRIQC_VERSION.sif"

# The root disk on this machine is nearly full, so every cache lives on /mnt/bigd.
export APPTAINER_CACHEDIR="$SOFTWARE/cache/apptainer"
export APPTAINER_TMPDIR="$SOFTWARE/cache/tmp"
export APPTAINERENV_TEMPLATEFLOW_HOME="$SOFTWARE/cache/templateflow"
export APPTAINERENV_MPLCONFIGDIR="$SOFTWARE/cache/matplotlib"
export APPTAINERENV_PROJECT="$PROJECT"
BINDS=(-B "$PROJECT" -B "$SOFTWARE/cache" -B "$CODE")
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$APPTAINERENV_TEMPLATEFLOW_HOME" \
    "$APPTAINERENV_MPLCONFIGDIR" "$DERIV" "$WORK" "$LOGS"

# Ryzen 7 9800X3D: 16 threads, 30 GB RAM. Override to share the machine between jobs,
# e.g. TOTAL_THREADS=4 TOTAL_MEM_MB=6000 code/run_mriqc.sh
TOTAL_THREADS=${TOTAL_THREADS:-16}
TOTAL_MEM_MB=${TOTAL_MEM_MB:-28000}
