# shellcheck shell=bash disable=SC2034  # sourced; the variables are used by the run_*.sh scripts
# Shared settings for the preprocessing scripts. Sourced, not executed.
#
# PROJECT holds one dataset (rawdata/ in BIDS, plus everything derived from it). Point it at a
# different folder to keep datasets apart, e.g. PROJECT=/mnt/bigd/patients code/process_subject.sh P001
# SOFTWARE holds the containers and caches shared by every dataset; nothing subject-specific goes there.

CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT=${PROJECT:-/mnt/bigd/fMRI}
export SOFTWARE=${SOFTWARE:-/mnt/bigd/fMRI}
BIDS="$PROJECT/rawdata"
DERIV="$PROJECT/derivatives"
WORK="$PROJECT/work"
LOGS="$PROJECT/logs"
CONTAINERS="$SOFTWARE/containers"
# FreeSurfer license path (override FS_LICENSE if stored elsewhere)
FS_LICENSE=${FS_LICENSE:-$HOME/.freesurfer/license.txt}

FMRIPREP_VERSION=${FMRIPREP_VERSION:-25.2.8}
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
export APPTAINERENV_TMPDIR=/tmp
export APPTAINERENV_PYTHONNOUSERSITE=1
export APPTAINERENV_TEMPLATEFLOW_HOME="$SOFTWARE/cache/templateflow"
export APPTAINERENV_MPLCONFIGDIR="$SOFTWARE/cache/matplotlib"
export APPTAINERENV_PROJECT="$PROJECT"
export APPTAINERENV_SOFTWARE="$SOFTWARE"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$APPTAINERENV_TEMPLATEFLOW_HOME" \
    "$APPTAINERENV_MPLCONFIGDIR" "$DERIV" "$WORK" "$LOGS"
APPTAINER_FLAGS=(--cleanenv --no-home)
# Bind only the writable pipeline directories RW; bind raw BIDS, atlases, and code read-only.
BINDS=(
    -B "$DERIV"
    -B "$WORK"
    -B "$LOGS"
    -B "$SOFTWARE/cache"
    -B "$APPTAINER_TMPDIR":/tmp
    -B "$CODE:$CODE:ro"
)
[[ -d "$BIDS" ]] && BINDS+=(-B "$BIDS:$BIDS:ro")
[[ -d "$PROJECT/atlases" ]] && BINDS+=(-B "$PROJECT/atlases:$PROJECT/atlases:ro")
[[ -d "$PROJECT/code" && "$PROJECT/code" != "$CODE" ]] && BINDS+=(-B "$PROJECT/code:$PROJECT/code:ro")

# How the tools are started. Where Apptainer is installed (the PC), each step runs in an image.
# Elsewhere the script is taken to be running inside the fMRIPrep or MRIQC Docker container already
# and the tools are called directly.
if command -v apptainer >/dev/null 2>&1; then
    FMRIPREP=(apptainer run "${APPTAINER_FLAGS[@]}" "${BINDS[@]}" -B "$FS_LICENSE":/opt/freesurfer/license.txt:ro "$FMRIPREP_SIF")
    MRIQC=(apptainer run "${APPTAINER_FLAGS[@]}" "${BINDS[@]}" "$MRIQC_SIF")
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
            APPTAINERENV_PYTHONPATH="$CODE" apptainer exec "${APPTAINER_FLAGS[@]}" "${BINDS[@]}" "$ANALYSIS_SIF" \
            sh -c 'if command -v python >/dev/null 2>&1; then exec python "$@"; else exec python3 "$@"; fi' _ "$@"
    else
        local py=python
        command -v python >/dev/null 2>&1 || py=python3
        OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH="$CODE" "$py" "$@"
    fi
}

# All processes that PID started, directly or not, parents before their children: a child that is killed first
# lets its parent start the next one. They are looked up from the table of parents, because a container's
# workers can be in a process group of their own.
descendants() {
    ps -eo pid=,ppid= 2>/dev/null | awk -v root="$1" '
        { parent[$1] = $2 }
        END {
            for (p in parent) {
                depth = 1
                for (q = parent[p]; q != root && q in parent && parent[q] != q; q = parent[q]) depth++
                if (q == root) print depth, p
            }
        }' | sort -n | awk '{ print $2 }' || true
}

# End PID with everything it started: TERM, up to GRACE seconds to clean up, then KILL.
# The tree is listed before each signal: children of a process that has ended cannot be found any more.
stop_tree() {
    local pid=$1 deadline=$((SECONDS + $2)) tree
    [[ -n "$pid" ]] || return 0
    tree="$pid $(descendants "$pid")"
    # shellcheck disable=SC2046,SC2086  # lists of numbers
    {
        kill -TERM -- "-$pid" $tree || true  # its process group too, if it leads one: containers may lack ps
        while kill -0 $tree && ((SECONDS < deadline)); do sleep 0.2; done
        kill -KILL -- "-$pid" $tree $(descendants "$pid") || true
    } 2>/dev/null
}

# Ryzen 7 9800X3D: 16 threads, 30 GB RAM. Override to share the machine between jobs,
# e.g. TOTAL_THREADS=4 TOTAL_MEM_MB=6000 code/run_mriqc.sh
TOTAL_THREADS=${TOTAL_THREADS:-16}
TOTAL_MEM_MB=${TOTAL_MEM_MB:-28000}
