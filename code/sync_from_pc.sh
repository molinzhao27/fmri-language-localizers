#!/usr/bin/env bash
# Sync processed neuroimaging derivatives, reports, MRIQC, and 3D viewers from the
# processing PC (molinpc) to local derivatives/ for fMRIViewer, BrainsightTMS and offline review.
#
# Usage:
#   code/sync_from_pc.sh [--dry-run]                  # sync all subjects + cohort reports
#   code/sync_from_pc.sh [--dry-run] SUB01 [SUB02]    # sync specific subject(s) + cohort reports
#
# Environment overrides:
#   PC_HOST        SSH host or IP (default: auto-detect 10.0.0.193 on LAN, else molinpc)
#   PC_USER        SSH username when using direct IP (default: molin)
#   PC_DERIV       Remote derivatives root (default: /mnt/bigd/fMRI/derivatives)
#   LOCAL_PROJECT  Local fMRI project root (default: repo root containing code/)

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: code/sync_from_pc.sh [--dry-run] [SUBJECT ...]

Syncs fMRIViewer and BrainsightTMS inputs (native T1w, brain mask, aparc+aseg,
pial/midthickness/white surfaces, sulc, cortex masks, FreeSurfer annotations,
task z-maps, rest FC, myelin, coverage and BOLD signal ratios) plus all HTML
reports, check figures, MRIQC pages, and offline 3D viewers from molinpc into
derivatives/. Excludes rawdata, 4D BOLD time series, *_space-* volumes,
firstlevel/*/estimates/, and runs.npz. Within existing remote subject directories
in firstlevel, rest, surface and validation, removes stale local files matching
the transfer filters. Use --dry-run to review deletions. Stroke lesion outputs
(derivatives/lesion/sub-*/) are copied without deletion and never replace a newer
local file, so a locally reviewed mask is kept.

Arguments:
  SUBJECT      Optional participant label(s) such as SUB01 or sub-SUB01.
               When omitted, syncs all subjects present on the remote host.
  -n, --dry-run
               Show what would be transferred without writing files.
  -h, --help   Show this help message.

Environment:
  PC_HOST        Override remote host (default: tries 10.0.0.193, then molinpc)
  PC_USER        Remote SSH user for direct IP connections (default: molin)
  PC_DERIV       Remote derivatives path (default: /mnt/bigd/fMRI/derivatives)
  LOCAL_PROJECT  Local project root (default: parent of code/)
EOF
}

DRY_RUN=0
REQ_SUBJECTS=()
while (($# > 0)); do
  case "$1" in
    -n|--dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      while (($# > 0)); do
        REQ_SUBJECTS+=("${1#sub-}")
        shift
      done
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      REQ_SUBJECTS+=("${1#sub-}")
      shift
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_ROOT="${LOCAL_PROJECT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
LOCAL_DERIV="${LOCAL_ROOT}/derivatives"
REMOTE_DERIV="${PC_DERIV:-/mnt/bigd/fMRI/derivatives}"
PC_USER="${PC_USER:-molin}"
DEFAULT_LAN_IP="10.0.0.193"

# Resolve SSH host & command (prefer direct LAN IP, fallback to molinpc alias).
SSH_BASE_OPTS=(-o BatchMode=yes -o ConnectTimeout=5)
SSH_TARGET=""
SSH_USE_NULL_CFG=0

if [[ -n "${PC_HOST:-}" ]]; then
  if [[ "$PC_HOST" == *@* ]]; then
    SSH_TARGET="$PC_HOST"
    host_part="${PC_HOST#*@}"
  else
    host_part="$PC_HOST"
  fi
  if [[ "$host_part" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    SSH_USE_NULL_CFG=1
    SSH_TARGET="${SSH_TARGET:-${PC_USER}@${host_part}}"
  else
    SSH_TARGET="${SSH_TARGET:-${PC_HOST}}"
  fi
else
  if ssh -F /dev/null -o BatchMode=yes -o ConnectTimeout=3 "${PC_USER}@${DEFAULT_LAN_IP}" true 2>/dev/null; then
    SSH_USE_NULL_CFG=1
    SSH_TARGET="${PC_USER}@${DEFAULT_LAN_IP}"
  elif ssh -o BatchMode=yes -o ConnectTimeout=5 molinpc true 2>/dev/null; then
    SSH_USE_NULL_CFG=0
    SSH_TARGET="molinpc"
  else
    echo "ERROR: Cannot reach processing PC via ${PC_USER}@${DEFAULT_LAN_IP} or molinpc." >&2
    echo "Set PC_HOST=<host> to override." >&2
    exit 1
  fi
fi

# Multiplex SSH across rsync calls using a short control socket path (macOS 104-byte limit).
CTRL_SOCK="/tmp/fmri_sync_$$.sock"
cleanup() {
  if [[ -S "$CTRL_SOCK" ]]; then
    ssh "${SSH_COMMON_ARGS[@]}" -O exit "$SSH_TARGET" >/dev/null 2>&1 || true
  fi
  rm -f "$CTRL_SOCK"
}
trap cleanup EXIT

SSH_COMMON_ARGS=("${SSH_BASE_OPTS[@]}")
if ((SSH_USE_NULL_CFG)); then
  SSH_COMMON_ARGS=(-F /dev/null "${SSH_COMMON_ARGS[@]}")
fi
SSH_COMMON_ARGS+=(-o "ControlPath=${CTRL_SOCK}" -o ControlMaster=auto -o ControlPersist=60)

# Start master connection and verify remote derivatives root exists.
if ! ssh "${SSH_COMMON_ARGS[@]}" "$SSH_TARGET" "test -d '${REMOTE_DERIV}'"; then
  echo "ERROR: Remote derivatives directory not found: ${SSH_TARGET}:${REMOTE_DERIV}" >&2
  exit 1
fi

# Build the rsync -e string and detect stats flag (GNU rsync 3.1+ vs macOS openrsync).
RSYNC_BIN="${RSYNC_BIN:-rsync}"
RSYNC_RSH="ssh"
for arg in "${SSH_COMMON_ARGS[@]}"; do
  printf -v q '%q' "$arg"
  RSYNC_RSH+=" ${q}"
done

if "$RSYNC_BIN" --version 2>/dev/null | grep -qi "openrsync"; then
  RSYNC_STATS_FLAG="--stats"
elif "$RSYNC_BIN" --help 2>/dev/null | grep -q -- "--info"; then
  RSYNC_STATS_FLAG="--info=stats2"
else
  RSYNC_STATS_FLAG="--stats"
fi

RSYNC_BASE=(-a "$RSYNC_STATS_FLAG" --prune-empty-dirs -e "$RSYNC_RSH")
if ((DRY_RUN)); then
  RSYNC_BASE+=(--dry-run --itemize-changes)
fi

ensure_dir() {
  if ((!DRY_RUN)); then
    mkdir -p "$1"
  fi
}

# Stand-in empty destination so --dry-run works when a local folder does not exist yet
DRY_EMPTY_DIR=""
if ((DRY_RUN)); then
  DRY_EMPTY_DIR="$(mktemp -d /tmp/fmri_sync_dry.XXXXXX)"
fi

# Wrapper around rsync that prints a compact per-step file/size summary
run_rsync() {
  local label="$1"
  shift
  local args=("$@")
  local last_idx=$((${#args[@]} - 1))
  local dest="${args[$last_idx]}"
  if ((DRY_RUN)) && [[ ! -d "$dest" ]]; then
    args[$last_idx]="${DRY_EMPTY_DIR}/"
  fi
  local out rc=0
  out="$("$RSYNC_BIN" "${RSYNC_BASE[@]}" "${args[@]}" 2>&1)" || rc=$?
  if ((rc != 0)); then
    echo "ERROR: rsync failed during [${label}] (exit ${rc}):" >&2
    echo "$out" >&2
    return "$rc"
  fi
  if ((DRY_RUN)); then
    local n_cand
    n_cand="$(printf '%s\n' "$out" | grep -c '^>f' || true)"
    printf '  %-28s would transfer %s file(s)\n' "${label}:" "${n_cand:-0}"
    printf '%s\n' "$out" | grep -E '^[<>ch.*]' | head -n 40 || true
    return 0
  fi
  local summary
  summary="$(printf '%s\n' "$out" | grep -E 'Number of (regular )?files transferred:|Total transferred file size:' || true)"
  if [[ -n "$summary" ]]; then
    local n_files bytes
    n_files="$(printf '%s\n' "$summary" | awk '/Number of (regular )?files transferred:/ {print $NF; exit}')"
    bytes="$(printf '%s\n' "$summary" | awk '/Total transferred file size:/ {print $5, $6; exit}')"
    printf '  %-28s transferred %s file(s) (%s)\n' "${label}:" "${n_files:-0}" "${bytes:-0 bytes}"
  else
    printf '  %-28s ok\n' "${label}:"
  fi
}

# Discover subjects to sync.
SUBJECTS=()
if ((${#REQ_SUBJECTS[@]} > 0)); then
  SUBJECTS=("${REQ_SUBJECTS[@]}")
else
  while IFS= read -r sub; do
    [[ -n "$sub" ]] && SUBJECTS+=("$sub")
  done < <(
    ssh "${SSH_COMMON_ARGS[@]}" "$SSH_TARGET" bash -s -- "$REMOTE_DERIV" <<'REMOTE_EOF'
deriv="$1"
for parent in fmriprep firstlevel rest surface validation mriqc; do
  if [ -d "$deriv/$parent" ]; then
    for d in "$deriv/$parent"/sub-*; do
      [ -d "$d" ] || continue
      base="$(basename "$d")"
      echo "${base#sub-}"
    done
  fi
done | sort -u
REMOTE_EOF
  )
fi

if ((${#SUBJECTS[@]} == 0)); then
  echo "No subjects found under ${SSH_TARGET}:${REMOTE_DERIV}." >&2
  exit 1
fi

# Keep each --delete destination inside exactly one subject directory.
for s in "${SUBJECTS[@]}"; do
  if [[ ! "$s" =~ ^[A-Za-z0-9]+$ ]]; then
    echo "Invalid subject label: $s" >&2
    exit 2
  fi
  for tree in firstlevel rest surface validation lesion; do
    if [[ -L "$LOCAL_DERIV/$tree/sub-$s" ]]; then
      echo "Refusing to mirror into symlink: $LOCAL_DERIV/$tree/sub-$s" >&2
      exit 2
    fi
  done
done

echo "Syncing from ${SSH_TARGET}:${REMOTE_DERIV} -> ${LOCAL_DERIV}"
echo "Subjects (${#SUBJECTS[@]}): ${SUBJECTS[*]}"
((DRY_RUN)) && echo "Mode: DRY RUN (no files will be modified)"

ensure_dir "$LOCAL_DERIV"

# Check which remote directories exist in a single SSH round-trip.
EXISTING_PATHS_FILE="$(mktemp /tmp/fmri_sync_paths.XXXXXX)"
trap 'rm -rf "$EXISTING_PATHS_FILE" "${DRY_EMPTY_DIR:-}"; cleanup' EXIT

{
  echo "reports"
  echo "mriqc"
  echo "firstlevel"
  echo "fmriprep"
  echo "fmriprep/sourcedata/freesurfer"
  for s in "${SUBJECTS[@]}"; do
    sub="sub-${s}"
    echo "fmriprep/${sub}"
    echo "fmriprep/${sub}/figures"
    echo "firstlevel/${sub}"
    echo "rest/${sub}"
    echo "surface/${sub}"
    echo "validation/${sub}"
    echo "mriqc/${sub}"
    echo "lesion/${sub}"
  done
} | ssh "${SSH_COMMON_ARGS[@]}" "$SSH_TARGET" "
  while IFS= read -r rel; do
    if [ -d '${REMOTE_DERIV}/'\"\$rel\" ]; then
      printf '%s\n' \"\$rel\"
    fi
  done
" > "$EXISTING_PATHS_FILE"

remote_dir_exists() {
  grep -Fxq "$1" "$EXISTING_PATHS_FILE"
}

# List FreeSurfer subject directories matching our subject list (sub-LABEL or sub-LABEL_ses-*).
FS_SUB_DIRS=()
if remote_dir_exists "fmriprep/sourcedata/freesurfer"; then
  while IFS= read -r d; do
    [[ -n "$d" ]] && FS_SUB_DIRS+=("$d")
  done < <(
    ssh "${SSH_COMMON_ARGS[@]}" "$SSH_TARGET" bash -s -- "$REMOTE_DERIV" "${SUBJECTS[@]}" <<'REMOTE_EOF'
deriv="$1"; shift
fsroot="$deriv/fmriprep/sourcedata/freesurfer"
for s in "$@"; do
  for d in "$fsroot/sub-$s" "$fsroot/sub-${s}_ses-"*; do
    [ -d "$d" ] && basename "$d"
  done
done | sort -u
REMOTE_EOF
  )
fi

# 1. Cohort-level reports/ (HTML reports, viewer.html, guide.html, guide_figures/, TSVs)
if remote_dir_exists "reports"; then
  ensure_dir "${LOCAL_DERIV}/reports"
  run_rsync "reports" \
    --exclude='.DS_Store' \
    "${SSH_TARGET}:${REMOTE_DERIV}/reports/" \
    "${LOCAL_DERIV}/reports/"
fi

# 2. Cohort-level firstlevel TSVs & MRIQC group files
if remote_dir_exists "firstlevel"; then
  ensure_dir "${LOCAL_DERIV}/firstlevel"
  run_rsync "firstlevel (cohort TSVs)" \
    --include='/*.tsv' \
    --exclude='/*' \
    "${SSH_TARGET}:${REMOTE_DERIV}/firstlevel/" \
    "${LOCAL_DERIV}/firstlevel/"
fi

if remote_dir_exists "mriqc"; then
  ensure_dir "${LOCAL_DERIV}/mriqc"
  if ((${#REQ_SUBJECTS[@]} == 0)); then
    run_rsync "mriqc (all)" \
      --exclude='.bids_db/' \
      --exclude='logs/' \
      --exclude='work/' \
      --exclude='*.nii' \
      --exclude='*.nii.gz' \
      --exclude='*.gii' \
      --exclude='*.npz' \
      --exclude='.DS_Store' \
      "${SSH_TARGET}:${REMOTE_DERIV}/mriqc/" \
      "${LOCAL_DERIV}/mriqc/"
  else
    mriqc_filters=(
      --include='/dataset_description.json'
      --include='/group_*.html'
      --include='/group_*.tsv'
    )
    for s in "${SUBJECTS[@]}"; do
      mriqc_filters+=(--include="/sub-${s}*.html")
    done
    mriqc_filters+=(--exclude='/*')
    run_rsync "mriqc (cohort + html)" \
      "${mriqc_filters[@]}" \
      "${SSH_TARGET}:${REMOTE_DERIV}/mriqc/" \
      "${LOCAL_DERIV}/mriqc/"
    for s in "${SUBJECTS[@]}"; do
      sub="sub-${s}"
      if remote_dir_exists "mriqc/${sub}"; then
        ensure_dir "${LOCAL_DERIV}/mriqc/${sub}"
        run_rsync "mriqc/${sub}" \
          --exclude='work/' \
          --exclude='*.nii' \
          --exclude='*.nii.gz' \
          --exclude='*.gii' \
          --exclude='*.npz' \
          --exclude='.DS_Store' \
          "${SSH_TARGET}:${REMOTE_DERIV}/mriqc/${sub}/" \
          "${LOCAL_DERIV}/mriqc/${sub}/"
      fi
    done
  fi
fi

# 3. fMRIPrep top-level HTML reports
if remote_dir_exists "fmriprep"; then
  ensure_dir "${LOCAL_DERIV}/fmriprep"
  fmriprep_html_filters=()
  if ((${#REQ_SUBJECTS[@]} == 0)); then
    fmriprep_html_filters+=(--include='/sub-*.html')
  else
    for s in "${SUBJECTS[@]}"; do
      fmriprep_html_filters+=(--include="/sub-${s}.html" --include="/sub-${s}_*.html")
    done
  fi
  fmriprep_html_filters+=(--exclude='/*')
  run_rsync "fmriprep (HTML reports)" \
    "${fmriprep_html_filters[@]}" \
    "${SSH_TARGET}:${REMOTE_DERIV}/fmriprep/" \
    "${LOCAL_DERIV}/fmriprep/"
fi

# 4. Per-subject derivatives
for s in "${SUBJECTS[@]}"; do
  sub="sub-${s}"

  # 4a. fMRIPrep native anatomy, cortical geometry, shading and medial wall masks
  #     EXCLUDING *_space-*, func/, fmap/, *.h5
  if remote_dir_exists "fmriprep/${sub}"; then
    ensure_dir "${LOCAL_DERIV}/fmriprep/${sub}"
    run_rsync "fmriprep/${sub} (anat)" \
      --exclude='/func/' \
      --exclude='/fmap/' \
      --exclude='/figures/' \
      --exclude='/log/' \
      --exclude='/*/func/' \
      --exclude='/*/fmap/' \
      --exclude='*_space-*' \
      --include='/anat/' \
      --include='/ses-*/' \
      --include='/ses-*/anat/' \
      --include='*_desc-preproc_T1w.nii.gz' \
      --include='*_desc-preproc_T1w.json' \
      --include='*_from-orig_to-T1w_mode-image_xfm.txt' \
      --include='*_desc-brain_mask.nii.gz' \
      --include='*_desc-brain_mask.json' \
      --include='*_desc-aparcaseg_dseg.nii.gz' \
      --include='*_hemi-L_pial.surf.gii' \
      --include='*_hemi-R_pial.surf.gii' \
      --include='*_hemi-L_midthickness.surf.gii' \
      --include='*_hemi-R_midthickness.surf.gii' \
      --include='*_hemi-L_white.surf.gii' \
      --include='*_hemi-R_white.surf.gii' \
      --include='*_hemi-L_sulc.shape.gii' \
      --include='*_hemi-R_sulc.shape.gii' \
      --include='*_hemi-L_desc-cortex_mask.label.gii' \
      --include='*_hemi-R_desc-cortex_mask.label.gii' \
      --exclude='*' \
      "${SSH_TARGET}:${REMOTE_DERIV}/fmriprep/${sub}/" \
      "${LOCAL_DERIV}/fmriprep/${sub}/"
  fi

  # 4b. fMRIPrep report figures (SVGs/HTML snippets linked by fmriprep/sub-*.html & guide.html)
  if remote_dir_exists "fmriprep/${sub}/figures"; then
    ensure_dir "${LOCAL_DERIV}/fmriprep/${sub}/figures"
    run_rsync "fmriprep/${sub}/figures" \
      --exclude='.DS_Store' \
      "${SSH_TARGET}:${REMOTE_DERIV}/fmriprep/${sub}/figures/" \
      "${LOCAL_DERIV}/fmriprep/${sub}/figures/"
  fi

  # 4c. First-level task z-maps (including *_desc-unsmoothed_stat-z.nii.gz), GLS maps and summaries
  #     EXCLUDING estimates/ and runs.npz
  if remote_dir_exists "firstlevel/${sub}"; then
    ensure_dir "${LOCAL_DERIV}/firstlevel/${sub}"
    run_rsync "firstlevel/${sub}" --delete \
      --exclude='/estimates/' \
      --exclude='runs.npz' \
      --exclude='.DS_Store' \
      --include='/figures/' \
      --include='/figures/**' \
      --include='/surface/' \
      --include='/surface/**/' \
      --include='/surface/**/*.shape.gii' \
      --include='/temporal/' \
      --include='/temporal/volume/' \
      --include='/temporal/volume/**/' \
      --include='/temporal/volume/**/*_stat-z.nii.gz' \
      --include='/temporal/surface/' \
      --include='/temporal/surface/**/' \
      --include='/temporal/surface/**/*.shape.gii' \
      --include='/temporal/**/*.tsv' \
      --include='/*_space-fsnative*_stat-z.shape.gii' \
      --include='/*_stat-z.nii.gz' \
      --include='/*.tsv' \
      --exclude='*' \
      "${SSH_TARGET}:${REMOTE_DERIV}/firstlevel/${sub}/" \
      "${LOCAL_DERIV}/firstlevel/${sub}/"
  fi

  # 4d. Resting-state functional connectivity surface maps & TSVs
  if remote_dir_exists "rest/${sub}"; then
    ensure_dir "${LOCAL_DERIV}/rest/${sub}"
    run_rsync "rest/${sub}" --delete \
      --include='*_space-fsnative_desc-fc_stat-r.shape.gii' \
      --include='*_desc-restSignal.shape.gii' \
      --include='*_seed_masks.npz' \
      --include='*_rest_lesion.json' \
      --include='*.tsv' \
      --exclude='*' \
      "${SSH_TARGET}:${REMOTE_DERIV}/rest/${sub}/" \
      "${LOCAL_DERIV}/rest/${sub}/"
  fi

  # 4e. Surface panels, myelin, task signal ratios, coverage and offline 3D viewers
  if remote_dir_exists "surface/${sub}"; then
    ensure_dir "${LOCAL_DERIV}/surface/${sub}"
    run_rsync "surface/${sub}" --delete \
      --exclude='.DS_Store' \
      "${SSH_TARGET}:${REMOTE_DERIV}/surface/${sub}/" \
      "${LOCAL_DERIV}/surface/${sub}/"
  fi

  # 4f. Validation check figures and TSV summaries (exclude any large imaging arrays)
  if remote_dir_exists "validation/${sub}"; then
    ensure_dir "${LOCAL_DERIV}/validation/${sub}"
    run_rsync "validation/${sub}" --delete \
      --exclude='*.nii' \
      --exclude='*.nii.gz' \
      --exclude='*.gii' \
      --exclude='*.npz' \
      --exclude='*.npy' \
      --exclude='*.h5' \
      --exclude='.DS_Store' \
      "${SSH_TARGET}:${REMOTE_DERIV}/validation/${sub}/" \
      "${LOCAL_DERIV}/validation/${sub}/"
  fi

  # 4g. Stroke lesion masks, probability map, metrics, QC figure and fsnative projections. No --delete;
  #     --update preserves newer local files, and when a local desc-reviewed_mask.nii.gz exists we also
  #     exclude all local review companions (reviewed mask/metrics, QC figure, surface projections) so
  #     remote timestamps can never overwrite local review work.
  if remote_dir_exists "lesion/${sub}"; then
    ensure_dir "${LOCAL_DERIV}/lesion/${sub}"
    local_reviewed="${LOCAL_DERIV}/lesion/${sub}/anat/${sub}_space-T1w_desc-reviewed_mask.nii.gz"
    lesion_excludes=(--exclude='.DS_Store' --exclude='*.tmp*')
    if [[ -f "${local_reviewed}" ]]; then
      lesion_excludes+=(
        --exclude='*_desc-reviewed_*'
        --exclude='*_desc-lesion_qc.png'
        --exclude='*_desc-lesion_mask.func.gii'
      )
      echo "  [preserve] keeping local reviewed lesion mask and review derivatives: ${local_reviewed}"
    fi
    run_rsync "lesion/${sub}" --update \
      "${lesion_excludes[@]}" \
      "${SSH_TARGET}:${REMOTE_DERIV}/lesion/${sub}/" \
      "${LOCAL_DERIV}/lesion/${sub}/"
  fi
done

# 5. FreeSurfer sulc/curv/aparc.annot under fmriprep/sourcedata/freesurfer/sub-*
for fs_dir in ${FS_SUB_DIRS[@]+"${FS_SUB_DIRS[@]}"}; do
  ensure_dir "${LOCAL_DERIV}/fmriprep/sourcedata/freesurfer/${fs_dir}"
  run_rsync "freesurfer/${fs_dir}" \
    --include='/surf/' \
    --include='/surf/lh.sulc' \
    --include='/surf/rh.sulc' \
    --include='/surf/lh.curv' \
    --include='/surf/rh.curv' \
    --include='/surf/lh.white' \
    --include='/surf/rh.white' \
    --include='/label/' \
    --include='/label/lh.aparc.annot' \
    --include='/label/rh.aparc.annot' \
    --exclude='*' \
    "${SSH_TARGET}:${REMOTE_DERIV}/fmriprep/sourcedata/freesurfer/${fs_dir}/" \
    "${LOCAL_DERIV}/fmriprep/sourcedata/freesurfer/${fs_dir}/"
done

echo ""
echo "=== Sync summary ==="
echo "Synced subjects: ${SUBJECTS[*]}"
if ((!DRY_RUN)) && [[ -d "$LOCAL_DERIV" ]]; then
  echo "Local derivatives disk usage (${LOCAL_DERIV}):"
  du -sh "${LOCAL_DERIV}"/* 2>/dev/null | sort -h || true
  du -sh "${LOCAL_DERIV}"
fi
