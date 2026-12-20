#!/usr/bin/env bash
# Sync processed neuroimaging derivatives, reports, MRIQC, and 3D viewers from the
# processing PC (molinpc) to local derivatives/ for fMRIViewer and offline review.
#
# Usage:
#   code/sync_from_pc.sh [--dry-run] [--delete|--no-delete]                  # sync all subjects + cohort reports
#   code/sync_from_pc.sh [--dry-run] [--delete|--no-delete] SUB01 [SUB02]    # sync specific subject(s) + cohort reports
#
# Environment overrides:
#   PC_HOST          SSH host or IP (default: auto-detect 10.0.0.193 on LAN, else molinpc)
#   PC_USER          SSH username for direct IP connections, or explicit override on hostnames (default: $USER)
#   PC_DERIV         Remote derivatives root (default: /mnt/bigd/fMRI/derivatives)
#   LOCAL_PROJECT    Local fMRI project root (default: repo root containing code/)
#   SYNC_MAX_DELETE  Max automatic deletions per tree without explicit --delete in
#                    non-interactive mode (default: 5)

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: code/sync_from_pc.sh [--dry-run] [--delete | --no-delete] [SUBJECT ...]

Syncs fMRIViewer inputs (native T1w, brain mask, aparc+aseg, pial/midthickness/white
surfaces, sulc, cortex masks, FreeSurfer annotations, task z-maps, rest FC, myelin,
coverage and BOLD signal ratios) plus all HTML reports, check figures, MRIQC pages,
and offline 3D viewers from molinpc into derivatives/. Excludes rawdata, 4D BOLD
time series, *_space-* volumes, firstlevel/*/estimates/, and runs.npz.

Mirror deletion safety:
  - In interactive terminal sessions, mirror deletion (--delete) is OFF by
    default so local work (such as locally expanded FC maps) cannot be wiped
    accidentally. Pass --delete to remove stale included files in firstlevel,
    rest, surface, and validation (or --dry-run --delete to preview).
  - In non-interactive runs without --delete or --no-delete, mirror deletion is
    pre-flight checked and aborted if a tree would delete more than
    SYNC_MAX_DELETE files (default: 5). Pass --delete to confirm or --no-delete
    to sync additively.
  - Stroke lesion outputs (derivatives/lesion/sub-*/) are always synced without
    --delete using --update. When a local desc-reviewed_mask.nii.gz exists, its
    SHA-256 is compared against the remote copy over SSH: if they match,
    PC-computed review metrics, QC PNG, and surface projections sync cleanly;
    otherwise all local review files are preserved.

Arguments:
  SUBJECT      Optional participant label(s) such as SUB01 or sub-SUB01.
               When omitted, syncs all subjects present on the remote host.
  -n, --dry-run
               Show what would be transferred and deleted without writing files.
  --delete     Enable mirror deletion of stale included files in firstlevel,
               rest, surface, and validation.
  --no-delete  Disable mirror deletion completely (additive sync only).
  -h, --help   Show this help message.

Environment:
  PC_HOST          Override remote host (default: tries 10.0.0.193, then molinpc)
  PC_USER          Remote SSH user for direct IPs, or explicit override on hostnames (default: $USER)
  PC_DERIV         Remote derivatives path (default: /mnt/bigd/fMRI/derivatives)
  LOCAL_PROJECT    Local project root (default: parent of code/)
  SYNC_MAX_DELETE  Max automatic deletions per tree without --delete in
                   non-interactive mode (default: 5)
EOF
}

DRY_RUN=0
DELETE_OPT=""
REQ_SUBJECTS=()
while (($# > 0)); do
  case "$1" in
    -n|--dry-run)
      DRY_RUN=1
      shift
      ;;
    --delete)
      if [[ "$DELETE_OPT" == "no" ]]; then
        echo "ERROR: --delete and --no-delete cannot be combined." >&2
        exit 2
      fi
      DELETE_OPT="yes"
      shift
      ;;
    --no-delete)
      if [[ "$DELETE_OPT" == "yes" ]]; then
        echo "ERROR: --delete and --no-delete cannot be combined." >&2
        exit 2
      fi
      DELETE_OPT="no"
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

SYNC_MAX_DELETE="${SYNC_MAX_DELETE:-5}"
if [[ ! "$SYNC_MAX_DELETE" =~ ^[0-9]+$ ]]; then
  echo "ERROR: SYNC_MAX_DELETE must be a non-negative integer, got: $SYNC_MAX_DELETE" >&2
  exit 2
fi

if [[ "$DELETE_OPT" == "yes" ]]; then
  DO_DELETE=1
  DELETE_EXPLICIT=1
elif [[ "$DELETE_OPT" == "no" ]]; then
  DO_DELETE=0
  DELETE_EXPLICIT=0
elif [[ -t 1 ]]; then
  DO_DELETE=0
  DELETE_EXPLICIT=0
else
  DO_DELETE=1
  DELETE_EXPLICIT=0
fi

MIRROR_DELETE_ARGS=()
if ((DO_DELETE)); then
  MIRROR_DELETE_ARGS=(--delete)
fi

sh_quote() {
  local s="$1" sq="'" rep="'\\''"
  printf "'%s'" "${s//$sq/$rep}"
}

local_sha256() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    python3 -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$1"
  fi
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_ROOT="${LOCAL_PROJECT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
LOCAL_DERIV="${LOCAL_ROOT}/derivatives"
REMOTE_DERIV="${PC_DERIV:-/mnt/bigd/fMRI/derivatives}"
REMOTE_DERIV_Q="$(sh_quote "$REMOTE_DERIV")"
PC_USER_EXPLICIT=0
if [[ -n "${PC_USER:-}" ]]; then
  PC_USER_EXPLICIT=1
fi
PC_USER="${PC_USER:-${USER:-$(id -un)}}"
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
  elif ((PC_USER_EXPLICIT)); then
    SSH_TARGET="${SSH_TARGET:-${PC_USER}@${host_part}}"
  else
    SSH_TARGET="${SSH_TARGET:-${PC_HOST}}"
  fi
else
  if ssh -F /dev/null -o BatchMode=yes -o ConnectTimeout=3 "${PC_USER}@${DEFAULT_LAN_IP}" true 2>/dev/null; then
    SSH_USE_NULL_CFG=1
    SSH_TARGET="${PC_USER}@${DEFAULT_LAN_IP}"
  else
    fallback_target="molinpc"
    ((PC_USER_EXPLICIT)) && fallback_target="${PC_USER}@molinpc"
    if ssh -o BatchMode=yes -o ConnectTimeout=5 "$fallback_target" true 2>/dev/null; then
      SSH_USE_NULL_CFG=0
      SSH_TARGET="$fallback_target"
    else
      echo "ERROR: Cannot reach processing PC via ${PC_USER}@${DEFAULT_LAN_IP} or ${fallback_target}." >&2
      echo "Set PC_HOST=<host> to override." >&2
      exit 1
    fi
  fi
fi

# Single private 0700 runtime directory for SSH ControlPath (short path for macOS 104-byte limit),
# remote path manifest, and dry-run stand-in destination.
SYNC_TMPDIR="$(mktemp -d /tmp/fmri_sync.XXXXXX)"
chmod 700 "$SYNC_TMPDIR"
CTRL_SOCK="${SYNC_TMPDIR}/s"
EXISTING_PATHS_FILE="${SYNC_TMPDIR}/paths"
DRY_EMPTY_DIR="${SYNC_TMPDIR}/empty"
if ((DRY_RUN)); then
  mkdir -p "$DRY_EMPTY_DIR"
fi

cleanup() {
  trap - EXIT INT TERM
  if [[ -n "${CTRL_SOCK:-}" && -S "$CTRL_SOCK" && -n "${SSH_TARGET:-}" ]]; then
    ssh ${SSH_COMMON_ARGS[@]+"${SSH_COMMON_ARGS[@]}"} -O exit "$SSH_TARGET" >/dev/null 2>&1 || true
  fi
  if [[ -n "${SYNC_TMPDIR:-}" && -d "$SYNC_TMPDIR" ]]; then
    rm -rf "$SYNC_TMPDIR"
  fi
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

SSH_COMMON_ARGS=("${SSH_BASE_OPTS[@]}")
if ((SSH_USE_NULL_CFG)); then
  SSH_COMMON_ARGS=(-F /dev/null "${SSH_COMMON_ARGS[@]}")
fi
SSH_COMMON_ARGS+=(-o "ControlPath=${CTRL_SOCK}" -o ControlMaster=auto -o ControlPersist=60)

# Start master connection and verify remote derivatives root exists.
if ! ssh "${SSH_COMMON_ARGS[@]}" "$SSH_TARGET" bash -s -- "$REMOTE_DERIV_Q" <<'REMOTE_EOF'
test -d "$1"
REMOTE_EOF
then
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

RSYNC_VERSION_OUT="$("$RSYNC_BIN" --version 2>/dev/null || true)"
RSYNC_HELP_OUT="$("$RSYNC_BIN" --help 2>/dev/null || true)"
if [[ "$RSYNC_VERSION_OUT" == *[Oo][Pp][Ee][Nn][Rr][Ss][Yy][Nn][Cc]* ]]; then
  RSYNC_STATS_FLAG="--stats"
elif [[ "$RSYNC_HELP_OUT" == *"--info"* ]]; then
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

  local has_delete=0 arg
  for arg in "${args[@]}"; do
    if [[ "$arg" == "--delete" ]]; then
      has_delete=1
      break
    fi
  done
  if ((has_delete && !DRY_RUN && !DELETE_EXPLICIT)); then
    local pre_args=("${args[@]}")
    if [[ ! -d "$dest" ]]; then
      mkdir -p "$DRY_EMPTY_DIR"
      pre_args[$last_idx]="${DRY_EMPTY_DIR}/"
    fi
    local pre_out pre_rc=0
    pre_out="$("$RSYNC_BIN" "${RSYNC_BASE[@]}" --dry-run --itemize-changes "${pre_args[@]}" 2>&1)" || pre_rc=$?
    if ((pre_rc != 0)); then
      echo "ERROR: rsync pre-flight failed during [${label}] (exit ${pre_rc}):" >&2
      echo "$pre_out" >&2
      return "$pre_rc"
    fi
    local pre_del
    pre_del="$(printf '%s\n' "$pre_out" | grep -c '^\*deleting' || true)"
    if ((${pre_del:-0} > SYNC_MAX_DELETE)); then
      echo "ERROR: [${label}] would delete ${pre_del} local file(s) (exceeds automatic safety limit of ${SYNC_MAX_DELETE} without explicit --delete):" >&2
      printf '%s\n' "$pre_out" | grep '^\*deleting' >&2 || true
      echo "Re-run with --dry-run --delete to review, --delete to confirm deletions, or --no-delete to sync without deleting." >&2
      return 1
    fi
  fi

  local out rc=0
  out="$("$RSYNC_BIN" "${RSYNC_BASE[@]}" "${args[@]}" 2>&1)" || rc=$?
  if ((rc != 0)); then
    echo "ERROR: rsync failed during [${label}] (exit ${rc}):" >&2
    echo "$out" >&2
    return "$rc"
  fi
  if ((DRY_RUN)); then
    local n_cand n_del del_lines other_lines n_other
    n_cand="$(printf '%s\n' "$out" | grep -c '^>f' || true)"
    n_del="$(printf '%s\n' "$out" | grep -c '^\*deleting' || true)"
    printf '  %-28s would transfer %s file(s), would delete %s file(s)\n' \
      "${label}:" "${n_cand:-0}" "${n_del:-0}"
    del_lines="$(printf '%s\n' "$out" | grep '^\*deleting' || true)"
    if [[ -n "$del_lines" ]]; then
      printf '%s\n' "$del_lines"
    fi
    other_lines="$(printf '%s\n' "$out" | awk '/^[<>ch.*]/ && !/^\*deleting/' || true)"
    if [[ -n "$other_lines" ]]; then
      n_other="$(printf '%s\n' "$other_lines" | wc -l | tr -d ' ')"
      printf '%s\n' "$other_lines" | awk 'NR <= 40 { print }'
      if ((n_other > 40)); then
        printf '  ... and %d more\n' "$((n_other - 40))"
      fi
    fi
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
    ssh "${SSH_COMMON_ARGS[@]}" "$SSH_TARGET" bash -s -- "$REMOTE_DERIV_Q" <<'REMOTE_EOF'
deriv="$1"
for parent in fmriprep firstlevel rest surface validation mriqc lesion; do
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
if ((!DO_DELETE)); then
  if [[ "$DELETE_OPT" == "no" ]]; then
    echo "Mirror deletion: OFF (--no-delete)"
  else
    echo "Mirror deletion: OFF by default in interactive mode (pass --delete to remove stale local files)"
  fi
fi

ensure_dir "$LOCAL_DERIV"

# Check which remote directories exist in a single SSH round-trip.
check_paths=(
  "reports"
  "mriqc"
  "firstlevel"
  "fmriprep"
  "fmriprep/sourcedata/freesurfer"
)
for s in "${SUBJECTS[@]}"; do
  sub="sub-${s}"
  check_paths+=(
    "fmriprep/${sub}"
    "fmriprep/${sub}/figures"
    "firstlevel/${sub}"
    "rest/${sub}"
    "surface/${sub}"
    "validation/${sub}"
    "mriqc/${sub}"
    "lesion/${sub}"
  )
done
ssh "${SSH_COMMON_ARGS[@]}" "$SSH_TARGET" bash -s -- "$REMOTE_DERIV_Q" "${check_paths[@]}" <<'REMOTE_EOF' > "$EXISTING_PATHS_FILE"
deriv="$1"; shift
for rel in "$@"; do
  if [ -d "$deriv/$rel" ]; then
    printf '%s\n' "$rel"
  fi
done
REMOTE_EOF

remote_dir_exists() {
  grep -Fxq "$1" "$EXISTING_PATHS_FILE"
}

# List FreeSurfer subject directories matching our subject list (sub-LABEL or sub-LABEL_ses-*).
FS_SUB_DIRS=()
if remote_dir_exists "fmriprep/sourcedata/freesurfer"; then
  while IFS= read -r d; do
    [[ -n "$d" ]] && FS_SUB_DIRS+=("$d")
  done < <(
    ssh "${SSH_COMMON_ARGS[@]}" "$SSH_TARGET" bash -s -- "$REMOTE_DERIV_Q" "${SUBJECTS[@]}" <<'REMOTE_EOF'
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
      mriqc_filters+=(--include="/sub-${s}.html" --include="/sub-${s}_*.html")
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

# 3. fMRIPrep top-level HTML reports and dataset metadata
if remote_dir_exists "fmriprep"; then
  ensure_dir "${LOCAL_DERIV}/fmriprep"
  fmriprep_html_filters=(--include='/dataset_description.json')
  if ((${#REQ_SUBJECTS[@]} == 0)); then
    fmriprep_html_filters+=(--include='/sub-*.html')
  else
    for s in "${SUBJECTS[@]}"; do
      fmriprep_html_filters+=(--include="/sub-${s}.html" --include="/sub-${s}_*.html")
    done
  fi
  fmriprep_html_filters+=(--exclude='/*')
  run_rsync "fmriprep (HTML + metadata)" \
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
      --include='/.lesion_registration.json' \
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
    run_rsync "firstlevel/${sub}" ${MIRROR_DELETE_ARGS[@]+"${MIRROR_DELETE_ARGS[@]}"} \
      --exclude='/estimates/' \
      --exclude='runs.npz' \
      --exclude='.DS_Store' \
      --include='/figures/' \
      --include='/figures/**' \
      --include='/surface/' \
      --include='/surface/**/' \
      --include='/surface/**/*.shape.gii' \
      --include='/temporal/' \
      --include='/temporal/**/' \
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
    run_rsync "rest/${sub}" ${MIRROR_DELETE_ARGS[@]+"${MIRROR_DELETE_ARGS[@]}"} \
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
    run_rsync "surface/${sub}" ${MIRROR_DELETE_ARGS[@]+"${MIRROR_DELETE_ARGS[@]}"} \
      --exclude='.DS_Store' \
      "${SSH_TARGET}:${REMOTE_DERIV}/surface/${sub}/" \
      "${LOCAL_DERIV}/surface/${sub}/"
  fi

  # 4f. Validation check figures and TSV summaries (exclude any large imaging arrays)
  if remote_dir_exists "validation/${sub}"; then
    ensure_dir "${LOCAL_DERIV}/validation/${sub}"
    run_rsync "validation/${sub}" ${MIRROR_DELETE_ARGS[@]+"${MIRROR_DELETE_ARGS[@]}"} \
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
  #     --update preserves newer local files. When a local desc-reviewed_mask.nii.gz exists, compare
  #     its SHA-256 against the remote copy over the ControlMaster socket: if they match, allow
  #     PC-computed desc-reviewed_metrics.json, desc-lesion_qc.png, and *_desc-lesion_mask.func.gii
  #     to sync cleanly; otherwise exclude them so remote timestamps can never clobber local review work.
  if remote_dir_exists "lesion/${sub}"; then
    ensure_dir "${LOCAL_DERIV}/lesion/${sub}"
    local_reviewed="${LOCAL_DERIV}/lesion/${sub}/anat/${sub}_space-T1w_desc-reviewed_mask.nii.gz"
    lesion_excludes=(--exclude='.DS_Store' --exclude='*.tmp*')
    if [[ -f "${local_reviewed}" ]]; then
      local_sha="$(local_sha256 "${local_reviewed}")"
      remote_sha="$(
        ssh "${SSH_COMMON_ARGS[@]}" "$SSH_TARGET" bash -s -- "$REMOTE_DERIV_Q" "$sub" <<'REMOTE_EOF'
f="$1/lesion/$2/anat/$2_space-T1w_desc-reviewed_mask.nii.gz"
if [ -f "$f" ]; then
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$f" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$f" | awk '{print $1}'
  else
    python3 -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$f"
  fi
fi
REMOTE_EOF
      )" || remote_sha=""
      if [[ -n "$local_sha" && "$local_sha" == "$remote_sha" ]]; then
        lesion_excludes+=(--exclude='*_desc-reviewed_mask.nii.gz')
        echo "  [reviewed match] local and remote reviewed masks match (${local_sha:0:12}); syncing PC-computed review metrics, QC, and surface projections"
      else
        lesion_excludes+=(
          --exclude='*_desc-reviewed_*'
          --exclude='*_desc-lesion_qc.png'
          --exclude='*_desc-lesion_mask.func.gii'
        )
        if [[ -z "$remote_sha" ]]; then
          echo "  [preserve] remote lacks reviewed lesion mask; keeping local reviewed mask and review derivatives: ${local_reviewed}"
        else
          echo "  [preserve] local reviewed lesion mask differs from remote (local ${local_sha:0:12} != remote ${remote_sha:0:12}); keeping local mask and review derivatives: ${local_reviewed}"
        fi
      fi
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
