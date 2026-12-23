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
#   LOCAL_DERIV      Local derivatives folder (default: $LOCAL_PROJECT/derivatives)
#   SOURCE_NAME      What to call the source in messages (default: "the PC")
#   SSH_USE_CONFIG   1 = read ~/.ssh/config even when PC_HOST is an IP address

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: code/sync_from_pc.sh [--dry-run] [--delete | --no-delete] [SUBJECT ...]

Syncs fMRIViewer inputs (native T1w, brain mask, aparc+aseg, pial/midthickness/white
surfaces, sulc, cortex masks, FreeSurfer annotations, task z-maps, rest FC, myelin,
coverage and BOLD signal ratios) plus all HTML reports, check figures, MRIQC pages,
and offline 3D viewers from molinpc into derivatives/. Excludes rawdata, 4D BOLD
time series, *_space-* volumes, firstlevel/*/estimates/, and runs.npz (unless this
machine already has that file: then it is updated together with its maps).

What a sync may change here:
  - A local file newer than the PC copy is never overwritten; it is listed as kept.
    To take the PC version, move the local file away and sync again.
  - A local file that is replaced is first saved under
    <project>/sync_backups/<timestamp>/ (outside derivatives/, never pruned).
  - Files and trees that exist only here are listed and left alone. With --delete,
    those in firstlevel, rest, surface and validation are moved to the same backup
    folder. Without --delete nothing is ever removed, in a terminal or in a script.
  - A tree that ends up holding files from different runs (say, a kept summary table
    beside replaced maps) is reported with a WARNING.
  - Stroke lesion outputs (derivatives/lesion/sub-*/) are never deleted. When a local
    desc-reviewed_mask.nii.gz exists, its SHA-256 is compared against the remote copy
    over SSH: if they match, PC-computed review metrics, QC PNG, and surface
    projections sync cleanly; otherwise all local review files are preserved, and a
    WARNING says that the masks differ.

Arguments:
  SUBJECT      Optional participant label(s) such as SUB01 or sub-SUB01. A label the
               PC does not have is an error. When omitted, syncs all subjects.
  -n, --dry-run
               Show what would be transferred and deleted without writing files.
  --delete     Move local files the PC no longer has (firstlevel, rest, surface,
               validation) into the backup folder.
  --no-delete  The default; accepted for older callers.
  -h, --help   Show this help message.

Environment:
  PC_HOST          Override remote host (default: tries 10.0.0.193, then molinpc)
  PC_USER          Remote SSH user for direct IPs, or explicit override on hostnames (default: $USER)
  PC_DERIV         Remote derivatives path (default: /mnt/bigd/fMRI/derivatives)
  LOCAL_PROJECT    Local project root (default: parent of code/)
  LOCAL_DERIV      Local derivatives folder (default: LOCAL_PROJECT/derivatives)
  SOURCE_NAME      What to call the source in messages (default: "the PC")
  SSH_USE_CONFIG   1 = read ~/.ssh/config even when PC_HOST is an IP address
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

# Removal needs an explicit --delete, however the script is started.
DO_DELETE=0
if [[ "$DELETE_OPT" == "yes" ]]; then
  DO_DELETE=1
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
LOCAL_DERIV="${LOCAL_DERIV:-${LOCAL_ROOT}/derivatives}"
SOURCE_NAME="${SOURCE_NAME:-the PC}"
BACKUP_ROOT="${LOCAL_ROOT}/sync_backups"
BACKUP_DIR="${BACKUP_ROOT}/$(date +%Y%m%d-%H%M%S)"
while [[ -e "$BACKUP_DIR" ]]; do BACKUP_DIR+="b"; done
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
# remote path manifest, and an empty stand-in for a folder that does not exist.
SYNC_TMPDIR="$(mktemp -d /tmp/fmri_sync.XXXXXX)"
chmod 700 "$SYNC_TMPDIR"
CTRL_SOCK="${SYNC_TMPDIR}/s"
EXISTING_PATHS_FILE="${SYNC_TMPDIR}/paths"
EMPTY_DIR="${SYNC_TMPDIR}/empty"
mkdir -p "$EMPTY_DIR"
# openrsync puts --backup-dir unquoted into the remote command, so hand it a path without special characters.
ln -s "$BACKUP_DIR" "${SYNC_TMPDIR}/backup"

cleanup() {
  trap - EXIT INT TERM
  if [[ -n "${CTRL_SOCK:-}" && -S "$CTRL_SOCK" && -n "${SSH_TARGET:-}" ]]; then
    ssh ${SSH_COMMON_ARGS[@]+"${SSH_COMMON_ARGS[@]}"} -O exit "$SSH_TARGET" >/dev/null 2>&1 || true
  fi
  if [[ -n "${SYNC_TMPDIR:-}" && -d "$SYNC_TMPDIR" ]]; then
    rm -rf "$SYNC_TMPDIR"
  fi
  if ((!DRY_RUN)) && [[ -d "$BACKUP_DIR" ]]; then
    find "$BACKUP_DIR" -depth -type d -empty -delete
    rmdir "$BACKUP_ROOT" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

SSH_COMMON_ARGS=("${SSH_BASE_OPTS[@]}")
if ((SSH_USE_NULL_CFG)) && [[ "${SSH_USE_CONFIG:-0}" != "1" ]]; then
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

# openrsync and rsync before 3.2.4 let the remote shell split the path, so quote one that needs it.
REMOTE_RSYNC="$REMOTE_DERIV"
if [[ ! "$REMOTE_DERIV" =~ ^[A-Za-z0-9_./-]+$ && "$RSYNC_HELP_OUT" != *"--old-args"* ]]; then
  REMOTE_RSYNC="$REMOTE_DERIV_Q"
fi

RSYNC_BASE=(-a "$RSYNC_STATS_FLAG" --itemize-changes -e "$RSYNC_RSH")

ensure_dir() {
  if ((!DRY_RUN)); then
    mkdir -p "$1"
  fi
}

WARNINGS=()
warn() {
  echo "WARNING: $1"
  WARNINGS+=("$1")
}

# Print "  <verb>: <name>" for each name in a file, up to a limit (0 = all).
list_names() {
  local verb="$1" file="$2" limit="${3:-0}" n
  awk -v verb="$verb" -v limit="$limit" '!limit || NR <= limit { print "    " verb ": " $0 }' "$file"
  n="$(count_lines "$file")"
  if ((limit && n > limit)); then
    printf '    ... and %d more\n' "$((n - limit))"
  fi
}

count_lines() {
  wc -l < "$1" | tr -d ' '
}

TOTAL_NEW=0 TOTAL_REPLACED=0 TOTAL_KEPT=0 TOTAL_REMOVED=0

# Sync one tree and say what happened to it: run_rsync LABEL [--mirror] FILTERS... SRC/ DEST/
# --mirror marks the trees that --delete applies to. Removal is done here and not by rsync, because
# macOS openrsync silently ignores --delete when it is given a --backup-dir.
run_rsync() {
  local label="$1" mirror=0
  shift
  if [[ "$1" == "--mirror" ]]; then
    mirror=1
    shift
  fi
  local args=("$@")
  local last_idx=$((${#args[@]} - 1))
  local dest="${args[$last_idx]%/}"
  local rel="${dest#"${LOCAL_DERIV}"/}"
  local backup="${BACKUP_DIR}/${rel}"
  if ((DRY_RUN)) && [[ ! -d "$dest" ]]; then
    args[$last_idx]="${EMPTY_DIR}/"
  fi

  # Every difference, ignoring dates: what rsync would take from the source, and what only exists here.
  # (Without --prune-empty-dirs: openrsync then lists nothing to delete when the source has no matching file.)
  local plan out rc=0 t="$SYNC_TMPDIR"
  plan="$("$RSYNC_BIN" "${RSYNC_BASE[@]}" --dry-run --delete "${args[@]}" 2>&1)" || rc=$?
  if ((rc != 0)); then
    echo "ERROR: rsync pre-flight failed during [${label}] (exit ${rc}):" >&2
    echo "$plan" >&2
    return "$rc"
  fi
  printf '%s\n' "$plan" | sed -n 's/^>f[^ ]* //p' | LC_ALL=C sort > "$t/differs"
  printf '%s\n' "$plan" | sed -n 's/^\*deleting  *//p' | LC_ALL=C sort -r > "$t/extra"
  grep -v '/$' "$t/extra" > "$t/only_here" || true

  local run_args=(--update --prune-empty-dirs)
  if ((DRY_RUN)); then
    run_args+=(--dry-run)
  else
    mkdir -p "$backup"
    run_args+=(--backup "--backup-dir=${SYNC_TMPDIR}/backup/${rel}")
  fi
  out="$("$RSYNC_BIN" "${RSYNC_BASE[@]}" "${run_args[@]}" "${args[@]}" 2>&1)" || rc=$?
  if ((rc != 0)); then
    echo "ERROR: rsync failed during [${label}] (exit ${rc}):" >&2
    echo "$out" >&2
    echo "Files replaced before the failure are in ${backup}" >&2
    return "$rc"
  fi
  printf '%s\n' "$out" | sed -n 's/^>f[^ ]* //p' | LC_ALL=C sort > "$t/taken"
  printf '%s\n' "$out" | sed -n 's/^>f++*  *//p' | LC_ALL=C sort > "$t/new"
  LC_ALL=C comm -23 "$t/taken" "$t/new" > "$t/replaced"
  LC_ALL=C comm -23 "$t/differs" "$t/taken" > "$t/kept"

  local name removed=0
  if ((!DRY_RUN)); then
    # A file whose content did not change (only its date) needs no backup and is not news.
    : > "$t/changed"
    while IFS= read -r name; do
      if [[ -f "$backup/$name" ]] && cmp -s "$backup/$name" "$dest/$name"; then
        rm -f "$backup/$name"
      else
        printf '%s\n' "$name" >> "$t/changed"
      fi
    done < "$t/replaced"
    mv "$t/changed" "$t/replaced"
    if ((mirror && DO_DELETE)); then
      removed=1
      while IFS= read -r name; do
        if [[ "$name" == */ ]]; then
          rmdir "$dest/$name" 2>/dev/null || true
        else
          mkdir -p "$(dirname "$backup/$name")"
          mv "$dest/$name" "$backup/$name"
        fi
      done < "$t/extra"
    fi
  fi

  local n_taken n_new n_replaced n_kept n_only
  n_taken="$(count_lines "$t/taken")"
  n_new="$(count_lines "$t/new")"
  n_replaced="$(count_lines "$t/replaced")"
  n_kept="$(count_lines "$t/kept")"
  n_only="$(count_lines "$t/only_here")"
  if ((DRY_RUN)); then
    local n_del=0
    ((mirror && DO_DELETE)) && n_del="$n_only"
    printf '  %-28s would transfer %s file(s), would delete %s file(s)\n' "${label}:" "$n_taken" "$n_del"
    if ((n_del)); then
      sed 's/^/*deleting /' "$t/only_here"
    fi
    printf '%s\n' "$out" | awk '/^[<>ch.*]/ { if (++n <= 40) print } END { if (n > 40) printf "  ... and %d more\n", n - 40 }'
  else
    local bytes
    bytes="$(printf '%s\n' "$out" | awk '/Total transferred file size:/ {print $5, $6; exit}')"
    printf '  %-28s %s new, %s replaced, %s kept, %s only here (%s transferred)\n' \
      "${label}:" "$n_new" "$n_replaced" "$n_kept" "$n_only" "${bytes:-0 bytes}"
    list_names "replaced" "$t/replaced" 40
    if ((removed)); then
      list_names "removed (moved to the backup)" "$t/only_here"
    fi
  fi
  list_names "kept, newer than on ${SOURCE_NAME}" "$t/kept"
  if ((!(mirror && DO_DELETE))); then
    list_names "only here, not on ${SOURCE_NAME}" "$t/only_here" 40
  fi

  # Tables describe the maps beside them, so say when the two may no longer belong together.
  local stale=$((n_kept))
  ((mirror && !DO_DELETE)) && stale=$((n_kept + n_only))
  if ((stale && n_new + n_replaced)); then
    warn "${label} now holds files from different versions: $((n_new + n_replaced)) taken from ${SOURCE_NAME} beside ${stale} kept local file(s) listed above. A summary table may not match its maps."
  fi
  TOTAL_NEW=$((TOTAL_NEW + n_new))
  TOTAL_REPLACED=$((TOTAL_REPLACED + n_replaced))
  TOTAL_KEPT=$((TOTAL_KEPT + n_kept))
  if ((removed)); then
    TOTAL_REMOVED=$((TOTAL_REMOVED + n_only))
  fi
}

# Discover the subjects on the PC, so a mistyped label fails instead of syncing nothing.
PC_SUBJECTS=()
while IFS= read -r sub; do
  [[ -n "$sub" ]] && PC_SUBJECTS+=("$sub")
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

SUBJECTS=()
if ((${#PC_SUBJECTS[@]} > 0)); then
  if ((${#REQ_SUBJECTS[@]} > 0)); then
    SUBJECTS=("${REQ_SUBJECTS[@]}")
    for s in "${SUBJECTS[@]}"; do
      if [[ " ${PC_SUBJECTS[*]} " != *" $s "* ]]; then
        echo "ERROR: no outputs for subject '$s' on ${SOURCE_NAME}. It has: ${PC_SUBJECTS[*]}. Nothing was synced." >&2
        exit 2
      fi
    done
  else
    # Include subjects that only exist here, so their missing trees are reported below.
    while IFS= read -r s; do
      SUBJECTS+=("$s")
    done < <(
      {
        printf '%s\n' "${PC_SUBJECTS[@]}"
        for tree in fmriprep firstlevel rest surface validation mriqc lesion; do
          for d in "$LOCAL_DERIV/$tree"/sub-*; do
            [[ ! -d "$d" ]] || basename "$d" | sed 's/^sub-//'
          done
        done
      } | sort -u
    )
  fi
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
if ((DO_DELETE)); then
  echo "Local files ${SOURCE_NAME} no longer has: moved to the backup folder (--delete)"
else
  echo "Local files ${SOURCE_NAME} no longer has: listed and kept (pass --delete to move them to the backup folder)"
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
  grep -Fxq "$1" "$EXISTING_PATHS_FILE" && return 0
  if [[ -n "$(find "$LOCAL_DERIV/$1" -type f 2>/dev/null | head -n 1)" ]]; then
    warn "$1 is present here but not on ${SOURCE_NAME}."
  fi
  return 1
}

# True when a tree --delete applies to has something to do; sets MIRROR_SRC. With --delete, a tree the PC
# no longer has is mirrored from an empty folder, which moves its files to the backup.
mirror_source() {
  MIRROR_SRC="${SSH_TARGET}:${REMOTE_RSYNC}/$1/"
  remote_dir_exists "$1" && return 0
  MIRROR_SRC="${EMPTY_DIR}/"
  ((DO_DELETE)) && [[ -d "$LOCAL_DERIV/$1" ]]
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
    "${SSH_TARGET}:${REMOTE_RSYNC}/reports/" \
    "${LOCAL_DERIV}/reports/"
fi

# 2. Cohort-level firstlevel TSVs & MRIQC group files
if remote_dir_exists "firstlevel"; then
  ensure_dir "${LOCAL_DERIV}/firstlevel"
  run_rsync "firstlevel (cohort TSVs)" \
    --include='/*.tsv' \
    --exclude='/*' \
    "${SSH_TARGET}:${REMOTE_RSYNC}/firstlevel/" \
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
      "${SSH_TARGET}:${REMOTE_RSYNC}/mriqc/" \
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
      "${SSH_TARGET}:${REMOTE_RSYNC}/mriqc/" \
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
          "${SSH_TARGET}:${REMOTE_RSYNC}/mriqc/${sub}/" \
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
    "${SSH_TARGET}:${REMOTE_RSYNC}/fmriprep/" \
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
      "${SSH_TARGET}:${REMOTE_RSYNC}/fmriprep/${sub}/" \
      "${LOCAL_DERIV}/fmriprep/${sub}/"
  fi

  # 4b. fMRIPrep report figures (SVGs/HTML snippets linked by fmriprep/sub-*.html & guide.html)
  if remote_dir_exists "fmriprep/${sub}/figures"; then
    ensure_dir "${LOCAL_DERIV}/fmriprep/${sub}/figures"
    run_rsync "fmriprep/${sub}/figures" \
      --exclude='.DS_Store' \
      "${SSH_TARGET}:${REMOTE_RSYNC}/fmriprep/${sub}/figures/" \
      "${LOCAL_DERIV}/fmriprep/${sub}/figures/"
  fi

  # 4c. First-level task z-maps (including *_desc-unsmoothed_stat-z.nii.gz), GLS maps and summaries
  #     EXCLUDING estimates/ and runs.npz (large). A runs.npz that is already here is synced like its maps,
  #     because the viewer and the Brainsight export read it beside them.
  if mirror_source "firstlevel/${sub}"; then
    ensure_dir "${LOCAL_DERIV}/firstlevel/${sub}"
    local_archives=()
    while IFS= read -r f; do
      [[ -n "$f" ]] && local_archives+=(--include="${f#"${LOCAL_DERIV}/firstlevel/${sub}"}")
    done < <(find "${LOCAL_DERIV}/firstlevel/${sub}/temporal" -type f -name runs.npz 2>/dev/null)
    run_rsync "firstlevel/${sub}" --mirror \
      --exclude='/estimates/' \
      ${local_archives[@]+"${local_archives[@]}"} \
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
      "$MIRROR_SRC" \
      "${LOCAL_DERIV}/firstlevel/${sub}/"
  fi

  # 4d. Resting-state functional connectivity surface maps & TSVs
  if mirror_source "rest/${sub}"; then
    ensure_dir "${LOCAL_DERIV}/rest/${sub}"
    run_rsync "rest/${sub}" --mirror \
      --include='*_space-fsnative_desc-fc_stat-r.shape.gii' \
      --include='*_desc-restSignal.shape.gii' \
      --include='*_seed_masks.npz' \
      --include='*_rest_lesion.json' \
      --include='*.tsv' \
      --exclude='*' \
      "$MIRROR_SRC" \
      "${LOCAL_DERIV}/rest/${sub}/"
  fi

  # 4e. Surface panels, myelin, task signal ratios, coverage and offline 3D viewers
  if mirror_source "surface/${sub}"; then
    ensure_dir "${LOCAL_DERIV}/surface/${sub}"
    run_rsync "surface/${sub}" --mirror \
      --exclude='.DS_Store' \
      "$MIRROR_SRC" \
      "${LOCAL_DERIV}/surface/${sub}/"
  fi

  # 4f. Validation check figures and TSV summaries (exclude any large imaging arrays)
  if mirror_source "validation/${sub}"; then
    ensure_dir "${LOCAL_DERIV}/validation/${sub}"
    run_rsync "validation/${sub}" --mirror \
      --exclude='*.nii' \
      --exclude='*.nii.gz' \
      --exclude='*.gii' \
      --exclude='*.npz' \
      --exclude='*.npy' \
      --exclude='*.h5' \
      --exclude='.DS_Store' \
      "$MIRROR_SRC" \
      "${LOCAL_DERIV}/validation/${sub}/"
  fi

  # 4g. Stroke lesion masks, probability map, metrics, QC figure and fsnative projections. Never deleted. When a local desc-reviewed_mask.nii.gz exists, compare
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
          warn "no reviewed lesion mask of ${sub} was found on ${SOURCE_NAME}, so its results do not use the one here (kept)."
        else
          echo "  [preserve] local reviewed lesion mask differs from remote (local ${local_sha:0:12} != remote ${remote_sha:0:12}); keeping local mask and review derivatives: ${local_reviewed}"
          warn "the reviewed lesion mask of ${sub} here is not the one on ${SOURCE_NAME}. It was kept, with its volume and QC figure."
        fi
      fi
    fi
    run_rsync "lesion/${sub}" \
      "${lesion_excludes[@]}" \
      "${SSH_TARGET}:${REMOTE_RSYNC}/lesion/${sub}/" \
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
    "${SSH_TARGET}:${REMOTE_RSYNC}/fmriprep/sourcedata/freesurfer/${fs_dir}/" \
    "${LOCAL_DERIV}/fmriprep/sourcedata/freesurfer/${fs_dir}/"
done

echo ""
echo "=== Sync summary ==="
echo "Synced subjects: ${SUBJECTS[*]}"
if ((!DRY_RUN)); then
  echo "Totals: ${TOTAL_NEW} new, ${TOTAL_REPLACED} replaced, ${TOTAL_KEPT} kept (newer here), ${TOTAL_REMOVED} removed"
  if ((TOTAL_REPLACED + TOTAL_REMOVED)); then
    echo "Backup folder: ${BACKUP_DIR}"
  fi
fi
for w in ${WARNINGS[@]+"${WARNINGS[@]}"}; do
  echo "WARNING: $w"
done
if ((!DRY_RUN)) && [[ -d "$LOCAL_DERIV" ]]; then
  echo "Local derivatives disk usage (${LOCAL_DERIV}):"
  du -sh "${LOCAL_DERIV}"/* 2>/dev/null | sort -h || true
  du -sh "${LOCAL_DERIV}"
fi
