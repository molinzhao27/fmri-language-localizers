#!/usr/bin/env python3
"""SSH / rsync orchestrator for fMRIPipeline (relay and direct modes).

Supports two transport modes defined in DatasetProfile:
- "relay": MBP -> Mac mini (relay_host) -> Processing PC (pc_host)
- "direct": MBP -> Processing PC (pc_direct_host / pc_host)

Security & safety guarantees:
- All SSH invocations use BatchMode=yes, ConnectTimeout=8, ServerAliveInterval=15.
- Every remote argument is quoted with shlex.quote (no unquoted shell interpolation).
- Subject IDs are strictly validated against ^[A-Za-z0-9]+$.
- --delete is NEVER passed for rawdata/ or sourcedata/.
- participants.tsv and sub-*_sessions.tsv are updated via atomic upsert (never clobbered).
- Local reviewed lesion masks are SHA-256 verified and protected against overwrite.
"""

from __future__ import annotations

import codecs
import csv
import hashlib
import json
import os
import re
import selectors
import shlex
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

SUBJECT_ID_RE = re.compile(r"^[A-Za-z0-9]+$")
STEP_HEADER_RE = re.compile(r"^===\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\s+(.+?)\s*$")
STEP_NUM_RE = re.compile(r"^(\d+(?:\.\d+)?)/(\d+)\s+(.+)$")
PID_RE = re.compile(r"\(PID\s+(\d+)\)")

SSH_BASE_OPTS: tuple[str, ...] = (
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=8",
    "-o",
    "ServerAliveInterval=15",
)
RSYNC_SSH_CMD = "ssh " + " ".join(shlex.quote(opt) for opt in SSH_BASE_OPTS)

FMRIPREP_SIF_NAME = "fmriprep-25.2.8.sif"
MRIQC_SIF_NAME = "mriqc-24.0.2.sif"
LESION_SIF_NAME = "nnunet-lesion.sif"

SYNC_GLOBAL_EXCLUDES: tuple[str, ...] = (
    "/rawdata/",
    "rawdata/",
    "estimates/",
    "runs.npz",
    "*_runs.npz",
    "*_bold.nii.gz",
    "*_bold.nii",
    "*_space-*_desc-preproc_bold*",
    "work/",
    ".bids_db/",
    ".DS_Store",
    "*.tmp*",
    "*.h5",
)

FMRIPREP_SUB_FILTERS: tuple[str, ...] = (
    "--prune-empty-dirs",
    "--exclude=/func/",
    "--exclude=/fmap/",
    "--exclude=/figures/",
    "--exclude=/log/",
    "--exclude=/*/func/",
    "--exclude=/*/fmap/",
    "--exclude=/*/figures/",
    "--exclude=*_space-*",
    "--exclude=*_boldref*",
    "--exclude=*.h5",
    "--exclude=.DS_Store",
    "--include=/dataset_description.json",
    "--include=/.lesion_registration.json",
    "--include=/anat/",
    "--include=/ses-*/",
    "--include=/ses-*/anat/",
    "--include=*_desc-preproc_T1w.nii.gz",
    "--include=*_desc-preproc_T1w.json",
    "--include=*_desc-brain_mask.nii.gz",
    "--include=*_desc-brain_mask.json",
    "--include=*_dseg.nii.gz",
    "--include=*_from-orig_to-T1w_mode-image_xfm.txt",
    "--include=*_hemi-*_pial.surf.gii",
    "--include=*_hemi-*_midthickness.surf.gii",
    "--include=*_hemi-*_white.surf.gii",
    "--include=*_hemi-*_smoothwm.surf.gii",
    "--include=*_hemi-*_inflated.surf.gii",
    "--include=*_hemi-*_sulc.shape.gii",
    "--include=*_hemi-*_curv.shape.gii",
    "--include=*_hemi-*_thickness.shape.gii",
    "--include=*_hemi-*_desc-cortex_mask.label.gii",
    "--exclude=*",
)

FREESURFER_SUB_FILTERS: tuple[str, ...] = (
    "--prune-empty-dirs",
    "--exclude=.DS_Store",
    "--include=/surf/",
    "--include=/surf/*.sulc",
    "--include=/surf/*.curv",
    "--include=/surf/*.pial",
    "--include=/surf/*.white",
    "--include=/surf/*.inflated",
    "--include=/surf/*.sphere*",
    "--include=/label/",
    "--include=/label/*.annot",
    "--include=/label/*.cortex.label",
    "--include=/mri/",
    "--include=/mri/aparc+aseg.mgz",
    "--include=/mri/T1.mgz",
    "--include=/mri/orig.mgz",
    "--exclude=*",
)

FIRSTLEVEL_SUB_FILTERS: tuple[str, ...] = (
    "--prune-empty-dirs",
    "--exclude=estimates/",
    "--exclude=/estimates/",
    "--exclude=runs.npz",
    "--exclude=*_runs.npz",
    "--exclude=*.npz",
    "--exclude=*_bold.nii.gz",
    "--exclude=*_bold.nii",
    "--exclude=*_space-*_desc-preproc_bold*",
    "--exclude=work/",
    "--exclude=*.h5",
    "--exclude=.DS_Store",
    "--exclude=*.tmp*",
)

REST_SUB_FILTERS: tuple[str, ...] = (
    "--prune-empty-dirs",
    "--exclude=estimates/",
    "--exclude=runs.npz",
    "--exclude=*_runs.npz",
    "--exclude=*_bold.nii.gz",
    "--exclude=*_bold.nii",
    "--exclude=*_space-*_desc-preproc_bold*",
    "--exclude=work/",
    "--exclude=*.h5",
    "--exclude=.DS_Store",
    "--exclude=*.tmp*",
)

SURFACE_SUB_FILTERS: tuple[str, ...] = (
    "--prune-empty-dirs",
    "--exclude=*_bold.nii.gz",
    "--exclude=*_bold.nii",
    "--exclude=work/",
    "--exclude=.DS_Store",
    "--exclude=*.tmp*",
)

VALIDATION_SUB_FILTERS: tuple[str, ...] = (
    "--prune-empty-dirs",
    "--exclude=*.nii",
    "--exclude=*.nii.gz",
    "--exclude=*.gii",
    "--exclude=*.npz",
    "--exclude=*.npy",
    "--exclude=*.h5",
    "--exclude=work/",
    "--exclude=.DS_Store",
    "--exclude=*.tmp*",
)

MRIQC_SUB_FILTERS: tuple[str, ...] = (
    "--prune-empty-dirs",
    "--exclude=.bids_db/",
    "--exclude=logs/",
    "--exclude=work/",
    "--exclude=*.nii",
    "--exclude=*.nii.gz",
    "--exclude=*.gii",
    "--exclude=*.npz",
    "--exclude=.DS_Store",
    "--exclude=*.tmp*",
)


class RelayError(RuntimeError):
    """Structured error raised by RelayClient operations."""

    def __init__(self, code: str, message: str, detail: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = detail


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


RunnerFn = Callable[..., CommandResult]
ProgressCb = Callable[[str, float, str], None]
LogCb = Callable[[str], None]


def _terminate_and_cleanup_proc(proc: subprocess.Popen[bytes]) -> None:
    """Terminate/kill a running subprocess and close any open pipes without blocking."""
    if proc.poll() is None:
        try:
            proc.terminate()
        except OSError:
            pass
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
    for stream in (proc.stdout, proc.stderr):
        if stream is not None and not stream.closed:
            try:
                stream.close()
            except OSError:
                pass


def default_runner(
    argv: list[str],
    *,
    input_text: str | None = None,
    timeout: float | None = None,
    line_cb: LogCb | None = None,
    env: dict[str, str] | None = None,
) -> CommandResult:
    """Execute a local command with optional line streaming and timeout."""
    run_env = os.environ.copy()
    if env:
        run_env.update(env)

    try:
        if line_cb is not None and input_text is None:
            proc = subprocess.Popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=run_env,
            )
            assert proc.stdout is not None
            assert proc.stderr is not None

            deadline = (time.monotonic() + timeout) if timeout is not None else None
            stdout_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            stderr_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            stdout_chunks: list[str] = []
            stderr_chunks: list[str] = []
            stdout_pending = ""

            selector = selectors.DefaultSelector()
            selector.register(proc.stdout, selectors.EVENT_READ, data="stdout")
            selector.register(proc.stderr, selectors.EVENT_READ, data="stderr")

            try:
                while selector.get_map():
                    if deadline is not None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise subprocess.TimeoutExpired(
                                argv,
                                timeout if timeout is not None else 0.0,
                                output="".join(stdout_chunks),
                                stderr="".join(stderr_chunks),
                            )
                        events = selector.select(timeout=remaining)
                        if not events:
                            if time.monotonic() >= deadline:
                                raise subprocess.TimeoutExpired(
                                    argv,
                                    timeout if timeout is not None else 0.0,
                                    output="".join(stdout_chunks),
                                    stderr="".join(stderr_chunks),
                                )
                            continue
                    else:
                        events = selector.select()

                    for key, _ in events:
                        chunk = os.read(key.fd, 65536)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            key.fileobj.close()
                            continue
                        if key.data == "stdout":
                            decoded = stdout_decoder.decode(chunk)
                            if decoded:
                                stdout_chunks.append(decoded)
                                stdout_pending += decoded
                                while "\n" in stdout_pending:
                                    line, stdout_pending = stdout_pending.split("\n", 1)
                                    stripped = line.rstrip("\r")
                                    if stripped:
                                        line_cb(stripped)
                        else:
                            decoded = stderr_decoder.decode(chunk)
                            if decoded:
                                stderr_chunks.append(decoded)

                tail_out = stdout_decoder.decode(b"", final=True)
                if tail_out:
                    stdout_chunks.append(tail_out)
                    stdout_pending += tail_out
                if stdout_pending:
                    for raw_line in stdout_pending.splitlines():
                        stripped = raw_line.rstrip("\r")
                        if stripped:
                            line_cb(stripped)
                tail_err = stderr_decoder.decode(b"", final=True)
                if tail_err:
                    stderr_chunks.append(tail_err)

                if deadline is not None:
                    rem = max(0.0, deadline - time.monotonic())
                    proc.wait(timeout=rem)
                else:
                    proc.wait()
            except subprocess.TimeoutExpired as exc:
                # Non-blocking drain of any bytes already buffered in OS pipes before killing.
                try:
                    for key, _ in selector.select(timeout=0):
                        try:
                            chunk = os.read(key.fd, 65536)
                        except OSError:
                            chunk = b""
                        if chunk:
                            if key.data == "stdout":
                                stdout_chunks.append(stdout_decoder.decode(chunk))
                            else:
                                stderr_chunks.append(stderr_decoder.decode(chunk))
                except Exception:
                    pass
                _terminate_and_cleanup_proc(proc)
                stdout_chunks.append(stdout_decoder.decode(b"", final=True))
                stderr_chunks.append(stderr_decoder.decode(b"", final=True))
                raise subprocess.TimeoutExpired(
                    argv,
                    timeout if timeout is not None else 0.0,
                    output="".join(stdout_chunks).replace("\r\n", "\n"),
                    stderr="".join(stderr_chunks).replace("\r\n", "\n"),
                ) from exc
            except BaseException:
                _terminate_and_cleanup_proc(proc)
                raise
            finally:
                try:
                    for key in list(selector.get_map().values()):
                        selector.unregister(key.fileobj)
                except Exception:
                    pass
                selector.close()
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None and not stream.closed:
                        try:
                            stream.close()
                        except OSError:
                            pass

            return CommandResult(
                returncode=proc.returncode,
                stdout="".join(stdout_chunks).replace("\r\n", "\n"),
                stderr="".join(stderr_chunks).replace("\r\n", "\n"),
            )

        completed = subprocess.run(
            argv,
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=run_env,
        )
        if line_cb is not None and completed.stdout:
            for raw_line in completed.stdout.splitlines():
                if raw_line:
                    line_cb(raw_line)
        return CommandResult(
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
    except FileNotFoundError as exc:
        raise RelayError(
            "COMMAND_NOT_FOUND",
            f"Required executable not found: {argv[0]}",
            str(exc),
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RelayError(
            "TIMEOUT_ERROR",
            f"Command timed out after {timeout}s: {argv[0]}",
            str(exc),
        ) from exc


def validate_subject_id(subject_id: str) -> str:
    """Validate and normalize a BIDS subject ID (strip optional 'sub-', require ^[A-Za-z0-9]+$)."""
    if not isinstance(subject_id, str):
        raise RelayError("VALIDATION_ERROR", "subject_id must be a string")
    raw = subject_id.strip()
    if raw.startswith("sub-"):
        raw = raw[4:]
    if not raw or not SUBJECT_ID_RE.match(raw):
        raise RelayError(
            "VALIDATION_ERROR",
            f"Invalid subject_id '{subject_id}': expected alphanumeric characters only (^[A-Za-z0-9]+$)",
        )
    return raw


def _ssh_target(user: str, host: str) -> str:
    """Build a safe SSH destination string from user and host."""
    if not isinstance(host, str) or not host.strip():
        raise RelayError("CONFIG_ERROR", "SSH host must be non-empty")
    host = host.strip()
    for ch in host:
        if ord(ch) < 32 or ord(ch) == 127 or ch.isspace():
            raise RelayError("CONFIG_ERROR", f"Invalid SSH host: {host!r}")
    if host.startswith("-"):
        raise RelayError("CONFIG_ERROR", f"SSH host cannot start with '-': {host!r}")
    if "@" in host or not user:
        return host
    user = user.strip()
    for ch in user:
        if ord(ch) < 32 or ord(ch) == 127 or ch.isspace():
            raise RelayError("CONFIG_ERROR", f"Invalid SSH user: {user!r}")
    if user.startswith("-") or "@" in user:
        raise RelayError("CONFIG_ERROR", f"Invalid SSH user: {user!r}")
    return f"{user}@{host}"


def _remote_rsync_spec(dest: str, path: str, *, trailing_slash: bool = False) -> str:
    """Format a remote rsync 'dest:path' spec with shlex-quoted remote path."""
    normalized = path
    if trailing_slash or (path.endswith("/") and path != "/"):
        normalized = path.rstrip("/") + "/"
    return f"{dest}:{shlex.quote(normalized)}"


def _local_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            if src.samefile(dst):
                return
        except OSError:
            pass
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.tmp-", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def read_tsv_payload(tsv_path: Path, key_col: str) -> dict[str, Any]:
    """Read a local TSV into a JSON-serializable upsert payload for REMOTE_TSV_MERGE_SCRIPT."""
    with tsv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        columns = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    if key_col not in columns:
        raise RelayError(
            "VALIDATION_ERROR",
            f"TSV {tsv_path} is missing required key column '{key_col}'",
        )
    return {"key_col": key_col, "columns": columns, "rows": rows}


def parse_pipeline_log_progress(log_text: str) -> dict[str, Any]:
    """Parse process_subject.sh '=== YYYY-MM-DD HH:MM:SS <step>' headers from log text.

    Handles logs containing multiple appended runs by resetting progress on each '1/7 ' header.
    """
    step_index = 0
    step_total = 7
    step_label = ""
    last_timestamp = ""
    terminal_tag = ""

    for raw_line in log_text.splitlines():
        match = STEP_HEADER_RE.match(raw_line.strip())
        if not match:
            continue
        ts_str, text = match.group(1), match.group(2).strip()
        last_timestamp = ts_str.replace(" ", "T")
        num_match = STEP_NUM_RE.match(text)
        if num_match:
            raw_num = float(num_match.group(1))
            total = int(num_match.group(2))
            if raw_num == 1.0:
                terminal_tag = ""
            step_index = int(raw_num)
            step_total = total
            step_label = text
        elif text.startswith("Block GLS"):
            step_index = max(step_index, 5)
            step_label = f"5/{step_total} {text}"
        elif text.startswith("DONE:"):
            step_index = step_total
            step_label = f"{step_total}/{step_total} complete"
            terminal_tag = "DONE"
        elif text.startswith("INCOMPLETE_QC:"):
            step_index = step_total
            step_label = f"{step_total}/{step_total} complete (incomplete QC)"
            terminal_tag = "INCOMPLETE_QC"
        elif text.startswith("FAILED"):
            terminal_tag = "FAILED"
            if step_label:
                step_label = f"Failed at {step_label}"
            else:
                step_label = text

    return {
        "step_index": step_index,
        "step_total": step_total,
        "step_label": step_label,
        "last_timestamp": last_timestamp,
        "terminal_tag": terminal_tag,
    }


def _reconcile_subject_state(
    *,
    is_locked: bool,
    pid_alive: bool,
    status_text: str,
    has_log: bool,
) -> str:
    """Reconcile flock status, PID liveness, and sub-*_status into canonical SubjectStatus.state."""
    status = status_text.strip().upper()
    if is_locked:
        return "RUNNING"
    if status == "RUNNING":
        return "RUNNING" if pid_alive else "FAILED"
    if status in ("DONE", "INCOMPLETE_QC", "FAILED"):
        return status
    if not status and not has_log:
        return "NOT_STARTED"
    return "UNKNOWN"


# ---------------------------------------------------------------------------
# Remote Python scripts (stdlib only, arguments passed safely via argv / stdin)
# ---------------------------------------------------------------------------

REMOTE_TSV_MERGE_SCRIPT = r"""
import csv, json, os, sys, tempfile
from pathlib import Path

payload = json.loads(sys.stdin.read())
target = Path(payload["target"])
key_col = payload["key_col"]
in_cols = list(payload.get("columns") or [])
in_rows = list(payload.get("rows") or [])

existing_cols = []
existing_rows = []
if target.is_file():
    with target.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        existing_cols = list(reader.fieldnames or [])
        existing_rows = [dict(r) for r in reader]

cols = list(existing_cols)
for c in in_cols:
    if c not in cols:
        cols.append(c)
if key_col not in cols:
    cols.insert(0, key_col)

ordered_keys = []
row_map = {}
for r in existing_rows:
    k = r.get(key_col)
    if not k:
        continue
    if k not in row_map:
        ordered_keys.append(k)
    row_map[k] = dict(r)

for r in in_rows:
    k = r.get(key_col)
    if not k:
        continue
    if k in row_map:
        merged = dict(row_map[k])
        for c in cols:
            if c == key_col:
                merged[c] = k
                continue
            val = r.get(c)
            if val is not None and val != "" and val != "n/a":
                merged[c] = val
            elif c not in merged or merged[c] in (None, ""):
                merged[c] = val if (val is not None and val != "") else "n/a"
        row_map[k] = merged
    else:
        ordered_keys.append(k)
        new_row = {}
        for c in cols:
            val = r.get(c)
            new_row[c] = val if (val is not None and val != "") else "n/a"
        new_row[key_col] = k
        row_map[k] = new_row

target.parent.mkdir(parents=True, exist_ok=True)
fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.tmp-", dir=str(target.parent))
tmp_path = Path(tmp_name)
try:
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for k in ordered_keys:
            row = {c: (row_map[k].get(c) if row_map[k].get(c) not in (None, "") else "n/a") for c in cols}
            writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, target)
except BaseException:
    tmp_path.unlink(missing_ok=True)
    raise
print(json.dumps({"target": str(target), "rows": len(ordered_keys), "columns": cols}))
""".strip()

REMOTE_CHECK_RELAY_SCRIPT = r"""
import json, os, shutil, socket, sys
from pathlib import Path

relay_root = Path(sys.argv[1])
relay_code = Path(sys.argv[2])

probe = relay_root
while not probe.exists() and probe != probe.parent:
    probe = probe.parent
disk_free_gb = None
try:
    disk_free_gb = round(shutil.disk_usage(probe).free / (1024 ** 3), 2)
except OSError:
    pass

print(json.dumps({
    "hostname": socket.gethostname(),
    "disk_free_gb": disk_free_gb,
    "root_exists": relay_root.is_dir(),
    "sync_script_exists": (relay_code / "sync_from_pc.sh").is_file(),
}))
""".strip()

REMOTE_CHECK_PC_SCRIPT = r"""
import json, os, shutil, socket, sys
from pathlib import Path

project_root = Path(sys.argv[1])
software_root = Path(sys.argv[2])
code_dir = Path(sys.argv[3])
fmriprep_name = sys.argv[4]
mriqc_name = sys.argv[5]
lesion_name = sys.argv[6]

probe = project_root
while not probe.exists() and probe != probe.parent:
    probe = probe.parent
disk_free_gb = None
try:
    disk_free_gb = round(shutil.disk_usage(probe).free / (1024 ** 3), 2)
except OSError:
    pass

containers_dir = software_root / "containers"
fs_license = Path(os.environ.get("FS_LICENSE") or os.path.expanduser("~/.freesurfer/license.txt"))

print(json.dumps({
    "hostname": socket.gethostname(),
    "disk_free_gb": disk_free_gb,
    "project_exists": project_root.is_dir(),
    "code_exists": (code_dir / "process_subject.sh").is_file(),
    "containers": {
        "fmriprep": (containers_dir / fmriprep_name).is_file(),
        "mriqc": (containers_dir / mriqc_name).is_file(),
        "lesion": (containers_dir / lesion_name).is_file(),
        "freesurfer_license": fs_license.is_file(),
    },
}))
""".strip()

REMOTE_ENSURE_RAWDATA_SCRIPT = r"""
import json, os, sys
from pathlib import Path

project_root = Path(sys.argv[1])
software_root = Path(sys.argv[2])
sub_id = sys.argv[3]
link_atlases = sys.argv[4] == "1"

raw_sub = project_root / "rawdata" / f"sub-{sub_id}"
src_sub = project_root / "rawdata" / "sourcedata" / f"sub-{sub_id}"
raw_sub.mkdir(parents=True, exist_ok=True)
src_sub.mkdir(parents=True, exist_ok=True)

atlases_linked = False
if link_atlases and project_root != software_root:
    src_atlases = software_root / "atlases"
    dst_atlases = project_root / "atlases"
    if not dst_atlases.exists() and not dst_atlases.is_symlink() and src_atlases.is_dir():
        os.symlink(str(src_atlases), str(dst_atlases))
        atlases_linked = True
    elif dst_atlases.is_dir():
        src_hcp = src_atlases / "HCP-MMP1"
        dst_hcp = dst_atlases / "HCP-MMP1"
        if not dst_hcp.exists() and not dst_hcp.is_symlink() and src_hcp.exists():
            os.symlink(str(src_hcp), str(dst_hcp))
            atlases_linked = True

print(json.dumps({"raw_sub": str(raw_sub), "atlases_linked": atlases_linked}))
""".strip()

REMOTE_SHA256_SCRIPT = r"""
import hashlib, json, sys
from pathlib import Path

paths = json.loads(sys.stdin.read())
out = {}
for p_str in paths:
    p = Path(p_str)
    if p.is_file():
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                h.update(chunk)
        out[p_str] = h.hexdigest()
    else:
        out[p_str] = ""
print(json.dumps(out))
""".strip()

REMOTE_INSPECT_SUBJECTS_SCRIPT = r"""
import csv, datetime, errno, fcntl, json, os, re, sys
from pathlib import Path

project_root = Path(sys.argv[1])
target_sub = sys.argv[2] if len(sys.argv) > 2 else ""
rawdata = project_root / "rawdata"
logs = project_root / "logs"
deriv = project_root / "derivatives"

part_info = {}
part_tsv = rawdata / "participants.tsv"
if part_tsv.is_file():
    try:
        with part_tsv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                pid = (row.get("participant_id") or "").strip()
                if pid:
                    sid = pid[4:] if pid.startswith("sub-") else pid
                    part_info[sid] = row
    except OSError:
        pass

if target_sub:
    subject_ids = [target_sub]
else:
    found = set()
    if rawdata.is_dir():
        for entry in rawdata.iterdir():
            if entry.is_dir() and entry.name.startswith("sub-"):
                sid = entry.name[4:]
                if re.match(r"^[A-Za-z0-9]+$", sid):
                    found.add(sid)
    subject_ids = sorted(found)

def check_lock(lock_path):
    if not lock_path.exists():
        return False
    fd = None
    try:
        fd = os.open(str(lock_path), os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                return True
            return False
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
    except OSError:
        return False
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

def check_pid_alive(pid):
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False

records = []
for sid in subject_ids:
    sub_dir = rawdata / f"sub-{sid}"
    sessions = []
    if sub_dir.is_dir():
        sessions = sorted(
            d.name[4:] for d in sub_dir.iterdir()
            if d.is_dir() and d.name.startswith("ses-")
        )

    p_row = part_info.get(sid, {})
    population = (p_row.get("population") or "").strip()
    if population == "n/a":
        population = ""
    response_hand = (p_row.get("response_hand") or "").strip()
    note = (p_row.get("note") or p_row.get("notes") or "").strip()
    if note == "n/a":
        note = ""

    status_path = logs / f"sub-{sid}_status"
    pid_path = logs / f"sub-{sid}_pipeline.pid"
    lock_path = logs / f"sub-{sid}_pipeline.lock"
    log_path = logs / f"sub-{sid}_pipeline.log"

    status_text = ""
    if status_path.is_file():
        try:
            status_text = status_path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            pass

    pid = None
    if pid_path.is_file():
        try:
            raw_pid = pid_path.read_text(encoding="utf-8", errors="replace").strip()
            if raw_pid.isdigit():
                pid = int(raw_pid)
        except OSError:
            pass

    is_locked = check_lock(lock_path)
    pid_alive = check_pid_alive(pid)

    header_lines = []
    has_log = log_path.is_file()
    if has_log:
        try:
            with log_path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("=== "):
                        header_lines.append(line.rstrip("\r\n"))
        except OSError:
            pass

    lesion_source = None
    lesion_volume_cm3 = None
    lesion_anat = deriv / "lesion" / f"sub-{sid}" / "anat"
    rev_mask = lesion_anat / f"sub-{sid}_space-T1w_desc-reviewed_mask.nii.gz"
    nn_mask = lesion_anat / f"sub-{sid}_space-T1w_desc-nnunet_mask.nii.gz"
    if rev_mask.is_file():
        lesion_source = "reviewed"
    elif nn_mask.is_file():
        lesion_source = "nnunet"
    if lesion_source:
        metrics_file = lesion_anat / f"sub-{sid}_space-T1w_desc-{lesion_source}_metrics.json"
        if metrics_file.is_file():
            try:
                mdata = json.loads(metrics_file.read_text(encoding="utf-8"))
                vol = mdata.get("volume_cm3")
                if isinstance(vol, (int, float)):
                    lesion_volume_cm3 = round(float(vol), 3)
            except (OSError, ValueError):
                pass

    report_path = deriv / "reports" / f"sub-{sid}.html"
    has_report_remote = report_path.is_file()

    mtime = 0.0
    for cand in (log_path, status_path, report_path, sub_dir):
        try:
            st = cand.stat()
            if st.st_mtime > mtime:
                mtime = st.st_mtime
        except OSError:
            pass
    mtime_iso = ""
    if mtime > 0:
        mtime_iso = datetime.datetime.fromtimestamp(mtime).astimezone().isoformat(timespec="seconds")

    records.append({
        "subject_id": sid,
        "exists_in_rawdata": sub_dir.is_dir(),
        "population": population,
        "sessions": sessions,
        "response_hand": response_hand,
        "note": note,
        "status_text": status_text,
        "pid": pid,
        "pid_alive": pid_alive,
        "is_locked": is_locked,
        "has_log": has_log,
        "header_lines": header_lines,
        "lesion_source": lesion_source,
        "lesion_volume_cm3": lesion_volume_cm3,
        "has_report_remote": has_report_remote,
        "mtime_iso": mtime_iso,
        "log_path": str(log_path),
    })

print(json.dumps(records))
""".strip()

REMOTE_STOP_JOB_SCRIPT = r"""
import json, os, signal, subprocess, sys
from pathlib import Path

project_root = Path(sys.argv[1])
sub_id = sys.argv[2]
pid_path = project_root / "logs" / f"sub-{sub_id}_pipeline.pid"

if not pid_path.is_file():
    print(json.dumps({"stopped": False, "pid": None, "message": f"No active PID file for sub-{sub_id}"}))
    sys.exit(0)

raw_pid = pid_path.read_text(encoding="utf-8", errors="replace").strip()
if not raw_pid.isdigit():
    print(json.dumps({"stopped": False, "pid": None, "message": f"Invalid PID file contents for sub-{sub_id}"}))
    sys.exit(0)

pid = int(raw_pid)
try:
    os.kill(pid, 0)
except ProcessLookupError:
    print(json.dumps({"stopped": False, "pid": pid, "message": f"Process {pid} for sub-{sub_id} is no longer running"}))
    sys.exit(0)
except PermissionError:
    print(json.dumps({"stopped": False, "pid": pid, "message": f"No permission to signal PID {pid}"}))
    sys.exit(1)

cmdline = ""
proc_cmdline = Path(f"/proc/{pid}/cmdline")
if proc_cmdline.is_file():
    try:
        cmdline = proc_cmdline.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace")
    except OSError:
        pass
if not cmdline:
    try:
        res = subprocess.run(["ps", "-p", str(pid), "-o", "args="], capture_output=True, text=True, timeout=5)
        cmdline = res.stdout.strip()
    except OSError:
        pass

if cmdline and ("process_subject" not in cmdline and sub_id not in cmdline):
    print(json.dumps({
        "stopped": False,
        "pid": pid,
        "message": f"Refusing to kill PID {pid}: command does not match process_subject/sub-{sub_id}",
    }))
    sys.exit(1)


def collect_descendants(root_pid):
    children_map = {}
    used_proc = False
    proc_dir = Path("/proc")
    if proc_dir.is_dir():
        for entry in proc_dir.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat_text = (entry / "stat").read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            rparen = stat_text.rfind(")")
            if rparen == -1:
                continue
            fields = stat_text[rparen + 1 :].split()
            if len(fields) < 2:
                continue
            try:
                c_pid = int(entry.name)
                p_pid = int(fields[1])
            except ValueError:
                continue
            used_proc = True
            children_map.setdefault(p_pid, []).append(c_pid)

    if not used_proc:
        try:
            res = subprocess.run(
                ["ps", "-eo", "pid=,ppid="],
                capture_output=True,
                text=True,
                timeout=5,
            )
            for line in res.stdout.splitlines():
                parts = line.split()
                if len(parts) != 2:
                    continue
                try:
                    c_pid, p_pid = int(parts[0]), int(parts[1])
                except ValueError:
                    continue
                children_map.setdefault(p_pid, []).append(c_pid)
        except OSError:
            pass

    descendants = []
    seen = {root_pid, os.getpid()}
    queue = list(children_map.get(root_pid, ()))
    while queue:
        cur = queue.pop(0)
        if cur in seen or cur <= 1:
            continue
        seen.add(cur)
        descendants.append(cur)
        queue.extend(children_map.get(cur, ()))
    return descendants


descendants = collect_descendants(pid)

try:
    target_pgid = os.getpgid(pid)
    my_pgid = os.getpgid(0)
    if target_pgid == pid and target_pgid != my_pgid:
        os.killpg(target_pgid, signal.SIGTERM)
    else:
        os.kill(pid, signal.SIGTERM)
except ProcessLookupError:
    print(json.dumps({"stopped": False, "pid": pid, "message": f"Process {pid} already exited"}))
    sys.exit(0)

signaled_descendants = []
for child_pid in descendants:
    try:
        os.kill(child_pid, signal.SIGTERM)
        signaled_descendants.append(child_pid)
    except (ProcessLookupError, PermissionError, OSError):
        pass

msg = f"Sent SIGTERM to PID {pid} for sub-{sub_id}"
if signaled_descendants:
    msg = f"Sent SIGTERM to PID {pid} and {len(signaled_descendants)} child process(es) for sub-{sub_id}"

print(json.dumps({
    "stopped": True,
    "pid": pid,
    "descendants": signaled_descendants,
    "message": msg,
}))
""".strip()

REMOTE_TAIL_LOG_SCRIPT = r"""
import collections, json, sys
from pathlib import Path

log_path = Path(sys.argv[1])
max_lines = max(1, min(10000, int(sys.argv[2])))
if not log_path.is_file():
    print(json.dumps({"lines": [], "total_bytes": 0}))
    sys.exit(0)

total_bytes = log_path.stat().st_size
with log_path.open("r", encoding="utf-8", errors="replace") as f:
    tail = [line.rstrip("\r\n") for line in collections.deque(f, maxlen=max_lines)]
print(json.dumps({"lines": tail, "total_bytes": total_bytes}))
""".strip()

REMOTE_LIST_DERIV_DIRS_SCRIPT = r"""
import json, re, sys
from pathlib import Path

deriv_root = Path(sys.argv[1])
sub_arg = sys.argv[2] if len(sys.argv) > 2 else ""

if sub_arg:
    subjects = [sub_arg]
else:
    found = set()
    for parent in ("fmriprep", "firstlevel", "rest", "surface", "validation", "mriqc", "lesion"):
        p_dir = deriv_root / parent
        if p_dir.is_dir():
            for entry in p_dir.iterdir():
                if entry.is_dir() and entry.name.startswith("sub-"):
                    sid = entry.name[4:]
                    if re.match(r"^[A-Za-z0-9]+$", sid):
                        found.add(sid)
    subjects = sorted(found)

dirs = []
for rel in ("reports", "firstlevel", "mriqc", "fmriprep"):
    if (deriv_root / rel).is_dir():
        dirs.append(rel)

for sid in subjects:
    sub = f"sub-{sid}"
    for rel in (
        f"fmriprep/{sub}",
        f"firstlevel/{sub}",
        f"rest/{sub}",
        f"surface/{sub}",
        f"validation/{sub}",
        f"mriqc/{sub}",
        f"lesion/{sub}",
    ):
        if (deriv_root / rel).is_dir():
            dirs.append(rel)

fs_root = deriv_root / "fmriprep" / "sourcedata" / "freesurfer"
fs_dirs = []
if fs_root.is_dir():
    sub_prefixes = tuple(f"sub-{sid}" for sid in subjects)
    for entry in sorted(fs_root.iterdir()):
        if not entry.is_dir():
            continue
        for sub in sub_prefixes:
            if entry.name == sub or entry.name.startswith(f"{sub}_ses-"):
                fs_dirs.append(entry.name)
                break

print(json.dumps({"subjects": subjects, "dirs": dirs, "fs_dirs": fs_dirs}))
""".strip()


class RelayClient:
    """Orchestrates SSH/rsync operations between MBP, optional Mac mini relay, and PC."""

    def __init__(self, profile: dict[str, Any], runner: RunnerFn | None = None) -> None:
        self.profile = dict(profile)
        self._runner: RunnerFn = runner or default_runner
        mode = self.profile.get("transport_mode", "relay")
        if mode not in ("relay", "direct"):
            raise RelayError("CONFIG_ERROR", f"Unsupported transport_mode: {mode!r}")
        self.transport_mode = mode

    @property
    def is_relay(self) -> bool:
        return self.transport_mode == "relay"

    def relay_target(self) -> str:
        return _ssh_target(self.profile.get("relay_user", ""), self.profile.get("relay_host", ""))

    def pc_target(self) -> str:
        if self.is_relay:
            return _ssh_target(self.profile.get("pc_user", ""), self.profile.get("pc_host", ""))
        host = self.profile.get("pc_direct_host") or self.profile.get("pc_host", "")
        return _ssh_target(self.profile.get("pc_user", ""), host)

    def _build_relay_ssh_argv(self, remote_cmd: str) -> list[str]:
        if not self.is_relay:
            raise RelayError("CONFIG_ERROR", "Cannot run relay command in direct transport mode")
        return ["ssh", *SSH_BASE_OPTS, self.relay_target(), remote_cmd]

    def _build_pc_ssh_argv(self, remote_cmd: str) -> list[str]:
        pc_dest = self.pc_target()
        if not self.is_relay:
            return ["ssh", *SSH_BASE_OPTS, pc_dest, remote_cmd]
        inner = "ssh " + " ".join(shlex.quote(tok) for tok in (*SSH_BASE_OPTS, pc_dest, remote_cmd))
        return ["ssh", *SSH_BASE_OPTS, self.relay_target(), inner]

    def run_on_relay(
        self,
        remote_cmd: str,
        *,
        input_text: str | None = None,
        timeout: float = 120.0,
        line_cb: LogCb | None = None,
        check: bool = True,
    ) -> CommandResult:
        argv = self._build_relay_ssh_argv(remote_cmd)
        res = self._runner(argv, input_text=input_text, timeout=timeout, line_cb=line_cb)
        if check and res.returncode != 0:
            raise RelayError(
                "SSH_ERROR",
                f"Relay command failed (exit {res.returncode})",
                (res.stderr or res.stdout).strip(),
            )
        return res

    def run_on_pc(
        self,
        remote_cmd: str,
        *,
        input_text: str | None = None,
        timeout: float = 120.0,
        line_cb: LogCb | None = None,
        check: bool = True,
    ) -> CommandResult:
        argv = self._build_pc_ssh_argv(remote_cmd)
        res = self._runner(argv, input_text=input_text, timeout=timeout, line_cb=line_cb)
        if check and res.returncode != 0:
            raise RelayError(
                "SSH_ERROR",
                f"PC command failed (exit {res.returncode})",
                (res.stderr or res.stdout).strip(),
            )
        return res

    def _run_python_on_relay(
        self,
        script: str,
        args: list[str] | None = None,
        *,
        input_text: str | None = None,
        timeout: float = 60.0,
        check: bool = True,
    ) -> CommandResult:
        cmd_parts = ["python3", "-c", script, *(args or [])]
        remote_cmd = " ".join(shlex.quote(p) for p in cmd_parts)
        return self.run_on_relay(remote_cmd, input_text=input_text, timeout=timeout, check=check)

    def _run_python_on_pc(
        self,
        script: str,
        args: list[str] | None = None,
        *,
        input_text: str | None = None,
        timeout: float = 60.0,
        check: bool = True,
    ) -> CommandResult:
        cmd_parts = ["python3", "-c", script, *(args or [])]
        remote_cmd = " ".join(shlex.quote(p) for p in cmd_parts)
        return self.run_on_pc(remote_cmd, input_text=input_text, timeout=timeout, check=check)

    def _run_local_rsync(
        self,
        rsync_args: list[str],
        *,
        timeout: float = 1800.0,
        line_cb: LogCb | None = None,
    ) -> CommandResult:
        argv = ["rsync", "-a", "-e", RSYNC_SSH_CMD, *rsync_args]
        res = self._runner(argv, timeout=timeout, line_cb=line_cb)
        if res.returncode != 0:
            raise RelayError(
                "RSYNC_ERROR",
                f"rsync failed (exit {res.returncode})",
                (res.stderr or res.stdout).strip(),
            )
        return res

    def _run_relay_to_pc_rsync(
        self,
        rsync_args: list[str],
        *,
        timeout: float = 1800.0,
        line_cb: LogCb | None = None,
    ) -> CommandResult:
        argv = ["rsync", "-a", "-e", RSYNC_SSH_CMD, *rsync_args]
        remote_cmd = shlex.join(argv)
        res = self.run_on_relay(remote_cmd, timeout=timeout, line_cb=line_cb, check=False)
        if res.returncode != 0:
            raise RelayError(
                "RSYNC_ERROR",
                f"Relay-to-PC rsync failed (exit {res.returncode})",
                (res.stderr or res.stdout).strip(),
            )
        return res

    def _find_dcm2niix_default(self, explicit_path: str = "") -> str:
        candidates = []
        if explicit_path:
            candidates.append(os.path.expanduser(explicit_path))
        which_hit = shutil.which("dcm2niix")
        if which_hit:
            candidates.append(which_hit)
        candidates.extend(["/opt/homebrew/bin/dcm2niix", "/usr/local/bin/dcm2niix"])
        for cand in candidates:
            if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
        return ""

    def _emit_progress(
        self,
        progress_cb: ProgressCb | None,
        stage: str,
        fraction: float,
        message: str,
    ) -> None:
        if progress_cb is not None:
            progress_cb(stage, max(0.0, min(1.0, float(fraction))), message)

    def _emit_log(self, log_cb: LogCb | None, line: str) -> None:
        if log_cb is not None and line:
            log_cb(line)

    # ------------------------------------------------------------------
    # 1. check_connectivity
    # ------------------------------------------------------------------
    def check_connectivity(
        self,
        dcm2niix_finder: Callable[[str], str] | None = None,
    ) -> dict[str, Any]:
        # Local dcm2niix
        explicit_dcm = self.profile.get("dcm2niix_path", "")
        finder = dcm2niix_finder or self._find_dcm2niix_default
        try:
            dcm_path = finder(explicit_dcm) or ""
        except Exception:
            dcm_path = ""

        if dcm_path:
            version_detail = dcm_path
            try:
                ver_res = self._runner([dcm_path, "--version"], timeout=10.0)
                combined = (ver_res.stdout + "\n" + ver_res.stderr).strip()
                first_line = next((ln.strip() for ln in combined.splitlines() if ln.strip()), "")
                if first_line:
                    version_detail = first_line
            except RelayError:
                pass
            dcm_item = {
                "ok": True,
                "label": "dcm2niix",
                "detail": version_detail,
                "path_or_host": dcm_path,
            }
        else:
            dcm_item = {
                "ok": False,
                "label": "dcm2niix",
                "detail": "dcm2niix not found (install via Homebrew or set path in profile)",
                "path_or_host": explicit_dcm,
            }

        # Local viewer app
        viewer_path = os.path.expanduser(self.profile.get("viewer_app_path", ""))
        viewer_exists = bool(viewer_path) and Path(viewer_path).exists()
        viewer_item = {
            "ok": viewer_exists,
            "label": "fMRIViewer",
            "detail": "Installed" if viewer_exists else "App not found at configured path",
            "path_or_host": viewer_path,
        }

        # Relay check
        relay_disk_free_gb: float | None = None
        relay_reachable = True
        if self.is_relay:
            relay_host = self.profile.get("relay_host", "")
            try:
                res = self._run_python_on_relay(
                    REMOTE_CHECK_RELAY_SCRIPT,
                    [self.profile["relay_root"], self.profile["relay_code_dir"]],
                    timeout=20.0,
                    check=True,
                )
                info = json.loads(res.stdout)
                relay_disk_free_gb = info.get("disk_free_gb")
                host_label = info.get("hostname") or relay_host
                detail = f"{host_label} ({relay_host})"
                if relay_disk_free_gb is not None:
                    detail += f" — {relay_disk_free_gb:.1f} GB free"
                sync_script_exists = bool(info.get("sync_script_exists", False))
                if not sync_script_exists:
                    detail = f"sync_from_pc.sh not found at {self.profile['relay_code_dir']} ({detail})"
                relay_item = {
                    "ok": sync_script_exists,
                    "label": "Mac mini Relay",
                    "detail": detail,
                    "path_or_host": relay_host,
                }
            except (RelayError, ValueError, KeyError) as exc:
                relay_reachable = False
                msg = exc.message if isinstance(exc, RelayError) else str(exc)
                relay_item = {
                    "ok": False,
                    "label": "Mac mini Relay",
                    "detail": msg,
                    "path_or_host": relay_host,
                }
        else:
            relay_item = {
                "ok": True,
                "label": "Mac mini Relay",
                "detail": "Direct mode (relay bypassed)",
                "path_or_host": "",
            }

        # PC check
        pc_disk_free_gb: float | None = None
        containers = {
            "fmriprep": False,
            "mriqc": False,
            "lesion": False,
            "freesurfer_license": False,
        }
        pc_display_host = (
            self.profile.get("pc_host", "")
            if self.is_relay
            else (self.profile.get("pc_direct_host") or self.profile.get("pc_host", ""))
        )
        if self.is_relay and not relay_reachable:
            pc_item = {
                "ok": False,
                "label": "Processing PC",
                "detail": "Skipped because Mac mini relay is unreachable",
                "path_or_host": pc_display_host,
            }
        else:
            try:
                res = self._run_python_on_pc(
                    REMOTE_CHECK_PC_SCRIPT,
                    [
                        self.profile["pc_project_root"],
                        self.profile["pc_software_root"],
                        self.profile["pc_code_dir"],
                        FMRIPREP_SIF_NAME,
                        MRIQC_SIF_NAME,
                        LESION_SIF_NAME,
                    ],
                    timeout=25.0,
                    check=True,
                )
                info = json.loads(res.stdout)
                pc_disk_free_gb = info.get("disk_free_gb")
                c_info = info.get("containers") or {}
                for k in containers:
                    containers[k] = bool(c_info.get(k, False))
                host_label = info.get("hostname") or pc_display_host
                detail = f"{host_label} ({pc_display_host})"
                if pc_disk_free_gb is not None:
                    detail += f" — {pc_disk_free_gb:.1f} GB free"
                code_exists = bool(info.get("code_exists", False))
                if not code_exists:
                    detail = f"process_subject.sh not found at {self.profile['pc_code_dir']} ({detail})"
                pc_item = {
                    "ok": code_exists,
                    "label": "Processing PC",
                    "detail": detail,
                    "path_or_host": pc_display_host,
                }
            except (RelayError, ValueError, KeyError) as exc:
                msg = exc.message if isinstance(exc, RelayError) else str(exc)
                pc_item = {
                    "ok": False,
                    "label": "Processing PC",
                    "detail": msg,
                    "path_or_host": pc_display_host,
                }

        all_ready = bool(
            dcm_item["ok"]
            and relay_item["ok"]
            and pc_item["ok"]
            and containers["fmriprep"]
            and containers["mriqc"]
            and containers["freesurfer_license"]
        )

        return {
            "dcm2niix": dcm_item,
            "viewer_app": viewer_item,
            "relay": relay_item,
            "pc": pc_item,
            "containers": containers,
            "pc_disk_free_gb": pc_disk_free_gb,
            "relay_disk_free_gb": relay_disk_free_gb,
            "all_ready": all_ready,
        }

    # ------------------------------------------------------------------
    # 2. push_staged
    # ------------------------------------------------------------------
    def _build_participants_payload(
        self,
        local_rawdata: Path,
        bundle: dict[str, Any],
        sub_id: str,
    ) -> dict[str, Any]:
        part_tsv = local_rawdata / "participants.tsv"
        if part_tsv.is_file():
            return read_tsv_payload(part_tsv, "participant_id")
        return {
            "key_col": "participant_id",
            "columns": ["participant_id", "population", "response_hand", "note"],
            "rows": [
                {
                    "participant_id": f"sub-{sub_id}",
                    "population": bundle.get("population") or "n/a",
                    "response_hand": bundle.get("response_hand") or "n/a",
                    "note": bundle.get("notes") or "n/a",
                }
            ],
        }

    def _build_sessions_payload(
        self,
        local_rawdata: Path,
        bundle: dict[str, Any],
        sub_id: str,
    ) -> dict[str, Any] | None:
        ses_tsv = local_rawdata / f"sub-{sub_id}" / f"sub-{sub_id}_sessions.tsv"
        if ses_tsv.is_file():
            return read_tsv_payload(ses_tsv, "session_id")
        ses_id = (bundle.get("session_id") or "").strip()
        if not ses_id:
            return None
        if not ses_id.startswith("ses-"):
            ses_id = f"ses-{ses_id}"
        return {
            "key_col": "session_id",
            "columns": ["session_id", "acq_date"],
            "rows": [
                {
                    "session_id": ses_id,
                    "acq_date": bundle.get("acq_date") or "n/a",
                }
            ],
        }

    def _merge_remote_tsv(
        self,
        *,
        on_pc: bool,
        target_path: str,
        payload: dict[str, Any],
    ) -> None:
        body = dict(payload)
        body["target"] = target_path
        stdin_json = json.dumps(body, ensure_ascii=False)
        if on_pc:
            self._run_python_on_pc(REMOTE_TSV_MERGE_SCRIPT, input_text=stdin_json, timeout=60.0)
        else:
            self._run_python_on_relay(REMOTE_TSV_MERGE_SCRIPT, input_text=stdin_json, timeout=60.0)

    def _remote_sha256_map(self, paths: list[str], *, on_pc: bool) -> dict[str, str]:
        if not paths:
            return {}
        payload = json.dumps(paths)
        if on_pc:
            res = self._run_python_on_pc(REMOTE_SHA256_SCRIPT, input_text=payload, timeout=60.0)
        else:
            res = self._run_python_on_relay(REMOTE_SHA256_SCRIPT, input_text=payload, timeout=60.0)
        return json.loads(res.stdout)

    def push_staged(
        self,
        bundle: dict[str, Any],
        progress_cb: ProgressCb | None = None,
        log_cb: LogCb | None = None,
    ) -> dict[str, Any]:
        sub_id = validate_subject_id(bundle.get("subject_id", ""))
        staging_dir_raw = bundle.get("staging_dir", "")
        if not staging_dir_raw:
            raise RelayError("VALIDATION_ERROR", "bundle.staging_dir is required")
        staging_dir = Path(staging_dir_raw).expanduser()
        if not staging_dir.is_dir():
            raise RelayError("NOT_FOUND", f"Staging directory does not exist: {staging_dir}")

        local_rawdata = staging_dir / "rawdata" if (staging_dir / "rawdata").is_dir() else staging_dir
        local_sub_dir = local_rawdata / f"sub-{sub_id}"
        if not local_sub_dir.is_dir():
            raise RelayError("NOT_FOUND", f"Staged subject directory not found: {local_sub_dir}")

        local_sourcedata_dir = local_rawdata / "sourcedata" / f"sub-{sub_id}"
        if not local_sourcedata_dir.is_dir():
            alt_src = staging_dir / "sourcedata" / f"sub-{sub_id}"
            if alt_src.is_dir():
                local_sourcedata_dir = alt_src

        has_sourcedata = local_sourcedata_dir.is_dir()
        has_root_meta = any(local_rawdata.glob("*.json")) or (local_rawdata / ".bidsignore").is_file()

        part_payload = self._build_participants_payload(local_rawdata, bundle, sub_id)
        ses_payload = self._build_sessions_payload(local_rawdata, bundle, sub_id)

        lesion_local: Path | None = None
        lesion_sha = ""
        lesion_raw = (bundle.get("lesion_mask_staged") or "").strip()
        if lesion_raw:
            lesion_local = Path(lesion_raw).expanduser()
            if not lesion_local.is_file():
                raise RelayError("NOT_FOUND", f"Staged lesion mask not found: {lesion_local}")
            lesion_sha = _local_sha256(lesion_local)
            expected_sha = (bundle.get("lesion_mask_sha256") or "").strip()
            if expected_sha and expected_sha != lesion_sha:
                raise RelayError(
                    "CHECKSUM_ERROR",
                    f"Staged lesion mask SHA-256 mismatch (expected {expected_sha[:12]}, got {lesion_sha[:12]})",
                )

        pc_root = self.profile["pc_project_root"]
        pc_sw_root = self.profile["pc_software_root"]
        pc_dest = self.pc_target()
        uploaded_to_relay = False
        lesion_uploaded = False

        if self.is_relay:
            relay_root = self.profile["relay_root"]
            relay_dest = self.relay_target()

            # Step 1: MBP -> Mac mini relay
            self._emit_progress(progress_cb, "push_relay", 0.05, f"Preparing relay directories for sub-{sub_id}...")
            self._run_python_on_relay(
                REMOTE_ENSURE_RAWDATA_SCRIPT,
                [relay_root, relay_root, sub_id, "0"],
                timeout=30.0,
            )

            if has_root_meta:
                self._emit_progress(progress_cb, "push_relay", 0.12, "Syncing missing root BIDS metadata to relay...")
                self._run_local_rsync(
                    [
                        "--ignore-existing",
                        "--include=/*.json",
                        "--include=/.bidsignore",
                        "--exclude=*",
                        f"{local_rawdata}/",
                        _remote_rsync_spec(relay_dest, f"{relay_root}/rawdata/"),
                    ],
                    line_cb=log_cb,
                )

            self._emit_progress(progress_cb, "push_relay", 0.22, f"Uploading rawdata/sub-{sub_id} to relay...")
            self._run_local_rsync(
                [
                    "--exclude=*_sessions.tsv",
                    "--exclude=.DS_Store",
                    f"{local_sub_dir}/",
                    _remote_rsync_spec(relay_dest, f"{relay_root}/rawdata/sub-{sub_id}/"),
                ],
                line_cb=log_cb,
            )

            if has_sourcedata:
                self._emit_progress(progress_cb, "push_relay", 0.35, f"Uploading sourcedata/sub-{sub_id} to relay...")
                self._run_local_rsync(
                    [
                        "--exclude=.DS_Store",
                        f"{local_sourcedata_dir}/",
                        _remote_rsync_spec(relay_dest, f"{relay_root}/rawdata/sourcedata/sub-{sub_id}/"),
                    ],
                    line_cb=log_cb,
                )

            self._emit_progress(progress_cb, "push_relay", 0.42, "Merging participants.tsv and sessions.tsv on relay...")
            self._merge_remote_tsv(
                on_pc=False,
                target_path=f"{relay_root}/rawdata/participants.tsv",
                payload=part_payload,
            )
            if ses_payload is not None:
                self._merge_remote_tsv(
                    on_pc=False,
                    target_path=f"{relay_root}/rawdata/sub-{sub_id}/sub-{sub_id}_sessions.tsv",
                    payload=ses_payload,
                )

            relay_lesion_dir = f"{relay_root}/derivatives/lesion/sub-{sub_id}/anat"
            if lesion_local is not None:
                self._emit_progress(progress_cb, "push_relay", 0.47, "Uploading lesion mask to relay...")
                self.run_on_relay(f"mkdir -p {shlex.quote(relay_lesion_dir)}", timeout=30.0)
                self._run_local_rsync(
                    [
                        str(lesion_local),
                        _remote_rsync_spec(relay_dest, f"{relay_lesion_dir}/{lesion_local.name}"),
                    ],
                    line_cb=log_cb,
                )

            uploaded_to_relay = True

            # Step 2: Mac mini relay -> Processing PC
            self._emit_progress(progress_cb, "push_pc", 0.52, f"Preparing PC directories for sub-{sub_id}...")
            self._run_python_on_pc(
                REMOTE_ENSURE_RAWDATA_SCRIPT,
                [pc_root, pc_sw_root, sub_id, "1"],
                timeout=30.0,
            )

            if has_root_meta:
                self._emit_progress(progress_cb, "push_pc", 0.60, "Syncing missing root BIDS metadata to PC...")
                self._run_relay_to_pc_rsync(
                    [
                        "--ignore-existing",
                        "--include=/*.json",
                        "--include=/.bidsignore",
                        "--exclude=*",
                        f"{relay_root}/rawdata/",
                        _remote_rsync_spec(pc_dest, f"{pc_root}/rawdata/"),
                    ],
                    line_cb=log_cb,
                )

            self._emit_progress(progress_cb, "push_pc", 0.72, f"Syncing rawdata/sub-{sub_id} from relay to PC...")
            self._run_relay_to_pc_rsync(
                [
                    "--exclude=*_sessions.tsv",
                    "--exclude=.DS_Store",
                    f"{relay_root}/rawdata/sub-{sub_id}/",
                    _remote_rsync_spec(pc_dest, f"{pc_root}/rawdata/sub-{sub_id}/"),
                ],
                line_cb=log_cb,
            )

            if has_sourcedata:
                self._emit_progress(progress_cb, "push_pc", 0.82, f"Syncing sourcedata/sub-{sub_id} from relay to PC...")
                self._run_relay_to_pc_rsync(
                    [
                        "--exclude=.DS_Store",
                        f"{relay_root}/rawdata/sourcedata/sub-{sub_id}/",
                        _remote_rsync_spec(pc_dest, f"{pc_root}/rawdata/sourcedata/sub-{sub_id}/"),
                    ],
                    line_cb=log_cb,
                )

            self._emit_progress(progress_cb, "push_pc", 0.88, "Merging participants.tsv and sessions.tsv on PC...")
            self._merge_remote_tsv(
                on_pc=True,
                target_path=f"{pc_root}/rawdata/participants.tsv",
                payload=part_payload,
            )
            if ses_payload is not None:
                self._merge_remote_tsv(
                    on_pc=True,
                    target_path=f"{pc_root}/rawdata/sub-{sub_id}/sub-{sub_id}_sessions.tsv",
                    payload=ses_payload,
                )

            if lesion_local is not None:
                pc_lesion_dir = f"{pc_root}/derivatives/lesion/sub-{sub_id}/anat"
                pc_lesion_path = f"{pc_lesion_dir}/{lesion_local.name}"
                self._emit_progress(progress_cb, "push_pc", 0.94, "Uploading lesion mask to PC and verifying SHA-256...")
                self.run_on_pc(f"mkdir -p {shlex.quote(pc_lesion_dir)}", timeout=30.0)
                self._run_relay_to_pc_rsync(
                    [
                        f"{relay_lesion_dir}/{lesion_local.name}",
                        _remote_rsync_spec(pc_dest, pc_lesion_path),
                    ],
                    line_cb=log_cb,
                )
                remote_sha = self._remote_sha256_map([pc_lesion_path], on_pc=True).get(pc_lesion_path, "")
                if remote_sha != lesion_sha:
                    raise RelayError(
                        "CHECKSUM_ERROR",
                        f"PC lesion mask SHA-256 mismatch (expected {lesion_sha[:12]}, got {remote_sha[:12]})",
                    )
                lesion_uploaded = True
        else:
            # Direct mode: MBP -> Processing PC
            self._emit_progress(progress_cb, "push_pc", 0.10, f"Preparing PC directories for sub-{sub_id}...")
            self._run_python_on_pc(
                REMOTE_ENSURE_RAWDATA_SCRIPT,
                [pc_root, pc_sw_root, sub_id, "1"],
                timeout=30.0,
            )

            if has_root_meta:
                self._emit_progress(progress_cb, "push_pc", 0.25, "Syncing missing root BIDS metadata to PC...")
                self._run_local_rsync(
                    [
                        "--ignore-existing",
                        "--include=/*.json",
                        "--include=/.bidsignore",
                        "--exclude=*",
                        f"{local_rawdata}/",
                        _remote_rsync_spec(pc_dest, f"{pc_root}/rawdata/"),
                    ],
                    line_cb=log_cb,
                )

            self._emit_progress(progress_cb, "push_pc", 0.50, f"Uploading rawdata/sub-{sub_id} directly to PC...")
            self._run_local_rsync(
                [
                    "--exclude=*_sessions.tsv",
                    "--exclude=.DS_Store",
                    f"{local_sub_dir}/",
                    _remote_rsync_spec(pc_dest, f"{pc_root}/rawdata/sub-{sub_id}/"),
                ],
                line_cb=log_cb,
            )

            if has_sourcedata:
                self._emit_progress(progress_cb, "push_pc", 0.70, f"Uploading sourcedata/sub-{sub_id} directly to PC...")
                self._run_local_rsync(
                    [
                        "--exclude=.DS_Store",
                        f"{local_sourcedata_dir}/",
                        _remote_rsync_spec(pc_dest, f"{pc_root}/rawdata/sourcedata/sub-{sub_id}/"),
                    ],
                    line_cb=log_cb,
                )

            self._emit_progress(progress_cb, "push_pc", 0.82, "Merging participants.tsv and sessions.tsv on PC...")
            self._merge_remote_tsv(
                on_pc=True,
                target_path=f"{pc_root}/rawdata/participants.tsv",
                payload=part_payload,
            )
            if ses_payload is not None:
                self._merge_remote_tsv(
                    on_pc=True,
                    target_path=f"{pc_root}/rawdata/sub-{sub_id}/sub-{sub_id}_sessions.tsv",
                    payload=ses_payload,
                )

            if lesion_local is not None:
                pc_lesion_dir = f"{pc_root}/derivatives/lesion/sub-{sub_id}/anat"
                pc_lesion_path = f"{pc_lesion_dir}/{lesion_local.name}"
                self._emit_progress(progress_cb, "push_pc", 0.92, "Uploading lesion mask to PC and verifying SHA-256...")
                self.run_on_pc(f"mkdir -p {shlex.quote(pc_lesion_dir)}", timeout=30.0)
                self._run_local_rsync(
                    [
                        str(lesion_local),
                        _remote_rsync_spec(pc_dest, pc_lesion_path),
                    ],
                    line_cb=log_cb,
                )
                remote_sha = self._remote_sha256_map([pc_lesion_path], on_pc=True).get(pc_lesion_path, "")
                if remote_sha != lesion_sha:
                    raise RelayError(
                        "CHECKSUM_ERROR",
                        f"PC lesion mask SHA-256 mismatch (expected {lesion_sha[:12]}, got {remote_sha[:12]})",
                    )
                lesion_uploaded = True

        self._emit_progress(progress_cb, "push_done", 1.0, f"Uploaded sub-{sub_id} to PC.")
        return {
            "uploaded_to_relay": uploaded_to_relay,
            "uploaded_to_pc": True,
            "remote_rawdata_path": f"{pc_root}/rawdata/sub-{sub_id}",
            "lesion_uploaded": lesion_uploaded,
        }

    # ------------------------------------------------------------------
    # 3. remote_plan
    # ------------------------------------------------------------------
    def remote_plan(self, subject_id: str) -> dict[str, Any]:
        sub_id = validate_subject_id(subject_id)
        remote_cmd = " ".join(
            [
                f"PROJECT={shlex.quote(self.profile['pc_project_root'])}",
                f"SOFTWARE={shlex.quote(self.profile['pc_software_root'])}",
                "python3",
                shlex.quote(f"{self.profile['pc_code_dir']}/preprocess.py"),
                "plan",
                shlex.quote(sub_id),
            ]
        )
        res = self.run_on_pc(remote_cmd, timeout=60.0)
        try:
            plan = json.loads(res.stdout)
        except json.JSONDecodeError as exc:
            raise RelayError(
                "REMOTE_ERROR",
                f"Failed to parse preprocess.py plan output for sub-{sub_id}",
                res.stdout[:1000],
            ) from exc
        plan.setdefault("subject", sub_id)
        plan.setdefault("passes", [])
        plan.setdefault("warnings", [])
        plan.setdefault("lesion_mask", None)
        plan.setdefault("lesion_source", None)
        return plan

    # ------------------------------------------------------------------
    # 4 & 5. list_subjects / job_status
    # ------------------------------------------------------------------
    def _build_subject_status(self, raw: dict[str, Any]) -> dict[str, Any]:
        sub_id = raw["subject_id"]
        log_text = "\n".join(raw.get("header_lines") or [])
        progress = parse_pipeline_log_progress(log_text)
        state = _reconcile_subject_state(
            is_locked=bool(raw.get("is_locked")),
            pid_alive=bool(raw.get("pid_alive")),
            status_text=raw.get("status_text", ""),
            has_log=bool(raw.get("has_log")),
        )
        step_index = progress["step_index"]
        step_total = progress["step_total"]
        step_label = progress["step_label"]
        if state == "DONE" and step_index < step_total:
            step_index = step_total
            step_label = step_label or f"{step_total}/{step_total} complete"
        elif state == "INCOMPLETE_QC" and step_index < step_total:
            step_index = step_total
            step_label = step_label or f"{step_total}/{step_total} complete (incomplete QC)"
        elif state == "NOT_STARTED":
            step_index = 0
            step_label = ""

        local_deriv = Path(self.profile["local_derivatives_dir"]).expanduser()
        report_file = local_deriv / "reports" / f"sub-{sub_id}.html"
        subject_viewer_file = local_deriv / "surface" / f"sub-{sub_id}" / f"sub-{sub_id}_desc-3d_viewer.html"
        cohort_viewer_file = local_deriv / "reports" / "viewer.html"

        has_report_local = report_file.is_file()
        local_report_path = str(report_file) if has_report_local else ""
        if subject_viewer_file.is_file():
            local_viewer_path = str(subject_viewer_file)
        elif has_report_local and cohort_viewer_file.is_file():
            local_viewer_path = str(cohort_viewer_file)
        else:
            local_viewer_path = ""

        local_derivatives_synced = has_report_local or any(
            (local_deriv / tree / f"sub-{sub_id}").is_dir()
            for tree in ("fmriprep", "firstlevel", "rest", "surface", "validation", "lesion", "mriqc")
        )

        last_updated = raw.get("mtime_iso") or progress["last_timestamp"] or ""

        return {
            "subject_id": sub_id,
            "population": raw.get("population") or "",
            "sessions": list(raw.get("sessions") or []),
            "response_hand": raw.get("response_hand") or "",
            "note": raw.get("note") or "",
            "state": state,
            "step_index": step_index,
            "step_total": step_total,
            "step_label": step_label,
            "pid": raw.get("pid") if (state == "RUNNING" or raw.get("pid_alive")) else None,
            "is_locked": bool(raw.get("is_locked")),
            "lesion_source": raw.get("lesion_source"),
            "lesion_volume_cm3": raw.get("lesion_volume_cm3"),
            "has_report_remote": bool(raw.get("has_report_remote")),
            "has_report_local": has_report_local,
            "local_report_path": local_report_path,
            "local_viewer_path": local_viewer_path,
            "local_derivatives_synced": local_derivatives_synced,
            "last_updated": last_updated,
            "log_path": raw.get("log_path") or f"{self.profile['pc_project_root']}/logs/sub-{sub_id}_pipeline.log",
        }

    def list_subjects(self) -> list[dict[str, Any]]:
        res = self._run_python_on_pc(
            REMOTE_INSPECT_SUBJECTS_SCRIPT,
            [self.profile["pc_project_root"]],
            timeout=60.0,
        )
        try:
            raw_list = json.loads(res.stdout)
        except json.JSONDecodeError as exc:
            raise RelayError("REMOTE_ERROR", "Failed to parse remote subject inventory", res.stdout[:1000]) from exc

        subjects = [self._build_subject_status(item) for item in raw_list]
        subjects.sort(key=lambda s: s["subject_id"])
        subjects.sort(key=lambda s: s["last_updated"] or "", reverse=True)
        subjects.sort(key=lambda s: 0 if s["state"] == "RUNNING" else 1)
        return subjects

    def job_status(self, subject_id: str) -> dict[str, Any]:
        sub_id = validate_subject_id(subject_id)
        res = self._run_python_on_pc(
            REMOTE_INSPECT_SUBJECTS_SCRIPT,
            [self.profile["pc_project_root"], sub_id],
            timeout=60.0,
        )
        try:
            raw_list = json.loads(res.stdout)
        except json.JSONDecodeError as exc:
            raise RelayError("REMOTE_ERROR", f"Failed to parse job status for sub-{sub_id}", res.stdout[:1000]) from exc
        if not raw_list:
            raise RelayError("NOT_FOUND", f"Subject sub-{sub_id} not found")
        return self._build_subject_status(raw_list[0])

    # ------------------------------------------------------------------
    # 6. start_job
    # ------------------------------------------------------------------
    def start_job(
        self,
        subject_id: str,
        *,
        lesion_mode: str = "none",
        fast: bool = False,
        reuse_preproc: bool = False,
        reuse_qc: bool = False,
        total_threads: int | None = None,
        total_mem_mb: int | None = None,
    ) -> dict[str, Any]:
        sub_id = validate_subject_id(subject_id)
        if lesion_mode not in ("none", "auto", "reuse"):
            raise RelayError(
                "VALIDATION_ERROR",
                f"Invalid lesion_mode '{lesion_mode}': expected 'none', 'auto', or 'reuse'",
            )
        if lesion_mode == "auto" and reuse_preproc:
            raise RelayError(
                "CONFLICT_ERROR",
                "Cannot combine --lesion (lesion_mode='auto') with --reuse-preproc "
                "(a new lesion mask requires re-running fMRIPrep).",
            )

        threads = self.profile["total_threads"] if total_threads is None else total_threads
        mem_mb = self.profile["total_mem_mb"] if total_mem_mb is None else total_mem_mb
        if not isinstance(threads, int) or isinstance(threads, bool) or threads <= 0:
            raise RelayError("VALIDATION_ERROR", "total_threads must be a positive integer")
        if not isinstance(mem_mb, int) or isinstance(mem_mb, bool) or mem_mb <= 0:
            raise RelayError("VALIDATION_ERROR", "total_mem_mb must be a positive integer")

        flags: list[str] = []
        if lesion_mode == "auto":
            flags.append("--lesion")
        elif lesion_mode == "reuse":
            flags.append("--reuse-lesion")
        if fast:
            flags.append("--fast")
        if reuse_preproc:
            flags.append("--reuse-preproc")
        if reuse_qc:
            flags.append("--reuse-qc")

        env_parts = [
            f"PROJECT={shlex.quote(self.profile['pc_project_root'])}",
            f"SOFTWARE={shlex.quote(self.profile['pc_software_root'])}",
            f"TOTAL_THREADS={shlex.quote(str(threads))}",
            f"TOTAL_MEM_MB={shlex.quote(str(mem_mb))}",
        ]
        cmd_parts = [
            shlex.quote(f"{self.profile['pc_code_dir']}/process_subject.sh"),
            *(shlex.quote(flag) for flag in flags),
            shlex.quote(sub_id),
        ]
        remote_cmd = " ".join(env_parts + cmd_parts)

        res = self.run_on_pc(remote_cmd, timeout=45.0)
        pid_match = PID_RE.search(res.stdout)
        pid = int(pid_match.group(1)) if pid_match else None
        msg = res.stdout.strip() or f"Started sub-{sub_id}"
        return {
            "started": True,
            "subject_id": sub_id,
            "pid": pid,
            "message": msg,
        }

    # ------------------------------------------------------------------
    # 7. stop_job
    # ------------------------------------------------------------------
    def stop_job(self, subject_id: str) -> dict[str, Any]:
        sub_id = validate_subject_id(subject_id)
        res = self._run_python_on_pc(
            REMOTE_STOP_JOB_SCRIPT,
            [self.profile["pc_project_root"], sub_id],
            timeout=30.0,
            check=False,
        )
        try:
            data = json.loads(res.stdout)
        except json.JSONDecodeError as exc:
            raise RelayError(
                "REMOTE_ERROR",
                f"Failed to stop job for sub-{sub_id} (exit {res.returncode})",
                (res.stderr or res.stdout).strip(),
            ) from exc
        if res.returncode != 0:
            raise RelayError("REMOTE_ERROR", data.get("message") or f"Failed to stop sub-{sub_id}", res.stderr.strip())
        return {
            "stopped": bool(data.get("stopped")),
            "subject_id": sub_id,
            "message": data.get("message") or "",
        }

    # ------------------------------------------------------------------
    # 8. tail_log
    # ------------------------------------------------------------------
    def tail_log(self, subject_id: str, lines: int = 200) -> dict[str, Any]:
        sub_id = validate_subject_id(subject_id)
        if not isinstance(lines, int) or isinstance(lines, bool) or lines <= 0:
            raise RelayError("VALIDATION_ERROR", "lines must be a positive integer")
        clamped = min(lines, 10000)
        log_path = f"{self.profile['pc_project_root']}/logs/sub-{sub_id}_pipeline.log"
        res = self._run_python_on_pc(
            REMOTE_TAIL_LOG_SCRIPT,
            [log_path, str(clamped)],
            timeout=30.0,
        )
        try:
            data = json.loads(res.stdout)
        except json.JSONDecodeError as exc:
            raise RelayError("REMOTE_ERROR", f"Failed to read log for sub-{sub_id}", res.stdout[:1000]) from exc
        return {
            "subject_id": sub_id,
            "lines": list(data.get("lines") or []),
            "total_bytes": int(data.get("total_bytes") or 0),
        }

    # ------------------------------------------------------------------
    # 9. upload_reviewed_lesion
    # ------------------------------------------------------------------
    def upload_reviewed_lesion(
        self,
        subject_id: str,
        mask_path: str,
        progress_cb: ProgressCb | None = None,
        log_cb: LogCb | None = None,
    ) -> dict[str, Any]:
        sub_id = validate_subject_id(subject_id)
        if not isinstance(mask_path, str) or not mask_path.strip():
            raise RelayError("VALIDATION_ERROR", "mask_path is required")
        src_mask = Path(mask_path).expanduser()
        if not src_mask.is_file():
            raise RelayError("NOT_FOUND", f"Reviewed lesion mask file not found: {src_mask}")

        mask_filename = f"sub-{sub_id}_space-T1w_desc-reviewed_mask.nii.gz"
        self._emit_progress(progress_cb, "lesion_hash", 0.10, f"Computing SHA-256 for {src_mask.name}...")
        local_sha = _local_sha256(src_mask)

        local_deriv = Path(self.profile["local_derivatives_dir"]).expanduser()
        local_dest = local_deriv / "lesion" / f"sub-{sub_id}" / "anat" / mask_filename
        self._emit_progress(progress_cb, "lesion_local", 0.25, f"Copying reviewed mask to {local_dest}...")
        _atomic_copy_file(src_mask, local_dest)

        pc_root = self.profile["pc_project_root"]
        pc_lesion_dir = f"{pc_root}/derivatives/lesion/sub-{sub_id}/anat"
        pc_lesion_path = f"{pc_lesion_dir}/{mask_filename}"
        pc_dest = self.pc_target()
        relay_lesion_path = ""

        if self.is_relay:
            relay_root = self.profile["relay_root"]
            relay_lesion_dir = f"{relay_root}/derivatives/lesion/sub-{sub_id}/anat"
            relay_lesion_path = f"{relay_lesion_dir}/{mask_filename}"
            relay_dest = self.relay_target()

            self._emit_progress(progress_cb, "lesion_relay", 0.45, "Uploading reviewed lesion mask to relay...")
            self.run_on_relay(f"mkdir -p {shlex.quote(relay_lesion_dir)}", timeout=30.0)
            self._run_local_rsync(
                [str(local_dest), _remote_rsync_spec(relay_dest, relay_lesion_path)],
                line_cb=log_cb,
            )

            self._emit_progress(progress_cb, "lesion_pc", 0.65, "Syncing reviewed lesion mask from relay to PC...")
            self.run_on_pc(f"mkdir -p {shlex.quote(pc_lesion_dir)}", timeout=30.0)
            self._run_relay_to_pc_rsync(
                [relay_lesion_path, _remote_rsync_spec(pc_dest, pc_lesion_path)],
                line_cb=log_cb,
            )
        else:
            self._emit_progress(progress_cb, "lesion_pc", 0.55, "Uploading reviewed lesion mask directly to PC...")
            self.run_on_pc(f"mkdir -p {shlex.quote(pc_lesion_dir)}", timeout=30.0)
            self._run_local_rsync(
                [str(local_dest), _remote_rsync_spec(pc_dest, pc_lesion_path)],
                line_cb=log_cb,
            )

        self._emit_progress(progress_cb, "lesion_verify", 0.80, "Verifying SHA-256 on PC...")
        remote_sha = self._remote_sha256_map([pc_lesion_path], on_pc=True).get(pc_lesion_path, "")
        if remote_sha != local_sha:
            raise RelayError(
                "CHECKSUM_ERROR",
                f"Remote reviewed lesion mask SHA-256 mismatch (expected {local_sha[:12]}, got {remote_sha[:12]})",
            )

        self._emit_progress(progress_cb, "lesion_metrics", 0.90, "Refreshing lesion metrics on PC...")
        metrics_cmd = " ".join(
            [
                f"PROJECT={shlex.quote(self.profile['pc_project_root'])}",
                f"SOFTWARE={shlex.quote(self.profile['pc_software_root'])}",
                "bash",
                "-c",
                shlex.quote('set -euo pipefail; source "$1/config.sh"; image_python "$1/lesion_seg.py" metrics "$2"'),
                "_",
                shlex.quote(self.profile["pc_code_dir"]),
                shlex.quote(sub_id),
            ]
        )
        metrics_res = self.run_on_pc(metrics_cmd, timeout=180.0, line_cb=log_cb, check=False)
        metrics_updated = metrics_res.returncode == 0
        if not metrics_updated:
            self._emit_log(
                log_cb,
                f"Warning: lesion_seg.py metrics returned exit {metrics_res.returncode}: "
                f"{(metrics_res.stderr or metrics_res.stdout).strip()}",
            )

        self._emit_progress(progress_cb, "lesion_done", 1.0, "Reviewed lesion mask uploaded and verified.")
        return {
            "subject_id": sub_id,
            "sha256": local_sha,
            "remote_path": pc_lesion_path,
            "relay_path": relay_lesion_path,
            "metrics_updated": metrics_updated,
        }

    # ------------------------------------------------------------------
    # 10. sync_results
    # ------------------------------------------------------------------
    def _lesion_preserve_excludes(
        self,
        local_deriv: Path,
        remote_deriv: str,
        *,
        on_pc: bool,
        subject_id: str = "",
        log_cb: LogCb | None = None,
    ) -> list[str]:
        """Compute rsync --exclude args protecting local reviewed lesion masks via SHA-256 check."""
        lesion_root = local_deriv / "lesion"
        if not lesion_root.is_dir():
            return []

        if subject_id:
            candidates = [
                (
                    subject_id,
                    lesion_root
                    / f"sub-{subject_id}"
                    / "anat"
                    / f"sub-{subject_id}_space-T1w_desc-reviewed_mask.nii.gz",
                )
            ]
        else:
            candidates = []
            for entry in sorted(lesion_root.iterdir()):
                if entry.is_dir() and entry.name.startswith("sub-"):
                    sid = entry.name[4:]
                    if SUBJECT_ID_RE.match(sid):
                        candidates.append(
                            (sid, entry / "anat" / f"sub-{sid}_space-T1w_desc-reviewed_mask.nii.gz")
                        )

        existing = [(sid, path) for sid, path in candidates if path.is_file()]
        if not existing:
            return []

        remote_paths = [
            f"{remote_deriv}/lesion/sub-{sid}/anat/sub-{sid}_space-T1w_desc-reviewed_mask.nii.gz"
            for sid, _ in existing
        ]
        remote_hashes = self._remote_sha256_map(remote_paths, on_pc=on_pc)

        excludes: list[str] = []
        for (sid, local_path), rpath in zip(existing, remote_paths):
            local_sha = _local_sha256(local_path)
            remote_sha = remote_hashes.get(rpath, "")
            sub = f"sub-{sid}"
            if local_sha and local_sha == remote_sha:
                excludes.append(f"--exclude=lesion/{sub}/anat/{sub}_space-T1w_desc-reviewed_mask.nii.gz")
                self._emit_log(
                    log_cb,
                    f"[reviewed match] {sub}: local and remote reviewed masks match ({local_sha[:12]})",
                )
            else:
                excludes.extend(
                    [
                        f"--exclude=lesion/{sub}/anat/*_desc-reviewed_*",
                        f"--exclude=lesion/{sub}/anat/*_desc-lesion_qc.png",
                        f"--exclude=lesion/{sub}/surf/*_desc-lesion_mask.func.gii",
                    ]
                )
                self._emit_log(
                    log_cb,
                    f"[preserve] {sub}: keeping local reviewed lesion mask and review derivatives",
                )
        return excludes

    def _sync_derivatives_via_rsync(
        self,
        *,
        remote_target: str,
        remote_deriv: str,
        local_deriv: Path,
        on_pc: bool,
        subject_id: str,
        progress_cb: ProgressCb | None,
        log_cb: LogCb | None,
    ) -> None:
        local_deriv.mkdir(parents=True, exist_ok=True)
        lesion_excludes = self._lesion_preserve_excludes(
            local_deriv,
            remote_deriv,
            on_pc=on_pc,
            subject_id=subject_id,
            log_cb=log_cb,
        )

        # Query existing remote directories first so absent trees never fail rsync
        # and both subject-scoped and full syncs apply lightweight per-tree filters.
        probe_args = [remote_deriv, subject_id] if subject_id else [remote_deriv]
        if on_pc:
            probe_res = self._run_python_on_pc(REMOTE_LIST_DERIV_DIRS_SCRIPT, probe_args, timeout=30.0)
        else:
            probe_res = self._run_python_on_relay(REMOTE_LIST_DERIV_DIRS_SCRIPT, probe_args, timeout=30.0)
        probe = json.loads(probe_res.stdout)
        avail_dirs = set(probe.get("dirs") or [])
        fs_dirs = list(probe.get("fs_dirs") or [])
        subjects = [subject_id] if subject_id else list(probe.get("subjects") or [])

        steps: list[tuple[str, list[str]]] = []
        if "reports" in avail_dirs:
            (local_deriv / "reports").mkdir(parents=True, exist_ok=True)
            steps.append(
                (
                    "reports",
                    [
                        "--update",
                        "--exclude=.DS_Store",
                        "--exclude=*.tmp*",
                        _remote_rsync_spec(remote_target, f"{remote_deriv}/reports/"),
                        f"{local_deriv}/reports/",
                    ],
                )
            )
        if "firstlevel" in avail_dirs:
            (local_deriv / "firstlevel").mkdir(parents=True, exist_ok=True)
            steps.append(
                (
                    "firstlevel (cohort TSVs)",
                    [
                        "--update",
                        "--include=/*.tsv",
                        "--exclude=/*",
                        _remote_rsync_spec(remote_target, f"{remote_deriv}/firstlevel/"),
                        f"{local_deriv}/firstlevel/",
                    ],
                )
            )
        if "fmriprep" in avail_dirs:
            (local_deriv / "fmriprep").mkdir(parents=True, exist_ok=True)
            fmriprep_top_filters = ["--include=/dataset_description.json"]
            if subject_id:
                sub = f"sub-{subject_id}"
                fmriprep_top_filters.extend([f"--include=/{sub}.html", f"--include=/{sub}_*.html"])
            else:
                fmriprep_top_filters.append("--include=/sub-*.html")
            fmriprep_top_filters.append("--exclude=/*")
            steps.append(
                (
                    "fmriprep (HTML + metadata)",
                    [
                        "--update",
                        *fmriprep_top_filters,
                        _remote_rsync_spec(remote_target, f"{remote_deriv}/fmriprep/"),
                        f"{local_deriv}/fmriprep/",
                    ],
                )
            )
        if "mriqc" in avail_dirs:
            (local_deriv / "mriqc").mkdir(parents=True, exist_ok=True)
            mriqc_top_filters = [
                "--include=/dataset_description.json",
                "--include=/group_*.html",
                "--include=/group_*.tsv",
            ]
            if subject_id:
                sub = f"sub-{subject_id}"
                mriqc_top_filters.extend([f"--include=/{sub}.html", f"--include=/{sub}_*.html"])
            else:
                mriqc_top_filters.append("--include=/sub-*.html")
            mriqc_top_filters.append("--exclude=/*")
            steps.append(
                (
                    "mriqc (HTML + cohort)",
                    [
                        "--update",
                        *mriqc_top_filters,
                        _remote_rsync_spec(remote_target, f"{remote_deriv}/mriqc/"),
                        f"{local_deriv}/mriqc/",
                    ],
                )
            )

        tree_filters: tuple[tuple[str, tuple[str, ...]], ...] = (
            ("fmriprep", FMRIPREP_SUB_FILTERS),
            ("firstlevel", FIRSTLEVEL_SUB_FILTERS),
            ("rest", REST_SUB_FILTERS),
            ("surface", SURFACE_SUB_FILTERS),
            ("validation", VALIDATION_SUB_FILTERS),
            ("mriqc", MRIQC_SUB_FILTERS),
        )

        for sid in subjects:
            sub = f"sub-{sid}"
            for tree, filters in tree_filters:
                rel = f"{tree}/{sub}"
                if rel in avail_dirs:
                    (local_deriv / tree / sub).mkdir(parents=True, exist_ok=True)
                    steps.append(
                        (
                            rel,
                            [
                                "--update",
                                *filters,
                                _remote_rsync_spec(remote_target, f"{remote_deriv}/{rel}/"),
                                f"{local_deriv}/{rel}/",
                            ],
                        )
                    )

            if f"lesion/{sub}" in avail_dirs:
                sub_lesion_prefix = f"--exclude=lesion/{sub}/"
                sub_lesion_excludes = [
                    "--exclude=" + ex[len(sub_lesion_prefix) :]
                    for ex in lesion_excludes
                    if ex.startswith(sub_lesion_prefix)
                ]
                (local_deriv / "lesion" / sub).mkdir(parents=True, exist_ok=True)
                steps.append(
                    (
                        f"lesion/{sub}",
                        [
                            "--update",
                            "--exclude=.DS_Store",
                            "--exclude=*.tmp*",
                            *sub_lesion_excludes,
                            _remote_rsync_spec(remote_target, f"{remote_deriv}/lesion/{sub}/"),
                            f"{local_deriv}/lesion/{sub}/",
                        ],
                    )
                )

        for fs_dir in fs_dirs:
            dst_fs = local_deriv / "fmriprep" / "sourcedata" / "freesurfer" / fs_dir
            dst_fs.mkdir(parents=True, exist_ok=True)
            steps.append(
                (
                    f"freesurfer/{fs_dir}",
                    [
                        "--update",
                        *FREESURFER_SUB_FILTERS,
                        _remote_rsync_spec(
                            remote_target,
                            f"{remote_deriv}/fmriprep/sourcedata/freesurfer/{fs_dir}/",
                        ),
                        f"{dst_fs}/",
                    ],
                )
            )

        total = max(1, len(steps))
        for idx, (label, args) in enumerate(steps, start=1):
            frac = 0.55 + 0.42 * (idx / total)
            self._emit_progress(progress_cb, "sync_local", frac, f"Syncing {label} to local machine...")
            self._run_local_rsync(args, line_cb=log_cb)

    def sync_results(
        self,
        subject_id: str = "",
        progress_cb: ProgressCb | None = None,
        log_cb: LogCb | None = None,
    ) -> dict[str, Any]:
        sub_id = validate_subject_id(subject_id) if subject_id else ""
        local_deriv = Path(self.profile["local_derivatives_dir"]).expanduser()
        local_deriv.mkdir(parents=True, exist_ok=True)
        synced_to_relay = False

        if self.is_relay:
            # Step 1: Mac mini pulls from PC via sync_from_pc.sh --no-delete
            self._emit_progress(progress_cb, "sync_relay", 0.10, "Syncing derivatives from PC to Mac mini relay...")
            env_parts = [
                f"PC_HOST={shlex.quote(self.profile['pc_host'])}",
                f"PC_DERIV={shlex.quote(self.profile['pc_project_root'] + '/derivatives')}",
                f"LOCAL_PROJECT={shlex.quote(self.profile['relay_root'])}",
            ]
            if self.profile.get("pc_user"):
                env_parts.insert(1, f"PC_USER={shlex.quote(self.profile['pc_user'])}")
            cmd_parts = [
                shlex.quote(f"{self.profile['relay_code_dir']}/sync_from_pc.sh"),
                "--no-delete",
            ]
            if sub_id:
                cmd_parts.append(shlex.quote(sub_id))
            relay_sync_cmd = " ".join(env_parts + cmd_parts)
            self.run_on_relay(relay_sync_cmd, timeout=1800.0, line_cb=log_cb)
            synced_to_relay = True

            # Step 2: MBP pulls from Mac mini relay
            self._emit_progress(progress_cb, "sync_local", 0.52, "Syncing derivatives from relay to local machine...")
            self._sync_derivatives_via_rsync(
                remote_target=self.relay_target(),
                remote_deriv=f"{self.profile['relay_root']}/derivatives",
                local_deriv=local_deriv,
                on_pc=False,
                subject_id=sub_id,
                progress_cb=progress_cb,
                log_cb=log_cb,
            )
        else:
            # Direct mode: prefer local code/sync_from_pc.sh --no-delete when local_deriv ends with /derivatives
            local_sync_script = Path(__file__).resolve().parents[2] / "code" / "sync_from_pc.sh"
            if local_deriv.name == "derivatives" and local_sync_script.is_file():
                self._emit_progress(progress_cb, "sync_local", 0.25, "Running sync_from_pc.sh directly from PC...")
                sync_env = {
                    "PC_HOST": self.profile.get("pc_direct_host") or self.profile.get("pc_host", ""),
                    "PC_DERIV": f"{self.profile['pc_project_root']}/derivatives",
                    "LOCAL_PROJECT": str(local_deriv.parent),
                }
                if self.profile.get("pc_user"):
                    sync_env["PC_USER"] = self.profile["pc_user"]
                argv = [str(local_sync_script), "--no-delete"]
                if sub_id:
                    argv.append(sub_id)
                res = self._runner(argv, timeout=1800.0, line_cb=log_cb, env=sync_env)
                if res.returncode != 0:
                    raise RelayError(
                        "RSYNC_ERROR",
                        f"sync_from_pc.sh failed (exit {res.returncode})",
                        (res.stderr or res.stdout).strip(),
                    )
            else:
                self._emit_progress(progress_cb, "sync_local", 0.25, "Syncing derivatives directly from PC...")
                self._sync_derivatives_via_rsync(
                    remote_target=self.pc_target(),
                    remote_deriv=f"{self.profile['pc_project_root']}/derivatives",
                    local_deriv=local_deriv,
                    on_pc=True,
                    subject_id=sub_id,
                    progress_cb=progress_cb,
                    log_cb=log_cb,
                )

        if sub_id:
            rep = local_deriv / "reports" / f"sub-{sub_id}.html"
            subj_viewer = local_deriv / "surface" / f"sub-{sub_id}" / f"sub-{sub_id}_desc-3d_viewer.html"
            cohort_viewer = local_deriv / "reports" / "viewer.html"
            local_report_path = str(rep) if rep.is_file() else ""
            if subj_viewer.is_file():
                local_viewer_path = str(subj_viewer)
            elif cohort_viewer.is_file():
                local_viewer_path = str(cohort_viewer)
            else:
                local_viewer_path = ""
        else:
            guide = local_deriv / "reports" / "guide.html"
            cohort_viewer = local_deriv / "reports" / "viewer.html"
            local_report_path = str(guide) if guide.is_file() else ""
            local_viewer_path = str(cohort_viewer) if cohort_viewer.is_file() else ""

        self._emit_progress(progress_cb, "sync_done", 1.0, "Sync complete.")
        return {
            "synced_to_relay": synced_to_relay,
            "synced_to_local": True,
            "local_derivatives_dir": str(local_deriv),
            "local_report_path": local_report_path,
            "local_viewer_path": local_viewer_path,
        }
