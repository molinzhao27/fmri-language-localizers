#!/usr/bin/env python3
"""SSH / rsync orchestrator for fMRIPipeline (relay and direct modes).

Supports two transport modes defined in DatasetProfile:
- "relay": MBP -> Mac mini (relay_host) -> Processing PC (pc_host)
- "direct": MBP -> Processing PC (pc_direct_host / pc_host)

Security & safety guarantees:
- All SSH invocations use BatchMode=yes, ConnectTimeout=8, ServerAliveInterval=15.
- Every remote argument is quoted with shlex.quote (no unquoted shell interpolation).
- Subject IDs are strictly validated against ^[A-Za-z0-9]+$.
- An upload never changes or removes a scan that is already there: it only adds files, and a session that
  would differ is moved to rawdata_replaced/ first, after the caller passes overwrite_existing=True.
- participants.tsv and sub-*_sessions.tsv are updated via atomic upsert (never clobbered).
- Reviewed lesion masks are validated before upload, backed up, and SHA-256 verified.
- What a sync may change on this Mac is decided by code/sync_from_pc.sh alone, on every hop.

Steps that need the user's word fail with a code the app turns into a question, and are repeated with the
matching flag: CONFIRM_NEW_SESSION, EXISTING_DATA, OTHER_JOB_RUNNING, SUBJECT_RUNNING (sync only).
"""

from __future__ import annotations

import array
import base64
import codecs
import csv
import gzip
import hashlib
import json
import os
import re
import selectors
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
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
# Folder dates are left out: on the PC they must say when scans arrived there, for the "needs processing" mark.
UPLOAD_RSYNC = ("rsync", "-a", "--omit-dir-times", "-e", RSYNC_SSH_CMD)

FMRIPREP_SIF_NAME = "fmriprep-25.2.8.sif"
MRIQC_SIF_NAME = "mriqc-24.0.2.sif"
LESION_SIF_NAME = "nnunet-lesion.sif"

# Overall limit for one data transfer (one rsync, or one hop of a results sync).
TRANSFER_TIMEOUT_S = 3600.0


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


FINISHED_LABELS = {
    "DONE": "complete",
    "DONE_REVIEW": "complete (review failed checks)",
    "INCOMPLETE_QC": "complete (incomplete QC)",
}


def parse_pipeline_log_progress(log_text: str) -> dict[str, Any]:
    """Parse process_subject.sh '=== YYYY-MM-DD HH:MM:SS <step>' headers from log text.

    Runs are appended to one log, so progress restarts at each START header (or '1/7 ' in older logs).
    """
    step_index = 0
    step_total = 7
    step_label = ""
    last_timestamp = ""
    run_started = ""
    terminal_tag = ""

    for raw_line in log_text.splitlines():
        match = STEP_HEADER_RE.match(raw_line.strip())
        if not match:
            continue
        ts_str, text = match.group(1), match.group(2).strip()
        last_timestamp = ts_str.replace(" ", "T")
        num_match = STEP_NUM_RE.match(text)
        finished = next((tag for tag in FINISHED_LABELS if text.startswith(f"{tag}:")), "")
        if text.startswith("START "):
            step_index, step_label, terminal_tag = 0, "", ""
            run_started = last_timestamp
        elif num_match:
            raw_num = float(num_match.group(1))
            total = int(num_match.group(2))
            if raw_num == 1.0:
                run_started = last_timestamp
                terminal_tag = ""
            step_index = int(raw_num)
            step_total = total
            step_label = text
        elif text.startswith("Block GLS"):
            step_index = max(step_index, 5)
            step_label = f"5/{step_total} {text}"
        elif finished:
            step_index = step_total
            step_label = f"{step_total}/{step_total} {FINISHED_LABELS[finished]}"
            terminal_tag = finished
        elif text.startswith("FAILED"):
            if terminal_tag:
                # The run before this one had ended: this one failed before its first step.
                step_index, step_label = 0, ""
            terminal_tag = "FAILED"
            step_label = f"Failed at {step_label}" if step_label else text

    return {
        "step_index": step_index,
        "step_total": step_total,
        "step_label": step_label,
        "last_timestamp": last_timestamp,
        "run_started": run_started,
        "terminal_tag": terminal_tag,
    }


def _reconcile_subject_state(*, is_locked: bool, status_text: str, has_log: bool) -> str:
    """Reconcile the per-subject lock and sub-*_status into canonical SubjectStatus.state.

    process_subject.sh holds the lock for its whole run and the kernel drops it when the run dies, so the
    lock alone says RUNNING. The PID file does not: after a crash or reboot its number is reused.
    """
    status = status_text.strip().upper()
    if is_locked:
        return "RUNNING"
    if status == "RUNNING":
        return "FAILED"
    if status in FINISHED_LABELS or status == "FAILED":
        return status
    if not status and not has_log:
        return "NOT_STARTED"
    return "UNKNOWN"


# ---------------------------------------------------------------------------
# NIfTI header and lesion mask checks (stdlib only, same rules as code/lesion_seg.py)
# ---------------------------------------------------------------------------

_NIFTI_TYPES = {
    2: "B", 4: "h", 8: "i", 16: "f", 64: "d", 256: "b", 512: "H", 768: "I", 1024: "q", 1280: "Q",
}


def _nifti_header(raw: bytes) -> dict[str, Any]:
    """Byte order, shape, affine and data layout from the first 348 bytes of a NIfTI-1 file."""
    order = next((o for o in "<>" if len(raw) >= 348 and struct.unpack(o + "i", raw[:4])[0] == 348), "")
    if not order:
        raise ValueError("it is not a NIfTI-1 image")
    dims = struct.unpack(order + "8h", raw[40:56])
    if not 1 <= dims[0] <= 7:
        raise ValueError("its NIfTI header is damaged")
    pixdim = struct.unpack(order + "8f", raw[76:108])
    qform_code, sform_code = struct.unpack(order + "2h", raw[252:256])
    if sform_code > 0:
        affine = [struct.unpack(order + "4f", raw[280 + 16 * i : 296 + 16 * i]) for i in range(3)]
    elif qform_code > 0:
        b, c, d, qx, qy, qz = struct.unpack(order + "6f", raw[256:280])
        a = max(0.0, 1.0 - (b * b + c * c + d * d)) ** 0.5
        sx, sy, sz = pixdim[1], pixdim[2], pixdim[3] * (-1.0 if pixdim[0] < 0 else 1.0)
        affine = [
            ((a * a + b * b - c * c - d * d) * sx, 2 * (b * c - a * d) * sy, 2 * (b * d + a * c) * sz, qx),
            (2 * (b * c + a * d) * sx, (a * a + c * c - b * b - d * d) * sy, 2 * (c * d - a * b) * sz, qy),
            (2 * (b * d - a * c) * sx, 2 * (c * d + a * b) * sy, (a * a + d * d - b * b - c * c) * sz, qz),
        ]
    else:
        affine = [tuple(pixdim[i + 1] if i == j else 0.0 for j in range(4)) for i in range(3)]
    vox_offset, slope, inter = struct.unpack(order + "3f", raw[108:120])
    if slope == 0 or slope != slope:  # 0 or NaN: not scaled
        slope, inter = 1.0, 0.0
    return {
        "order": order,
        "shape": tuple(dims[1 : 1 + dims[0]]),
        "affine": affine,
        "datatype": struct.unpack(order + "h", raw[70:72])[0],
        "offset": int(vox_offset),
        "slope": slope,
        "inter": inter,
    }


def validate_reviewed_mask(mask: Path, t1w_header: bytes, t1w_name: str) -> None:
    """Require a complete, non-empty, binary 3D .nii.gz mask on the grid of the subject's raw T1w."""

    def bad(why: str) -> RelayError:
        return RelayError("INVALID_MASK", f"{mask.name} cannot be used as the reviewed lesion mask: {why}. Nothing was replaced.")

    try:
        with gzip.open(mask, "rb") as handle:
            data = handle.read()
    except (OSError, EOFError, zlib.error) as exc:
        raise bad(f"it is not a complete gzip-compressed .nii.gz file ({exc})") from exc
    try:
        head, t1w = _nifti_header(data[:348]), _nifti_header(t1w_header)
    except ValueError as exc:
        raise bad(str(exc)) from exc
    shape = head["shape"]
    if len(shape) != 3:
        raise bad(f"it is not a 3D image (shape {shape})")
    if shape != t1w["shape"][:3]:
        raise bad(f"its grid {shape} is not the grid of {t1w_name} {t1w['shape'][:3]}")
    # `not <=` also rejects NaN.
    if not all(abs(a - b) <= 1e-4 for ra, rb in zip(head["affine"], t1w["affine"]) for a, b in zip(ra, rb)):
        raise bad(f"its orientation or position differs from {t1w_name}")
    code = _NIFTI_TYPES.get(head["datatype"])
    if code is None:
        raise bad(f"its data type (NIfTI code {head['datatype']}) is not a plain number type")
    count = shape[0] * shape[1] * shape[2]
    voxels = array.array(code)
    body = data[head["offset"] : head["offset"] + count * voxels.itemsize]
    if len(body) != count * voxels.itemsize:
        raise bad("its image data is cut short")
    voxels.frombytes(body)
    if (head["order"] == "<") != (sys.byteorder == "little"):
        voxels.byteswap()
    values = {v * head["slope"] + head["inter"] for v in set(voxels)}
    if not values <= {0, 1}:
        raise bad("it has values other than 0 and 1")
    if 1 not in values:
        raise bad("it is empty")


# ---------------------------------------------------------------------------
# Remote Python scripts (stdlib only, arguments passed safely via argv / stdin)
# ---------------------------------------------------------------------------

# process_subject.sh holds this lock for its whole run. Opened read-only: only the lock is tested.
REMOTE_LOCK_SNIPPET = r"""
import errno, fcntl, json, os, re, sys
from pathlib import Path

def locked(path):
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except OSError as exc:
        if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
            return True
        raise
    finally:
        os.close(fd)
"""

REMOTE_RUNNING_SCRIPT = REMOTE_LOCK_SNIPPET + r"""
logs = Path(sys.argv[1]) / "logs"
print(json.dumps(sorted(p.name[4:-len("_pipeline.lock")] for p in logs.glob("sub-*_pipeline.lock") if locked(p))))
"""

# Compare staged files (path below the project root -> [size, sha256]) with what is already there.
REMOTE_COMPARE_SCRIPT = r"""
import gzip, hashlib, json, re, sys, zlib
from pathlib import Path

root, sub, ses = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
staged = json.loads(sys.stdin.read())

def digest(path, opener=open):
    h = hashlib.sha256()
    with opener(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

identical, missing, changed, extra, partial = [], [], {}, [], []
for rel, (size, sha) in staged.items():
    p = root / rel
    if not p.exists() and not p.is_symlink():
        missing.append(rel)
    elif p.is_file() and p.stat().st_size == size and digest(p) == sha:
        identical.append(rel)
    else:
        # A gzip header holds a date, so the same scan can have different bytes. Return its content hash.
        changed[rel] = ""
        if rel.endswith(".gz"):
            try:
                changed[rel] = digest(p, gzip.open)
            except (OSError, EOFError, zlib.error):
                pass

raw = root / "rawdata"
for folder in (raw / sub / ses, raw / "sourcedata" / sub / ses):
    if not folder.is_dir():
        continue
    for p in sorted(folder.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_dir() and not p.is_symlink() or rel in staged or p.name == ".DS_Store":
            continue
        # .NAME.xxxxxx is what rsync leaves behind when an upload of NAME is cut off.
        temp = re.match(r"^\.(.+)\.[A-Za-z0-9]+$", p.name)
        if temp and p.with_name(temp.group(1)).relative_to(root).as_posix() in staged:
            partial.append(rel)
        else:
            extra.append(rel)

sub_dir = raw / sub
sessions = sorted(d.name for d in sub_dir.glob("ses-*") if any(f.is_file() for f in d.rglob("*")))
if any((sub_dir / d).is_dir() for d in ("anat", "func", "fmap", "dwi")):
    sessions.append("scans without a session label")
results = [t for t in ("fmriprep", "firstlevel", "rest", "surface", "validation", "lesion", "mriqc")
           if (root / "derivatives" / t / sub).is_dir()]
print(json.dumps({"sessions": sessions, "results": results, "identical": identical, "missing": missing,
                  "changed": changed, "extra": extra, "partial": partial}))
""".strip()

# Keep earlier files in a timestamped folder below the project root: "move" and "copy" list paths below it.
# "drop_rows" lists [table, key column, key] of rows to take out. Moving comes last: until then a retry still
# sees the old files, and does the rest too.
REMOTE_SET_ASIDE_SCRIPT = r"""
import csv, json, os, shutil, sys
from pathlib import Path

root = Path(sys.argv[1])
job = json.loads(sys.stdin.read())
aside = root / job["into"]
done = []

def drop_row(table, key, value):
    if not table.is_file():
        return
    # surrogateescape writes back bytes that are not UTF-8 exactly as they were.
    text = {"encoding": "utf-8", "errors": "surrogateescape", "newline": ""}
    with table.open(**text) as f:
        rows = list(csv.reader(f, delimiter="\t"))
    if not rows or key not in rows[0]:
        return
    col = rows[0].index(key)
    kept = rows[:1] + [r for r in rows[1:] if r[col:col + 1] != [value]]
    if len(kept) < len(rows):
        temp = table.with_name(f".{table.name}.tmp-{os.getpid()}")
        with temp.open("w", **text) as f:
            csv.writer(f, delimiter="\t", lineterminator="\n").writerows(kept)
        os.replace(temp, table)

def keep(rel, how):
    src, dst = root / rel, aside / rel
    if not src.exists():
        return
    if dst.exists():
        sys.exit(f"{dst} already exists")
    dst.parent.mkdir(parents=True, exist_ok=True)
    how(src, dst)
    done.append(rel)

for rel in job.get("copy", []):
    keep(rel, shutil.copy2)
for rel, key, value in job.get("drop_rows", []):
    drop_row(root / rel, key, value)
for rel in job.get("move", []):
    keep(rel, os.rename)
for rel in job.get("remove_partial", []):
    (root / rel).unlink()
print(json.dumps({"folder": str(aside) if done else "", "files": done}))
""".strip()

# Header of the T1w the pipeline uses as its reference (first in sorted order, as in lesion_seg.default_t1w).
REMOTE_T1W_HEADER_SCRIPT = r"""
import base64, gzip, json, sys
from pathlib import Path

raw = Path(sys.argv[1]) / "rawdata"
anat = sorted((raw / sys.argv[2]).glob("**/anat/*_T1w.nii.gz"))
if not anat:
    print(json.dumps({"path": "", "header": ""}))
else:
    with gzip.open(anat[0], "rb") as f:
        print(json.dumps({"path": anat[0].relative_to(raw).as_posix(),
                          "header": base64.b64encode(f.read(348)).decode()}))
""".strip()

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
    # surrogateescape writes back bytes that are not UTF-8 exactly as they were.
    with target.open("r", encoding="utf-8", errors="surrogateescape", newline="") as f:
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
        if k not in row_map:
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
    with os.fdopen(fd, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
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

script = relay_code / "sync_from_pc.sh"
print(json.dumps({
    "hostname": socket.gethostname(),
    "disk_free_gb": disk_free_gb,
    "root_exists": relay_root.is_dir(),
    "sync_script_exists": script.is_file(),
    "sync_script_current": script.is_file() and "sync_backups" in script.read_text(errors="replace"),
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

REMOTE_INSPECT_SUBJECTS_SCRIPT = REMOTE_LOCK_SNIPPET + r"""
import csv, datetime

project_root = Path(sys.argv[1])
target_sub = sys.argv[2] if len(sys.argv) > 2 else ""
rawdata = project_root / "rawdata"
logs = project_root / "logs"
deriv = project_root / "derivatives"

part_info = {}
part_tsv = rawdata / "participants.tsv"
if part_tsv.is_file():
    try:
        with part_tsv.open("r", encoding="utf-8", errors="replace", newline="") as f:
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

records = []
for sid in subject_ids:
    sub_dir = rawdata / f"sub-{sid}"
    sessions = []
    session_info = []
    if sub_dir.is_dir():
        for d in sorted(sub_dir.iterdir()):
            if not d.is_dir() or not d.name.startswith("ses-"):
                continue
            sessions.append(d.name[4:])
            # Folder dates move when files are added or the session is replaced. Local time, like the log.
            changed = max(f.stat().st_mtime for f in [d] + [c for c in d.iterdir() if c.is_dir()])
            session_info.append({
                "id": d.name[4:],
                "has_bold": any(d.glob("func/*_bold.nii.gz")),
                "changed": datetime.datetime.fromtimestamp(changed).isoformat(timespec="seconds"),
            })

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

    is_locked = locked(lock_path)

    # Sessions the last run planned; None when there is no readable plan.
    planned_sessions = None
    try:
        plan = json.loads((logs / f"sub-{sid}_plan.json").read_text(encoding="utf-8"))
        planned_sessions = sorted({b.get("session") or "" for b in plan["passes"]})
    except (OSError, ValueError, KeyError, TypeError):
        pass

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
        "session_info": session_info,
        "planned_sessions": planned_sessions,
        "response_hand": response_hand,
        "note": note,
        "status_text": status_text,
        "pid": pid,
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

REMOTE_STOP_JOB_SCRIPT = REMOTE_LOCK_SNIPPET + r"""
import signal, subprocess

project_root = Path(sys.argv[1])
sub_id = sys.argv[2]
pid_path = project_root / "logs" / f"sub-{sub_id}_pipeline.pid"

if not locked(project_root / "logs" / f"sub-{sub_id}_pipeline.lock"):
    print(json.dumps({"stopped": False, "pid": None, "message": f"sub-{sub_id} is not running"}))
    sys.exit(0)

def refuse(pid, why):
    print(json.dumps({"stopped": False, "pid": pid, "message": f"sub-{sub_id} is running, but {why}. Nothing was stopped."}))
    sys.exit(1)

raw_pid = pid_path.read_text(encoding="utf-8", errors="replace").strip() if pid_path.is_file() else ""
if not raw_pid.isdigit():
    refuse(None, "its PID file is missing or unreadable")
pid = int(raw_pid)

words = []
try:
    words = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", errors="replace").split("\0")
except OSError:
    try:
        words = subprocess.run(["ps", "-ww", "-p", str(pid), "-o", "args="],
                               capture_output=True, text=True, timeout=5).stdout.split()
    except OSError:
        pass
# The number may belong to another program by now, so its command must name both the script and this subject.
if not (any("process_subject" in w for w in words) and sub_id in words):
    refuse(pid, f"process {pid} is not its process_subject.sh")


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


def _sync_script() -> Path:
    """sync_from_pc.sh, packaged beside the engine in the app or in this repository."""
    here = Path(__file__).resolve()
    for candidate in (here.parent / "sync_from_pc.sh", here.parents[2] / "code" / "sync_from_pc.sh"):
        if candidate.is_file():
            return candidate
    raise RelayError("CONFIG_ERROR", "sync_from_pc.sh was not found next to the engine or in code/")


def _count(n: int, noun: str = "file") -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _preview(paths: list[str], limit: int = 12) -> str:
    more = [f"... and {len(paths) - limit} more"] if len(paths) > limit else []
    return "\n".join(f"  {p}" for p in [*paths[:limit], *more])


class RelayClient:
    """Orchestrates SSH/rsync operations between MBP, optional Mac mini relay, and PC."""

    def __init__(self, profile: dict[str, Any], runner: RunnerFn | None = None) -> None:
        self.profile = dict(profile)
        self._runner: RunnerFn = runner or default_runner
        mode = self.profile.get("transport_mode", "relay")
        if mode not in ("relay", "direct"):
            raise RelayError("CONFIG_ERROR", f"Unsupported transport_mode: {mode!r}")
        self.transport_mode = mode
        remote_paths = ["pc_project_root", "pc_software_root", "pc_code_dir"]
        if self.is_relay:
            remote_paths += ["relay_root", "relay_code_dir"]
        for key in remote_paths:
            # Remote paths are quoted, so "~" would become a folder with that name.
            if not str(self.profile.get(key) or "").startswith("/"):
                raise RelayError("CONFIG_ERROR", f"Profile setting {key} must be a full path starting with '/': {self.profile.get(key)!r}")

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
        timeout: float = TRANSFER_TIMEOUT_S,
        line_cb: LogCb | None = None,
    ) -> CommandResult:
        res = self._runner([*UPLOAD_RSYNC, *rsync_args], timeout=timeout, line_cb=line_cb)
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
        timeout: float = TRANSFER_TIMEOUT_S,
        line_cb: LogCb | None = None,
    ) -> CommandResult:
        remote_cmd = shlex.join([*UPLOAD_RSYNC, *rsync_args])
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
                elif not info.get("sync_script_current", True):
                    sync_script_exists = False
                    detail = f"sync_from_pc.sh at {self.profile['relay_code_dir']} is an older version. Update the repository there ({detail})"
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

    def _run_python(self, on_pc: bool, script: str, args: list[str], payload: Any = None, timeout: float = 60.0) -> Any:
        """Run a remote script on the PC or the relay and return the JSON it prints."""
        run = self._run_python_on_pc if on_pc else self._run_python_on_relay
        res = run(script, args, input_text=None if payload is None else json.dumps(payload), timeout=timeout)
        try:
            return json.loads(res.stdout)
        except json.JSONDecodeError as exc:
            raise RelayError("REMOTE_ERROR", "Could not read the reply of a remote script", res.stdout[:1000]) from exc

    def _machines(self) -> list[tuple[str, bool, str]]:
        """(name, on_pc, project root) of every machine an upload passes through, in order."""
        relay = [("Mac mini", False, self.profile["relay_root"])] if self.is_relay else []
        return [*relay, ("PC", True, self.profile["pc_project_root"])]

    def running_subjects(self) -> list[str]:
        """IDs whose process_subject.sh holds its lock on the PC now."""
        return self._run_python(True, REMOTE_RUNNING_SCRIPT, [self.profile["pc_project_root"]], timeout=30.0)

    def _require_idle(self, sub_id: str, why: str) -> None:
        if sub_id in self.running_subjects():
            raise RelayError("SUBJECT_RUNNING", f"sub-{sub_id} is being processed. {why}")

    def _compare_staged(
        self, staging_dir: Path, staged: dict[str, list[Any]], sub: str, ses: str, *, on_pc: bool, root: str
    ) -> dict[str, Any]:
        """How the staged files relate to what one machine already has for this session."""
        found = self._run_python(on_pc, REMOTE_COMPARE_SCRIPT, [root, sub, ses], staged, timeout=900.0)
        changed = []
        for rel, content_sha in found["changed"].items():
            digest = hashlib.sha256()
            if content_sha:
                with gzip.open(staging_dir / rel, "rb") as handle:
                    for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                        digest.update(chunk)
            (found["identical"] if content_sha and digest.hexdigest() == content_sha else changed).append(rel)
        found["changed"] = changed
        return found

    def _check_remote_plan(self, bundle: dict[str, Any], ses: str, *, only_session: bool, has_mask: bool) -> None:
        """The PC must plan the uploaded session exactly as it was staged, or no job may start."""

        def shape(passes: list[dict[str, Any]]) -> list[str]:
            return sorted(
                f"{'rest' if p.get('rest') else 'task'} {p.get('correction')}"
                + (f" anatomy={p.get('anatomy')}" if only_session else "")
                + f" fieldmaps={sorted(p.get('fieldmaps') or [])} bold={sorted(p.get('bold') or [])}"
                for p in passes
                if (p.get("session") or "") == ses
            )

        uploaded = "The files are uploaded, but do not start a job until this is understood."
        try:
            remote = self.remote_plan(bundle["subject_id"])
        except RelayError as exc:
            raise RelayError(
                "PLAN_MISMATCH", f"The PC cannot plan the processing of sub-{bundle['subject_id']}. {uploaded}", exc.detail or exc.message
            ) from exc
        want, got = shape(bundle["preflight"]["passes"]), shape(remote["passes"])
        problems = [f"only in the staged plan: {p}" for p in want if p not in got]
        problems += [f"only in the PC's plan: {p}" for p in got if p not in want]
        if has_mask and remote.get("lesion_source") != "reviewed":
            problems.append(f"the PC would use lesion mask '{remote.get('lesion_source')}', not the reviewed one")
        if problems:
            raise RelayError(
                "PLAN_MISMATCH",
                f"The PC would not process sub-{bundle['subject_id']} ses-{ses} as it was staged. {uploaded}",
                "\n".join(problems),
            )

    def _staged_mask_t1w(self, staging_dir: Path, sub: str) -> tuple[bytes, str]:
        """Header and name of the raw T1w the PC will use as reference once this upload is there."""
        raw = staging_dir / "rawdata"
        candidates: dict[PurePosixPath, bytes] = {}
        for t1w in sorted((raw / sub).glob("**/anat/*_T1w.nii.gz"))[:1]:
            with gzip.open(t1w, "rb") as handle:
                candidates[PurePosixPath(t1w.relative_to(raw).as_posix())] = handle.read(348)
        there = self._run_python(True, REMOTE_T1W_HEADER_SCRIPT, [self.profile["pc_project_root"], sub])
        if there["path"]:
            candidates.setdefault(PurePosixPath(there["path"]), base64.b64decode(there["header"]))
        if not candidates:
            raise RelayError("INVALID_MASK", f"There is no T1w scan of {sub} to check the lesion mask against.")
        first = min(candidates)
        return candidates[first], first.name

    def push_staged(
        self,
        bundle: dict[str, Any],
        progress_cb: ProgressCb | None = None,
        log_cb: LogCb | None = None,
        *,
        confirm_new_session: bool = False,
        overwrite_existing: bool = False,
    ) -> dict[str, Any]:
        sub_id = validate_subject_id(bundle.get("subject_id", ""))
        ses_id = str(bundle.get("session_id") or "").strip()
        ses_id = ses_id[4:] if ses_id.startswith("ses-") else ses_id
        if not SUBJECT_ID_RE.match(ses_id):
            raise RelayError("VALIDATION_ERROR", f"Invalid session_id '{ses_id}'")
        bundle = {**bundle, "subject_id": sub_id, "session_id": ses_id}
        sub, ses = f"sub-{sub_id}", f"ses-{ses_id}"
        staging_dir_raw = bundle.get("staging_dir", "")
        if not staging_dir_raw:
            raise RelayError("VALIDATION_ERROR", "bundle.staging_dir is required")
        staging_dir = Path(staging_dir_raw).expanduser()
        local_rawdata = staging_dir / "rawdata"
        if not (local_rawdata / sub / ses).is_dir():
            raise RelayError("NOT_FOUND", f"Staged session not found: {local_rawdata / sub / ses}")
        preflight = bundle.get("preflight") or {}
        if not preflight.get("ok") or not preflight.get("passes"):
            why = "; ".join(preflight.get("errors") or ["it has no plan"])
            raise RelayError("VALIDATION_ERROR", f"The staged session did not pass its preflight check: {why}")

        # The staging folder is laid out like the project root on the relay and the PC.
        trees = [t for t in (f"rawdata/{sub}/{ses}", f"rawdata/sourcedata/{sub}/{ses}") if (staging_dir / t).is_dir()]
        paths = [f for t in trees for f in sorted((staging_dir / t).rglob("*")) if f.is_file() and f.name != ".DS_Store"]
        mask_rel = f"derivatives/lesion/{sub}/anat/{sub}_space-T1w_desc-reviewed_mask.nii.gz"
        has_mask = bool((bundle.get("lesion_mask_staged") or "").strip())
        if has_mask:
            if not (staging_dir / mask_rel).is_file():
                raise RelayError("NOT_FOUND", f"Staged lesion mask not found: {staging_dir / mask_rel}")
            paths.append(staging_dir / mask_rel)
        self._emit_progress(progress_cb, "push_check", 0.02, f"Checking what is already stored for {sub}...")
        self._require_idle(sub_id, "Wait for the run to finish, or stop it, before uploading scans.")
        staged = {f.relative_to(staging_dir).as_posix(): [f.stat().st_size, _local_sha256(f)] for f in paths}
        expected_sha = (bundle.get("lesion_mask_sha256") or "").strip()
        if has_mask:
            if expected_sha and expected_sha != staged[mask_rel][1]:
                raise RelayError("CHECKSUM_ERROR", "The staged lesion mask changed since it was staged")
            validate_reviewed_mask(staging_dir / mask_rel, *self._staged_mask_t1w(staging_dir, sub))

        # Compare with every machine before writing to any of them.
        found = {
            name: self._compare_staged(staging_dir, staged, sub, ses, on_pc=on_pc, root=root)
            for name, on_pc, root in self._machines()
        }
        sessions = sorted({x for f in found.values() for x in f["sessions"]})
        others = [x for x in sessions if x != ses]
        conflicts = {name: f for name, f in found.items() if f["changed"] or f["extra"]}
        if conflicts:
            kind = "replace"
            n_changed = max(len(f["changed"]) for f in conflicts.values())
            n_extra = max(len(f["extra"]) for f in conflicts.values())
            has_lesion = not others and any("lesion" in f["results"] for f in found.values())
            goes = f"the stored session and all lesion masks of {sub}" if has_lesion else "the stored session"
            if not overwrite_existing:
                raise RelayError(
                    "EXISTING_DATA",
                    f"{sub} already has {ses}, and it is not the same data: of the stored files, {_count(n_changed)} would "
                    f"change and {_count(n_extra)} would be left behind by the {len(staged)} staged ones. Check that this is "
                    f"the same participant and session. Replacing moves {goes} to rawdata_replaced/ first.",
                    "\n".join(
                        f"{name}: {label}\n{_preview(f[key])}"
                        for name, f in conflicts.items()
                        for key, label in (("changed", "would change"), ("extra", "would be left behind"))
                        if f[key]
                    ),
                )
        elif ses in sessions:
            kind = "resume"
        elif others or any(f["results"] for f in found.values()):
            kind = "new_session"
            if not confirm_new_session:
                has = f"already has {', '.join(others)}" if others else "has no scans stored, but results from earlier ones"
                raise RelayError(
                    "CONFIRM_NEW_SESSION",
                    f"{sub} {has}. {ses} ({_count(len(staged))}) would be added as a new session of the same "
                    "participant. Check that this is the same person.",
                )
        else:
            kind = "new_subject"

        replaced_dirs: list[str] = []
        stamp = time.strftime("%Y%m%d-%H%M%S")
        tables = ["rawdata/participants.tsv", f"rawdata/{sub}/{sub}_sessions.tsv"]
        for name, on_pc, root in self._machines():
            job: dict[str, Any] = {"into": f"rawdata_replaced/{stamp}", "remove_partial": found[name]["partial"]}
            if kind == "replace":
                # The old session goes as a whole, so files of two people can never end up side by side. Its rows go
                # on every machine now, or they would fill gaps in the new ones if this upload is cut off and resumed.
                job["copy"] = tables
                job["drop_rows"] = [[tables[1], "session_id", ses]]
                job["move"] = [mask_rel] if mask_rel in found[name]["changed"] else []
                if not others:
                    job["drop_rows"].append([tables[0], "participant_id", sub])
                    job["move"] = [f"derivatives/lesion/{sub}"]
                if name in conflicts:
                    job["move"] += [f"rawdata/{sub}/{ses}", f"rawdata/sourcedata/{sub}/{ses}"]
            elif not found[name]["partial"]:
                continue
            aside = self._run_python(on_pc, REMOTE_SET_ASIDE_SCRIPT, [root], job, timeout=120.0)
            for rel in found[name]["partial"]:
                self._emit_log(log_cb, f"{name}: removed {rel}, left by an interrupted upload")
            if aside["folder"]:
                replaced_dirs.append(f"{name}: {aside['folder']}")
                self._emit_log(log_cb, f"{name}: what was stored is kept in {aside['folder']}: {', '.join(aside['files'])}")

        part_payload = self._build_participants_payload(local_rawdata, bundle, sub_id)
        ses_payload = self._build_sessions_payload(local_rawdata, bundle, sub_id)
        has_root_meta = any(local_rawdata.glob("*.json")) or (local_rawdata / ".bidsignore").is_file()
        for hop, (name, on_pc, root) in enumerate(self._machines()):
            stage = "push_pc" if on_pc else "push_relay"
            base, span = (0.05, 0.42) if not on_pc else (0.50, 0.40) if hop else (0.05, 0.85)
            dest = self.pc_target() if on_pc else self.relay_target()
            # The second hop runs on the relay and sends what the first one put there.
            copy = self._run_relay_to_pc_rsync if hop else self._run_local_rsync
            source = self.profile["relay_root"] if hop else str(staging_dir)

            self._emit_progress(progress_cb, stage, base, f"Preparing {name} folders for {sub}...")
            sw_root = self.profile["pc_software_root"] if on_pc else root
            self._run_python(on_pc, REMOTE_ENSURE_RAWDATA_SCRIPT, [root, sw_root, sub_id, "1" if on_pc else "0"], timeout=30.0)
            # Everything already there was found identical, so --ignore-existing never leaves an old file in place.
            if has_root_meta:
                copy(
                    ["--ignore-existing", "--include=/*.json", "--include=/.bidsignore", "--exclude=*",
                     f"{source}/rawdata/", _remote_rsync_spec(dest, f"{root}/rawdata/")],
                    line_cb=log_cb,
                )
            for i, tree in enumerate(trees):
                self._emit_progress(progress_cb, stage, base + span * (0.1 + 0.4 * i), f"Uploading {tree} to {name}...")
                copy(
                    ["--ignore-existing", "--exclude=.DS_Store", f"{source}/{tree}/", _remote_rsync_spec(dest, f"{root}/{tree}/")],
                    line_cb=log_cb,
                )
            if has_mask:
                run = self.run_on_pc if on_pc else self.run_on_relay
                run(f"mkdir -p {shlex.quote(os.path.dirname(f'{root}/{mask_rel}'))}", timeout=30.0)
                copy(["--ignore-existing", f"{source}/{mask_rel}", _remote_rsync_spec(dest, f"{root}/{mask_rel}")], line_cb=log_cb)
            self._emit_progress(progress_cb, stage, base + span, f"Merging participants.tsv and sessions.tsv on {name}...")
            self._merge_remote_tsv(on_pc=on_pc, target_path=f"{root}/rawdata/participants.tsv", payload=part_payload)
            if ses_payload is not None:
                self._merge_remote_tsv(on_pc=on_pc, target_path=f"{root}/rawdata/{sub}/{sub}_sessions.tsv", payload=ses_payload)

        self._emit_progress(progress_cb, "push_verify", 0.93, "Checking the uploaded files and the PC's plan...")
        pc_root = self.profile["pc_project_root"]
        after = self._compare_staged(staging_dir, staged, sub, ses, on_pc=True, root=pc_root)
        wrong = [f"{key}: {rel}" for key in ("missing", "changed", "extra") for rel in after[key]]
        if wrong:
            raise RelayError("UPLOAD_MISMATCH", f"{_count(len(wrong))} on the PC differ from the staged ones after the upload.", _preview(wrong))
        self._check_remote_plan(bundle, ses_id, only_session=not others, has_mask=has_mask)

        self._emit_progress(progress_cb, "push_done", 1.0, f"Uploaded {sub} to the PC.")
        return {
            "uploaded_to_relay": self.is_relay,
            "uploaded_to_pc": True,
            "remote_rawdata_path": f"{pc_root}/rawdata/{sub}",
            "lesion_uploaded": has_mask,
            "upload_kind": kind,
            "replaced_dirs": replaced_dirs,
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
            status_text=raw.get("status_text", ""),
            has_log=bool(raw.get("has_log")),
        )
        step_index = progress["step_index"]
        step_total = progress["step_total"]
        step_label = progress["step_label"]
        if state in FINISHED_LABELS and step_index < step_total:
            step_index = step_total
            step_label = step_label or f"{step_total}/{step_total} {FINISHED_LABELS[state]}"
        elif state == "NOT_STARTED":
            step_index = 0
            step_label = ""
        elif state == "RUNNING" and (progress["terminal_tag"] or not step_label):
            # The last header is an earlier run's: this one has not logged a step yet.
            step_index, step_label = 0, "Starting"
        elif state == "FAILED" and progress["terminal_tag"] != "FAILED":
            # Killed or rebooted: the script never got to write FAILED.
            if progress["terminal_tag"] or not step_label:
                step_index, step_label = 0, "Stopped before its first step"
            else:
                step_label = f"Stopped at {step_label}"

        # Scans the last run has not seen: not in its plan, or stored or replaced after it started.
        planned = raw.get("planned_sessions")
        run_started = progress["run_started"]
        unprocessed = [
            info["id"]
            for info in (raw.get("session_info") or [] if state != "NOT_STARTED" else [])
            if (planned is not None and info["has_bold"] and info["id"] not in planned)
            or (run_started and info["changed"] > run_started)
        ]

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
            "unprocessed_sessions": unprocessed,
            "pid": raw.get("pid") if state == "RUNNING" else None,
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
        allow_concurrent: bool = False,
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

        others = [s for s in self.running_subjects() if s != sub_id]
        if others and not allow_concurrent:
            names = ", ".join(f"sub-{s}" for s in others)
            raise RelayError(
                "OTHER_JOB_RUNNING",
                f"{names} is still being processed. Starting sub-{sub_id} now runs both at once, each set up to use "
                f"{mem_mb / 1000:.0f} GB of memory and {threads} threads.",
            )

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

        # Check everything first: the mask in place may be hours of hand editing.
        sub = f"sub-{sub_id}"
        pc_root = self.profile["pc_project_root"]
        self._emit_progress(progress_cb, "lesion_check", 0.05, f"Checking {src_mask.name} against the T1w of {sub}...")
        self._require_idle(sub_id, "Its results would mix two lesion masks. Upload the mask when the run has finished.")
        t1w = self._run_python(True, REMOTE_T1W_HEADER_SCRIPT, [pc_root, sub])
        if not t1w["path"]:
            raise RelayError("NOT_FOUND", f"There is no T1w scan of {sub} on the PC to check the mask against.")
        validate_reviewed_mask(src_mask, base64.b64decode(t1w["header"]), PurePosixPath(t1w["path"]).name)
        local_sha = _local_sha256(src_mask)

        mask_filename = f"{sub}_space-T1w_desc-reviewed_mask.nii.gz"
        rel = f"lesion/{sub}/anat/{mask_filename}"
        into = f"lesion_replaced/{time.strftime('%Y%m%d-%H%M%S')}"
        backups: list[str] = []
        local_deriv = Path(self.profile["local_derivatives_dir"]).expanduser()
        local_dest = local_deriv / rel
        if local_dest.is_file() and _local_sha256(local_dest) != local_sha:
            kept = local_deriv.parent / into / "derivatives" / rel
            _atomic_copy_file(local_dest, kept)
            backups.append(f"This Mac: {kept}")
        self._emit_progress(progress_cb, "lesion_local", 0.25, f"Copying reviewed mask to {local_dest}...")
        _atomic_copy_file(src_mask, local_dest)

        relay_lesion_path = ""
        pc_lesion_path = f"{pc_root}/derivatives/{rel}"
        for hop, (name, on_pc, root) in enumerate(self._machines()):
            path = f"{root}/derivatives/{rel}"
            there = self._remote_sha256_map([path], on_pc=on_pc).get(path, "")
            if there and there != local_sha:
                job = {"into": into, "copy": [f"derivatives/{rel}"]}
                backups.append(f"{name}: {self._run_python(on_pc, REMOTE_SET_ASIDE_SCRIPT, [root], job)['folder']}")
            self._emit_progress(progress_cb, "lesion_pc" if on_pc else "lesion_relay", 0.65 if on_pc else 0.45, f"Uploading reviewed lesion mask to {name}...")
            run = self.run_on_pc if on_pc else self.run_on_relay
            run(f"mkdir -p {shlex.quote(os.path.dirname(path))}", timeout=30.0)
            copy = self._run_relay_to_pc_rsync if hop else self._run_local_rsync
            target = self.pc_target() if on_pc else self.relay_target()
            copy([relay_lesion_path if hop else str(local_dest), _remote_rsync_spec(target, path)], line_cb=log_cb)
            if not on_pc:
                relay_lesion_path = path
        for line in backups:
            self._emit_log(log_cb, f"Earlier reviewed mask kept in {line}")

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
        warnings: list[str] = []
        if not metrics_updated:
            detail = (metrics_res.stderr or metrics_res.stdout).strip()
            warnings.append(
                f"The mask is uploaded, but its volume and QC image could not be refreshed (exit {metrics_res.returncode}), "
                "so the ones shown still describe the previous mask." + (f" {detail.splitlines()[-1]}" if detail else "")
            )
            self._emit_log(log_cb, f"Warning: lesion_seg.py metrics returned exit {metrics_res.returncode}: {detail}")

        self._emit_progress(progress_cb, "lesion_done", 1.0, "Reviewed lesion mask uploaded and verified.")
        return {
            "subject_id": sub_id,
            "sha256": local_sha,
            "remote_path": pc_lesion_path,
            "relay_path": relay_lesion_path,
            "metrics_updated": metrics_updated,
            "warnings": warnings,
            "backups": backups,
        }

    # ------------------------------------------------------------------
    # 10. sync_results
    # ------------------------------------------------------------------
    def _sync_report(self, res: CommandResult, where: str, report: dict[str, Any]) -> None:
        """Fail on a failed sync_from_pc.sh, or report what it kept, replaced and warned about on this machine."""
        if res.returncode != 0:
            errors = [line for line in (res.stderr + "\n" + res.stdout).splitlines() if line.startswith("ERROR")]
            why = errors[0] if errors else f"sync_from_pc.sh failed (exit {res.returncode})"
            raise RelayError("RSYNC_ERROR", f"{where}: {why}", (res.stderr or res.stdout).strip())
        for line in dict.fromkeys(res.stdout.splitlines()):
            if line.startswith("WARNING: "):
                report["warnings"].append(f"{where}: {line[9:]}")
        totals = re.search(r"^Totals: \d+ new, (\d+) replaced, (\d+) kept", res.stdout, re.M)
        replaced, kept = (int(totals[1]), int(totals[2])) if totals else (0, 0)
        backup = re.search(r"^Backup folder: (.+)$", res.stdout, re.M)
        report["machines"].append(
            {"machine": where, "replaced": replaced, "kept_newer": kept, "backup_dir": backup[1] if backup else ""}
        )

    def sync_results(
        self,
        subject_id: str = "",
        progress_cb: ProgressCb | None = None,
        log_cb: LogCb | None = None,
        *,
        allow_running: bool = False,
    ) -> dict[str, Any]:
        sub_id = validate_subject_id(subject_id) if subject_id else ""
        local_deriv = Path(self.profile["local_derivatives_dir"]).expanduser()
        busy = [s for s in self.running_subjects() if sub_id in ("", s)]
        if busy and not allow_running:
            raise RelayError(
                "SUBJECT_RUNNING",
                f"{', '.join(f'sub-{s}' for s in busy)} is being processed, so its results are being rewritten. "
                "Syncing now can copy tables and maps from two different runs.",
            )
        local_deriv.mkdir(parents=True, exist_ok=True)
        report: dict[str, Any] = {"warnings": [], "machines": []}
        script_args = ["--no-delete", *([sub_id] if sub_id else [])]
        env = {
            "PC_HOST": self.profile.get("pc_direct_host") or self.profile.get("pc_host", ""),
            "PC_USER": self.profile.get("pc_user", ""),
            "PC_DERIV": f"{self.profile['pc_project_root']}/derivatives",
        }

        if self.is_relay:
            # Step 1: Mac mini pulls from PC. An older copy of the script there would overwrite newer files.
            self._emit_progress(progress_cb, "sync_relay", 0.10, "Syncing derivatives from PC to Mac mini relay...")
            script = shlex.quote(f"{self.profile['relay_code_dir']}/sync_from_pc.sh")
            outdated = (
                f"ERROR: {self.profile['relay_code_dir']}/sync_from_pc.sh on the Mac mini is missing or an older version "
                "that can overwrite newer files. Update the repository there."
            )
            env.update(PC_HOST=self.profile["pc_host"], LOCAL_PROJECT=self.profile["relay_root"])
            settings = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items() if v)
            res = self.run_on_relay(
                f"grep -qs sync_backups {script} || {{ echo {shlex.quote(outdated)} >&2; exit 4; }}; "
                f"{settings} {script} {shlex.join(script_args)}",
                timeout=TRANSFER_TIMEOUT_S,
                line_cb=log_cb,
                check=False,
            )
            self._sync_report(res, "Mac mini", report)
            if kept := report["machines"][0]["kept_newer"]:
                report["warnings"].append(
                    f"Mac mini: kept what is newer there than on the PC ({_count(kept)}). This Mac syncs from the Mac mini, "
                    "so it does not get the PC's version."
                )
            # Step 2 pulls from the Mac mini, which now holds the PC's derivatives.
            env = {
                "PC_HOST": self.relay_target(),
                "PC_USER": "",
                "PC_DERIV": f"{self.profile['relay_root']}/derivatives",
                "SOURCE_NAME": "the Mac mini",
            }

        self._emit_progress(progress_cb, "sync_local", 0.52, "Syncing derivatives to this Mac...")
        # Use the same ssh settings as every other call here, also for hosts given as an IP address.
        env.update(LOCAL_PROJECT=str(local_deriv.parent), LOCAL_DERIV=str(local_deriv), SSH_USE_CONFIG="1")
        res = self._runner(["/bin/bash", str(_sync_script()), *script_args], timeout=TRANSFER_TIMEOUT_S, line_cb=log_cb, env=env)
        self._sync_report(res, "This Mac", report)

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
            "synced_to_relay": self.is_relay,
            "synced_to_local": True,
            **report,
            "local_derivatives_dir": str(local_deriv),
            "local_report_path": local_report_path,
            "local_viewer_path": local_viewer_path,
        }
