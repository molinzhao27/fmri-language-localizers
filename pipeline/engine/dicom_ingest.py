"""DICOM / Stim-PC and pre-BIDS ingestion, validation, staging, and preflight engine.

Pure Python standard library only. Strictly follows `pipeline/docs/engine_contract.md`
and mirrors the BIDS/SDC rules enforced by `code/preprocess.py`.
"""

from __future__ import annotations

import copy
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
import zlib
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any, Callable, Iterable, Iterator

if __package__:
    from . import bids_schema
else:
    import bids_schema  # type: ignore[no-redef]

ProgressCallback = Callable[[str, float, str], None]

ALLOWED_MODALITIES = frozenset(
    {"T1w", "T2w", "fmap_task", "fmap_hcp", "bold_task", "bold_rest", "ignore"}
)
VALID_PE_DIRECTIONS = frozenset({"i", "i-", "j", "j-", "k", "k-"})
CLOCK_OFFSET_WARN_S = 600.0  # stim PC and scanner clocks further apart than this are worth a warning
CLOCK_EXACT_TOL_S = 3.0  # real residuals are within ~0.5 s; beyond this the event onsets themselves are off
CLOCK_MATCH_TOL_S = 30.0  # runs start minutes apart, so a log this close to a scan is still that scan's log
VISIT_GAP_S = 3 * 3600.0  # a visit past midnight has runs this close on two dates; separate visits do not
EVENT_OVERRUN_TOL_S = 20.0  # one task block
SHORT_BOLD_EXCLUDE_VOLS = 40
SHORT_BOLD_WARN_VOLS = 50
SHORT_BOLD_WARN_DUR_S = 140.0

_PREPROCESS_LOCK = threading.Lock()
_WORK_DIR_PREFIX = "fmripipeline_inspect_"
_STAGED_MARKER = ".staged"
_WORK_DIR_MAX_AGE_S = 24 * 3600.0
_MATCH_NOTE = "Match note: "
_DEFAULT_SESSION_NOTE = (
    "No session was entered and no behavior file names one, so ses-01 was filled in. "
    "Change it if this is a repeat visit."
)
_DYNAMIC_WARNING_PREFIXES = (
    "Fieldmap pairing:",
    "Fieldmap link:",
    "SyN fallback:",
    "Fieldmap SliceTiming:",
    "Missing PhaseEncodingDirection",
)
_CLEARED_REST_TASK_WARNING = (
    "Task name 'hcprest' is reserved for resting-state BOLD and was cleared; select a task name."
)

# Regexes for series classification
_ALWAYS_IGNORE_RE = re.compile(
    r"(aahead|scout|phoenix|moco|tracew|_trace\b|\badc\b|\bfa\b|colfa|"
    r"t1_fl2d|fl2d|sbref|physio|\bdwi\b|\bdti\b|ep2d_diff|flair|\bswi\b|"
    r"\btof\b|gre_field_mapping|\bb0map\b|t2_tse|mpr_cor|mpr_axi|mpr_tra|perfusion|"
    r"(?<![a-z])(?:perf|dti|dwi|dmri|asl|pasl|pcasl|swi|tof)(?![a-z]))",
    re.IGNORECASE,
)
_ANAT_LOCALIZER_RE = re.compile(r"(localizer|3plane|loc_sag|loc_cor|loc_axi)", re.IGNORECASE)
_T1W_RE = re.compile(r"(mprage|t1_mpr|3d[\s_\-]*sag[\s_\-]*t1|3d[\s_\-]*t1|\bt1w\b|bravo|spgr)", re.IGNORECASE)
_T2W_RE = re.compile(r"(\bt2w\b|t2_spc|t2[\s_\-]*space|3d[\s_\-]*t2|cube[\s_\-]*t2)", re.IGNORECASE)
_FMAP_GENERIC_RE = re.compile(
    r"(ep2d_se_fmap|se_fmap|spinechofieldmap|spin[\s_\-]*echo|ep2d_se|\bfmap\b|fieldmap|topup|distmap)",
    re.IGNORECASE,
)
_FMAP_HCP_RE = re.compile(
    r"(rest[\s_\-]*se|hcp.*fmap|hcp.*se|spin[\s_\-]*echo.*rest|rest.*fmap|"
    r"rfmri.*se|se.*rest|fmap.*rest|fmap.*hcp|se_epi.*rest|rest.*se_epi)",
    re.IGNORECASE,
)
_FMAP_TASK_RE = re.compile(
    r"(task.*fmap|fmap.*task|ep2d_se_fmap_task|se_fmap.*task|task.*se_fmap)",
    re.IGNORECASE,
)
_BOLD_REST_RE = re.compile(r"(rest[\s_\-]*fmri|hcprest|rfmri|(?<![a-z])rest(?:ing)?(?![a-z]))", re.IGNORECASE)
_BOLD_TASK_RE = re.compile(
    r"(ep2d_bold|\bbold\b|\bfmri\b|\bepi\b|alm|prodloc|production|syllrep|syllable|reading|auditory|langloc)",
    re.IGNORECASE,
)

# The scanner only names the task family: every ALM task runs as "ep2d_bold_task_ALM", both EvLab
# localizers as "ep2d_bold_task_EVLAB".
_ALM_TASKS = frozenset({"almsemanticvisual", "almrhymevisual", "almsentencecompletion", "almwordgeneration"})
_EVLAB_TASKS = frozenset({"readinglocalizer", "auditorylocalizer"})

# Sidecar keys that name the people running the session, and those that identify a person or visit at all
# (recursively stripped on staging)
_STAFF_KEY_RE = re.compile(r"experimenter|operator", re.IGNORECASE)
_IDENTIFYING_KEY_RE = re.compile(
    rf"{_STAFF_KEY_RE.pattern}|^(?:issuerof|other|additional)?patient(?!position|orientation)|physician|accession|"
    r"^(?:study|series|sop|media|frameofreference|concatenation|synchronization).*uid$|^studyid$|"
    r"birth|address|telephone|admission|medicalrecord|insurance|person|^requestedprocedureid$|"
    r"(?:image|study)comments|(?:date|datetime)$",
    re.IGNORECASE,
)

_BOLD_NAME_RE = re.compile(r"(bold|fmri|(?<![a-z])epfid|(?<![a-z])epi(?![a-z]))", re.IGNORECASE)
_TASK_NAME_RE = re.compile(r"(?<![a-z])(tfmri|task)(?![a-z])", re.IGNORECASE)

# Task name aliases -> canonical BIDS task label
_TASK_ALIAS_MAP = {
    "almsemanticvisual": "almsemanticvisual",
    "almsemantic": "almsemanticvisual",
    "semanticvisual": "almsemanticvisual",
    "semantic": "almsemanticvisual",
    "almrhymevisual": "almrhymevisual",
    "almrhyme": "almrhymevisual",
    "rhymevisual": "almrhymevisual",
    "rhyme": "almrhymevisual",
    "almsentencecompletion": "almsentencecompletion",
    "sentencecompletion": "almsentencecompletion",
    "sentcomp": "almsentencecompletion",
    "almwordgeneration": "almwordgeneration",
    "wordgeneration": "almwordgeneration",
    "wordgen": "almwordgeneration",
    "readinglocalizer": "readinglocalizer",
    "reading": "readinglocalizer",
    "langloc": "readinglocalizer",
    "kanlangloc": "readinglocalizer",
    "evlabreading": "readinglocalizer",
    "auditorylocalizer": "auditorylocalizer",
    "auditory": "auditorylocalizer",
    "audloc": "auditorylocalizer",
    "production": "production",
    "prodloc": "production",
    "productionlocalizer": "production",
    "syllableseq": "syllableseq",
    "syllrep": "syllableseq",
    "syllablesequencing": "syllableseq",
    "syllablesequence": "syllableseq",
    "hcprest": "hcprest",
    "rest": "hcprest",
}

_AUX_FUNC_PATTERNS = (
    re.compile(r"^kan_langloc_.*\.mat$", re.IGNORECASE),
    re.compile(r".*diary.*\.txt$", re.IGNORECASE),
    re.compile(r"^ProdLoc_.*keypresses.*\.csv$", re.IGNORECASE),
    re.compile(r".*keypresses.*\.csv$", re.IGNORECASE),
)

_AUX_BEHAVIOR_PATTERNS = (
    *_AUX_FUNC_PATTERNS,
    re.compile(r".*session_log\.tsv$", re.IGNORECASE),
    re.compile(r".*registry\.json$", re.IGNORECASE),
    re.compile(r".*\.mat$", re.IGNORECASE),
)


# ---------------------------------------------------------------------------
# Tool discovery & progress helper
# ---------------------------------------------------------------------------


def _emit_progress(progress_cb: ProgressCallback | None, stage: str, fraction: float, message: str) -> None:
    if progress_cb is not None:
        progress_cb(stage, max(0.0, min(1.0, float(fraction))), str(message))


def _is_executable(path: str | Path) -> bool:
    p = Path(path)
    return p.is_file() and os.access(p, os.X_OK)


def find_dcm2niix(explicit_path: str = "") -> str:
    """Locate `dcm2niix` binary, checking explicit path, PATH, Homebrew, and /usr/local/bin."""
    candidates: list[str] = []
    if explicit_path:
        expanded = str(Path(explicit_path).expanduser())
        if _is_executable(expanded):
            return str(Path(expanded).resolve())
        found = shutil.which(expanded)
        if found:
            return found

    which_bin = shutil.which("dcm2niix")
    if which_bin:
        return which_bin

    candidates.extend(
        [
            "/opt/homebrew/bin/dcm2niix",
            "/usr/local/bin/dcm2niix",
        ]
    )
    for cand in candidates:
        if _is_executable(cand):
            return cand
    return ""


# ---------------------------------------------------------------------------
# Safe archive extraction & DICOM detection
# ---------------------------------------------------------------------------


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> Path:
    """Extract a .zip archive into dest_dir with strict zip-slip and symlink protection."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            name = info.filename
            if not name or name.startswith("__MACOSX/") or "/__MACOSX/" in name:
                continue
            if Path(name).name.startswith("._"):
                continue
            # Reject symlinks encoded in unix external_attr (0o120000)
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise ValueError(f"Refusing to extract symlink from zip archive: {name}")
            if os.path.isabs(name) or name.startswith("\\"):
                raise ValueError(f"Unsafe absolute path in zip archive: {name}")
            target = (dest_root / name).resolve()
            try:
                target.relative_to(dest_root)
            except ValueError as exc:
                raise ValueError(f"Zip-slip path traversal detected in archive: {name}") from exc
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    return dest_root


_NOT_DICOM_SUFFIXES = (".nii", ".nii.gz", ".json", ".tsv", ".csv", ".txt", ".mat", ".md", ".zip")


def _visible_files(folder: Path) -> Iterator[Path]:
    """Every file under `folder`, skipping dotfiles and macOS archive leftovers."""
    for p in sorted(folder.rglob("*")):
        if p.is_file() and not any(
            part.startswith(".") or part == "__MACOSX" for part in p.relative_to(folder).parts
        ):
            yield p


def _looks_like_dicom(path: Path) -> bool:
    name = path.name
    if name.startswith(".") or name.startswith("._"):
        return False
    lower = name.lower()
    if lower in ("dicomdir",) or lower.endswith((".dcm", ".ima")):
        return True
    if lower.endswith(_NOT_DICOM_SUFFIXES):
        return False
    try:
        with path.open("rb") as f:
            f.seek(128)
            return f.read(4) == b"DICM"
    except OSError:
        return False


def _find_nifti_json_pairs(folder: Path) -> list[tuple[Path, Path | None]]:
    """Find NIfTI files and matching JSON sidecars recursively, ignoring dotfiles."""
    niftis: dict[str, Path] = {}
    for p in _visible_files(folder):
        if p.name.endswith(".nii.gz"):
            key = str(p.with_name(p.name[:-7]))
            niftis[key] = p
        elif p.name.endswith(".nii"):
            key = str(p.with_name(p.name[:-4]))
            # Prefer .nii.gz if both exist
            if key not in niftis:
                niftis[key] = p
    pairs: list[tuple[Path, Path | None]] = []
    for key in sorted(niftis):
        nii = niftis[key]
        sidecar = Path(key + ".json")
        pairs.append((nii, sidecar if sidecar.is_file() else None))
    return pairs


def _dicom_folder_depth(folder: Path) -> int:
    """Deepest folder level below `folder` that holds DICOM files (0 = directly inside), -1 if none."""
    return max((len(p.relative_to(folder).parts) - 1 for p in _visible_files(folder) if _looks_like_dicom(p)),
               default=-1)


# ---------------------------------------------------------------------------
# Who and when: patient, study and date counts read from DICOM headers
# ---------------------------------------------------------------------------

_DCM_LONG_VRS = frozenset({b"OB", b"OD", b"OF", b"OL", b"OV", b"OW", b"SQ", b"SV", b"UC", b"UN", b"UR", b"UT", b"UV"})
_DCM_UNDEFINED = 0xFFFFFFFF
_DCM_WANTED = {
    (0x0008, 0x0016): "sop_class",
    (0x0008, 0x0020): "study_date",
    (0x0008, 0x0022): "acquisition_date",
    (0x0010, 0x0010): "name",
    (0x0010, 0x0020): "patient_id",
    (0x0010, 0x0030): "birth_date",
    (0x0020, 0x000D): "study_uid",
    (0x0020, 0x0011): "series_number",
}
_DCM_LAST_WANTED = max(_DCM_WANTED)


def _dicom_element(f: Any, order: str, explicit: bool) -> tuple[tuple[int, int], bytes, int] | None:
    """Read one element header as (tag, VR, length), leaving `f` at its value. None at end of file."""
    raw = f.read(4)
    if len(raw) < 4:
        return None
    tag = struct.unpack(order + "HH", raw)
    if not explicit or tag[0] == 0xFFFE:  # item and delimiter tags never carry a VR
        return tag, b"", struct.unpack(order + "I", f.read(4))[0]
    vr = f.read(2)
    if vr in _DCM_LONG_VRS:
        f.read(2)
        return tag, vr, struct.unpack(order + "I", f.read(4))[0]
    return tag, vr, struct.unpack(order + "H", f.read(2))[0]


def _skip_dicom_sequence(f: Any, order: str, explicit: bool) -> None:
    """Step over a sequence of undefined length, including nested ones."""
    while (item := _dicom_element(f, order, explicit)) is not None:
        tag, _, length = item
        if tag == (0xFFFE, 0xE0DD):
            return
        if tag != (0xFFFE, 0xE000):
            raise ValueError("Malformed DICOM sequence")
        if length != _DCM_UNDEFINED:
            f.seek(length, 1)
            continue
        while (elem := _dicom_element(f, order, explicit)) is not None:
            tag, vr, length = elem
            if tag == (0xFFFE, 0xE00D):
                break
            if length == _DCM_UNDEFINED:
                _skip_dicom_sequence(f, order, explicit and vr != b"UN")
            else:
                f.seek(length, 1)


def _read_dicom_header(path: Path) -> dict[str, str] | None:
    """Read the identity fields of one DICOM file, or None when it is not readable DICOM.

    Handles explicit/implicit little endian, explicit big endian and deflated files, with or without
    the 128-byte preamble. Values are for in-memory comparison only: never store, log or report them.
    """
    try:
        with path.open("rb") as raw:
            f: Any = raw
            f.seek(0 if f.read(132)[128:] != b"DICM" else 132)
            start = f.tell()
            first = f.read(6)
            f.seek(start)
            if len(first) < 6 or (start == 0 and struct.unpack("<H", first[:2])[0] not in (0x0002, 0x0008)):
                return None
            if first[:2] == b"\x02\x00":  # file meta group: always explicit little endian
                syntax, dataset_at = "", start
                while (elem := _dicom_element(f, "<", True)) is not None and elem[0][0] == 0x0002:
                    value = f.read(elem[2])
                    if elem[0] == (0x0002, 0x0010):
                        syntax = value.decode("ascii", "replace").strip("\0 ")
                    dataset_at = f.tell()
                f.seek(dataset_at)
                explicit, order = syntax != "1.2.840.10008.1.2", "<"
                if syntax == "1.2.840.10008.1.2.2":
                    order = ">"
                elif syntax == "1.2.840.10008.1.2.1.99":
                    f = io.BytesIO(zlib.decompressobj(-15).decompress(f.read(), 4 * 1024 * 1024))
            else:
                explicit, order = first[4:6].isalpha() and first[4:6].isupper(), "<"

            found: dict[str, str] = {}
            while (elem := _dicom_element(f, order, explicit)) is not None:
                tag, vr, length = elem
                if tag > _DCM_LAST_WANTED:
                    break
                if length == _DCM_UNDEFINED:
                    _skip_dicom_sequence(f, order, explicit and vr != b"UN")
                elif tag in _DCM_WANTED:
                    found[_DCM_WANTED[tag]] = f.read(length).decode("latin-1").strip("\0 ")
                else:
                    f.seek(length, 1)
            return found if "sop_class" in found or "study_uid" in found else None
    except (OSError, ValueError, struct.error, zlib.error):
        return None


def _iso_date(raw: Any) -> str:
    m = re.match(r"^\s*(\d{4})[-./]?(\d{2})[-./]?(\d{2})", str(raw or ""))
    return "-".join(m.groups()) if m else ""


class _IdentitySurvey:
    """Counts patients, studies and scan dates in the input. Identifiers never leave this object."""

    def __init__(self) -> None:
        self._people: dict[str, set[tuple[str, str]]] = defaultdict(set)
        self._studies: set[str] = set()
        self._dates: set[str] = set()
        self.series_dates: dict[int, set[str]] = defaultdict(set)
        self.image_series: set[int] = set()

    def add(self, header: dict[str, str]) -> None:
        clean = {k: re.sub(r"[\s^]+", " ", header.get(k) or "").strip().upper()
                 for k in ("patient_id", "name", "birth_date")}
        if any(clean.values()):
            key = clean["patient_id"] or f"{clean['name']}|{clean['birth_date']}"
            self._people[key].add((clean["name"], clean["birth_date"]))
        if header.get("study_uid"):
            self._studies.add(header["study_uid"])
        day = _iso_date(header.get("study_date")) or _iso_date(header.get("acquisition_date"))
        if day:
            self._dates.add(day)
        number = _safe_int(header.get("series_number"), 0)
        if number and day:
            self.series_dates[number].add(day)
        # (Enhanced) MR images only: reports and spectroscopy have no NIfTI to expect
        if number and re.fullmatch(r"1\.2\.840\.10008\.5\.1\.4\.1\.1\.4(\.[134])?", header.get("sop_class", "")):
            self.image_series.add(number)

    def add_folder(self, folder: Path) -> None:
        for p in _visible_files(folder):
            if p.name.lower() == "dicomdir" or p.name.lower().endswith(_NOT_DICOM_SUFFIXES):
                continue
            header = _read_dicom_header(p)
            if header is not None:
                self.add(header)

    def add_sidecar(self, meta: dict[str, Any]) -> None:
        self.add({
            "patient_id": str(meta.get("PatientID") or ""),
            "name": str(meta.get("PatientName") or ""),
            "birth_date": str(meta.get("PatientBirthDate") or ""),
            "study_uid": str(meta.get("StudyInstanceUID") or ""),
            "study_date": _extract_date_from_json(meta),
        })

    def summary(self) -> dict[str, Any]:
        """0 patients or studies means the input does not say (anonymized before it got here)."""
        patients = 0
        for who in self._people.values():
            # One ID covering two names AND two birth dates is a reused ID, not a typo
            names, births = {n for n, _ in who if n}, {b for _, b in who if b}
            patients += max(1, min(len(names), len(births)))
        return {"patients": patients, "studies": len(self._studies), "scan_dates": sorted(self._dates)}


# ---------------------------------------------------------------------------
# Parsing helpers (timestamps, task names, BIDS entities)
# ---------------------------------------------------------------------------


def _read_text(path: Path) -> str:
    """Decode a Stim-PC text file: UTF-8 with or without a BOM, else Windows cp1252."""
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", "replace")


def _load_json(path: Path | str | None) -> dict[str, Any]:
    """JSON object in `path`, or {} when it is missing, unreadable or not an object."""
    if not path or not Path(path).is_file():
        return {}
    try:
        data = json.loads(_read_text(Path(path)))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _strip_identifiers(value: Any, keys: re.Pattern[str] = _IDENTIFYING_KEY_RE) -> Any:
    """Copy of a sidecar without the keys that identify a person, visit or operator."""
    if isinstance(value, dict):
        return {k: _strip_identifiers(v, keys) for k, v in value.items() if not keys.search(str(k))}
    if isinstance(value, list):
        return [_strip_identifiers(v, keys) for v in value]
    return value


def normalize_task_name(raw: str) -> str:
    """Map free-form or Stim-PC task name to canonical BIDS task label when known."""
    if not raw:
        return ""
    cleaned = re.sub(r"[^a-z0-9]", "", raw.strip().lower())
    if not cleaned:
        return ""
    if cleaned in _TASK_ALIAS_MAP:
        return _TASK_ALIAS_MAP[cleaned]
    for alias, canon in _TASK_ALIAS_MAP.items():
        if alias in cleaned and len(alias) >= 6:
            return canon
    return cleaned


def _infer_task_hints(series_description: str, protocol_name: str, json_task_name: str = "") -> set[str]:
    """Return set of compatible canonical task labels inferred from scanner metadata, or empty if generic."""
    if json_task_name:
        norm = normalize_task_name(json_task_name)
        if norm in bids_schema.KNOWN_TASKS:
            return {norm}
    text = f"{series_description} {protocol_name}".lower()
    compact = re.sub(r"[^a-z0-9]", "", text)

    for task in bids_schema.KNOWN_TASKS:
        if task in compact:
            return {task}

    hints: set[str] = set()
    if "semantic" in text:
        hints.add("almsemanticvisual")
    if "rhyme" in text:
        hints.add("almrhymevisual")
    if "sentcomp" in compact or "sentencecompletion" in compact or "sentence" in text:
        hints.add("almsentencecompletion")
    if "wordgen" in compact or "wordgeneration" in compact:
        hints.add("almwordgeneration")
    if "prodloc" in compact or "production" in text:
        hints.add("production")
    if "syllrep" in compact or "syllseq" in compact or "syllable" in text:
        hints.add("syllableseq")
    if "reading" in text or "langloc" in compact:
        hints.add("readinglocalizer")
    if "auditory" in text or "audloc" in compact:
        hints.add("auditorylocalizer")
    if not hints and "evlab" in compact:
        hints.update(_EVLAB_TASKS)
    if not hints and re.search(r"(?<![a-z])alm(?![a-z])", text):
        hints.update(_ALM_TASKS)
    return hints


def _parse_hms_seconds(val: Any) -> float | None:
    """Seconds since midnight of 'H:M:S[.f]' (dcm2niix does not pad: '14:45:7.867500') or DICOM 'HHMMSS[.f]'."""
    s = str(val or "").strip()
    m = re.fullmatch(r"(\d{1,2}):(\d{1,2}):(\d{1,2}(?:\.\d*)?)", s) or re.fullmatch(
        r"(\d{2})(\d{2})(\d{2}(?:\.\d*)?)", s
    )
    if not m:
        return None
    hh, mm, ss = int(m.group(1)), int(m.group(2)), float(m.group(3))
    if not (hh < 24 and mm < 60 and ss < 61.0):
        return None
    return hh * 3600.0 + mm * 60.0 + ss


def _parse_iso_time_of_day(val: str) -> tuple[float | None, str]:
    """Parse ISO-8601 TriggerWallClock to (local_seconds_since_midnight, YYYY-MM-DD)."""
    if not val or not isinstance(val, str):
        return None, ""
    s = val.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        sec = dt.hour * 3600.0 + dt.minute * 60.0 + dt.second + dt.microsecond / 1_000_000.0
        return sec, dt.strftime("%Y-%m-%d")
    except ValueError:
        pass
    # Fallback: date-only or time-only
    date_match = re.search(r"(\d{4}-\d{2}-\d{2})", s)
    date_str = date_match.group(1) if date_match else ""
    time_match = re.search(r"(?<![\d:])(\d{1,2}:\d{1,2}:\d{1,2}(?:\.\d+)?)", s)
    if time_match:
        return _parse_hms_seconds(time_match.group(1)), date_str
    return None, date_str


def _extract_date_from_json(meta: dict[str, Any]) -> str:
    for key in ("AcquisitionDateTime", "AcquisitionDate", "StudyDate"):
        raw = meta.get(key)
        if not raw or not isinstance(raw, str):
            continue
        m = re.search(r"(\d{4})-(\d{2})-(\d{2})", raw)
        if m:
            return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        m = re.match(r"^(\d{4})(\d{2})(\d{2})", raw.strip())
        if m:
            return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return ""


def _wrap_day_diff(diff_s: float) -> float:
    return (diff_s + 43200.0) % 86400.0 - 43200.0


def _scan_seconds(s: dict[str, Any]) -> float | None:
    return _parse_hms_seconds(s.get("acquisition_time"))


def _log_seconds(b: dict[str, Any]) -> float | None:
    return _parse_iso_time_of_day(b.get("trigger_wallclock") or "")[0]


def _series_label(s: dict[str, Any]) -> str:
    """How messages name a scan: series number, scanner name and start time, as on the scanner console."""
    when = f", {s['acquisition_time'].split('.')[0]}" if s.get("acquisition_time") else ""
    return f"Series {s.get('series_number', '?')} ({s.get('series_description') or s.get('id', '?')}{when})"


def _bids_entities(stem: str) -> tuple[dict[str, str] | None, str]:
    parts = stem.split("_")
    suffix = parts[-1]
    entities: dict[str, str] = {}
    for part in parts[:-1]:
        if "-" not in part:
            return None, suffix
        k, v = part.split("-", 1)
        entities[k] = v
    return entities, suffix


def _resolve_bids_metadata(image: Path, bids_root: Path) -> dict[str, Any]:
    """Resolve BIDS JSON metadata for `image` via inheritance (mirrors code/preprocess.metadata)."""
    stem = image.name
    for ext in (".nii.gz", ".nii", ".tsv"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    target_entities, target_suffix = _bids_entities(stem)
    if target_entities is None:
        target_entities = {}
    try:
        rel_parent = image.parent.resolve().relative_to(bids_root.resolve())
        dirs = [bids_root]
        cur = bids_root
        for part in rel_parent.parts:
            cur = cur / part
            dirs.append(cur)
    except ValueError:
        dirs = [image.parent]

    merged: dict[str, Any] = {}
    for directory in dirs:
        if not directory.is_dir():
            continue
        matches = []
        for cand in sorted(directory.glob(f"*{target_suffix}.json")):
            if cand.name.startswith("."):
                continue
            c_entities, c_suffix = _bids_entities(cand.stem)
            if c_entities is None or c_suffix != target_suffix:
                continue
            if all(target_entities.get(k) == v for k, v in c_entities.items()):
                matches.append((len(c_entities), cand.name, cand))
        for _, _, cand in sorted(matches):
            merged.update(_load_json(cand))
    return merged


# ---------------------------------------------------------------------------
# Series classification
# ---------------------------------------------------------------------------


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _distortion_correction_score(image_type: list[str], series_desc: str) -> int:
    """Higher score means preferred distortion-corrected anatomical image."""
    img_upper = {str(x).upper() for x in image_type}
    desc_upper = (series_desc or "").upper()
    has_dis = bool(img_upper & {"DIS2D", "DIS3D"})
    has_norm = "NORM" in img_upper or "NORM" in desc_upper
    has_nd = "ND" in img_upper or desc_upper.endswith("_ND") or "_ND_" in desc_upper
    if has_dis and has_norm and not has_nd:
        return 3
    if has_dis and not has_nd:
        return 2
    if has_norm and not has_nd:
        return 2
    if has_norm:
        return 1
    return 0


def _classify_single_series(nifti_path: Path, json_path: Path | None) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    warnings: list[str] = []
    if json_path is not None and json_path.is_file():
        try:
            meta = json.loads(_read_text(json_path))
        except (OSError, json.JSONDecodeError) as exc:
            warnings.append(f"Unreadable JSON sidecar ({json_path.name}): {exc}")

    try:
        hdr = bids_schema.read_nifti_header_info(nifti_path)
        n_vols = int(hdr["n_volumes"])
        affine = hdr["affine"]
    except (OSError, ValueError) as exc:
        n_vols = 1
        affine = None
        warnings.append(f"Could not read NIfTI header ({nifti_path.name}): {exc}")

    series_number = _safe_int(meta.get("SeriesNumber"), 0)
    if series_number == 0:
        m_num = re.match(r"^(\d+)_", nifti_path.name)
        if m_num:
            series_number = int(m_num.group(1))

    series_desc = str(meta.get("SeriesDescription") or "").strip()
    protocol_name = str(meta.get("ProtocolName") or "").strip()
    if not series_desc:
        series_desc = nifti_path.name.removesuffix(".nii.gz").removesuffix(".nii")
    acq_time = str(meta.get("AcquisitionTime") or "").strip()
    acq_date = _extract_date_from_json(meta)
    tr_s = _safe_float(meta.get("RepetitionTime"), 0.0)
    pe_dir = str(meta.get("PhaseEncodingDirection") or "").strip()
    pe_label = bids_schema.pe_axis_to_label(pe_dir, affine) if pe_dir else ""
    raw_img_type = meta.get("ImageType") or []
    image_type = [str(x) for x in raw_img_type] if isinstance(raw_img_type, list) else [str(raw_img_type)]
    img_upper = {x.upper() for x in image_type}
    duration_s = round(tr_s * n_vols, 3) if tr_s > 0 else 0.0

    combined = f"{series_desc} {protocol_name}".strip()
    json_task = str(meta.get("TaskName") or "").strip()

    modality = "ignore"
    include = False
    task = ""
    fmap_acq = ""
    generic_fmap = False
    scanner_hints = _infer_task_hints(series_desc, protocol_name, json_task)
    names_task = bool(scanner_hints) or bool(_TASK_NAME_RE.search(combined))

    # 1. Explicit ignore rules (scouts, derived maps, phase-only images, anatomical localizers)
    is_phase_only = ("P" in img_upper or "PHASE" in img_upper) and "M" not in img_upper
    is_anat_localizer = bool(_ANAT_LOCALIZER_RE.search(combined)) and n_vols < 10 and not re.search(
        r"(bold|fmri|reading|auditory|prodloc|production|langloc)", combined, re.IGNORECASE
    )
    if is_phase_only or _ALWAYS_IGNORE_RE.search(combined) or is_anat_localizer:
        modality = "ignore"
        include = False
    # 2. Structural T1w / T2w
    elif _T1W_RE.search(combined) and not _T2W_RE.search(combined) and n_vols <= 2:
        modality = "T1w"
        include = True
    elif _T2W_RE.search(combined) and n_vols <= 2:
        modality = "T2w"
        include = True
    # 3. Spin-echo fieldmaps (HCP rest vs task)
    elif _FMAP_HCP_RE.search(combined) and n_vols <= 10:
        modality = "fmap_hcp"
        fmap_acq = "hcp"
        include = True
    elif _FMAP_TASK_RE.search(combined) and n_vols <= 10:
        modality = "fmap_task"
        fmap_acq = "task"
        include = True
    elif _FMAP_GENERIC_RE.search(combined) and n_vols <= 10:
        # The name does not say which scans it serves; _sort_generic_fieldmaps decides from the session
        modality = "fmap_task"
        fmap_acq = "task"
        generic_fmap = True
        include = True
    # 4. Resting-state BOLD: named as rest, or a fast BOLD series that names no task
    elif n_vols >= 10 and (
        (_BOLD_REST_RE.search(combined) and not scanner_hints)
        or (0.0 < tr_s <= 1.5 and _BOLD_NAME_RE.search(combined) and not names_task)
    ):
        modality = "bold_rest"
        task = bids_schema.REST_TASK
        include = True
        if not _BOLD_REST_RE.search(combined):
            warnings.append(
                f"The scanner name does not say rest or task; assumed rest from the short TR ({tr_s:g} s)."
            )
        if n_vols < SHORT_BOLD_EXCLUDE_VOLS:
            include = False
            warnings.append(
                f"Short/untriggered resting BOLD ({n_vols} volumes < {SHORT_BOLD_EXCLUDE_VOLS}); excluded by default."
            )
        elif n_vols < SHORT_BOLD_WARN_VOLS:
            warnings.append(f"Short resting BOLD ({n_vols} volumes); verify run completed.")
    # 5. Task BOLD (TR > 1.5s, >= 10 volumes)
    elif n_vols >= 10 and (
        tr_s > 1.5 or names_task or _BOLD_TASK_RE.search(combined) or _BOLD_NAME_RE.search(combined)
    ):
        modality = "bold_task"
        include = True
        if len(scanner_hints) == 1:
            task = next(iter(scanner_hints))
        if n_vols < SHORT_BOLD_EXCLUDE_VOLS:
            include = False
            warnings.append(
                f"Short/untriggered task BOLD ({n_vols} volumes < {SHORT_BOLD_EXCLUDE_VOLS}); excluded by default."
            )
        elif n_vols < SHORT_BOLD_WARN_VOLS or (duration_s > 0.0 and duration_s < SHORT_BOLD_WARN_DUR_S):
            warnings.append(
                f"Short task BOLD ({n_vols} volumes, {duration_s:.1f} s); verify run was not aborted early."
            )
    else:
        modality = "ignore"
        include = False
        if n_vols >= SHORT_BOLD_EXCLUDE_VOLS:
            warnings.append(f"{n_vols} volumes, but the name is not recognized; set the modality if this is BOLD.")

    return {
        "id": "",
        "include": include,
        "source_nifti": str(nifti_path),
        "source_json": str(json_path) if json_path is not None and json_path.is_file() else "",
        "series_number": series_number,
        "series_description": series_desc,
        "protocol_name": protocol_name,
        "acquisition_time": acq_time,
        "acquisition_date": acq_date,
        "modality": modality,
        "task": task,
        "run": 0,
        "fmap_acq": fmap_acq,
        "pe_direction": pe_dir,
        "pe_label": pe_label,
        "tr_s": tr_s,
        "n_volumes": n_vols,
        "duration_s": duration_s,
        "image_type": image_type,
        "matched_events_tsv": "",
        "matched_events_json": "",
        "match_confidence": "unmatched" if modality == "bold_task" else "none",
        "clock_residual_s": None,
        "clock_residual_signed_s": None,
        "apply_onset_correction": False,
        "behavior_run": None,
        "fmap_pairing": "none",
        "bids_relpath": "",
        "warnings": warnings,
        "errors": [],
        "_generic_fmap": generic_fmap,
    }


def _apply_anat_dc_preference(series_list: list[dict[str, Any]]) -> None:
    """Prefer distortion-corrected (NORM/DIS2D/DIS3D) T1w/T2w over raw duplicates."""
    for mod in ("T1w", "T2w"):
        candidates = [s for s in series_list if s["modality"] == mod and s["include"]]
        if len(candidates) <= 1:
            continue
        scores = [_distortion_correction_score(s["image_type"], s["series_description"]) for s in candidates]
        best = max(scores)
        if best > 0 and min(scores) < best:
            for s, sc in zip(candidates, scores):
                if sc < best:
                    s["include"] = False
                    s["warnings"].append(
                        f"Raw (non-distortion-corrected) {mod} excluded in favor of distortion-corrected (NORM/DIS2D/DIS3D) series."
                    )


# ---------------------------------------------------------------------------
# Fieldmap classes, pairs and links
# ---------------------------------------------------------------------------


def _bids_root_of(plan: dict[str, Any]) -> Path | None:
    """Dataset root of a pre-BIDS import (the user may have picked the root, sub-* or ses-* folder)."""
    if plan.get("mode") != "pre_bids" or not plan.get("bids_input"):
        return None
    folder = Path(plan["bids_input"])
    if folder.name.lower().startswith("ses-"):
        return folder.parent.parent
    return folder.parent if folder.name.lower().startswith("sub-") else folder


def _series_meta(s: dict[str, Any], bids_root: Path | None) -> dict[str, Any]:
    """Sidecar of a series, with inherited fields for a pre-BIDS source."""
    if bids_root is not None:
        return _resolve_bids_metadata(Path(s["source_nifti"]), bids_root)
    return _load_json(s.get("source_json"))


def _epi_profile(s: dict[str, Any], bids_root: Path | None = None) -> dict[str, Any]:
    """What decides whether a fieldmap can correct a BOLD: matrix, voxel size, readout time, multiband."""
    meta = _series_meta(s, bids_root)
    try:
        hdr = bids_schema.read_nifti_header_info(s.get("source_nifti") or "")
        matrix, voxel = tuple(hdr["shape"][:2]), tuple(abs(v) for v in hdr["pixdim"][:3])
    except (OSError, ValueError):
        matrix, voxel = (), ()
    readout = _safe_float(meta.get("TotalReadoutTime"))
    if not readout:
        lines = _safe_int(meta.get("ReconMatrixPE"))
        readout = _safe_float(meta.get("EffectiveEchoSpacing")) * max(lines - 1, 0)
    return {
        "meta": meta,
        "matrix": matrix,
        "voxel": voxel,
        "readout": readout,
        "multiband": _safe_float(meta.get("MultibandAccelerationFactor")),
    }


def _scan_ranks(series_list: list[dict[str, Any]], bids_root: Path | None) -> dict[int, float]:
    """id(series) -> place in scan order. A BIDS folder lists files by name, so go by clock or series number there."""
    if bids_root is None:
        return {id(s): float(i) for i, s in enumerate(series_list)}
    times = {id(s): _scan_seconds(s) for s in series_list if s["modality"].startswith(("bold", "fmap"))}
    if times and None not in times.values():
        return {id(s): times.get(id(s)) or 0.0 for s in series_list}
    return {id(s): float(s.get("series_number") or 0) for s in series_list}


def _epi_compatible(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Same in-plane matrix, voxel size and readout time. A value one side does not record is no evidence."""
    if a["matrix"] and b["matrix"]:
        if a["matrix"] != b["matrix"] or len(a["voxel"]) != len(b["voxel"]):
            return False
        if any(not math.isclose(x, y, rel_tol=0.02, abs_tol=0.01) for x, y in zip(a["voxel"], b["voxel"])):
            return False
    return not (a["readout"] and b["readout"]) or math.isclose(a["readout"], b["readout"], rel_tol=0.05)


def _file_linked_fieldmaps(series_list: list[dict[str, Any]], bids_root: Path) -> None:
    """A fieldmap the source dataset links to one kind of BOLD belongs to that class, whatever its name."""
    fmaps = [s for s in series_list if s.get("_generic_fmap")]
    bolds = [s for s in series_list if s["modality"] in ("bold_task", "bold_rest")]
    profile = {id(s): _epi_profile(s, bids_root) for s in [*fmaps, *bolds]}
    for f in fmaps:
        kinds = {b["modality"] for b in bolds if _source_fieldmap_links(b, [f], profile)}
        if len(kinds) == 1:
            f["_generic_fmap"] = False
            if kinds == {"bold_rest"}:
                f["modality"], f["fmap_acq"] = "fmap_hcp", "hcp"


def _sort_generic_fieldmaps(series_list: list[dict[str, Any]], bids_root: Path | None = None) -> None:
    """Decide whether spin-echo pairs with a generic name (SpinEchoFieldMap_AP) serve the rest or task scans.

    Geometry and readout decide when only one kind of BOLD fits, then multiband. If both fit, the pair
    belongs to the BOLD it was acquired for: the next one, or the last one when none follows.
    """
    generic = [s for s in series_list if s.pop("_generic_fmap", False)]
    bolds = {
        kind: [s for s in series_list if s["include"] and s["modality"] == kind]
        for kind in ("bold_task", "bold_rest")
    }
    if not bolds["bold_rest"]:
        return  # fmap_task is already the default
    profile = {id(s): _epi_profile(s, bids_root) for s in [*generic, *bolds["bold_task"], *bolds["bold_rest"]]}
    rank = _scan_ranks(series_list, bids_root)
    in_order = sorted([*bolds["bold_task"], *bolds["bold_rest"]], key=lambda b: rank[id(b)])
    for s in generic:
        fits = {k: any(_epi_compatible(profile[id(s)], profile[id(b)]) for b in v) for k, v in bolds.items()}
        kind = ""
        if fits["bold_task"] != fits["bold_rest"]:
            kind = "bold_rest" if fits["bold_rest"] else "bold_task"
        elif bolds["bold_task"]:
            band = profile[id(s)]["multiband"]
            same = {k: band > 1 and any(profile[id(b)]["multiband"] == band for b in v) for k, v in bolds.items()}
            if same["bold_task"] != same["bold_rest"]:
                kind = "bold_rest" if same["bold_rest"] else "bold_task"
        if not kind:
            later = [b for b in in_order if rank[id(b)] > rank[id(s)]]
            kind = (later[0] if later else in_order[-1])["modality"]
            if bolds["bold_task"]:
                s["warnings"].append(
                    f"The name fits both rest and task scans; filed as a {'rest' if kind == 'bold_rest' else 'task'} "
                    "fieldmap because of the scan it was acquired next to."
                )
        if kind == "bold_rest":
            s["modality"], s["fmap_acq"] = "fmap_hcp", "hcp"


def _fmap_pairs(
    fmaps: list[dict[str, Any]], profile: dict[int, dict[str, Any]]
) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
    """Group one class of fieldmaps, in scan order, into reversed-PE pairs. Returns (pairs, left over)."""
    pairs: list[list[dict[str, Any]]] = []
    waiting: list[dict[str, Any]] = []
    for s in fmaps:
        pe = str(s.get("pe_direction") or "").strip()
        if pe not in VALID_PE_DIRECTIONS:
            waiting.append(s)
            continue
        opposite = pe[0] if pe.endswith("-") else pe + "-"
        partner = next(
            (
                w
                for w in reversed(waiting)
                if str(w.get("pe_direction") or "").strip() == opposite
                and _epi_compatible(profile[id(w)], profile[id(s)])
            ),
            None,
        )
        if partner is None:
            waiting.append(s)
        else:
            waiting = [w for w in waiting if w is not partner]
            pairs.append([partner, s])
    return pairs, waiting


def _scan_gap(
    bold: dict[str, Any], pair: list[dict[str, Any]], rank: dict[int, float], use_clock: bool
) -> float:
    """Idle time (s, or number of series when a clock time is missing) between a BOLD and a fieldmap pair."""
    if not use_clock:
        return min(abs(rank[id(bold)] - rank[id(f)]) for f in pair)
    start = _scan_seconds(bold) or 0.0
    times = [_scan_seconds(f) or 0.0 for f in pair]
    before = min(_wrap_day_diff(start - t) for t in times)
    after = min(_wrap_day_diff(t - start) for t in times) - _safe_float(bold.get("duration_s"))
    return max(0.0, before if before > 0 else after)


def _source_fieldmap_links(
    bold: dict[str, Any], fmaps: list[dict[str, Any]], profile: dict[int, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Fieldmaps the source dataset links to this BOLD by IntendedFor or B0FieldSource."""
    name = Path(bold.get("source_nifti") or "").name.removesuffix(".gz").removesuffix(".nii")
    wanted = set(_many(profile[id(bold)]["meta"].get("B0FieldSource")))
    linked = []
    for f in fmaps:
        meta = profile[id(f)]["meta"]
        targets = {
            str(t).rsplit("/", 1)[-1].removesuffix(".gz").removesuffix(".nii") for t in _many(meta.get("IntendedFor"))
        }
        if name in targets or wanted.intersection(_many(meta.get("B0FieldIdentifier"))):
            linked.append(f)
    return linked


def _link_fieldmaps(
    series_list: list[dict[str, Any]], bids_root: Path | None
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str], dict[str, tuple[bool, list[str], str]]]:
    """Choose the fieldmaps for each included BOLD.

    A valid link in the source dataset wins. Otherwise a BOLD takes the reversed pair of its own class
    (task or HCP rest) that is nearest in time among those with its geometry and readout.

    Returns {bold id: fieldmaps}, {bold id: note on the choice}, and per class (has a pair, PE
    directions, diagnostic).
    """
    included = [s for s in series_list if s.get("include")]
    epis = [s for s in included if s.get("modality") in ("fmap_task", "fmap_hcp", "bold_task", "bold_rest")]
    profile = {id(s): _epi_profile(s, bids_root) for s in epis}
    rank = _scan_ranks(series_list, bids_root)
    all_fmaps = [s for s in epis if s["modality"].startswith("fmap")]
    links: dict[str, list[dict[str, Any]]] = {}
    notes: dict[str, str] = {}
    classes: dict[str, tuple[bool, list[str], str]] = {}

    for fmap_mod, bold_mod, label in (
        ("fmap_task", "bold_task", "Task"),
        ("fmap_hcp", "bold_rest", "HCP rest"),
    ):
        fmaps = sorted((s for s in epis if s["modality"] == fmap_mod), key=lambda s: rank[id(s)])
        pairs, unpaired = _fmap_pairs(fmaps, profile)
        pe_dirs = [str(s.get("pe_direction") or "").strip() for s in fmaps]
        message = "" if pairs else _evaluate_fmap_group(fmaps, label)
        if pairs and unpaired:
            message = (
                f"{label} fieldmaps without a reversed-PE partner stay unlinked: "
                + ", ".join(_series_label(s) for s in unpaired)
            )
        classes[fmap_mod] = (bool(pairs), pe_dirs if pairs else [d for d in pe_dirs if d], message)

        for bold in (s for s in epis if s["modality"] == bold_mod):
            pe = str(bold.get("pe_direction") or "").strip()
            links[bold["id"]] = []
            if pe not in VALID_PE_DIRECTIONS:
                notes[bold["id"]] = (
                    "Missing PhaseEncodingDirection in BOLD JSON; falling back to SyN SDC (not linking fieldmaps)"
                )
                continue
            wanted = {pe[0], pe[0] + "-"}
            source = _source_fieldmap_links(bold, all_fmaps, profile)
            if source and {str(f.get("pe_direction") or "").strip() for f in source} == wanted:
                links[bold["id"]] = source
                continue
            stale = "The fieldmap link in the source dataset is not a reversed pair of included scans. " if source else ""
            on_axis = [p for p in pairs if str(p[0]["pe_direction"]).strip()[0] == pe[0]]
            usable = [p for p in on_axis if all(_epi_compatible(profile[id(f)], profile[id(bold)]) for f in p)]
            if usable:
                clocked = all(_scan_seconds(s) is not None for p in usable for s in [bold, *p])
                # On a tie the later pair wins: it was acquired after any repositioning
                nearest = min(reversed(usable), key=lambda p: _scan_gap(bold, p, rank, clocked))
                links[bold["id"]] = nearest
                if stale or len(usable) > 1:
                    notes[bold["id"]] = (
                        f"Fieldmap link: {stale}Uses the nearest matching pair, series "
                        + " and ".join(str(f.get("series_number")) for f in nearest)
                        + ("." if clocked else " (by series number: an acquisition time is missing).")
                    )
            elif on_axis:
                notes[bold["id"]] = (
                    f"SyN fallback: {stale}No {label} fieldmap pair has this scan's matrix, voxel size and readout time."
                )
            elif pairs:
                axes = ", ".join(sorted({str(p[0]["pe_direction"]).strip()[0] for p in pairs}))
                notes[bold["id"]] = (
                    f"SyN fallback: {stale}BOLD PhaseEncodingDirection ({pe}) axis differs from the {label} "
                    f"fieldmap pair axis ({axes}); fieldmaps will not be linked."
                )
            else:
                notes[bold["id"]] = (
                    f"SyN fallback: {stale}No valid reversed-PE {label} fieldmap pair; fMRIPrep will use SyN SDC."
                )
    return links, notes, classes


# ---------------------------------------------------------------------------
# Stim-PC behavior folder parsing
# ---------------------------------------------------------------------------


def _events_rows(tsv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    reader = csv.DictReader(io.StringIO(_read_text(tsv_path), newline=""), delimiter="\t")
    return list(reader.fieldnames or []), [row for row in reader if row]


def _finite(raw: Any) -> float | None:
    try:
        val = float(str(raw).strip())
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _read_events_stats(tsv_path: Path, skip_fixation: bool = False) -> tuple[int, float]:
    """(number of events with a usable onset, end of the last one in s). `skip_fixation` ignores trailing rest."""
    ends: list[float] = []
    n_events = 0
    try:
        _, rows = _events_rows(tsv_path)
    except (OSError, csv.Error):
        return 0, 0.0
    for row in rows:
        onset = _finite(row.get("onset"))
        if onset is None:
            continue
        n_events += 1
        if skip_fixation and (row.get("trial_type") or "").strip().lower() in ("fix", "fixation", "rest"):
            continue
        ends.append(onset + max(_finite(row.get("duration")) or 0.0, 0.0))
    return n_events, round(max([0.0, *ends]), 3)


def _label(raw: Any, prefix: str) -> str:
    """BIDS label from free text: 'ses-02' -> '02', 'NNC-005' -> 'NNC005'."""
    text = re.sub(rf"^{prefix}-", "", str("" if raw is None else raw).strip(), flags=re.IGNORECASE)
    return re.sub(r"[^A-Za-z0-9]", "", text)


def _session_label(raw: Any) -> str:
    text = _label(raw, "ses")
    return text.zfill(2) if text.isdigit() else text


def _path_label(path: Path, prefix: str) -> str:
    """Innermost `prefix-<label>` in a file's name or its nearest folders, '' if none."""
    near = "/".join(path.parts[-6:])  # .../sub-X/ses-Y/behavior/func/<file>, not the user's folders above
    hits = re.findall(rf"(?:^|[/_]){prefix}-([A-Za-z0-9]+)", near, re.IGNORECASE)
    return hits[-1] if hits else ""


def _other_visit(path: Path, subjects: str, sessions: str) -> bool:
    """True when a file is labelled with a subject or session outside the given (comma-separated) ones."""
    sub, ses = _path_label(path, "sub").upper(), _path_label(path, "ses")
    if sub and subjects and sub not in subjects.upper().split(", "):
        return True
    return bool(ses and sessions) and not any(_same_session(ses, s) for s in sessions.split(", "))


def _events_identity(tsv: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """Subject, session, date, task and run an events file claims in its JSON, name or folder ('' / None if silent)."""

    def claim(prefix: str, *keys: str) -> str:
        for key in keys:
            if meta.get(key) not in (None, ""):
                return str(meta[key])
        return _path_label(tsv, prefix)

    task = normalize_task_name(claim("task", "TaskName"))
    run = re.search(r"run-?(\d+)", tsv.name, re.IGNORECASE)
    trigger = meta.get("TriggerWallClock") or meta.get("trigger_wallclock") or meta.get("TriggerTime") or ""
    return {
        "subject": _label(claim("sub", "Subject", "ParticipantID", "subject_id"), "sub").upper(),
        "session": _session_label(claim("ses", "Session", "session_id")),
        "date": _parse_iso_time_of_day(str(trigger))[1],
        "task": task or next((t for t in bids_schema.KNOWN_TASKS if t in tsv.name.lower()), ""),
        "run": _safe_int(meta.get("Run") or meta.get("RunNumber"), int(run.group(1)) if run else 0) or None,
        "trigger": str(trigger).strip(),
    }


def _log_name(plan: dict[str, Any], b: dict[str, Any]) -> str:
    """How messages name a log: its path in the behavior folder, as two of them can share a file name."""
    return os.path.relpath(b["events_tsv"], plan.get("behavior_input") or os.path.dirname(b["events_tsv"]))


def _is_aborted(b: dict[str, Any]) -> bool:
    return (b.get("status") or "").lower() in ("aborted", "cancelled", "canceled", "failed")


def _is_under_aborted(path: Path, root: Path) -> bool:
    try:
        rel_parts = path.relative_to(root).parts[:-1]
    except ValueError:
        rel_parts = path.parts[:-1]
    return any("aborted" in part.lower() for part in rel_parts)


def _parse_session_logs(log_files: list[Path]) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Parse *_session_log.tsv files for run metadata and subject/session hints."""
    rows: list[dict[str, str]] = []
    hints: dict[str, str] = {}
    for p in log_files:
        try:
            _, raw_rows = _events_rows(p)
        except (OSError, csv.Error):
            continue
        for row in raw_rows:
            clean = {
                re.sub(r"[\s_]", "", str(k)).lower(): (str(v).strip() if v is not None else "")
                for k, v in row.items()
                if k
            }
            rows.append(clean)
            for k in ("subject", "subjectid", "participantid"):
                if clean.get(k) and not hints.get("subject_id"):
                    hints["subject_id"] = clean[k]
            for k in ("session", "sessionid"):
                if clean.get(k) and not hints.get("session_id"):
                    hints["session_id"] = clean[k]
    return rows, hints


def _find_log_row(
    rows: list[dict[str, str]], tsv: Path, who: dict[str, Any], attempt: int | None, aborted: bool, same_task: list[int]
) -> int | None:
    """Index of the session-log row that describes one events file, or None when the log cannot tell.

    `same_task` holds the run numbers of this task's other usable files, for logs without a run column.
    """
    named = [i for i, r in enumerate(rows)
             if re.split(r"[\\/]", r.get("eventstsv") or r.get("file") or "")[-1] == tsv.name]
    if named:
        return named[-1]

    def is_aborted(i: int) -> bool:
        return _is_aborted(rows[i])

    def agrees(theirs: str, ours: str) -> bool:
        return not theirs or not ours or theirs == ours

    found = [
        i
        for i, r in enumerate(rows)
        if normalize_task_name(r.get("task") or r.get("taskname") or "") == who["task"]
        and agrees(_session_label(r.get("session") or r.get("sessionid")), who["session"])
        and agrees(_label(r.get("subject") or r.get("subjectid"), "sub").upper(), who["subject"])
    ]
    if any(rows[i].get("run") for i in found):
        found = [i for i in found if _safe_int(rows[i].get("run"), -1) == (who["run"] or 1)]
        if attempt is not None and any(rows[i].get("attempt") for i in found):
            found = [i for i in found if _safe_int(rows[i].get("attempt"), -1) == attempt]
        # The file kept in func/ is the attempt that finished; a file under aborted/ is one that did not
        found = [i for i in found if is_aborted(i) == aborted] or found
        return max(found, key=lambda i: (_safe_int(rows[i].get("attempt"), 0), i), default=None)
    found = [i for i in found if not is_aborted(i)]
    if aborted or len(found) != len(same_task):
        return None
    return found[sorted(same_task).index(who["run"] or 1)]


def _parse_registries(registry_files: list[Path]) -> dict[str, str]:
    hints: dict[str, str] = {}
    for p in registry_files:
        data = _load_json(p)
        if data:
            for k in ("subject", "subject_id", "participant_id", "Subject"):
                if data.get(k) and not hints.get("subject_id"):
                    hints["subject_id"] = str(data[k])
            for k in ("session", "session_id", "Session"):
                if data.get(k) and not hints.get("session_id"):
                    hints["session_id"] = str(data[k])
            for k in ("acq_date", "session_date", "date"):
                if data.get(k) and not hints.get("acq_date"):
                    m = re.search(r"(\d{4}-\d{2}-\d{2})", str(data[k]))
                    if m:
                        hints["acq_date"] = m.group(1)
    return hints


def parse_behavior_folder(behavior_path: str | Path) -> dict[str, Any]:
    """Parse a Stim-PC behavior directory into BehaviorRun records, sourcedata files, and detected metadata.

    Returns:
        {
            "behavior_runs": list[BehaviorRun],
            "sourcedata_files": list[str],
            "detected_subject_id": str,
            "detected_session_id": str,
            "detected_acq_date": str,
            "log_order": dict[str, int],   # events_tsv -> row in the session log, where it has one
            "warnings": list[str],
        }
    """
    root = Path(behavior_path)
    if not root.exists():
        raise FileNotFoundError(f"Behavior folder not found: {root}")

    all_files = list(_visible_files(root))
    events_tsvs: list[Path] = []
    session_logs: list[Path] = []
    registries: list[Path] = []
    sourcedata_files: list[Path] = []
    unrecognized: list[str] = []
    aux_by_kind: dict[str, list[str]] = defaultdict(list)

    for p in all_files:
        name = p.name
        lower = name.lower()
        if lower.endswith("_events.tsv"):
            events_tsvs.append(p)
            continue
        if lower.endswith("_events.json"):
            continue
        if lower.endswith("session_log.tsv"):
            session_logs.append(p)
            sourcedata_files.append(p)
            continue
        if lower.endswith("registry.json"):
            registries.append(p)
            sourcedata_files.append(p)
            continue
        if any(pat.match(name) for pat in _AUX_BEHAVIOR_PATTERNS):
            sourcedata_files.append(p)
            if "keypresses" in lower:
                aux_by_kind["production"].append(str(p))
            elif lower.startswith("kan_langloc_") and lower.endswith(".mat"):
                aux_by_kind["readinglocalizer"].append(str(p))
            elif "diary" in lower and lower.endswith(".txt"):
                aux_by_kind["alm"].append(str(p))
        else:
            unrecognized.append(str(p.relative_to(root)))

    log_rows, log_hints = _parse_session_logs(session_logs)
    reg_hints = _parse_registries(registries)

    detected_sub = log_hints.get("subject_id") or reg_hints.get("subject_id") or ""
    detected_ses = log_hints.get("session_id") or reg_hints.get("session_id") or ""
    detected_date = reg_hints.get("acq_date") or ""
    warnings: list[str] = []
    if unrecognized:
        shown = ", ".join(unrecognized[:5]) + (", ..." if len(unrecognized) > 5 else "")
        warnings.append(f"{len(unrecognized)} behavior file(s) are of no known type and will not be staged: {shown}")

    metas: dict[Path, dict[str, Any]] = {}
    for tsv in events_tsvs:
        sidecar = tsv.with_name(tsv.name[:-4] + ".json")
        metas[tsv] = _load_json(sidecar)
        if sidecar.is_file() and not metas[tsv]:
            warnings.append(f"Unreadable or empty behavior JSON: {sidecar.name}")
    claims = {tsv: _events_identity(tsv, metas[tsv]) for tsv in events_tsvs}

    behavior_runs: list[dict[str, Any]] = []
    log_order: dict[str, int] = {}
    for idx, tsv in enumerate(events_tsvs, start=1):
        sidecar = tsv.with_name(tsv.name[:-4] + ".json")
        meta = metas[tsv]
        who = claims[tsv]
        aborted = _is_under_aborted(tsv, root)
        detected_sub = detected_sub or who["subject"]
        detected_ses = detected_ses or who["session"]

        # Task name
        m_task = re.search(r"task-([A-Za-z0-9]+)", tsv.name, re.IGNORECASE)
        raw_task = str(meta.get("TaskName") or (m_task.group(1) if m_task else "")).strip()
        if not raw_task:
            # Try inferring from filename stem
            raw_task = tsv.name.replace("_events.tsv", "")
        task = normalize_task_name(raw_task)

        # Run & Attempt
        run_num = who["run"] or 1
        m_att = re.search(r"attempt-?(\d+)", tsv.name, re.IGNORECASE)
        attempt = _safe_int(meta.get("Attempt"), int(m_att.group(1)) if m_att else 0) or None

        # Status & TriggerWallClock (fallback to session_log.tsv if missing)
        status = str(meta.get("Status") or meta.get("status") or "").strip().lower()
        trigger_wc = who["trigger"]
        same_task = [
            claims[t]["run"] or 1
            for t in events_tsvs
            if (claims[t]["subject"], claims[t]["session"], claims[t]["task"])
            == (who["subject"], who["session"], who["task"])
            and not _is_under_aborted(t, root)
        ]
        row_idx = _find_log_row(log_rows, tsv, {**who, "task": task}, attempt, aborted, same_task)
        if row_idx is not None:
            row = log_rows[row_idx]
            log_order[str(tsv)] = row_idx
            status = status or row.get("status", "").lower()
            trigger_wc = trigger_wc or row.get("triggerwallclock", "")
            attempt = attempt or _safe_int(row.get("attempt"), 0) or None
        attempt_num = attempt or 1

        if aborted:
            status = "aborted"
        elif not status:
            status = "completed"

        t_wc, wc_date = _parse_iso_time_of_day(trigger_wc)
        if trigger_wc and t_wc is None:
            warnings.append(f"Trigger time {trigger_wc!r} of {tsv.name} could not be read; it cannot be matched by clock.")
        if wc_date and not detected_date:
            detected_date = wc_date

        onset_shift = _safe_float(meta.get("OnsetShiftAdded_s"), 0.0)
        n_events, last_event_s = _read_events_stats(tsv)

        aux: list[str] = []
        if task == "production":
            aux = list(aux_by_kind.get("production", []))
        elif task == "readinglocalizer":
            aux = list(aux_by_kind.get("readinglocalizer", []))
        elif task.startswith("alm"):
            aux = list(aux_by_kind.get("alm", []))

        notes = ""
        if status == "aborted":
            notes = f"Aborted run excluded from automatic matching ({tsv.relative_to(root)})."
            warnings.append(f"Excluded aborted behavior run: {tsv.relative_to(root)}")

        behavior_runs.append(
            {
                "id": f"b-{idx:03d}",
                "task": task,
                "run": run_num,
                "attempt": attempt_num,
                "status": status,
                "trigger_wallclock": trigger_wc,
                "events_tsv": str(tsv),
                "events_json": str(sidecar) if sidecar.is_file() else "",
                "onset_shift_added_s": onset_shift,
                "n_events": n_events,
                "last_event_s": last_event_s,
                "matched_series_id": "",
                "auxiliary_files": aux,
                "notes": notes,
            }
        )

    # Normalize detected IDs safely without failing if folder had odd naming
    norm_sub = ""
    if detected_sub:
        try:
            norm_sub = bids_schema.normalize_subject_id(detected_sub, uppercase=True)
        except ValueError:
            norm_sub = ""
    norm_ses = ""
    if detected_ses:
        try:
            norm_ses = bids_schema.normalize_session_id(detected_ses, default=None)
        except ValueError:
            norm_ses = ""

    return {
        "behavior_runs": behavior_runs,
        "sourcedata_files": sorted({str(p) for p in sourcedata_files}),
        "detected_subject_id": norm_sub,
        "detected_session_id": norm_ses,
        "detected_acq_date": detected_date,
        "log_order": log_order,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Matching BOLD runs to Stim-PC logs, as one session
# ---------------------------------------------------------------------------


def _clock_groups(
    runs: list[tuple[dict[str, Any], float]], aborted: list[list[float]]
) -> list[tuple[int, float, list[dict[str, Any]]]]:
    """Runs that agree on the stim-minus-scan clock offset, as (votes, offset, scans), most votes first.

    `runs` holds (scan, trigger minus scan start). `aborted` holds the same differences between the aborted logs and
    each scan without events: an aborted run stages nothing, but is one more vote for the offset it agrees with.
    """

    def near(diff: float, offset: float) -> bool:
        return abs(_wrap_day_diff(diff - offset)) <= CLOCK_EXACT_TOL_S

    groups = []
    while runs:
        group = max(([(s, d) for s, d in runs if near(d, c)] for _, c in runs), key=len)
        offset = round(median(d for _, d in group), 3)
        votes = len(group) + sum(any(near(d, offset) for d in diffs) for diffs in aborted)
        groups.append((votes, offset, [s for s, _ in group]))
        runs = [(s, d) for s, d in runs if all(s is not g for g, _ in group)]
    return sorted(groups, key=lambda g: -g[0])


def _visit_days(stamps: Iterable[tuple[str, float | None]]) -> dict[str, str]:
    """First day of the visit each date belongs to: a visit that runs past midnight has two.

    `stamps` holds (date, seconds since midnight) of scans and logs; a date without times is left out.
    """
    times: dict[str, list[float]] = defaultdict(list)
    for day, seconds in stamps:
        try:
            midnight = datetime.fromisoformat(day).toordinal() * 86400.0
        except ValueError:
            continue
        if seconds is not None:
            times[day].append(midnight + seconds)
    first: dict[str, str] = {}
    before = ""
    for day in sorted(times):
        same = before and min(times[day]) - max(times[before]) <= VISIT_GAP_S
        first[day] = first[before] if same else day
        before = day
    return first


def _scan_stamps(series_list: list[dict[str, Any]]) -> list[tuple[str, float | None]]:
    return [(s.get("acquisition_date") or "", _scan_seconds(s)) for s in series_list]


def _log_stamps(runs: list[dict[str, Any]]) -> list[tuple[str, float | None]]:
    return [_parse_iso_time_of_day(b.get("trigger_wallclock") or "")[::-1] for b in runs]


def _single_scan_date(scan_dates: list[str], series_list: list[dict[str, Any]]) -> str:
    """Date on which the scans started, '' when they are of several visits or have no date."""
    days = _visit_days(_scan_stamps(series_list))
    return scan_dates[0] if len({days.get(d, d) for d in scan_dates}) == 1 else ""


def _task_fits(hints: set[str], task: str) -> bool:
    return not hints or not task or task in hints


def _behavior_visits(
    runs: list[dict[str, Any]],
    claims: list[dict[str, Any]],
    series_list: list[dict[str, Any]],
    scan_date: str,
    subject: str,
    session: str,
) -> list[list[int]]:
    """Group logs by subject and day: one clock offset can only hold within a visit.

    Keeps the groups that fit the typed subject, the scan date and the typed session, in that order, as
    long as any group does. Whatever still disagrees is reported by revalidate_plan.
    """
    days = {
        sub: _visit_days(
            _scan_stamps(series_list) + _log_stamps([b for b, who in zip(runs, claims) if who["subject"] in ("", sub)])
        )
        for sub in {who["subject"] for who in claims}
    }
    groups: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for j, who in enumerate(claims):
        day = who["date"] or _parse_iso_time_of_day(runs[j].get("trigger_wallclock") or "")[1]
        day = days[who["subject"]].get(day, day)
        groups[(who["subject"], day, "" if day else who["session"])].append(j)
    # Logs that do not say who or when join the one visit that says more and does not contradict them
    for key in sorted(groups, key=lambda k: (bool(k[1]), bool(k[0]))):
        homes = [
            k
            for k in groups
            if (bool(k[1]), bool(k[0])) > (bool(key[1]), bool(key[0]))
            and (not key[0] or not k[0] or k[0] == key[0])
            and (not key[1] or k[1] == key[1])
            and (not key[2] or {claims[j]["session"] for j in groups[k]} <= {"", key[2]})
        ]
        if len(homes) == 1:
            groups[homes[0]].extend(groups.pop(key))
    kept = list(groups.items())
    for fits in (
        lambda key, js: subject and key[0] in ("", subject),
        lambda key, js: scan_date and key[1] == days[key[0]].get(scan_date, scan_date),
        lambda key, js: session and any(_same_session(claims[j]["session"], session) for j in js),
    ):
        kept = [(key, js) for key, js in kept if fits(key, js)] or kept
    return [sorted(js) for _, js in kept]


def _same_session(a: str, b: str) -> bool:
    return bool(a) and bool(b) and a.lstrip("0").upper() == b.lstrip("0").upper()


def _clock_alignments(
    scans: list[dict[str, Any]], hints: list[set[str]], runs: list[dict[str, Any]], members: list[int]
) -> list[dict[str, Any]]:
    """Every distinct pairing of scans and logs that one constant clock offset allows.

    Each has `offset`, `pairs` {scan index: (log index, signed residual)}, `agree` (runs within
    CLOCK_EXACT_TOL_S) and `total`. An aborted log may pair with an excluded (too short) scan: it stages
    nothing but still tells how far the clocks are apart.
    """
    edges = []
    for i, s in enumerate(scans):
        ts = _scan_seconds(s)
        for j in members:
            tb = _log_seconds(runs[j])
            if ts is None or tb is None or _is_aborted(runs[j]) == bool(s.get("include")):
                continue
            if _task_fits(hints[i], runs[j].get("task") or ""):
                edges.append((i, j, _wrap_day_diff(tb - ts)))

    def pair_up(offset: float) -> dict[int, tuple[int, float]]:
        near = sorted((abs(r), i, j, r) for i, j, diff in edges
                      if abs(r := _wrap_day_diff(diff - offset)) <= CLOCK_MATCH_TOL_S)
        pairs: dict[int, tuple[int, float]] = {}
        taken: set[int] = set()
        for _, i, j, r in near:
            if i not in pairs and j not in taken:
                pairs[i] = (j, r)
                taken.add(j)
        return pairs

    found: dict[frozenset[tuple[int, int]], dict[str, Any]] = {}
    for start in sorted({round(diff, 2) for _, _, diff in edges}):
        close = [r for _, r in pair_up(start).values() if abs(r) <= CLOCK_EXACT_TOL_S]
        offset = _wrap_day_diff(start + median(close)) if close else start
        pairs = pair_up(offset)
        if not pairs:
            continue
        agree = sum(abs(r) <= CLOCK_EXACT_TOL_S for _, r in pairs.values())
        key = frozenset((i, j) for i, (j, _) in pairs.items())
        if key not in found or agree > found[key]["agree"]:
            found[key] = {"offset": offset, "pairs": pairs, "agree": agree, "total": len(pairs), "key": key}
    return list(found.values())


def _match_by_order(
    scans: list[dict[str, Any]],
    hints: list[set[str]],
    runs: list[dict[str, Any]],
    members: list[int],
    matched: dict[int, int],
    offset: float | None,
    log_order: dict[str, int],
) -> dict[int, int]:
    """Pair runs the clock could not judge because a time is missing on one side.

    A log goes to a scan only if it fits between the clock-matched runs around it, and only when scans
    and logs that could belong together are equally many: with one log missing, order says nothing.
    Order means trigger time or session-log row, never the file name.
    """

    def row(j: int) -> int | None:
        return log_order.get(str(runs[j].get("events_tsv") or ""))

    def fits(i: int, j: int) -> bool:
        ts, tb = _scan_seconds(scans[i]), _log_seconds(runs[j])
        if ts is not None and tb is not None:
            return False  # both timed: the clock already ruled this pair out
        if not _task_fits(hints[i], runs[j].get("task") or ""):
            return False
        if tb is not None and offset is not None:
            for k, other in enumerate(scans):
                t = _scan_seconds(other)
                if t is not None and (k < i) != (_wrap_day_diff(tb - offset - t) > 0):
                    return False
        if row(j) is not None:
            for k, m in matched.items():
                if row(m) is not None and (k < i) != (row(m) < row(j)):
                    return False
        return True

    free_scans = [i for i, s in enumerate(scans) if s.get("include") and i not in matched]
    free_logs = [j for j in members if j not in matched.values() and not _is_aborted(runs[j])]
    options = {i: {j for j in free_logs if fits(i, j)} for i in free_scans}
    result: dict[int, int] = {}
    todo = [i for i in free_scans if options[i]]
    while todo:
        # Grow one group of scans and logs that compete with each other
        group, logs = {todo[0]}, set(options[todo[0]])
        while more := {i for i in todo if i not in group and options[i] & logs}:
            group |= more
            logs = set().union(*(options[i] for i in group))
        todo = [i for i in todo if i not in group]
        if len(group) != len(logs):
            continue
        if len(logs) == 1 or all(_log_seconds(runs[j]) is not None for j in logs):
            ranked = sorted(logs, key=lambda j: _log_stamps([runs[j]]))
        elif all(row(j) is not None for j in logs):
            ranked = sorted(logs, key=lambda j: row(j) or 0)
        elif len({runs[j].get("task") for j in logs}) == 1 and len({runs[j].get("run") for j in logs}) == len(logs):
            ranked = sorted(logs, key=lambda j: runs[j].get("run") or 0)  # runs of one task are numbered in order
        else:
            continue
        pairs = list(zip(sorted(group), ranked))
        if all(j in options[i] for i, j in pairs):
            result.update(pairs)
    return result


def _match_bold_to_behavior(
    series_list: list[dict[str, Any]],
    behavior_runs: list[dict[str, Any]],
    scan_date: str = "",
    subject: str = "",
    session: str = "",
    log_order: dict[str, int] | None = None,
) -> float | None:
    """Assign Stim-PC logs to the included task BOLDs and return the stim-minus-scan clock offset.

    The offset is the one most runs agree on. The runs of a pairing are "ambiguous" when another offset
    explains about as many runs with other partners, or when fewer than two runs agree on the offset.
    """
    scans = [s for s in series_list if s.get("modality") == "bold_task"]
    if not any(s.get("include") for s in scans) or not behavior_runs:
        return None
    hints = [
        _infer_task_hints(s.get("series_description", ""), s.get("protocol_name", ""), s.get("task", ""))
        for s in scans
    ]
    claims = [
        _events_identity(Path(b.get("events_tsv") or ""), _load_json(b.get("events_json"))) for b in behavior_runs
    ]
    visits = _behavior_visits(behavior_runs, claims, series_list, scan_date, subject, session)

    def misfit(a: dict[str, Any]) -> float:
        """How badly the logs' length differs from the scans' (only ranks equally good alignments)."""
        return sum(
            abs(_safe_float(scans[i].get("duration_s")) - _safe_float(behavior_runs[j].get("last_event_s")))
            for i, (j, _) in a["pairs"].items()
        )

    alignments = [
        {**a, "visit": v} for v, members in enumerate(visits)
        for a in _clock_alignments(scans, hints, behavior_runs, members)
    ]
    alignments.sort(key=lambda a: (-a["agree"], -a["total"], misfit(a), abs(a["offset"])))
    matched: dict[int, int] = {}
    offset: float | None = None
    visit = 0 if len(visits) == 1 else None

    def assign(i: int, j: int, confidence: str, residual: float | None, note: str = "") -> None:
        s, b, run = scans[i], behavior_runs[j], claims[j]["run"]
        matched[i] = j
        s["task"] = b.get("task") or s.get("task", "")
        s["matched_events_tsv"] = b.get("events_tsv", "")
        s["matched_events_json"] = b.get("events_json", "")
        s["match_confidence"] = confidence
        s["clock_residual_signed_s"] = None if residual is None else round(residual, 3)
        s["clock_residual_s"] = None if residual is None else round(abs(residual), 3)
        s["behavior_run"] = run
        s["run"] = run or s.get("run", 0)
        b["matched_series_id"] = s.get("id", "")
        if note:
            s.setdefault("warnings", []).append(_MATCH_NOTE + note)

    if alignments:
        best = alignments[0]
        offset, visit = best["offset"], best["visit"]
        rivals = [
            a
            for a in alignments[1:]
            if a["agree"] >= best["agree"] or (a["total"] >= best["total"] and best["agree"] - a["agree"] < 2)
        ]
        lonely = best["agree"] < (3 if abs(offset) > CLOCK_OFFSET_WARN_S else 2)
        for i, (j, residual) in sorted(best["pairs"].items()):
            if not scans[i].get("include"):
                matched[i] = j  # clock evidence only
                continue
            other = next((a for a in rivals if a["pairs"].get(i, (None,))[0] != j), None)
            if other is not None:
                there = other["pairs"].get(i)
                note = (
                    f"it fits a clock offset of {offset:+.0f} s, but {other['offset']:+.0f} s explains about as many runs and "
                    + (f"would give {Path(behavior_runs[there[0]]['events_tsv']).name}." if there else "would leave this scan without a log.")
                )
                assign(i, j, "ambiguous", residual, note)
            elif lonely:
                note = (
                    f"only {best['agree']} run(s) support the clock offset of {offset:+.0f} s, too few to cross-check it."
                )
                assign(i, j, "ambiguous", residual, note)
            else:
                assign(i, j, "exact" if abs(residual) <= CLOCK_EXACT_TOL_S else "clock", residual)

    if visit is not None:
        for i, j in _match_by_order(
            scans, hints, behavior_runs, visits[visit], dict(matched), offset, log_order or {}
        ).items():
            missing = "scan has no usable acquisition time" if _scan_seconds(scans[i]) is None else "log has no trigger time"
            assign(i, j, "order", None, f"the {missing}.")
    return None if offset is None else round(offset, 3)


# ---------------------------------------------------------------------------
# Public inspection APIs: inspect_raw & inspect_bids
# ---------------------------------------------------------------------------


def _purge_work_dirs() -> None:
    """Remove conversion folders left by earlier inspections: already staged, or over a day old."""
    for old in Path(tempfile.gettempdir()).glob(_WORK_DIR_PREFIX + "*"):
        try:
            if old.is_symlink() or not old.is_dir():
                continue
            if (old / _STAGED_MARKER).exists() or time.time() - old.stat().st_mtime > _WORK_DIR_MAX_AGE_S:
                shutil.rmtree(old, ignore_errors=True)
        except OSError:
            continue


def _new_plan(**fields: Any) -> dict[str, Any]:
    """IngestPlan with every contract key present."""
    plan: dict[str, Any] = {
        "mode": "raw_dicom",
        "work_dir": "",
        "subject_id": "",
        "session_id": "",
        "population": "stroke",
        "acq_date": "",
        "response_hand": "n/a",
        "notes": "",
        "allow_no_t1w": False,
        "lesion_mask_path": "",
        "dicom_inputs": [],
        "behavior_input": "",
        "bids_input": "",
        "clock_offset_s": None,
        "series": [],
        "behavior_runs": [],
        "sourcedata_files": [],
        "fmap_summary": {
            "task_pair_valid": False,
            "task_pair_dirs": [],
            "hcp_pair_valid": False,
            "hcp_pair_dirs": [],
            "messages": [],
        },
        "behavior_subject_id": "",
        "behavior_session_id": "",
        "behavior_date": "",
        "scan_date": "",
        "input_identity": {"patients": 0, "studies": 0, "scan_dates": []},
        "issues": [],
        "confirmed_issue_ids": [],
        "warnings": [],
        "errors": [],
        "can_stage": False,
    }
    return {**plan, **fields}


def inspect_raw(
    dicom_paths: str | Path | list[str | Path],
    behavior_path: str | Path = "",
    subject_id: str = "",
    session_id: str = "",
    population: str = "stroke",
    response_hand: str = "n/a",
    dcm2niix_path: str = "",
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Convert/inspect raw DICOM folders or .zip archives (or pre-converted NIfTIs) + Stim-PC behavior."""
    if isinstance(dicom_paths, (str, Path)):
        raw_inputs = [Path(dicom_paths).expanduser()]
    else:
        raw_inputs = [Path(p).expanduser() for p in dicom_paths]
    if not raw_inputs:
        raise ValueError("dicom_paths must contain at least one directory or .zip archive")

    for inp in raw_inputs:
        if not inp.exists():
            raise FileNotFoundError(f"DICOM input not found: {inp}")

    _purge_work_dirs()
    work_dir = Path(tempfile.mkdtemp(prefix=_WORK_DIR_PREFIX)).resolve()
    try:
        return _inspect_raw(
            raw_inputs, work_dir, behavior_path, subject_id, session_id, population, response_hand, dcm2niix_path, progress_cb
        )
    except BaseException:
        shutil.rmtree(work_dir, ignore_errors=True)  # may hold unzipped DICOMs
        raise


def _run_dcm2niix(binary: str, source: Path, out_dir: Path, name: str) -> tuple[list[tuple[Path, Path | None]], str]:
    """Convert one input. Returns (NIfTI/JSON pairs, warning or '')."""
    depth = _dicom_folder_depth(source)
    if depth > 9:  # dcm2niix cannot search deeper and would leave those series out without a word
        raise ValueError(f"DICOM files in {name} sit {depth} folder levels down; choose a folder closer to the images.")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "-z", "y", "-b", "y", "-ba", "y", "-f", "%s_%p_%d", "-d", "9", "-o", str(out_dir), str(source)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    pairs = _find_nifti_json_pairs(out_dir)
    if proc.returncode != 0 and not pairs:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"dcm2niix failed on {name} (exit {proc.returncode}): {detail}")
    if proc.returncode != 0:
        return pairs, (
            f"dcm2niix exited with status {proc.returncode} on {name}, but produced {len(pairs)} NIfTI series."
        )
    return pairs, ""


def _inspect_raw(
    raw_inputs: list[Path],
    work_dir: Path,
    behavior_path: str | Path,
    subject_id: str,
    session_id: str,
    population: str,
    response_hand: str,
    dcm2niix_path: str,
    progress_cb: ProgressCallback | None,
) -> dict[str, Any]:
    ingest_warnings: list[str] = []
    total = len(raw_inputs)
    # Inputs are named by number in messages: PACS exports often carry the patient's name in the file name
    names = [f"input {i}/{total}" for i in range(1, total + 1)]

    # 1. Who is in here? Read it from the headers before converting anything (-ba y drops it).
    survey = _IdentitySurvey()
    sources: list[tuple[Path, bool, list[tuple[Path, Path | None]]]] = []
    for idx, inp in enumerate(raw_inputs):
        source_dir = inp
        if inp.is_file() and inp.suffix.lower() == ".zip":
            _emit_progress(progress_cb, "dcm2niix", 0.0, f"Extracting archive ({names[idx]})...")
            source_dir = _safe_extract_zip(inp, work_dir / f"unzipped_{idx:02d}")
        elif not inp.is_dir():
            raise ValueError(f"Unsupported DICOM input (expected directory or .zip): {inp}")
        _emit_progress(progress_cb, "dcm2niix", 0.0, f"Reading scan headers ({names[idx]})...")
        pairs = _find_nifti_json_pairs(source_dir)
        has_dicoms = _dicom_folder_depth(source_dir) >= 0
        if has_dicoms or not pairs:
            survey.add_folder(source_dir)
            if pairs:
                ingest_warnings.append(
                    f"{names[idx]} holds DICOMs and {len(pairs)} NIfTI file(s); only the DICOMs were used."
                )
        else:
            for _, sidecar in pairs:
                survey.add_sidecar(_load_json(sidecar))
        sources.append((source_dir, has_dicoms or not pairs, pairs))
    identity = survey.summary()

    # 2. Convert, unless the input mixes people: that has to be sorted out first
    discovered_pairs: list[tuple[Path, Path | None]] = []
    converted_any = False
    if identity["patients"] <= 1:
        for idx, (source_dir, convert, pairs) in enumerate(sources):
            if not convert:
                _emit_progress(
                    progress_cb, "dcm2niix", (idx + 0.8) / total, f"Using {len(pairs)} pre-converted NIfTI series ({names[idx]})..."
                )
                discovered_pairs.extend(pairs)
                continue
            dcm2niix_bin = find_dcm2niix(dcm2niix_path)
            if not dcm2niix_bin:
                raise FileNotFoundError(
                    "dcm2niix not found. Install dcm2niix (e.g. `brew install dcm2niix`) "
                    "or set dcm2niix_path in the active profile."
                )
            _emit_progress(progress_cb, "dcm2niix", idx / total, f"Converting DICOM folder {idx + 1}/{total}...")
            new_pairs, warning = _run_dcm2niix(
                dcm2niix_bin, source_dir, work_dir / "converted" / f"input_{idx:02d}", names[idx]
            )
            if warning:
                ingest_warnings.append(warning)
            discovered_pairs.extend(new_pairs)
            converted_any = True
    for source_dir, convert, _ in sources:
        if source_dir.parent == work_dir and (convert or identity["patients"] > 1):
            shutil.rmtree(source_dir, ignore_errors=True)  # identified DICOMs: not needed once converted
    if not any(work_dir.iterdir()):
        work_dir.rmdir()

    _emit_progress(progress_cb, "classify", 0.85, f"Classifying {len(discovered_pairs)} converted series...")

    series_list = [_classify_single_series(nii, sidecar) for nii, sidecar in discovered_pairs]
    for s in series_list:
        days = survey.series_dates.get(s["series_number"], set())
        if not s["acquisition_date"] and len(days) == 1:
            s["acquisition_date"] = next(iter(days))
    if converted_any:
        lost = sorted(survey.image_series - {s["series_number"] for s in series_list})
        if lost:
            ingest_warnings.append(
                f"dcm2niix wrote no NIfTI for series {', '.join(map(str, lost))}. Check the input if one of them is needed."
            )
    # Series numbers restart when the console is restarted, so several studies are ordered by time
    by_time = identity["studies"] > 1 or len(identity["scan_dates"]) > 1
    series_list.sort(
        key=lambda s: (
            (s["acquisition_date"], _scan_seconds(s) or 0.0) if by_time else ("", 0.0),
            s["series_number"],
            _scan_seconds(s) or 0.0,
            s["source_nifti"],
        )
    )
    for idx, s in enumerate(series_list, start=1):
        s["id"] = f"s-{idx:03d}"

    _apply_anat_dc_preference(series_list)
    _sort_generic_fieldmaps(series_list)
    scan_dates = identity["scan_dates"] or sorted({s["acquisition_date"] for s in series_list if s["acquisition_date"]})
    identity["scan_dates"] = scan_dates
    scan_date = _single_scan_date(scan_dates, series_list)

    # 3. Behavior folder parsing & session-wide matching
    beh_info: dict[str, Any] = {}
    if behavior_path:
        _emit_progress(progress_cb, "behavior", 0.92, "Parsing Stim-PC behavior folder...")
        behavior_path = str(Path(behavior_path).expanduser())
        beh_info = parse_behavior_folder(behavior_path)
        ingest_warnings.extend(beh_info["warnings"])
    behavior_runs: list[dict[str, Any]] = beh_info.get("behavior_runs", [])
    _match_bold_to_behavior(
        series_list,
        behavior_runs,
        scan_date=scan_date,
        subject=_label(subject_id, "sub").upper(),
        session=_session_label(session_id),
        log_order=beh_info.get("log_order"),
    )

    # 4. Fill in what the user left blank, from the matched logs before the folder as a whole
    matched = [
        _events_identity(Path(s["matched_events_tsv"]), _load_json(s["matched_events_json"]))
        for s in series_list
        if s["matched_events_tsv"]
    ]

    def from_logs(field: str, folder_value: str) -> str:
        values = {who[field] for who in matched if who[field]}
        if not values:
            values = {
                _events_identity(Path(b["events_tsv"]), _load_json(b["events_json"]))[field] for b in behavior_runs
            } - {""}
            if len(values) > 1:
                return "?"  # several people or visits and no way to tell which: the user has to say
        return values.pop() if len(values) == 1 else folder_value

    beh_sub = from_logs("subject", beh_info.get("detected_subject_id", ""))
    beh_ses = from_logs("session", beh_info.get("detected_session_id", ""))
    typed_ses = (session_id or "").strip()
    if not typed_ses and not beh_ses:
        ingest_warnings.append(_DEFAULT_SESSION_NOTE)
    final_sub = (subject_id or "").strip() or beh_sub.strip("?")
    final_ses = typed_ses or ("01" if not beh_ses else beh_ses.strip("?"))

    plan = _new_plan(
        work_dir=str(work_dir) if work_dir.exists() else "",
        subject_id=final_sub,
        session_id=final_ses,
        population=(population or "stroke").strip().lower(),
        acq_date=scan_date or beh_info.get("detected_acq_date", ""),
        response_hand=(response_hand or "n/a").strip().lower(),
        dicom_inputs=[str(p) for p in raw_inputs],
        behavior_input=str(behavior_path) if behavior_path else "",
        series=series_list,
        behavior_runs=behavior_runs,
        sourcedata_files=beh_info.get("sourcedata_files", []),
        behavior_subject_id=beh_sub.strip("?"),
        behavior_session_id=beh_ses.strip("?"),
        behavior_date=beh_info.get("detected_acq_date", ""),
        scan_date=scan_date,
        input_identity=identity,
    )
    if ingest_warnings:
        plan["_ingest_warnings"] = list(ingest_warnings)

    _emit_progress(progress_cb, "validate", 0.98, "Validating BIDS plan and fieldmap pairs...")
    validated = revalidate_plan(plan)
    _emit_progress(progress_cb, "done", 1.0, "Inspection complete.")
    return validated


def _read_tsv_lookup(tsv_path: Path, key_col: str, target_key: str) -> dict[str, str]:
    if not tsv_path.is_file():
        return {}
    try:
        _, rows = _events_rows(tsv_path)
    except (OSError, csv.Error):
        return {}
    for row in rows:
        if (row.get(key_col) or "").strip().lower() == target_key.lower():
            return {str(k).strip(): (str(v).strip() if v is not None else "") for k, v in row.items() if k}
    return {}


def inspect_bids(
    bids_path: str | Path,
    subject_id: str = "",
    session_id: str = "",
    population: str = "stroke",
    response_hand: str = "n/a",
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Inspect an existing BIDS root, sub-<ID> folder, or ses-<SES> folder into an IngestPlan."""
    root_input = Path(bids_path).expanduser()
    if not root_input.exists() or not root_input.is_dir():
        raise FileNotFoundError(f"BIDS directory not found: {root_input}")

    subject_id = (subject_id or "").strip()
    session_id = (session_id or "").strip()

    _emit_progress(progress_cb, "inspect_bids", 0.1, f"Scanning BIDS path {root_input.name}...")

    ses_dir: Path | None = None
    if root_input.name.lower().startswith("ses-"):
        ses_dir = root_input
        sub_dir = root_input.parent
        bids_root = sub_dir.parent
    elif root_input.name.lower().startswith("sub-"):
        sub_dir = root_input
        bids_root = sub_dir.parent
    else:
        bids_root = root_input
        sub_dirs = sorted(p for p in bids_root.iterdir() if p.is_dir() and p.name.lower().startswith("sub-"))
        if not sub_dirs:
            raise ValueError(f"No sub-* directory found under BIDS root: {bids_root}")
        if subject_id:
            want = bids_schema.normalize_subject_id(subject_id, uppercase=False).lower()
            matches = [p for p in sub_dirs if p.name[4:].lower() == want]
            if not matches:
                raise FileNotFoundError(f"Subject sub-{want} not found under {bids_root}")
            sub_dir = matches[0]
        elif len(sub_dirs) == 1:
            sub_dir = sub_dirs[0]
        else:
            raise ValueError(
                f"Multiple subjects found under {bids_root} ({', '.join(p.name for p in sub_dirs)}); "
                "specify subject_id."
            )

    raw_sub_label = sub_dir.name[4:] if sub_dir.name.lower().startswith("sub-") else ""
    if ses_dir is None:
        ses_dirs = sorted(p for p in sub_dir.iterdir() if p.is_dir() and p.name.lower().startswith("ses-"))
        if session_id:
            want_ses = bids_schema.normalize_session_id(session_id, default=None).lower()
            matches = [p for p in ses_dirs if p.name[4:].lower() == want_ses]
            if matches:
                ses_dir = matches[0]
            elif ses_dirs:
                raise FileNotFoundError(f"Session ses-{want_ses} not found under {sub_dir}")
        elif len(ses_dirs) == 1:
            ses_dir = ses_dirs[0]
        elif ses_dirs:
            raise ValueError(
                f"{sub_dir.name} holds several sessions ({', '.join(p.name for p in ses_dirs)}); "
                "enter the session to import, or choose its ses-* folder. Each session is imported on its own."
            )

    raw_ses_label = ses_dir.name[4:] if ses_dir is not None else (session_id or "01")
    scan_dir = ses_dir if ses_dir is not None else sub_dir

    norm_sub = bids_schema.normalize_subject_id(subject_id or raw_sub_label, uppercase=True)
    norm_ses = bids_schema.normalize_session_id(session_id or raw_ses_label, default="01")

    # Preserve existing participants.tsv / sessions.tsv metadata
    part_row = _read_tsv_lookup(bids_root / "participants.tsv", "participant_id", f"sub-{raw_sub_label}")
    sess_tsv_candidates = sorted(sub_dir.glob("*_sessions.tsv"))
    sess_row: dict[str, str] = {}
    if sess_tsv_candidates:
        sess_row = _read_tsv_lookup(sess_tsv_candidates[0], "session_id", f"ses-{raw_ses_label}")

    resolved_pop = (population or "stroke").strip().lower()
    if part_row.get("population") and part_row["population"].lower() in bids_schema.VALID_POPULATIONS:
        resolved_pop = part_row["population"].lower()

    resolved_hand = (response_hand or "n/a").strip().lower()
    for candidate_row in (sess_row, part_row):
        hand_val = (candidate_row.get("response_hand") or "").strip().lower()
        if hand_val in ("left", "right"):
            resolved_hand = hand_val
            break

    acq_date = ""
    for candidate in (
        sess_row.get("acq_time"),
        sess_row.get("session_date"),
        part_row.get("session_date"),
    ):
        if candidate and candidate.lower() != "n/a":
            m = re.search(r"(\d{4}-\d{2}-\d{2})", candidate)
            acq_date = m.group(1) if m else candidate
            break

    notes = ""
    for candidate in (sess_row.get("note"), part_row.get("note")):
        if candidate and candidate.lower() != "n/a":
            notes = candidate
            break

    series_list: list[dict[str, Any]] = []
    behavior_runs: list[dict[str, Any]] = []
    ingest_warnings: list[str] = []
    series_counter = 0
    beh_counter = 0

    survey = _IdentitySurvey()

    def _add_bids_nifti(nii: Path, modality: str, generic_fmap: bool = False) -> None:
        nonlocal series_counter, beh_counter
        series_counter += 1
        stem = nii.name[:-7] if nii.name.endswith(".nii.gz") else nii.name[:-4]
        sidecar = nii.with_name(stem + ".json")
        meta = _resolve_bids_metadata(nii, bids_root)
        survey.add_sidecar(meta)
        try:
            hdr = bids_schema.read_nifti_header_info(nii)
            n_vols = int(hdr["n_volumes"])
            affine = hdr["affine"]
        except (OSError, ValueError):
            n_vols = 1
            affine = None

        entities, _ = _bids_entities(stem)
        entities = entities or {}

        tr_s = _safe_float(meta.get("RepetitionTime"), 0.0)
        pe_dir = str(meta.get("PhaseEncodingDirection") or "").strip()
        pe_label = entities.get("dir") or (bids_schema.pe_axis_to_label(pe_dir, affine) if pe_dir else "")
        run_num = _safe_int(entities.get("run"), 0)
        raw_img_type = meta.get("ImageType") or []
        image_type = [str(x) for x in raw_img_type] if isinstance(raw_img_type, list) else [str(raw_img_type)]
        series_desc = str(meta.get("SeriesDescription") or stem)
        protocol_name = str(meta.get("ProtocolName") or "")
        acq_time = str(meta.get("AcquisitionTime") or "")
        img_date = _extract_date_from_json(meta)
        duration_s = round(tr_s * n_vols, 3) if tr_s > 0 else 0.0

        task = ""
        fmap_acq = ""
        matched_tsv = ""
        matched_json = ""
        match_conf = "none"

        if modality == "fmap_task":
            fmap_acq = "task"
        elif modality == "fmap_hcp":
            fmap_acq = "hcp"
        elif modality == "bold_rest":
            task = bids_schema.REST_TASK
        elif modality == "bold_task":
            raw_task = entities.get("task") or str(meta.get("TaskName") or "")
            task = normalize_task_name(raw_task)
            ev_tsv = nii.with_name(stem.removesuffix("_bold") + "_events.tsv")
            ev_json = nii.with_name(stem.removesuffix("_bold") + "_events.json")
            if ev_tsv.is_file():
                beh_counter += 1
                matched_tsv = str(ev_tsv)
                matched_json = str(ev_json) if ev_json.is_file() else ""
                match_conf = "exact"
                ev_meta = _resolve_bids_metadata(ev_tsv, bids_root)
                who = _events_identity(ev_tsv, ev_meta)
                n_ev, last_ev = _read_events_stats(ev_tsv)
                behavior_runs.append(
                    {
                        "id": f"b-{beh_counter:03d}",
                        "task": task,
                        "run": who["run"] or 1,
                        "attempt": _safe_int(ev_meta.get("Attempt"), 1),
                        "status": str(ev_meta.get("Status") or "completed").lower(),
                        "trigger_wallclock": who["trigger"],
                        "events_tsv": matched_tsv,
                        "events_json": matched_json,
                        "onset_shift_added_s": _safe_float(ev_meta.get("OnsetShiftAdded_s"), 0.0),
                        "n_events": n_ev,
                        "last_event_s": last_ev,
                        "matched_series_id": f"s-{series_counter:03d}",
                        "auxiliary_files": [],
                        "notes": "",
                    }
                )
            else:
                match_conf = "unmatched"

        series_list.append(
            {
                "id": f"s-{series_counter:03d}",
                "include": True,
                "source_nifti": str(nii),
                "source_json": str(sidecar) if sidecar.is_file() else "",
                "series_number": _safe_int(meta.get("SeriesNumber"), series_counter),
                "series_description": series_desc,
                "protocol_name": protocol_name,
                "acquisition_time": acq_time,
                "acquisition_date": img_date,
                "modality": modality,
                "task": task,
                "run": run_num,
                "fmap_acq": fmap_acq,
                "pe_direction": pe_dir,
                "pe_label": pe_label,
                "tr_s": tr_s,
                "n_volumes": n_vols,
                "duration_s": duration_s,
                "image_type": image_type,
                "matched_events_tsv": matched_tsv,
                "matched_events_json": matched_json,
                "match_confidence": match_conf,
                "clock_residual_s": None,
                "clock_residual_signed_s": None,
                "apply_onset_correction": False,
                "behavior_run": None,
                "fmap_pairing": "none",
                "bids_relpath": "",
                "warnings": [],
                "errors": [],
                "_generic_fmap": generic_fmap,
            }
        )

    # Scan anat/, fmap/, func/
    def _unique_niftis(folder: Path, suffix: str) -> list[Path]:
        if not folder.is_dir():
            return []
        found: dict[str, Path] = {}
        for p in sorted(folder.glob(f"*_{suffix}.nii*")):
            if not p.is_file() or p.name.startswith("."):
                continue
            if p.name.endswith(".nii.gz"):
                found[p.name[:-7]] = p
            elif p.name.endswith(".nii"):
                found.setdefault(p.name[:-4], p)
        return [found[k] for k in sorted(found)]

    for nii in _unique_niftis(scan_dir / "anat", "T1w"):
        _add_bids_nifti(nii, "T1w")
    for nii in _unique_niftis(scan_dir / "anat", "T2w"):
        _add_bids_nifti(nii, "T2w")
    for nii in _unique_niftis(scan_dir / "fmap", "epi"):
        stem = nii.name[:-7] if nii.name.endswith(".nii.gz") else nii.name[:-4]
        entities, _ = _bids_entities(stem)
        acq = (entities or {}).get("acq", "").lower()
        desc = f"{stem} {_resolve_bids_metadata(nii, bids_root).get('SeriesDescription', '')}"
        if acq == "hcp" or (acq != "task" and _FMAP_HCP_RE.search(desc)):
            _add_bids_nifti(nii, "fmap_hcp")
        else:
            _add_bids_nifti(nii, "fmap_task", generic_fmap=acq != "task" and not _FMAP_TASK_RE.search(desc))
    for nii in _unique_niftis(scan_dir / "func", "bold"):
        stem = nii.name[:-7] if nii.name.endswith(".nii.gz") else nii.name[:-4]
        entities, _ = _bids_entities(stem)
        task_ent = normalize_task_name((entities or {}).get("task", ""))
        if task_ent == bids_schema.REST_TASK:
            _add_bids_nifti(nii, "bold_rest")
        else:
            _add_bids_nifti(nii, "bold_task")
    _file_linked_fieldmaps(series_list, bids_root)
    _sort_generic_fieldmaps(series_list, bids_root)

    handled = {s["source_nifti"] for s in series_list}
    left_out = [
        str(p.relative_to(scan_dir)) for p, _ in _find_nifti_json_pairs(scan_dir)
        if str(p) not in handled and (ses_dir is not None or not p.relative_to(scan_dir).parts[0].startswith("ses-"))
    ]
    if left_out:
        ingest_warnings.append(
            f"{len(left_out)} image(s) of types this import does not handle stay behind: " + ", ".join(left_out)
        )
    if ses_dir is None and not session_id:
        ingest_warnings.append(_DEFAULT_SESSION_NOTE)
    identity = survey.summary()
    scan_date = _single_scan_date(identity["scan_dates"], series_list)

    if not acq_date:
        for s in series_list:
            if s.get("acquisition_date"):
                acq_date = s["acquisition_date"]
                break

    # Collect sibling sourcedata if present, never another session's
    sourcedata_files: list[str] = []
    foreign: list[Path] = []
    for sd_dir in dict.fromkeys(
        [
            bids_root / "sourcedata" / sub_dir.name / (ses_dir.name if ses_dir is not None else ""),
            bids_root / "sourcedata" / sub_dir.name,
        ]
    ):
        if not sd_dir.is_dir():
            continue
        found = list(_visible_files(sd_dir))
        others = [p for p in found if _other_visit(p, "", raw_ses_label)]
        sourcedata_files = [str(p) for p in found if p not in others]
        foreign = [p for p in others if p not in foreign]
        if sourcedata_files:
            foreign = []
            break
    if foreign:
        ingest_warnings.append(
            f"sourcedata has no behavior files for ses-{raw_ses_label}; {len(foreign)} file(s) of other sessions were left out."
        )

    plan = _new_plan(
        mode="pre_bids",
        subject_id=norm_sub,
        session_id=norm_ses,
        population=resolved_pop,
        acq_date=acq_date,
        response_hand=resolved_hand,
        notes=notes,
        bids_input=str(root_input),
        series=series_list,
        behavior_runs=behavior_runs,
        sourcedata_files=sourcedata_files,
        behavior_subject_id=_label(raw_sub_label, "sub").upper(),
        behavior_session_id=_session_label(ses_dir.name) if ses_dir is not None else "",
        scan_date=scan_date,
        input_identity=identity,
    )
    if ingest_warnings:
        plan["_ingest_warnings"] = ingest_warnings

    _emit_progress(progress_cb, "validate", 0.9, "Validating pre-BIDS plan...")
    validated = revalidate_plan(plan)
    _emit_progress(progress_cb, "done", 1.0, "BIDS inspection complete.")
    return validated


# ---------------------------------------------------------------------------
# Revalidation (fmap pairing, canonical bids_relpath, blocking errors)
# ---------------------------------------------------------------------------


def _evaluate_fmap_group(fmaps: list[dict[str, Any]], group_label: str) -> str:
    """Say why one class of included fieldmaps holds no reversed-PE pair ('' when there are none)."""
    pe_dirs = [str(s.get("pe_direction") or "").strip() for s in fmaps]
    if not fmaps:
        return ""
    fallback = "will not link. BOLDs will fall back to SyN SDC."
    if len(fmaps) < 2:
        return (
            f"{group_label} fieldmap has only {len(fmaps)} included scan ({pe_dirs[0] or 'missing PE'}); "
            "cannot form a reversed-PE pair. BOLDs will fall back to SyN SDC."
        )
    if any(d not in VALID_PE_DIRECTIONS for d in pe_dirs):
        return f"{group_label} fieldmaps contain missing or invalid PhaseEncodingDirection ({pe_dirs}); {fallback}"
    if len({d[0] for d in pe_dirs}) != 1:
        return f"{group_label} fieldmaps have mismatched/orthogonal PE axes ({pe_dirs}); {fallback}"
    if len(set(pe_dirs)) == 1:
        axis = pe_dirs[0][0]
        return (
            f"{group_label} fieldmaps share the same PhaseEncodingDirection ({pe_dirs}) instead of a "
            f"reversed pair {{{axis}, {axis}-}}; {fallback}"
        )
    return f"{group_label} fieldmaps with reversed PE differ in matrix, voxel size or readout time; {fallback}"


def _events_meta(s: dict[str, Any], bids_root: Path | None) -> dict[str, Any]:
    """JSON of the events file assigned to a series, with inherited fields for a pre-BIDS source."""
    tsv = Path(s.get("matched_events_tsv") or "")
    if bids_root is not None and bids_root in tsv.parents:
        return _resolve_bids_metadata(tsv, bids_root)
    return _load_json(s.get("matched_events_json") or tsv.with_name(tsv.name[:-4] + ".json" if tsv.name else "_"))


class _IssueList:
    """Collects plan issues. An id hashes the facts of its issue, so a confirmation lapses when they change."""

    def __init__(self, confirmed: Iterable[str]) -> None:
        self._confirmed = set(confirmed)
        self.items: list[dict[str, Any]] = []

    def _add(
        self, severity: str, kind: str, message: str, s: dict[str, Any] | None, facts: tuple, overridable: bool
    ) -> bool:
        """Record the issue once. Returns True when it stands, i.e. was not confirmed by the user."""
        series_id = str((s or {}).get("id") or "")
        about = [str((s or {}).get("source_nifti") or ""), *map(str, facts or (message,))]
        digest = hashlib.sha256(json.dumps(about).encode()).hexdigest()[:12]
        issue_id = f"{kind}:{series_id or 'plan'}:{digest}"
        confirmed = overridable and issue_id in self._confirmed
        if not any(i["id"] == issue_id for i in self.items):
            self.items.append(
                {
                    "id": issue_id,
                    "severity": severity,
                    "message": message,
                    "series_id": series_id,
                    "overridable": overridable,
                    "confirmed": confirmed,
                }
            )
        return not confirmed

    def warn(self, kind: str, message: str, s: dict[str, Any] | None = None) -> None:
        self._add("warning", kind, message, s, (), False)

    def error(self, kind: str, message: str, s: dict[str, Any] | None = None) -> None:
        """A problem that has to be fixed."""
        self._add("error", kind, message, s, (), False)
        if s is not None and message not in s["errors"]:
            s["errors"].append(message)

    def confirm(self, kind: str, message: str, *facts: Any, s: dict[str, Any] | None = None) -> None:
        """A problem the user may accept by confirming exactly these facts."""
        if self._add("error", kind, message, s, facts, True) and s is not None and message not in s["errors"]:
            s["errors"].append(message)


def _check_events(
    s: dict[str, Any],
    who: dict[str, Any],
    meta: dict[str, Any],
    signed: float | None,
    issues: _IssueList,
) -> None:
    """Check one included task BOLD against its assigned events file, triggered `signed` s after the scan started."""
    label = _series_label(s)
    tsv = Path(s["matched_events_tsv"])
    n_events, _ = _read_events_stats(tsv)
    if n_events == 0:
        issues.error("events-empty", f"{label}: {tsv.name} has no events with a usable onset.", s)

    s["clock_residual_signed_s"] = signed
    s["clock_residual_s"] = None if signed is None else abs(signed)
    s["behavior_run"] = who["run"]
    source = os.path.realpath(tsv)

    if s.get("match_confidence") in ("exact", "clock") and signed is not None:
        s["match_confidence"] = "exact" if abs(signed) <= CLOCK_EXACT_TOL_S else "clock"
    confidence = s.get("match_confidence")
    if confidence in ("order", "ambiguous"):
        note = next((w.removeprefix(_MATCH_NOTE) for w in s["warnings"] if w.startswith(_MATCH_NOTE)), "")
        what = "was matched by run order only" if confidence == "order" else "has no unique match"
        issues.confirm(
            f"match-{confidence}",
            f"{label} {what} ({tsv.name}): {note} Check that this is the right log, then confirm.",
            source,
            confidence,
            s=s,
        )
    else:
        s["warnings"] = [w for w in s["warnings"] if not w.startswith(_MATCH_NOTE)]

    if signed is not None and abs(signed) > CLOCK_MATCH_TOL_S:
        issues.confirm(
            "clock-mismatch",
            f"{label}: {tsv.name} was started {abs(signed):.0f} s {'before' if signed < 0 else 'after'} this scan by the "
            "session's clock offset. It looks like another run's log.",
            source,
            round(signed),
            s=s,
        )
    elif signed is not None and abs(signed) > CLOCK_EXACT_TOL_S and not s.get("apply_onset_correction"):
        issues.confirm(
            "clock-residual",
            f"{label}: the task was triggered {abs(signed):.1f} s {'before' if signed < 0 else 'after'} the scan started, "
            f"unlike the other runs. Apply the correction to shift its onsets by {signed:+.1f} s, or confirm them as they are.",
            source,
            round(signed),
            s=s,
        )
    elif signed is None and s.get("apply_onset_correction"):
        issues.warn("correction-unknown", f"{label}: no clock residual is known, so no onset correction is applied.", s)

    hints = _infer_task_hints(s.get("series_description", ""), s.get("protocol_name", ""))
    if who["task"] and (who["task"] != s.get("task") or not _task_fits(hints, who["task"])) and s.get("task"):
        scanner = f" and the scanner name fits {', '.join(sorted(hints))}" if hints and who["task"] not in hints else ""
        issues.confirm(
            "task-mismatch",
            f"{label}: {tsv.name} holds {who['task']} events, but the scan is labelled {s['task']}{scanner}.",
            source,
            who["task"],
            s["task"],
            sorted(hints),
            s=s,
        )

    duration = _safe_float(s.get("duration_s"))
    end = _read_events_stats(tsv, skip_fixation=True)[1] - _safe_float(meta.get("OnsetShiftAdded_s"))
    if s.get("apply_onset_correction") and signed is not None:
        end += signed
    if duration <= 0:
        issues.warn("duration-unknown", f"{label}: repetition time is missing, so event times cannot be checked.", s)
    elif end > duration + EVENT_OVERRUN_TOL_S:
        issues.confirm(
            "events-overrun",
            f"{label}: events in {tsv.name} run to {end:.0f} s, but the scan lasts {duration:.0f} s.",
            source,
            round(end),
            round(duration),
            s=s,
        )

    if who["run"] is not None and _safe_int(s.get("run")) >= 1 and who["run"] != s["run"]:
        issues.confirm(
            "run-mismatch",
            f"{label}: staged as run {s['run']}, but its log is behavior run {who['run']}. Button presses are looked up by "
            "run number and would be missed.",
            source,
            who["run"],
            s["run"],
            s=s,
        )


def revalidate_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Recompute fmap_pairing, bids_relpath, issues, warnings, errors, and can_stage idempotently."""
    out = copy.deepcopy(plan)
    for key, default in _new_plan().items():
        out.setdefault(key, default)
    out["allow_no_t1w"] = bool(out["allow_no_t1w"])
    out["confirmed_issue_ids"] = list(dict.fromkeys(str(i) for i in out["confirmed_issue_ids"] or []))
    identity = {**_new_plan()["input_identity"], **(out["input_identity"] or {})}
    out["input_identity"] = identity
    bids_root = _bids_root_of(out)
    issues = _IssueList(out["confirmed_issue_ids"])
    series_list: list[dict[str, Any]] = out["series"] or []
    behavior_runs: list[dict[str, Any]] = out["behavior_runs"] or []

    # 1. Who is in the input
    if _safe_int(identity["patients"]) > 1:
        issues.error(
            "several-patients",
            f"The input holds scans of {identity['patients']} different patients. Choose one person's scans and inspect "
            "again. If one person was registered under two IDs, correct that in the export first.",
        )
    if len(identity["scan_dates"]) > 1 and not _single_scan_date(identity["scan_dates"], series_list):
        issues.confirm(
            "several-dates",
            f"The input holds scans from several days ({', '.join(identity['scan_dates'])}). A session is one visit.",
            *identity["scan_dates"],
        )
    elif _safe_int(identity["studies"]) > 1:
        issues.warn(
            "several-studies",
            f"The input holds {identity['studies']} scanner studies from one day, as after a console restart. Check that "
            "they are one visit and that no series appears twice.",
        )

    # 2. Validate top-level IDs & metadata
    sub_valid = ses_valid = ""
    try:
        sub_valid = out["subject_id"] = bids_schema.normalize_subject_id(str(out.get("subject_id") or ""))
    except ValueError as exc:
        issues.error("subject-id", str(exc))
    try:
        ses_valid = out["session_id"] = bids_schema.normalize_session_id(str(out.get("session_id") or ""), default=None)
    except ValueError as exc:
        issues.error("session-id", str(exc))
    try:
        out["population"] = bids_schema.normalize_population(str(out.get("population") or "stroke"))
    except ValueError as exc:
        issues.error("population", str(exc))
    try:
        out["response_hand"] = bids_schema.normalize_response_hand(str(out.get("response_hand") or "n/a"))
    except ValueError as exc:
        issues.error("response-hand", str(exc))
    for note in out.get("_ingest_warnings") or []:
        if note != _DEFAULT_SESSION_NOTE or ses_valid == "01":
            issues.warn("ingest", note)

    # Reset dynamic series errors/warnings while preserving original ingest warnings
    for s in series_list:
        s.pop("_generic_fmap", None)
        s["errors"] = []
        s["warnings"] = [
            w for w in (s.get("warnings") or []) if not w.startswith(_DYNAMIC_WARNING_PREFIXES)
        ]
        s["apply_onset_correction"] = bool(s.get("apply_onset_correction"))
        s["behavior_run"] = s["clock_residual_s"] = s["clock_residual_signed_s"] = None
        if s.get("modality") not in ALLOWED_MODALITIES:
            issues.error("modality", f"{_series_label(s)}: invalid modality {s.get('modality')!r}", s)

        # Sync pe_label if pe_direction is set
        pe_dir = str(s.get("pe_direction") or "").strip()
        if pe_dir in VALID_PE_DIRECTIONS:
            affine = None
            src_nii = s.get("source_nifti") or ""
            if src_nii and Path(src_nii).is_file():
                try:
                    _, affine = bids_schema.nifti_grid(src_nii)
                except (OSError, ValueError):
                    affine = None
            s["pe_label"] = bids_schema.pe_axis_to_label(pe_dir, affine)

        if s.get("modality") == "fmap_task":
            s["fmap_acq"] = "task"
        elif s.get("modality") == "fmap_hcp":
            s["fmap_acq"] = "hcp"
        elif s.get("modality") == "bold_rest":
            s["task"] = bids_schema.REST_TASK
            s["fmap_acq"] = ""
        else:
            s["fmap_acq"] = ""

        # Ensure switching bold_rest -> bold_task never leaves "hcprest" behind as a task BOLD
        if s.get("modality") == "bold_task":
            raw_task_norm = normalize_task_name(str(s.get("task") or ""))
            if raw_task_norm == bids_schema.REST_TASK:
                s["task"] = ""
                if _CLEARED_REST_TASK_WARNING not in s["warnings"]:
                    s["warnings"].append(_CLEARED_REST_TASK_WARNING)
            else:
                s["task"] = raw_task_norm
                if raw_task_norm:
                    s["warnings"] = [w for w in s["warnings"] if w != _CLEARED_REST_TASK_WARNING]
            if _CLEARED_REST_TASK_WARNING in s["warnings"]:
                issues.warn("task-cleared", f"{_series_label(s)}: {_CLEARED_REST_TASK_WARNING}", s)
        else:
            s["warnings"] = [w for w in s["warnings"] if w != _CLEARED_REST_TASK_WARNING]

        # Check manual events override on bold_task
        if s.get("modality") == "bold_task":
            ev_path = str(s.get("matched_events_tsv") or "").strip()
            if ev_path and Path(ev_path).is_file():
                if s.get("match_confidence") in ("unmatched", "none", ""):
                    s["match_confidence"] = "manual"
            elif not ev_path:
                s["match_confidence"] = "unmatched"
        else:
            s["match_confidence"] = "none"

        if s.get("include") and s.get("acquisition_time") and _scan_seconds(s) is None:
            issues.warn(
                "acquisition-time",
                f"{_series_label(s)}: acquisition time {s['acquisition_time']!r} could not be read; this scan cannot be "
                "matched by clock.",
                s,
            )

    inc_t1ws = [s for s in series_list if s.get("include") and s.get("modality") == "T1w"]
    inc_task_bolds = [s for s in series_list if s.get("include") and s.get("modality") == "bold_task"]
    inc_rest_bolds = [s for s in series_list if s.get("include") and s.get("modality") == "bold_rest"]

    # 3. Run numbers. The log's number wins on inspection, so only fill in what is still missing.
    _number_and_name(series_list, sub_valid, ses_valid)

    # 4. Behavior logs: identity, then each scan against its events
    with_events = [s for s in inc_task_bolds if Path(str(s.get("matched_events_tsv") or "")).is_file()]
    metas = {id(s): _events_meta(s, bids_root) for s in with_events}
    claims = {id(s): _events_identity(Path(s["matched_events_tsv"]), metas[id(s)]) for s in with_events}
    runs_by_tsv = {str(b.get("events_tsv") or ""): b for b in behavior_runs}
    triggers: dict[int, str] = {}
    for s in with_events:
        run = runs_by_tsv.get(s["matched_events_tsv"], {})
        triggers[id(s)] = str(run.get("trigger_wallclock") or claims[id(s)]["trigger"])
        claims[id(s)]["date"] = claims[id(s)]["date"] or _parse_iso_time_of_day(triggers[id(s)])[1]

    _check_visit(out, with_events, claims, behavior_runs, sub_valid, ses_valid, issues)

    # The clock offset follows from the logs as assigned now, less any onset correction already made
    started = {
        id(s): _wrap_day_diff(t_log - t_scan) - _safe_float(metas[id(s)].get("AlignmentCorrection_s"))
        for s in with_events
        if (t_log := _parse_iso_time_of_day(triggers[id(s)])[0]) is not None and (t_scan := _scan_seconds(s)) is not None
    }
    aborted = [b for b in behavior_runs if _is_aborted(b) and _log_seconds(b) is not None]
    no_events = [
        [_wrap_day_diff(_log_seconds(b) - t_scan) for b in aborted]
        for s in series_list
        if s.get("modality") == "bold_task" and id(s) not in metas and (t_scan := _scan_seconds(s)) is not None
    ]
    groups = _clock_groups([(s, started[id(s)]) for s in with_events if id(s) in started], no_events)
    # Runs with an ambiguous match cannot outvote one that has none, such as a log assigned by hand
    doubtful = [all(s["match_confidence"] == "ambiguous" for s in scans) for _, _, scans in groups]
    tied = [g for g, d in zip(groups, doubtful) if g[0] == groups[0][0] or doubtful[0] and not d]
    offset = tied[0][1] if len(tied) == 1 and tied[0][0] >= 2 else None
    out["clock_offset_s"] = offset
    if offset is not None and abs(offset) > CLOCK_OFFSET_WARN_S:
        issues.warn(
            "clock-offset",
            f"The Stim-PC clock differs from the scanner clock by {offset / 60:+.1f} min. Check its time setting.",
        )
    if len(tied) > 1:
        offsets = [g[1] for g in tied]
        issues.confirm(
            "clock-tie",
            f"{'Two groups of runs' if len(tied) == 2 else f'{len(tied)} groups of runs'} disagree by "
            f"{max(offsets) - min(offsets):.1f} s on the time from scan start to trigger, and it is unknown which is off: "
            + " against ".join(" and ".join(map(_series_label, scans)) for _, _, scans in tied)
            + ". Check that each scan has its own log, then confirm to use the onsets as they are.",
            *sorted(
                (os.path.realpath(s["matched_events_tsv"]), round(started[id(s)], 1)) for _, _, scans in tied for s in scans
            ),
        )
        for s in (s for _, _, scans in tied for s in scans if s["match_confidence"] == "exact"):
            s["match_confidence"] = "clock"
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in with_events:
        by_source[os.path.realpath(s["matched_events_tsv"])].append(s)
        known = offset is not None and id(s) in started
        _check_events(
            s, claims[id(s)], metas[id(s)], round(_wrap_day_diff(started[id(s)] - offset), 3) if known else None, issues
        )
    for users in by_source.values():
        for s in users if len(users) > 1 else []:
            others = ", ".join(_series_label(o) for o in users if o is not s)
            issues.error(
                "events-duplicate",
                f"{_series_label(s)} uses the same events file as {others} ({Path(s['matched_events_tsv']).name}). "
                "A log belongs to one scan.",
                s,
            )

    # 5. Fieldmap pairs and links
    links, notes, classes = _link_fieldmaps(series_list, bids_root)
    task_valid, task_dirs, task_msg = classes["fmap_task"]
    hcp_valid, hcp_dirs, hcp_msg = classes["fmap_hcp"]
    fmap_messages: list[str] = []
    for bolds, message, dirs, missing in (
        (inc_task_bolds, task_msg, task_dirs, "No task spin-echo fieldmaps included; task BOLDs will fall back to SyN SDC."),
        (
            inc_rest_bolds,
            hcp_msg,
            hcp_dirs,
            "No HCP rest spin-echo fieldmaps included; resting BOLDs will fall back to SyN SDC.",
        ),
    ):
        if not message and bolds and not dirs and all(not links.get(b["id"]) for b in bolds):
            message = missing
        if message:
            fmap_messages.append(message)
            issues.warn("fieldmaps", message)

    for s in series_list:
        if s.get("id") not in links:
            s["fmap_pairing"] = "none"
            continue
        s["fmap_pairing"] = "pepolar" if links[s["id"]] else "syn_fallback"
        note = notes.get(s["id"])
        if note:
            s["warnings"].append(note)
            if "No valid reversed-PE" not in note:  # the class message above already says so once
                fmap_messages.append(f"{s['id']}: {note}")
                issues.warn("fieldmap-link", f"{_series_label(s)}: {note}", s)

    out["fmap_summary"] = {
        "task_pair_valid": task_valid,
        "task_pair_dirs": task_dirs,
        "hcp_pair_valid": hcp_valid,
        "hcp_pair_dirs": hcp_dirs,
        "messages": fmap_messages,
    }

    # Warn on implausible fieldmap SliceTiming (>= RepetitionTime) mirroring preprocess.py
    for fm in series_list:
        if not fm.get("include") or fm.get("modality") not in ("fmap_task", "fmap_hcp"):
            continue
        fmeta = _series_meta(fm, bids_root)
        try:
            latest = max(float(x) for x in fmeta.get("SliceTiming") or [0.0])
        except (TypeError, ValueError):
            continue
        if latest and latest >= _safe_float(fmeta.get("RepetitionTime"), float("inf")):
            w = "Fieldmap SliceTiming: implausible SliceTiming >= RepetitionTime (preprocess.py will strip in processing view)."
            fm["warnings"].append(w)
            issues.warn("fieldmap-slicetiming", f"{_series_label(fm)}: {w}", fm)

    # 6. Blocking errors about the set of scans. Pointless while the input still mixes people.
    if _safe_int(identity["patients"]) <= 1:
        if not inc_t1ws and not out["allow_no_t1w"]:
            issues.error(
                "no-t1w",
                "No included T1w structural scan. Include a T1w scan (or set allow_no_t1w for a follow-up session).",
            )
        if not inc_task_bolds and not inc_rest_bolds:
            issues.error("no-bold", "No included BOLD functional scans.")

    seen_relpaths: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in series_list:
        if not s.get("include"):
            continue
        src_nii = str(s.get("source_nifti") or "")
        if not src_nii or not Path(src_nii).is_file():
            issues.error("source-missing", f"{_series_label(s)}: Source NIfTI not found: {src_nii or '<empty>'}", s)
        if s.get("modality") == "bold_task":
            if not s.get("task"):
                issues.error("task-missing", f"{_series_label(s)}: Included task BOLD is missing a task name.", s)
            if id(s) not in claims:
                t_scan = _scan_seconds(s)
                message = "Included task BOLD is missing an events.tsv file; assign events or exclude this scan."
                # Another match would put the trigger elsewhere, so an ambiguous one gives no hint
                if offset is not None and t_scan is not None and not any(r["match_confidence"] == "ambiguous" for r in with_events):
                    at = int(round(t_scan + offset)) % 86400
                    message += f" Its log would have a trigger time near {at // 3600:02d}:{at % 3600 // 60:02d}:{at % 60:02d}."
                    own = [b for b in aborted if abs(_wrap_day_diff(_log_seconds(b) - t_scan - offset)) <= CLOCK_MATCH_TOL_S]
                    if own:
                        message = f"The task was aborted during this scan ({_log_name(out, own[0])}). Exclude this scan."
                issues.error("events-missing", f"{_series_label(s)}: {message}", s)
        if s.get("bids_relpath"):
            seen_relpaths[s["bids_relpath"]].append(s)
    for rel, dup_items in seen_relpaths.items():
        if len(dup_items) > 1:
            issues.error("path-duplicate", f"Duplicate BIDS output path: {rel}")
            for item in dup_items:
                item["errors"].append(f"Duplicate BIDS output path: {rel}")

    # Validate lesion mask if specified
    lesion_path_str = str(out.get("lesion_mask_path") or "").strip()
    if lesion_path_str:
        lp = Path(lesion_path_str)
        if not lp.is_file():
            issues.error("lesion-mask", f"Lesion mask not found: {lp}")
        elif not (lp.name.endswith(".nii.gz") or lp.name.endswith(".nii")):
            issues.error("lesion-mask", f"Lesion mask must be a .nii or .nii.gz file: {lp.name}")
        else:
            try:
                l_shape, _ = bids_schema.nifti_grid(lp)
                if len(l_shape) != 3:
                    issues.error("lesion-mask", f"Lesion mask must be 3D, got shape {l_shape}")
                elif inc_t1ws:
                    t1_src = Path(inc_t1ws[0]["source_nifti"])
                    if t1_src.is_file() and not bids_schema.grids_match_header(lp, t1_src):
                        issues.error(
                            "lesion-mask",
                            f"Lesion mask {lp.name} grid/affine does not match included T1w {t1_src.name}.",
                        )
            except (OSError, ValueError) as exc:
                issues.error("lesion-mask", f"Invalid lesion mask header ({lp.name}): {exc}")

    out["issues"] = issues.items
    out["warnings"] = list(dict.fromkeys(i["message"] for i in issues.items if i["severity"] == "warning"))
    out["errors"] = [i["message"] for i in issues.items if i["severity"] == "error" and not i["confirmed"]]
    out["can_stage"] = not out["errors"]
    return out


def _check_visit(
    out: dict[str, Any],
    with_events: list[dict[str, Any]],
    claims: dict[int, dict[str, Any]],
    behavior_runs: list[dict[str, Any]],
    subject: str,
    session: str,
    issues: _IssueList,
) -> None:
    """Compare the subject, session and date of the logs with the plan and the scans; list logs left over."""
    run_claims = [
        _events_identity(Path(b.get("events_tsv") or ""), _load_json(b.get("events_json"))) for b in behavior_runs
    ]
    for b, who in zip(behavior_runs, run_claims):
        who["date"] = who["date"] or _parse_iso_time_of_day(b.get("trigger_wallclock") or "")[1]
    for key, field in (
        ("behavior_subject_id", "subject"),
        ("behavior_session_id", "session"),
        ("behavior_date", "date"),
    ):
        values = {claims[id(s)][field] for s in with_events} - {""}
        if not values and len(folder := {who[field] for who in run_claims} - {""}) == 1:
            values = folder
        if values:
            out[key] = ", ".join(sorted(values))

    days = _visit_days(_scan_stamps(out["series"] or []) + _log_stamps(behavior_runs))

    def visit(day: str) -> str:
        return days.get(day, day)

    def recording(b: dict[str, Any]) -> tuple[Any, ...]:
        return b.get("task"), b.get("run"), _log_stamps([b])[0]

    source = "The source files are" if out.get("mode") == "pre_bids" else "The behavior files are"
    scan_date = out.get("scan_date") or ""
    if not scan_date and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(out.get("acq_date") or "")):
        scan_date = out["acq_date"]
    elif scan_date and out.get("acq_date") and visit(out["acq_date"][:10]) != visit(scan_date):
        issues.warn("acq-date", f"The entered scan date {out['acq_date']} differs from the date in the images ({scan_date}).")
    for value in out["behavior_subject_id"].split(", "):
        if value and subject and value != subject.upper():
            issues.confirm(
                "behavior-subject", f"{source} labelled {value}, but this participant is {subject}.", value, subject
            )
    for value in out["behavior_session_id"].split(", "):
        if value and session and not _same_session(value, session):
            issues.confirm(
                "behavior-session", f"{source} labelled session {value}, but this is session {session}.", value, session
            )
    for value in out["behavior_date"].split(", "):
        if value and scan_date and visit(value) != visit(scan_date):
            issues.confirm("behavior-date", f"The tasks were run on {value}, but the scan is from {scan_date}.", value, scan_date)

    # Sync behavior_runs matched_series_id against current included bold_task assignments
    ev_to_series = {str(s["matched_events_tsv"]): str(s.get("id") or "") for s in with_events}
    used_days = {visit(day) for day in out["behavior_date"].split(", ")}
    used: dict[tuple[Any, ...], dict[str, Any]] = {}
    for b in behavior_runs:
        b["matched_series_id"] = ev_to_series.get(str(b.get("events_tsv") or ""), "")
        if b["matched_series_id"]:
            used[recording(b)] = b
    elsewhere = 0
    for b, who in zip(behavior_runs, run_claims):
        if b["matched_series_id"] or _is_aborted(b):
            continue
        same = used.get(recording(b)) if _log_seconds(b) is not None else None
        if same and Path(b["events_tsv"]).is_file():
            # A second copy of this run's log. Only one that says something else matters.
            files = [Path(x["events_tsv"]) for x in (same, b)]
            if _events_rows(files[0]) != _events_rows(files[1]):
                s = next(s for s in with_events if s["id"] == same["matched_series_id"])
                issues.confirm(
                    "log-versions",
                    f"{_series_label(s)}: this run has two logs with different events. {_log_name(out, same)} is used, "
                    f"{_log_name(out, b)} is not. Assign the right one, then confirm.",
                    *(x for f in files for x in (os.path.realpath(f), _digest_file(f))),
                    s=s,
                )
            continue
        if with_events and (
            (who["date"] and out["behavior_date"] and visit(who["date"]) not in used_days)
            or _other_visit(Path(b.get("events_tsv") or ""), out["behavior_subject_id"], out["behavior_session_id"])
        ):
            elsewhere += 1
        else:
            issues.warn(
                "log-unmatched",
                f"{(b.get('status') or 'unknown').capitalize()} behavior run {b.get('id', '?')} ({b.get('task', '?')} "
                f"run {b.get('run', 1)}) is not matched to any included BOLD series.",
            )
    if elsewhere:
        issues.warn("log-other-visit", f"{elsewhere} behavior run(s) belong to another visit or person and are left out.")
    skipped = [p for p in out["sourcedata_files"] if _other_visit(Path(p), out["behavior_subject_id"], out["behavior_session_id"])]
    if skipped:
        issues.warn(
            "sourcedata-other-visit",
            f"{len(skipped)} behavior file(s) labelled with another visit or person will not be staged.",
        )


def _number_and_name(series_list: list[dict[str, Any]], subject: str, session: str) -> None:
    """Fill in missing run numbers and compute canonical bids_relpath."""
    tag = f"sub-{subject or 'UNKNOWN'}_ses-{session or '01'}"
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for s in series_list:
        mod = s.get("modality")
        s["bids_relpath"] = ""
        if not s.get("include") or mod not in ALLOWED_MODALITIES or mod == "ignore":
            if _safe_int(s.get("run")) < 1:
                s["run"] = 1
        elif mod in ("T1w", "T2w"):
            groups[("anat", tag, mod)].append(s)
        elif mod in ("fmap_task", "fmap_hcp"):
            pe_lbl = str(s.get("pe_label") or "").strip() or "unknown"
            groups[("fmap", f"{tag}_acq-{s['fmap_acq']}_dir-{pe_lbl}", "epi")].append(s)
        elif s.get("task"):
            groups[("func", f"{tag}_task-{s['task']}", "bold")].append(s)
        elif _safe_int(s.get("run")) < 1:
            s["run"] = 1

    for (folder, stem, suffix), items in groups.items():
        if folder != "func":
            for number, item in enumerate(items, start=1):
                item["run"] = number
                run = f"_run-{number:02d}" if len(items) > 1 else ""
                item["bids_relpath"] = f"{folder}/{stem}{run}_{suffix}.nii.gz"
            continue
        # Keep each positive run number as set (never snap back user edits on temporary collisions)
        used = {_safe_int(it.get("run")) for it in items}
        free = (n for n in range(1, len(items) + len(used) + 1) if n not in used)
        for item in items:
            item["run"] = _safe_int(item.get("run")) if _safe_int(item.get("run")) >= 1 else next(free)
            item["bids_relpath"] = f"func/{stem}_run-{item['run']:02d}_bold.nii.gz"


# ---------------------------------------------------------------------------
# Local preflight check (mirrors code/preprocess.py plan + live verification)
# ---------------------------------------------------------------------------


def _many(x: Any) -> list[Any]:
    return x if isinstance(x, list) else ([x] if x else [])


def _entity(path: Path, key: str) -> str | None:
    m = re.search(rf"_{key}-([a-zA-Z0-9]+)_", path.name)
    return m.group(1) if m else None


def _digest_file(path: Path, compressed: bool = False) -> str:
    sha = bids_schema.hashlib.sha256()
    opener = gzip.open if compressed else open
    with opener(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _local_preprocess_plan(rawdata_dir: Path, sub: str, allow_no_t1w: bool = False) -> dict[str, Any]:
    """Pure-Python mirror of code/preprocess.py plan(sub)."""
    subject = rawdata_dir / f"sub-{sub}"
    anat = sorted(subject.glob("**/anat/*_T1w.nii.gz"))
    warnings: list[str] = []
    has_local_t1w = bool(anat)
    if not has_local_t1w:
        if not allow_no_t1w:
            raise ValueError("No structural reference")
        warnings.append(
            "No T1w in this session; PC will reuse an existing session's T1w during remote preflight/fMRIPrep"
        )

    for p in subject.rglob("*.nii"):
        gz = p.with_suffix(".nii.gz")
        if not gz.exists() or _digest_file(p) != _digest_file(gz, True):
            raise ValueError(f"Uncompressed input is unique or conflicting: {p}")
        warnings.append(f"Verified duplicate, using compressed copy of {p.name}")

    maps = {m: _resolve_bids_metadata(m, rawdata_dir) for m in sorted(subject.glob("**/fmap/*_epi.nii.gz"))}
    for m, info in maps.items():
        if max(info.get("SliceTiming") or [0]) >= info.get("RepetitionTime", float("inf")):
            warnings.append(
                f"{m.name}: implausible fieldmap SliceTiming, SliceTiming tag stripped in processing view"
            )

    groups: dict[tuple[bool, str, tuple[Path, ...]], list[Path]] = defaultdict(list)
    for b in sorted(subject.glob("**/func/*_bold.nii.gz")):
        session, task = _entity(b, "ses"), _entity(b, "task")
        info = _resolve_bids_metadata(b, rawdata_dir)
        targets = {str(b.relative_to(subject)), "bids::" + str(b.relative_to(rawdata_dir))}
        sources = set(_many(info.get("B0FieldSource")))
        linked = tuple(
            sorted(
                m
                for m, d in maps.items()
                if _entity(m, "ses") == session
                and (
                    targets.intersection(_many(d.get("IntendedFor")))
                    or sources.intersection(_many(d.get("B0FieldIdentifier")))
                )
            )
        )
        if sources and not sources.issubset(
            {i for m in linked for i in _many(maps[m].get("B0FieldIdentifier"))}
        ):
            raise ValueError(f"Missing B0 source for {b}")
        if linked:
            bold_pe = str(info.get("PhaseEncodingDirection") or "").strip()
            if not bold_pe:
                raise ValueError(
                    f"Linked fieldmaps for {b.name} but BOLD is missing PhaseEncodingDirection"
                )
            axis = bold_pe.rstrip("-")
            if {maps[m].get("PhaseEncodingDirection") for m in linked} != {axis, axis + "-"}:
                raise ValueError(f"Linked fieldmaps do not form a reversed pair for {b.name}")
        if task != "hcprest" and not b.with_name(b.name.replace("_bold.nii.gz", "_events.tsv")).exists():
            raise ValueError(f"Missing events for {b.name}")
        groups[(task == "hcprest", session or "", linked)].append(b)

    if not groups:
        raise ValueError("No BOLDs")

    anatomy_label = (
        str(anat[0].parent.relative_to(rawdata_dir))
        if has_local_t1w
        else "(existing prior-session T1w on PC)"
    )
    passes = []
    for i, ((rest, ses, linked), images) in enumerate(sorted(groups.items())):
        name = ("hcprest" if rest else "tasks") + ("_ses-" + ses if ses else "")
        passes.append(
            {
                "key": f"{i:02d}_{name}",
                "session": ses,
                "rest": rest,
                "correction": "PEPOLAR" if linked else "SyN",
                "anatomy": anatomy_label,
                "fieldmaps": [str(m.relative_to(rawdata_dir)) for m in linked],
                "bold": [str(b.relative_to(rawdata_dir)) for b in images],
            }
        )
    return {
        "subject": sub,
        "warnings": warnings,
        "passes": passes,
        "has_local_t1w": has_local_t1w,
    }


def _try_verify_with_repo_preprocess(rawdata_dir: Path, sub: str) -> dict[str, Any] | None:
    """If code/preprocess.py is present in this repo, run its plan(sub) to verify full compatibility."""
    repo_code = Path(__file__).resolve().parents[2] / "code"
    if not (repo_code / "preprocess.py").is_file():
        return None
    with _PREPROCESS_LOCK:
        added_sys_path = False
        code_str = str(repo_code)
        if code_str not in sys.path:
            sys.path.insert(0, code_str)
            added_sys_path = True
        try:
            import preprocess as repo_preprocess  # type: ignore[import-not-found]
        except Exception:
            if added_sys_path and code_str in sys.path:
                sys.path.remove(code_str)
            return None

        old_root, old_raw, old_deriv = repo_preprocess.ROOT, repo_preprocess.RAW, repo_preprocess.DERIV
        try:
            repo_preprocess.ROOT = rawdata_dir.parent
            repo_preprocess.RAW = rawdata_dir
            repo_preprocess.DERIV = rawdata_dir.parent / "derivatives"
            return repo_preprocess.plan(sub)
        finally:
            repo_preprocess.ROOT = old_root
            repo_preprocess.RAW = old_raw
            repo_preprocess.DERIV = old_deriv
            if added_sys_path and code_str in sys.path:
                sys.path.remove(code_str)


def preflight_check(
    staged_rawdata: str | Path,
    subject_id: str,
    allow_no_t1w: bool = False,
) -> dict[str, Any]:
    """Run local BIDS/SDC preflight mirroring code/preprocess.py plan and cross-check if importable."""
    rawdata_dir = Path(staged_rawdata)
    sub = bids_schema.normalize_subject_id(subject_id, uppercase=False)
    try:
        local_recipe = _local_preprocess_plan(rawdata_dir, sub, allow_no_t1w=allow_no_t1w)
    except Exception as exc:
        return {
            "ok": False,
            "passes": [],
            "warnings": [],
            "errors": [str(exc)],
        }

    warnings = list(local_recipe.get("warnings") or [])
    errors: list[str] = []
    passes = list(local_recipe.get("passes") or [])
    has_local_t1w = bool(local_recipe.get("has_local_t1w", True))

    if has_local_t1w:
        try:
            repo_recipe = _try_verify_with_repo_preprocess(rawdata_dir, sub)
            theirs = [{k: p.get(k) for k in passes[0]} for p in (repo_recipe or {}).get("passes") or []]
            if repo_recipe is not None and theirs != passes:
                errors.append(
                    "Preflight pass mismatch between local mirror and code/preprocess.py plan."
                )
        except Exception as exc:
            errors.append(f"code/preprocess.py plan failed: {exc}")

    return {
        "ok": len(errors) == 0,
        "passes": passes,
        "warnings": warnings,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# BIDS Staging
# ---------------------------------------------------------------------------


def _copy_as_nifti_gz(src: Path, dest_gz: Path) -> None:
    """Copy a .nii.gz or compress an uncompressed .nii to dest_gz without touching src."""
    dest_gz.parent.mkdir(parents=True, exist_ok=True)
    if src.name.endswith(".nii.gz"):
        shutil.copy2(src, dest_gz)
    elif src.name.endswith(".nii"):
        with src.open("rb") as f_in, gzip.open(dest_gz, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    else:
        raise ValueError(f"Expected .nii or .nii.gz source file, got: {src}")


def _sourcedata_relpath(src: Path, behavior_input: str, bids_input: str) -> Path:
    """Determine destination path under sourcedata/sub-<ID>/ses-<SES>/behavior/."""
    rel = Path(src.name)
    if behavior_input and src.resolve().is_relative_to(Path(behavior_input).resolve()):
        rel = src.resolve().relative_to(Path(behavior_input).resolve())
    elif bids_input and "behavior" in src.parts[:-1]:
        idx = len(src.parts) - 1 - src.parts[::-1].index("behavior")
        rel = Path(*src.parts[idx + 1 :])
    # motor_events.py looks directly inside sourcedata/sub-<ID>/ses-<SES>/behavior/func/
    # using non-recursive globbing, so always stage those artifacts directly under func/.
    # Logs of aborted runs keep their folder: in func/ they would pass for the completed run.
    aborted = any("aborted" in part.lower() for part in rel.parts[:-1])
    if not aborted and any(pat.match(src.name) for pat in _AUX_FUNC_PATTERNS):
        return Path("func") / src.name
    return rel


def _plan_sourcedata(plan: dict[str, Any]) -> tuple[list[tuple[Path, Path]], list[str]]:
    """Destination of every behavior artifact, plus notes on what was left out or renamed."""
    near_events = {Path(s["matched_events_tsv"]).parent for s in plan["series"] if s.get("matched_events_tsv")}
    files = [
        Path(p)
        for p in plan.get("sourcedata_files") or []
        if not _other_visit(Path(p), plan["behavior_subject_id"], plan["behavior_session_id"])
    ]
    placed: dict[Path, Path] = {}
    notes: list[str] = []
    # Files next to the matched events come first, so they get the name when two share one
    for src in sorted(files, key=lambda p: (p.parent not in near_events, str(p))):
        if not src.is_file():
            notes.append(f"Behavior file no longer exists and was not staged: {src.name}")
            continue
        rel = _sourcedata_relpath(src, str(plan.get("behavior_input") or ""), str(plan.get("bids_input") or ""))
        number = 2
        clash = placed.get(rel)
        while clash is not None and _digest_file(clash) != _digest_file(src):
            if number == 2:
                notes.append(f"Two different behavior files are named {src.name}; the second is kept beside the first.")
            rel = rel.with_name(f"{src.stem}_copy{number}{src.suffix}")
            clash = placed.get(rel)
            number += 1
        placed[rel] = src
    return [(src, rel) for rel, src in placed.items()], notes


def _stage_events(src: Path, dest: Path, shift: float) -> None:
    """Write an events file as plain UTF-8, moving its onsets by `shift` seconds."""
    if not shift:
        dest.write_text(_read_text(src), encoding="utf-8", newline="")
        return
    fields, rows = _events_rows(src)
    with dest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            onset = _finite(row.get("onset"))
            writer.writerow(row if onset is None else {**row, "onset": f"{onset + shift:.4f}"})


def stage_bids(
    plan: dict[str, Any],
    staging_root: str | Path,
    profile_id: str = "default",
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Build a self-contained, preflight-verified staged BIDS tree without mutating user originals."""
    created: list[Path] = []
    try:
        return _stage_bids(plan, staging_root, profile_id, progress_cb, created)
    except BaseException:
        for folder in created:
            shutil.rmtree(folder, ignore_errors=True)  # never leave half a participant behind
        raise


def _stage_bids(
    plan: dict[str, Any],
    staging_root: str | Path,
    profile_id: str,
    progress_cb: ProgressCallback | None,
    created: list[Path],
) -> dict[str, Any]:
    _emit_progress(progress_cb, "stage", 0.05, "Revalidating plan before staging...")
    validated = revalidate_plan(plan)
    if not validated.get("can_stage"):
        raise ValueError("Cannot stage BIDS bundle: " + "; ".join(validated.get("errors") or []))

    sub = validated["subject_id"]
    ses = validated["session_id"]
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base_dir = Path(staging_root).expanduser() / (profile_id or "default")
    staging_dir = base_dir / f"sub-{sub}_ses-{ses}_{timestamp}"
    suffix_idx = 1
    while staging_dir.exists():
        staging_dir = base_dir / f"sub-{sub}_ses-{ses}_{timestamp}-{suffix_idx:02d}"
        suffix_idx += 1

    created.append(staging_dir)
    rawdata_dir = staging_dir / "rawdata"
    bids_schema.bootstrap_rawdata_root(rawdata_dir)

    bids_schema.upsert_participants_tsv(
        rawdata_dir,
        sub,
        population=validated.get("population") or "stroke",
        session_date=validated.get("acq_date") or None,
        response_hand=validated.get("response_hand") or "n/a",
        note=validated.get("notes") or None,
    )
    bids_schema.upsert_sessions_tsv(
        rawdata_dir,
        sub,
        ses,
        acq_time=validated.get("acq_date") or None,
        response_hand=validated.get("response_hand") or "n/a",
        note=validated.get("notes") or None,
    )

    included_series = [s for s in validated["series"] if s.get("include") and s.get("modality") != "ignore"]

    # Which BOLDs each fieldmap corrects (paths relative to sub-<ID>/)
    bids_root = _bids_root_of(validated)
    links, _, _ = _link_fieldmaps(validated["series"], bids_root)
    intended_for: dict[str, list[str]] = defaultdict(list)
    for s in included_series:
        for fmap in links.get(s["id"], []):
            intended_for[fmap["id"]].append(f"ses-{ses}/{s['bids_relpath']}")
    notes = [f"Confirmed by the user: {i['message']}" for i in validated["issues"] if i["confirmed"]]

    sub_ses_dir = rawdata_dir / f"sub-{sub}" / f"ses-{ses}"
    rawdata_files: list[str] = []

    total_items = max(len(included_series), 1)
    for idx, s in enumerate(included_series):
        _emit_progress(
            progress_cb,
            "stage",
            0.15 + 0.60 * (idx / total_items),
            f"Staging {s['bids_relpath']}...",
        )
        src_nii = Path(s["source_nifti"])
        dest_nii = sub_ses_dir / s["bids_relpath"]
        _copy_as_nifti_gz(src_nii, dest_nii)
        rawdata_files.append(str(dest_nii.relative_to(rawdata_dir)))

        # Build clean JSON sidecar without mutating originals: inherited fields included, identifiers and
        # stale SDC linkage tags left out
        meta = _strip_identifiers(_series_meta(s, bids_root))
        for key in ("IntendedFor", "B0FieldIdentifier", "B0FieldSource"):
            meta.pop(key, None)

        if s["modality"] in ("bold_task", "bold_rest"):
            meta["TaskName"] = s["task"]
            if s.get("tr_s") and "RepetitionTime" not in meta:
                meta["RepetitionTime"] = s["tr_s"]
        if s["modality"] in ("bold_task", "bold_rest", "fmap_task", "fmap_hcp") and s.get("pe_direction"):
            meta["PhaseEncodingDirection"] = s["pe_direction"]
        if intended_for.get(s["id"]):
            meta["IntendedFor"] = intended_for[s["id"]]

        dest_json = dest_nii.with_name(dest_nii.name[:-7] + ".json")
        dest_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        rawdata_files.append(str(dest_json.relative_to(rawdata_dir)))

        # Stage events files for bold_task
        if s["modality"] == "bold_task":
            events = dest_nii.with_name(dest_nii.name.replace("_bold.nii.gz", "_events.tsv"))
            shift = (s.get("clock_residual_signed_s") or 0.0) if s.get("apply_onset_correction") else 0.0
            _stage_events(Path(s["matched_events_tsv"]), events, shift)
            rawdata_files.append(str(events.relative_to(rawdata_dir)))

            ev_meta = _strip_identifiers(_events_meta(s, bids_root))
            if shift:
                ev_meta["AlignmentCorrection_s"] = round(_safe_float(ev_meta.get("AlignmentCorrection_s")) + shift, 4)
                ev_meta["AlignmentCorrectionNote"] = (
                    f"Onsets were moved by {shift:+.3f} s on import because the task was triggered {abs(shift):.3f} s "
                    f"{'before' if shift < 0 else 'after'} the scan started, judged by the clock offset of the "
                    "session's other runs. The values in this events file already include AlignmentCorrection_s."
                )
                notes.append(f"{events.name}: onsets moved by {shift:+.3f} s (AlignmentCorrection_s).")
            if ev_meta:
                ev_json_dest = events.with_suffix(".json")
                ev_json_dest.write_text(json.dumps(ev_meta, indent=2) + "\n", encoding="utf-8")
                rawdata_files.append(str(ev_json_dest.relative_to(rawdata_dir)))

    # Stage sourcedata behavioral artifacts
    _emit_progress(progress_cb, "stage", 0.80, "Staging sourcedata behavioral artifacts...")
    sourcedata_base = rawdata_dir / "sourcedata" / f"sub-{sub}" / f"ses-{ses}" / "behavior"
    sourcedata, sourcedata_notes = _plan_sourcedata(validated)
    notes.extend(sourcedata_notes)
    for src, rel in sourcedata:
        dest = sourcedata_base / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = _load_json(src) if src.suffix.lower() == ".json" else {}
        clean = _strip_identifiers(data, _STAFF_KEY_RE)
        if clean != data:
            dest.write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")
        else:
            shutil.copy2(src, dest)

    # Stage optional reviewed lesion mask
    lesion_mask_staged = ""
    lesion_mask_sha256 = ""
    lesion_src_str = str(validated.get("lesion_mask_path") or "").strip()
    if lesion_src_str:
        _emit_progress(progress_cb, "stage", 0.88, "Staging reviewed lesion mask...")
        lesion_src = Path(lesion_src_str)
        dest_mask = (
            staging_dir
            / "derivatives"
            / "lesion"
            / f"sub-{sub}"
            / "anat"
            / f"sub-{sub}_space-T1w_desc-reviewed_mask.nii.gz"
        )
        _copy_as_nifti_gz(lesion_src, dest_mask)
        lesion_mask_staged = str(dest_mask)
        lesion_mask_sha256 = bids_schema.sha256_file(dest_mask)

    _emit_progress(progress_cb, "preflight", 0.94, "Running BIDS preflight check...")
    preflight = preflight_check(
        rawdata_dir,
        sub,
        allow_no_t1w=bool(validated.get("allow_no_t1w", False)),
    )
    # The recipe the PC will follow has to correct each scan the way the plan showed it
    planned = {f"sub-{sub}/ses-{ses}/{s['bids_relpath']}": links.get(s["id"]) for s in included_series}
    for batch in preflight["passes"]:
        for bold in batch["bold"]:
            expected = "PEPOLAR" if planned.get(bold) else "SyN"
            if batch["correction"] != expected:
                preflight["errors"].append(f"{bold}: the plan shows {expected}, but preprocessing would use {batch['correction']}.")
                preflight["ok"] = False
    preflight["warnings"] = [*preflight["warnings"], *notes]

    # Conversions of a staged plan are no longer needed once the next participant is inspected. They stay
    # until then so a failed upload can be retried.
    work_dir = Path(validated.get("work_dir") or "")
    if preflight["ok"] and work_dir.name.startswith(_WORK_DIR_PREFIX) and work_dir.is_dir():
        (work_dir / _STAGED_MARKER).touch()

    _emit_progress(progress_cb, "done", 1.0, "Staging complete.")
    return {
        "staging_dir": str(staging_dir),
        "subject_id": sub,
        "session_id": ses,
        "population": validated["population"],
        "acq_date": validated.get("acq_date", ""),
        "response_hand": validated.get("response_hand", "n/a"),
        "notes": validated.get("notes", ""),
        "lesion_mask_staged": lesion_mask_staged,
        "lesion_mask_sha256": lesion_mask_sha256,
        "rawdata_files": sorted(rawdata_files),
        "sourcedata_count": len(sourcedata),
        "preflight": preflight,
    }
