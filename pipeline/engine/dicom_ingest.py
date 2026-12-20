"""DICOM / Stim-PC and pre-BIDS ingestion, validation, staging, and preflight engine.

Pure Python standard library only. Strictly follows `pipeline/docs/engine_contract.md`
and mirrors the BIDS/SDC rules enforced by `code/preprocess.py`.
"""

from __future__ import annotations

import copy
import csv
import gzip
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

if __package__:
    from . import bids_schema
else:
    import bids_schema  # type: ignore[no-redef]

ProgressCallback = Callable[[str, float, str], None]

ALLOWED_MODALITIES = frozenset(
    {"T1w", "T2w", "fmap_task", "fmap_hcp", "bold_task", "bold_rest", "ignore"}
)
VALID_PE_DIRECTIONS = frozenset({"i", "i-", "j", "j-", "k", "k-"})
CLOCK_SEARCH_WINDOW_S = 600.0  # +/- 10 minutes max clock offset
CLOCK_EXACT_TOL_S = 5.0
CLOCK_MATCH_TOL_S = 30.0
SHORT_BOLD_EXCLUDE_VOLS = 40
SHORT_BOLD_WARN_VOLS = 50
SHORT_BOLD_WARN_DUR_S = 140.0

_PREPROCESS_LOCK = threading.Lock()
_DYNAMIC_WARNING_PREFIXES = (
    "Fieldmap pairing:",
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
    r"\btof\b|gre_field_mapping|\bb0map\b|t2_tse|mpr_cor|mpr_axi|mpr_tra)",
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
_BOLD_REST_RE = re.compile(r"(rest[\s_\-]*fmri|hcprest|rfmri|\brest\b.*bold|bold.*\brest\b|rest_epi)", re.IGNORECASE)
_BOLD_TASK_RE = re.compile(
    r"(ep2d_bold|\bbold\b|\bfmri\b|\bepi\b|alm|prodloc|production|syllrep|syllable|reading|auditory|langloc)",
    re.IGNORECASE,
)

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


def _looks_like_dicom(path: Path) -> bool:
    name = path.name
    if name.startswith(".") or name.startswith("._"):
        return False
    lower = name.lower()
    if lower in ("dicomdir",) or lower.endswith((".dcm", ".ima")):
        return True
    if lower.endswith((".nii", ".nii.gz", ".json", ".tsv", ".csv", ".txt", ".mat", ".md", ".zip")):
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
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or any(part.startswith(".") or part == "__MACOSX" for part in p.relative_to(folder).parts):
            continue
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


def _dir_has_raw_dicoms(folder: Path) -> bool:
    for p in folder.rglob("*"):
        if not p.is_file():
            continue
        if any(part.startswith(".") or part == "__MACOSX" for part in p.relative_to(folder).parts):
            continue
        if _looks_like_dicom(p):
            return True
    return False


# ---------------------------------------------------------------------------
# Parsing helpers (timestamps, task names, BIDS entities)
# ---------------------------------------------------------------------------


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
    if not hints and re.search(r"\balm\b|_alm_|alm_", text):
        hints.update(
            {
                "almsemanticvisual",
                "almrhymevisual",
                "almsentencecompletion",
                "almwordgeneration",
            }
        )
    return hints


def _parse_hms_seconds(val: str) -> float | None:
    """Parse DICOM/dcm2niix AcquisitionTime ('HH:MM:SS.ffffff' or 'HHMMSS.ffffff') to seconds since midnight."""
    if not val or not isinstance(val, str):
        return None
    s = val.strip()
    m = re.match(r"^(\d{2}):(\d{2}):(\d{2}(?:\.\d+)?)$", s)
    if not m:
        m = re.match(r"^(\d{2})(\d{2})(\d{2}(?:\.\d+)?)$", s)
    if not m:
        return None
    hh, mm, ss = int(m.group(1)), int(m.group(2)), float(m.group(3))
    if not (0 <= hh < 24 and 0 <= mm < 60 and 0.0 <= ss < 61.0):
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
    time_match = re.search(r"(\d{2}:\d{2}:\d{2}(?:\.\d+)?)", s)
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
    for ext in (".nii.gz", ".nii"):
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
            try:
                merged.update(json.loads(cand.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                pass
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
            meta = json.loads(json_path.read_text(encoding="utf-8"))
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
        if 6.5 <= tr_s < 7.8:
            modality = "fmap_hcp"
            fmap_acq = "hcp"
        else:
            modality = "fmap_task"
            fmap_acq = "task"
        include = True
    # 4. Resting-state BOLD (HCP rest / multiband TR <= 1.5s)
    elif (_BOLD_REST_RE.search(combined) and n_vols >= 10) or (
        n_vols >= 10 and 0.0 < tr_s <= 1.5 and not _FMAP_GENERIC_RE.search(combined)
    ):
        modality = "bold_rest"
        task = bids_schema.REST_TASK
        include = True
        if n_vols < SHORT_BOLD_EXCLUDE_VOLS:
            include = False
            warnings.append(
                f"Short/untriggered resting BOLD ({n_vols} volumes < {SHORT_BOLD_EXCLUDE_VOLS}); excluded by default."
            )
        elif n_vols < SHORT_BOLD_WARN_VOLS:
            warnings.append(f"Short resting BOLD ({n_vols} volumes); verify run completed.")
    # 5. Task BOLD (TR > 1.5s, >= 10 volumes)
    elif n_vols >= 10 and (tr_s > 1.5 or _BOLD_TASK_RE.search(combined)):
        modality = "bold_task"
        include = True
        hints = _infer_task_hints(series_desc, protocol_name, json_task)
        if len(hints) == 1:
            task = next(iter(hints))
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
        "fmap_pairing": "none",
        "bids_relpath": "",
        "warnings": warnings,
        "errors": [],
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
# Stim-PC behavior folder parsing
# ---------------------------------------------------------------------------


def _read_events_stats(tsv_path: Path) -> tuple[int, float]:
    n_events = 0
    last_event_s = 0.0
    try:
        with tsv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                if not row:
                    continue
                onset_raw = (row.get("onset") or "").strip()
                if not onset_raw or onset_raw.lower() == "n/a":
                    continue
                try:
                    onset = float(onset_raw)
                except ValueError:
                    continue
                if not math.isfinite(onset):
                    continue
                n_events += 1
                dur_raw = (row.get("duration") or "").strip()
                dur = 0.0
                if dur_raw and dur_raw.lower() != "n/a":
                    try:
                        d_val = float(dur_raw)
                        if math.isfinite(d_val) and d_val > 0:
                            dur = d_val
                    except ValueError:
                        pass
                end_t = onset + dur
                if end_t > last_event_s:
                    last_event_s = end_t
    except OSError:
        return 0, 0.0
    return n_events, round(last_event_s, 3)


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
            with p.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f, delimiter="\t")
                for row in reader:
                    if not row:
                        continue
                    clean = {str(k).strip(): (str(v).strip() if v is not None else "") for k, v in row.items() if k}
                    rows.append(clean)
                    for k in ("subject", "subject_id", "participant_id", "Subject"):
                        if clean.get(k) and not hints.get("subject_id"):
                            hints["subject_id"] = clean[k]
                    for k in ("session", "session_id", "Session"):
                        if clean.get(k) and not hints.get("session_id"):
                            hints["session_id"] = clean[k]
        except OSError:
            continue
    return rows, hints


def _parse_registries(registry_files: list[Path]) -> dict[str, str]:
    hints: dict[str, str] = {}
    for p in registry_files:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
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
            "warnings": list[str],
        }
    """
    root = Path(behavior_path)
    if not root.exists():
        raise FileNotFoundError(f"Behavior folder not found: {root}")

    all_files: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts
        if any(part.startswith(".") or part == "__MACOSX" for part in rel_parts):
            continue
        all_files.append(p)

    events_tsvs: list[Path] = []
    session_logs: list[Path] = []
    registries: list[Path] = []
    sourcedata_files: list[Path] = []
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

    log_rows, log_hints = _parse_session_logs(session_logs)
    reg_hints = _parse_registries(registries)

    detected_sub = log_hints.get("subject_id") or reg_hints.get("subject_id") or ""
    detected_ses = log_hints.get("session_id") or reg_hints.get("session_id") or ""
    detected_date = reg_hints.get("acq_date") or ""
    warnings: list[str] = []

    behavior_runs: list[dict[str, Any]] = []
    for idx, tsv in enumerate(events_tsvs, start=1):
        sidecar = tsv.with_name(tsv.name[:-4] + ".json")
        meta: dict[str, Any] = {}
        if sidecar.is_file():
            try:
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                warnings.append(f"Unreadable behavior JSON ({sidecar.name}): {exc}")

        aborted = _is_under_aborted(tsv, root)

        # Extract subject/session hints from filename or JSON
        m_sub = re.search(r"sub-([A-Za-z0-9]+)", tsv.name, re.IGNORECASE)
        if not detected_sub:
            detected_sub = str(
                meta.get("Subject")
                or meta.get("ParticipantID")
                or meta.get("subject_id")
                or (m_sub.group(1) if m_sub else "")
            ).strip()
        m_ses = re.search(r"ses-([A-Za-z0-9]+)", tsv.name, re.IGNORECASE)
        if not detected_ses:
            detected_ses = str(
                meta.get("Session")
                or meta.get("session_id")
                or (m_ses.group(1) if m_ses else "")
            ).strip()

        # Task name
        m_task = re.search(r"task-([A-Za-z0-9]+)", tsv.name, re.IGNORECASE)
        raw_task = str(meta.get("TaskName") or (m_task.group(1) if m_task else "")).strip()
        if not raw_task:
            # Try inferring from filename stem
            raw_task = tsv.name.replace("_events.tsv", "")
        task = normalize_task_name(raw_task)

        # Run & Attempt
        m_run = re.search(r"run-?(\d+)", tsv.name, re.IGNORECASE)
        run_num = _safe_int(meta.get("Run") or meta.get("RunNumber"), int(m_run.group(1)) if m_run else 1)
        m_att = re.search(r"attempt-?(\d+)", tsv.name, re.IGNORECASE)
        attempt_num = _safe_int(meta.get("Attempt"), int(m_att.group(1)) if m_att else 1)

        # Status & TriggerWallClock (fallback to session_log.tsv if missing)
        status = str(meta.get("Status") or meta.get("status") or "").strip().lower()
        trigger_wc = str(
            meta.get("TriggerWallClock")
            or meta.get("trigger_wallclock")
            or meta.get("TriggerTime")
            or ""
        ).strip()

        if (not status or not trigger_wc) and log_rows:
            for lr in log_rows:
                lr_task = normalize_task_name(lr.get("task") or lr.get("TaskName") or "")
                lr_run = _safe_int(lr.get("run") or lr.get("Run"), -1)
                lr_file = lr.get("events_tsv") or lr.get("file") or ""
                if (lr_file and Path(lr_file).name == tsv.name) or (
                    lr_task == task and (lr_run == run_num or lr_run == -1)
                ):
                    if not status and (lr.get("status") or lr.get("Status")):
                        status = (lr.get("status") or lr.get("Status") or "").strip().lower()
                    if not trigger_wc and (lr.get("trigger_wallclock") or lr.get("TriggerWallClock")):
                        trigger_wc = (lr.get("trigger_wallclock") or lr.get("TriggerWallClock") or "").strip()
                    break

        if aborted:
            status = "aborted"
        elif not status:
            status = "completed"

        _, wc_date = _parse_iso_time_of_day(trigger_wc)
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
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Optimal 1-to-1 BOLD <-> Behavior clock matching (Hungarian algorithm)
# ---------------------------------------------------------------------------


def _hungarian_min_cost(cost: list[list[float]]) -> list[tuple[int, int]]:
    """Solve rectangular minimum-cost linear assignment in pure Python (Jonker-Volgenant/Hungarian)."""
    n_rows = len(cost)
    if n_rows == 0:
        return []
    n_cols = len(cost[0])
    if n_cols == 0:
        return []

    transposed = False
    mat = cost
    if n_rows > n_cols:
        mat = [[cost[r][c] for r in range(n_rows)] for c in range(n_cols)]
        n_rows, n_cols = n_cols, n_rows
        transposed = True

    u = [0.0] * (n_rows + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = mat[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    result: list[tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            r, c = p[j] - 1, j - 1
            result.append((c, r) if transposed else (r, c))
    return result


def _match_bold_to_behavior(
    series_list: list[dict[str, Any]],
    behavior_runs: list[dict[str, Any]],
) -> float | None:
    """Estimate constant scanner-vs-Stim-PC clock offset and match included bold_task runs 1-to-1."""
    bold_indices = [
        idx
        for idx, s in enumerate(series_list)
        if s["modality"] == "bold_task" and s["include"]
    ]
    beh_indices = [
        idx
        for idx, b in enumerate(behavior_runs)
        if (b.get("status") or "").lower() not in ("aborted", "cancelled", "failed")
    ]
    if not bold_indices or not beh_indices:
        return None

    bold_times: dict[int, float | None] = {}
    bold_hints: dict[int, set[str]] = {}
    for bi in bold_indices:
        s = series_list[bi]
        bold_times[bi] = _parse_hms_seconds(s.get("acquisition_time", ""))
        bold_hints[bi] = _infer_task_hints(
            s.get("series_description", ""),
            s.get("protocol_name", ""),
            s.get("task", ""),
        )

    beh_times: dict[int, float | None] = {}
    for rj in beh_indices:
        t_stim, _ = _parse_iso_time_of_day(behavior_runs[rj].get("trigger_wallclock", ""))
        beh_times[rj] = t_stim

    def _task_compatible(bi: int, rj: int) -> tuple[bool, bool]:
        hints = bold_hints[bi]
        beh_task = behavior_runs[rj].get("task", "")
        if not hints or not beh_task:
            return True, False
        if beh_task in hints:
            return True, True
        return False, False

    # Step 1: Collect candidate clock offsets (t_stim - t_scan) within +/- 10 min
    candidate_deltas: list[float] = []
    for bi in bold_indices:
        ts = bold_times[bi]
        if ts is None:
            continue
        for rj in beh_indices:
            tb = beh_times[rj]
            if tb is None:
                continue
            compat, _ = _task_compatible(bi, rj)
            if not compat:
                continue
            diff = _wrap_day_diff(tb - ts)
            if abs(diff) <= CLOCK_SEARCH_WINDOW_S:
                candidate_deltas.append(diff)

    clock_offset_s: float | None = None
    matched_bold: set[int] = set()
    matched_beh: set[int] = set()

    if candidate_deltas:
        BIG_COST = 1e6

        def _solve_for_delta(delta: float) -> tuple[list[tuple[int, int, float, bool]], int, int, int, float]:
            n_b = len(bold_indices)
            n_r = len(beh_indices)
            # Pad with dummy unmatched columns/rows so incompatible pairs are never forced
            size = n_b + n_r
            cost = [[BIG_COST for _ in range(size)] for _ in range(size)]
            for i in range(n_b):
                cost[i][n_r + i] = 1000.0  # leave bold unmatched
            for j in range(n_r):
                cost[n_b + j][j] = 1000.0  # leave beh unmatched
            for i in range(n_b):
                for j in range(n_r):
                    cost[n_b + j][n_r + i] = 0.0

            for i, bi in enumerate(bold_indices):
                ts = bold_times[bi]
                if ts is None:
                    continue
                for j, rj in enumerate(beh_indices):
                    tb = beh_times[rj]
                    if tb is None:
                        continue
                    compat, explicit_hit = _task_compatible(bi, rj)
                    if not compat:
                        continue
                    diff = _wrap_day_diff(tb - ts)
                    res = abs(_wrap_day_diff(diff - delta))
                    if res <= CLOCK_MATCH_TOL_S:
                        # Strongly prefer matching over leaving unmatched (1000+1000=2000)
                        bonus = -5.0 if explicit_hit else 0.0
                        cost[i][j] = res + bonus

            assignment = _hungarian_min_cost(cost)
            pairs: list[tuple[int, int, float, bool]] = []
            exact_cnt = 0
            hint_cnt = 0
            sq_err = 0.0
            for i, j in assignment:
                if i < n_b and j < n_r and cost[i][j] < 500.0:
                    bi = bold_indices[i]
                    rj = beh_indices[j]
                    diff = _wrap_day_diff(beh_times[rj] - bold_times[bi])  # type: ignore[operator]
                    res = abs(_wrap_day_diff(diff - delta))
                    _, explicit_hit = _task_compatible(bi, rj)
                    pairs.append((bi, rj, res, explicit_hit))
                    if res <= CLOCK_EXACT_TOL_S:
                        exact_cnt += 1
                    if explicit_hit:
                        hint_cnt += 1
                    sq_err += res * res
            return pairs, len(pairs), exact_cnt, hint_cnt, sq_err

        best_key: tuple[int, int, int, float, float] | None = None
        best_pairs: list[tuple[int, int, float, bool]] = []
        best_delta = 0.0

        # Deduplicate near-identical candidate deltas to keep runtime fast
        unique_deltas: list[float] = []
        for d in sorted(candidate_deltas):
            if not unique_deltas or abs(d - unique_deltas[-1]) > 0.25:
                unique_deltas.append(d)

        for cand in unique_deltas:
            pairs, cnt, exact_cnt, hint_cnt, sq_err = _solve_for_delta(cand)
            if cnt == 0:
                continue
            score_key = (cnt, exact_cnt, hint_cnt, -sq_err, -abs(cand))
            if best_key is None or score_key > best_key:
                best_key = score_key
                best_pairs = pairs
                best_delta = cand

        if best_pairs:
            # Refine clock_offset_s as median of inlier (t_stim - t_scan)
            diffs = sorted(
                _wrap_day_diff(beh_times[rj] - bold_times[bi])  # type: ignore[operator]
                for bi, rj, _, _ in best_pairs
            )
            mid = len(diffs) // 2
            refined_delta = (
                diffs[mid] if len(diffs) % 2 == 1 else 0.5 * (diffs[mid - 1] + diffs[mid])
            )
            # Re-solve once with refined offset for exact residuals
            best_pairs, _, _, _, _ = _solve_for_delta(refined_delta)
            clock_offset_s = round(refined_delta, 3)

            for bi, rj, res, _ in best_pairs:
                s = series_list[bi]
                b = behavior_runs[rj]
                s["task"] = b["task"] or s["task"]
                s["matched_events_tsv"] = b["events_tsv"]
                s["matched_events_json"] = b["events_json"]
                s["clock_residual_s"] = round(res, 3)
                s["match_confidence"] = "exact" if res <= CLOCK_EXACT_TOL_S else "clock"
                b["matched_series_id"] = s["id"]
                matched_bold.add(bi)
                matched_beh.add(rj)

    # Step 2: Order-based fallback ONLY for runs missing timestamps
    rem_bold = [bi for bi in bold_indices if bi not in matched_bold]
    rem_beh = [rj for rj in beh_indices if rj not in matched_beh]
    if rem_bold and rem_beh:
        used_beh: set[int] = set()
        for bi in rem_bold:
            for rj in rem_beh:
                if rj in used_beh:
                    continue
                # Only use order fallback if at least one side lacks a valid timestamp
                if bold_times[bi] is not None and beh_times[rj] is not None:
                    continue
                compat, _ = _task_compatible(bi, rj)
                if not compat:
                    continue
                s = series_list[bi]
                b = behavior_runs[rj]
                s["task"] = b["task"] or s["task"]
                s["matched_events_tsv"] = b["events_tsv"]
                s["matched_events_json"] = b["events_json"]
                s["clock_residual_s"] = None
                s["match_confidence"] = "order"
                b["matched_series_id"] = s["id"]
                used_beh.add(rj)
                matched_bold.add(bi)
                matched_beh.add(rj)
                break

    return clock_offset_s


# ---------------------------------------------------------------------------
# Public inspection APIs: inspect_raw & inspect_bids
# ---------------------------------------------------------------------------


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

    work_dir = Path(tempfile.mkdtemp(prefix="fmripipeline_inspect_"))
    converted_root = work_dir / "converted"
    converted_root.mkdir(parents=True, exist_ok=True)

    discovered_pairs: list[tuple[Path, Path | None]] = []
    ingest_warnings: list[str] = []
    dcm2niix_bin = ""

    total_inputs = len(raw_inputs)
    for idx, inp in enumerate(raw_inputs):
        base_frac = idx / max(total_inputs, 1)
        source_dir = inp
        if inp.is_file() and inp.suffix.lower() == ".zip":
            _emit_progress(progress_cb, "dcm2niix", base_frac, f"Extracting archive {inp.name}...")
            source_dir = _safe_extract_zip(inp, work_dir / f"unzipped_{idx:02d}")
        elif not inp.is_dir():
            raise ValueError(f"Unsupported DICOM input (expected directory or .zip): {inp}")

        has_dicoms = _dir_has_raw_dicoms(source_dir)
        existing_pairs = _find_nifti_json_pairs(source_dir)

        if not has_dicoms and existing_pairs:
            _emit_progress(
                progress_cb,
                "dcm2niix",
                (idx + 0.8) / max(total_inputs, 1),
                f"Using {len(existing_pairs)} pre-converted NIfTI series from {inp.name}...",
            )
            discovered_pairs.extend(existing_pairs)
        else:
            if not dcm2niix_bin:
                dcm2niix_bin = find_dcm2niix(dcm2niix_path)
                if not dcm2niix_bin:
                    raise FileNotFoundError(
                        "dcm2niix not found. Install dcm2niix (e.g. `brew install dcm2niix`) "
                        "or set dcm2niix_path in the active profile."
                    )
            out_dir = converted_root / f"input_{idx:02d}"
            out_dir.mkdir(parents=True, exist_ok=True)
            _emit_progress(
                progress_cb,
                "dcm2niix",
                base_frac,
                f"Converting DICOM folder {idx + 1}/{total_inputs} ({inp.name})...",
            )
            cmd = [
                dcm2niix_bin,
                "-z",
                "y",
                "-b",
                "y",
                "-ba",
                "y",
                "-f",
                "%s_%p_%d",
                "-o",
                str(out_dir),
                str(source_dir),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            new_pairs = _find_nifti_json_pairs(out_dir)
            if proc.returncode != 0 and not new_pairs:
                detail = (proc.stderr or proc.stdout or "").strip()
                raise RuntimeError(f"dcm2niix failed on {inp} (exit {proc.returncode}): {detail}")
            if proc.returncode != 0 and new_pairs:
                ingest_warnings.append(
                    f"dcm2niix exited with status {proc.returncode} on {inp.name}, "
                    f"but produced {len(new_pairs)} NIfTI series."
                )
            discovered_pairs.extend(new_pairs)

    _emit_progress(progress_cb, "classify", 0.85, f"Classifying {len(discovered_pairs)} converted series...")

    series_list = [_classify_single_series(nii, sidecar) for nii, sidecar in discovered_pairs]
    series_list.sort(key=lambda s: (s["series_number"], s["acquisition_time"], s["source_nifti"]))
    for idx, s in enumerate(series_list, start=1):
        s["id"] = f"s-{idx:03d}"

    _apply_anat_dc_preference(series_list)

    # Behavior folder parsing & clock matching
    behavior_runs: list[dict[str, Any]] = []
    sourcedata_files: list[str] = []
    detected_sub = ""
    detected_ses = ""
    detected_date = ""

    if behavior_path:
        _emit_progress(progress_cb, "behavior", 0.92, "Parsing Stim-PC behavior folder...")
        beh_path_obj = Path(behavior_path).expanduser()
        beh_info = parse_behavior_folder(beh_path_obj)
        behavior_runs = beh_info["behavior_runs"]
        sourcedata_files = beh_info["sourcedata_files"]
        detected_sub = beh_info["detected_subject_id"]
        detected_ses = beh_info["detected_session_id"]
        detected_date = beh_info["detected_acq_date"]
        ingest_warnings.extend(beh_info["warnings"])
        behavior_path = str(beh_path_obj)

    clock_offset_s = _match_bold_to_behavior(series_list, behavior_runs)

    # Auto-detect acq_date from series if behavior didn't supply one
    acq_date = detected_date
    if not acq_date:
        for s in series_list:
            if s.get("acquisition_date"):
                acq_date = s["acquisition_date"]
                break

    final_sub = subject_id.strip() if subject_id else detected_sub
    if final_sub:
        try:
            final_sub = bids_schema.normalize_subject_id(final_sub, uppercase=True)
        except ValueError:
            # Leave raw so revalidate_plan reports a clear validation error
            pass

    raw_ses_in = (session_id or "").strip()
    final_ses = raw_ses_in if raw_ses_in else (detected_ses or "01")
    if final_ses:
        try:
            final_ses = bids_schema.normalize_session_id(final_ses, default="01")
        except ValueError:
            pass

    plan: dict[str, Any] = {
        "mode": "raw_dicom",
        "work_dir": str(work_dir),
        "subject_id": final_sub,
        "session_id": final_ses or "01",
        "population": (population or "stroke").strip().lower(),
        "acq_date": acq_date,
        "response_hand": (response_hand or "n/a").strip().lower(),
        "notes": "",
        "allow_no_t1w": False,
        "lesion_mask_path": "",
        "dicom_inputs": [str(p) for p in raw_inputs],
        "behavior_input": str(behavior_path) if behavior_path else "",
        "bids_input": "",
        "clock_offset_s": clock_offset_s,
        "series": series_list,
        "behavior_runs": behavior_runs,
        "sourcedata_files": sourcedata_files,
        "fmap_summary": {
            "task_pair_valid": False,
            "task_pair_dirs": [],
            "hcp_pair_valid": False,
            "hcp_pair_dirs": [],
            "messages": [],
        },
        "warnings": list(ingest_warnings),
        "errors": [],
        "can_stage": False,
    }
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
        with tsv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                if not row:
                    continue
                val = (row.get(key_col) or "").strip()
                if val.lower() == target_key.lower():
                    return {str(k).strip(): (str(v).strip() if v is not None else "") for k, v in row.items() if k}
    except OSError:
        return {}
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
        elif len(ses_dirs) > 1:
            ses_dir = ses_dirs[0]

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
    series_counter = 0
    beh_counter = 0

    def _add_bids_nifti(nii: Path, modality: str) -> None:
        nonlocal series_counter, beh_counter
        series_counter += 1
        stem = nii.name[:-7] if nii.name.endswith(".nii.gz") else nii.name[:-4]
        sidecar = nii.with_name(stem + ".json")
        meta = _resolve_bids_metadata(nii, bids_root)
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
                ev_meta: dict[str, Any] = {}
                if ev_json.is_file():
                    try:
                        ev_meta = json.loads(ev_json.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        pass
                n_ev, last_ev = _read_events_stats(ev_tsv)
                behavior_runs.append(
                    {
                        "id": f"b-{beh_counter:03d}",
                        "task": task,
                        "run": run_num,
                        "attempt": _safe_int(ev_meta.get("Attempt"), 1),
                        "status": str(ev_meta.get("Status") or "completed").lower(),
                        "trigger_wallclock": str(ev_meta.get("TriggerWallClock") or ""),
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
                "fmap_pairing": "none",
                "bids_relpath": "",
                "warnings": [],
                "errors": [],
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
        meta = _resolve_bids_metadata(nii, bids_root)
        tr = _safe_float(meta.get("RepetitionTime"), 0.0)
        desc = f"{stem} {meta.get('SeriesDescription', '')}"
        if acq == "hcp" or _FMAP_HCP_RE.search(desc) or (acq == "" and 6.5 <= tr < 7.8):
            _add_bids_nifti(nii, "fmap_hcp")
        else:
            _add_bids_nifti(nii, "fmap_task")
    for nii in _unique_niftis(scan_dir / "func", "bold"):
        stem = nii.name[:-7] if nii.name.endswith(".nii.gz") else nii.name[:-4]
        entities, _ = _bids_entities(stem)
        task_ent = normalize_task_name((entities or {}).get("task", ""))
        if task_ent == bids_schema.REST_TASK:
            _add_bids_nifti(nii, "bold_rest")
        else:
            _add_bids_nifti(nii, "bold_task")

    if not acq_date:
        for s in series_list:
            if s.get("acquisition_date"):
                acq_date = s["acquisition_date"]
                break

    # Collect sibling sourcedata if present
    sourcedata_files: list[str] = []
    sd_candidates = [
        bids_root / "sourcedata" / sub_dir.name / (ses_dir.name if ses_dir is not None else ""),
        bids_root / "sourcedata" / sub_dir.name,
    ]
    seen_sd: set[str] = set()
    for sd_dir in sd_candidates:
        if sd_dir.is_dir():
            for p in sorted(sd_dir.rglob("*")):
                if p.is_file() and not any(part.startswith(".") for part in p.relative_to(sd_dir).parts):
                    sp = str(p)
                    if sp not in seen_sd:
                        seen_sd.add(sp)
                        sourcedata_files.append(sp)
            if sourcedata_files:
                break

    plan: dict[str, Any] = {
        "mode": "pre_bids",
        "work_dir": "",
        "subject_id": norm_sub,
        "session_id": norm_ses,
        "population": resolved_pop,
        "acq_date": acq_date,
        "response_hand": resolved_hand,
        "notes": notes,
        "allow_no_t1w": False,
        "lesion_mask_path": "",
        "dicom_inputs": [],
        "behavior_input": "",
        "bids_input": str(root_input),
        "clock_offset_s": None,
        "series": series_list,
        "behavior_runs": behavior_runs,
        "sourcedata_files": sourcedata_files,
        "fmap_summary": {
            "task_pair_valid": False,
            "task_pair_dirs": [],
            "hcp_pair_valid": False,
            "hcp_pair_dirs": [],
            "messages": [],
        },
        "warnings": [],
        "errors": [],
        "can_stage": False,
    }

    _emit_progress(progress_cb, "validate", 0.9, "Validating pre-BIDS plan...")
    validated = revalidate_plan(plan)
    _emit_progress(progress_cb, "done", 1.0, "BIDS inspection complete.")
    return validated


# ---------------------------------------------------------------------------
# Revalidation (fmap pairing, canonical bids_relpath, blocking errors)
# ---------------------------------------------------------------------------


def _evaluate_fmap_group(
    fmaps: list[dict[str, Any]],
    group_label: str,
) -> tuple[bool, str | None, list[str], str]:
    """Validate whether included fieldmaps form an exact reversed-PE pair {axis, axis + '-'}.

    Returns (is_valid, axis_or_none, pe_dirs_list, diagnostic_message).
    """
    pe_dirs = [str(s.get("pe_direction") or "").strip() for s in fmaps]
    non_empty = [d for d in pe_dirs if d]
    if not fmaps:
        return False, None, [], ""

    if len(fmaps) < 2:
        return (
            False,
            None,
            non_empty,
            f"{group_label} fieldmap has only {len(fmaps)} included scan ({non_empty or ['missing PE']}); "
            "cannot form a reversed-PE pair. BOLDs will fall back to SyN SDC.",
        )

    if any(d not in VALID_PE_DIRECTIONS for d in pe_dirs):
        return (
            False,
            None,
            non_empty,
            f"{group_label} fieldmaps contain missing or invalid PhaseEncodingDirection ({pe_dirs}); "
            "will not link. BOLDs will fall back to SyN SDC.",
        )

    pe_set = set(pe_dirs)
    axes = {d.rstrip("-") for d in pe_set}
    if len(axes) != 1:
        return (
            False,
            None,
            pe_dirs,
            f"{group_label} fieldmaps have mismatched/orthogonal PE axes ({pe_dirs}); "
            "will not link. BOLDs will fall back to SyN SDC.",
        )
    axis = next(iter(axes))
    if pe_set != {axis, axis + "-"}:
        return (
            False,
            None,
            pe_dirs,
            f"{group_label} fieldmaps share the same PhaseEncodingDirection ({pe_dirs}) instead of a "
            f"reversed pair {{{axis}, {axis}-}}; will not link. BOLDs will fall back to SyN SDC.",
        )
    return True, axis, pe_dirs, ""


def revalidate_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Recompute fmap_pairing, bids_relpath, warnings, errors, and can_stage idempotently."""
    out = copy.deepcopy(plan)
    out["allow_no_t1w"] = bool(out.get("allow_no_t1w", False))
    warnings: list[str] = list(out.get("_ingest_warnings") or [])
    errors: list[str] = []

    # 1. Validate top-level IDs & metadata
    sub_raw = str(out.get("subject_id") or "")
    sub_valid = ""
    try:
        sub_valid = bids_schema.normalize_subject_id(sub_raw, uppercase=False)
        out["subject_id"] = sub_valid
    except ValueError as exc:
        errors.append(str(exc))

    ses_raw = str(out.get("session_id") or "")
    ses_valid = ""
    try:
        ses_valid = bids_schema.normalize_session_id(ses_raw, default=None)
        out["session_id"] = ses_valid
    except ValueError as exc:
        errors.append(str(exc))

    try:
        out["population"] = bids_schema.normalize_population(str(out.get("population") or "stroke"))
    except ValueError as exc:
        errors.append(str(exc))

    try:
        out["response_hand"] = bids_schema.normalize_response_hand(str(out.get("response_hand") or "n/a"))
    except ValueError as exc:
        errors.append(str(exc))

    series_list: list[dict[str, Any]] = out.get("series") or []
    behavior_runs: list[dict[str, Any]] = out.get("behavior_runs") or []

    # Reset dynamic series errors/warnings while preserving original ingest warnings
    for s in series_list:
        s["errors"] = []
        s["warnings"] = [
            w for w in (s.get("warnings") or []) if not w.startswith(_DYNAMIC_WARNING_PREFIXES)
        ]
        if s.get("modality") not in ALLOWED_MODALITIES:
            s["errors"].append(f"Invalid modality {s.get('modality')!r}")
            errors.append(f"Series {s.get('id', '?')}: invalid modality {s.get('modality')!r}")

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
            elif raw_task_norm:
                s["warnings"] = [w for w in s["warnings"] if w != _CLEARED_REST_TASK_WARNING]
            if _CLEARED_REST_TASK_WARNING in s["warnings"]:
                warnings.append(f"{s.get('id', '?')}: {_CLEARED_REST_TASK_WARNING}")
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

    # Sync behavior_runs matched_series_id against current included bold_task assignments
    ev_to_series: dict[str, str] = {}
    for s in series_list:
        if s.get("include") and s.get("modality") == "bold_task" and s.get("matched_events_tsv"):
            ev_to_series[str(s["matched_events_tsv"])] = str(s.get("id") or "")
    for b in behavior_runs:
        ev = str(b.get("events_tsv") or "")
        b["matched_series_id"] = ev_to_series.get(ev, "")
        if (b.get("status") or "").lower() == "completed" and not b["matched_series_id"]:
            warnings.append(
                f"Completed behavior run {b.get('id', '?')} ({b.get('task', '?')} run {b.get('run', 1)}) "
                "is not matched to any included BOLD series."
            )

    # 2. Evaluate fieldmap pairs (task & hcp)
    inc_task_fmaps = [s for s in series_list if s.get("include") and s.get("modality") == "fmap_task"]
    inc_hcp_fmaps = [s for s in series_list if s.get("include") and s.get("modality") == "fmap_hcp"]
    inc_task_bolds = [s for s in series_list if s.get("include") and s.get("modality") == "bold_task"]
    inc_rest_bolds = [s for s in series_list if s.get("include") and s.get("modality") == "bold_rest"]

    task_valid, task_axis, task_dirs, task_msg = _evaluate_fmap_group(inc_task_fmaps, "Task")
    hcp_valid, hcp_axis, hcp_dirs, hcp_msg = _evaluate_fmap_group(inc_hcp_fmaps, "HCP rest")

    fmap_messages: list[str] = []
    if task_msg:
        fmap_messages.append(task_msg)
        warnings.append(task_msg)
    elif inc_task_bolds and not inc_task_fmaps:
        msg = "No task spin-echo fieldmaps included; task BOLDs will fall back to SyN SDC."
        fmap_messages.append(msg)
        warnings.append(msg)

    if hcp_msg:
        fmap_messages.append(hcp_msg)
        warnings.append(hcp_msg)
    elif inc_rest_bolds and not inc_hcp_fmaps:
        msg = "No HCP rest spin-echo fieldmaps included; resting BOLDs will fall back to SyN SDC."
        fmap_messages.append(msg)
        warnings.append(msg)

    # Warn on implausible fieldmap SliceTiming (>= RepetitionTime) mirroring preprocess.py
    for fm in inc_task_fmaps + inc_hcp_fmaps:
        src_json = fm.get("source_json") or ""
        if src_json and Path(src_json).is_file():
            try:
                fmeta = json.loads(Path(src_json).read_text(encoding="utf-8"))
                st = fmeta.get("SliceTiming") or []
                tr = _safe_float(fmeta.get("RepetitionTime"), float("inf"))
                if isinstance(st, list) and st and max(float(x) for x in st) >= tr:
                    w = "Fieldmap SliceTiming: implausible SliceTiming >= RepetitionTime (preprocess.py will strip in processing view)."
                    fm["warnings"].append(w)
                    warnings.append(f"{fm.get('id', '?')}: {w}")
            except (OSError, json.JSONDecodeError, ValueError, TypeError):
                pass

    # Assign fmap_pairing to every series (and check BOLD PE axis compatibility with valid fmap pair!)
    for s in series_list:
        mod = s.get("modality")
        if not s.get("include") or mod not in ("bold_task", "bold_rest"):
            s["fmap_pairing"] = "none"
            continue

        bold_pe = str(s.get("pe_direction") or "").strip()
        bold_axis = bold_pe.rstrip("-") if bold_pe in VALID_PE_DIRECTIONS else None

        if bold_axis is None:
            s["fmap_pairing"] = "syn_fallback"
            msg = "Missing PhaseEncodingDirection in BOLD JSON; falling back to SyN SDC (not linking fieldmaps)"
            s["warnings"].append(msg)
            fmap_messages.append(f"{s.get('id', '?')}: {msg}")
            warnings.append(f"{s.get('id', '?')}: {msg}")
        elif mod == "bold_task":
            if task_valid and bold_axis == task_axis:
                s["fmap_pairing"] = "pepolar"
            else:
                s["fmap_pairing"] = "syn_fallback"
                if task_valid and bold_axis != task_axis:
                    msg = (
                        f"SyN fallback: BOLD PhaseEncodingDirection ({bold_pe}) axis differs from "
                        f"task fieldmap pair axis ({task_axis}); fieldmaps will not be linked."
                    )
                    s["warnings"].append(msg)
                    fmap_messages.append(f"{s.get('id', '?')}: {msg}")
                    warnings.append(f"{s.get('id', '?')}: {msg}")
                else:
                    s["warnings"].append(
                        "SyN fallback: no valid reversed-PE task fieldmap pair; fMRIPrep will use SyN SDC."
                    )
        else:  # bold_rest
            if hcp_valid and bold_axis == hcp_axis:
                s["fmap_pairing"] = "pepolar"
            else:
                s["fmap_pairing"] = "syn_fallback"
                if hcp_valid and bold_axis != hcp_axis:
                    msg = (
                        f"SyN fallback: resting BOLD PhaseEncodingDirection ({bold_pe}) axis differs from "
                        f"HCP fieldmap pair axis ({hcp_axis}); fieldmaps will not be linked."
                    )
                    s["warnings"].append(msg)
                    fmap_messages.append(f"{s.get('id', '?')}: {msg}")
                    warnings.append(f"{s.get('id', '?')}: {msg}")
                else:
                    s["warnings"].append(
                        "SyN fallback: no valid reversed-PE HCP fieldmap pair; fMRIPrep will use SyN SDC."
                    )

    out["fmap_summary"] = {
        "task_pair_valid": task_valid,
        "task_pair_dirs": task_dirs,
        "hcp_pair_valid": hcp_valid,
        "hcp_pair_dirs": hcp_dirs,
        "messages": fmap_messages,
    }

    # 3. Auto-number runs and compute canonical bids_relpath
    sub_tag = f"sub-{sub_valid or 'UNKNOWN'}"
    ses_tag = f"ses-{ses_valid or '01'}"

    # Group included series by category for deterministic run numbering
    anat_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fmap_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    bold_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for s in series_list:
        if not s.get("include") or s.get("modality") == "ignore":
            s["bids_relpath"] = ""
            if _safe_int(s.get("run"), 0) < 1:
                s["run"] = 1
            continue
        mod = s["modality"]
        if mod in ("T1w", "T2w"):
            anat_groups[mod].append(s)
        elif mod in ("fmap_task", "fmap_hcp"):
            acq = "hcp" if mod == "fmap_hcp" else "task"
            pe_lbl = str(s.get("pe_label") or "").strip() or "unknown"
            fmap_groups[(acq, pe_lbl)].append(s)
        elif mod == "bold_task":
            task_clean = normalize_task_name(str(s.get("task") or ""))
            if task_clean == bids_schema.REST_TASK:
                task_clean = ""
            s["task"] = task_clean
            bold_groups[(mod, task_clean)].append(s)
        elif mod == "bold_rest":
            s["task"] = bids_schema.REST_TASK
            bold_groups[(mod, bids_schema.REST_TASK)].append(s)

    for mod, items in anat_groups.items():
        if len(items) == 1:
            items[0]["run"] = 1
            items[0]["bids_relpath"] = f"anat/{sub_tag}_{ses_tag}_{mod}.nii.gz"
        else:
            for r_idx, item in enumerate(items, start=1):
                item["run"] = r_idx
                item["bids_relpath"] = f"anat/{sub_tag}_{ses_tag}_run-{r_idx:02d}_{mod}.nii.gz"

    for (acq, pe_lbl), items in fmap_groups.items():
        if len(items) == 1:
            items[0]["run"] = 1
            items[0]["bids_relpath"] = f"fmap/{sub_tag}_{ses_tag}_acq-{acq}_dir-{pe_lbl}_epi.nii.gz"
        else:
            for r_idx, item in enumerate(items, start=1):
                item["run"] = r_idx
                items[r_idx - 1]["bids_relpath"] = (
                    f"fmap/{sub_tag}_{ses_tag}_acq-{acq}_dir-{pe_lbl}_run-{r_idx:02d}_epi.nii.gz"
                )

    for (_mod, task_name), items in bold_groups.items():
        if not task_name:
            for item in items:
                item["bids_relpath"] = ""
                if _safe_int(item.get("run"), 0) < 1:
                    item["run"] = 1
            continue
        # Preserve each item's positive integer run as set (never snap back user edits on
        # temporary collisions); only assign sequential positive numbers when run <= 0 or missing.
        used_runs = {
            _safe_int(it.get("run"), 0)
            for it in items
            if _safe_int(it.get("run"), 0) >= 1
        }
        next_seq = 1
        for item in items:
            raw_run = _safe_int(item.get("run"), 0)
            if raw_run >= 1:
                r_num = raw_run
            else:
                while next_seq in used_runs:
                    next_seq += 1
                r_num = next_seq
                used_runs.add(r_num)
                next_seq += 1
            item["run"] = r_num
            item["bids_relpath"] = f"func/{sub_tag}_{ses_tag}_task-{task_name}_run-{r_num:02d}_bold.nii.gz"

    # 4. Validate blocking errors
    inc_t1ws = [s for s in series_list if s.get("include") and s.get("modality") == "T1w"]
    if not inc_t1ws and not bool(out.get("allow_no_t1w")):
        errors.append(
            "No included T1w structural scan. Include a T1w scan (or set allow_no_t1w for a follow-up session)."
        )

    if not inc_task_bolds and not inc_rest_bolds:
        errors.append("No included BOLD functional scans.")

    seen_relpaths: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in series_list:
        if not s.get("include"):
            continue
        src_nii = str(s.get("source_nifti") or "")
        if not src_nii or not Path(src_nii).is_file():
            msg = f"Source NIfTI not found: {src_nii or '<empty>'}"
            s["errors"].append(msg)
            errors.append(f"{s.get('id', '?')}: {msg}")

        if s.get("modality") == "bold_task":
            if not s.get("task"):
                msg = "Included task BOLD is missing a task name."
                s["errors"].append(msg)
                errors.append(f"{s.get('id', '?')}: {msg}")
            ev_tsv = str(s.get("matched_events_tsv") or "").strip()
            if not ev_tsv or not Path(ev_tsv).is_file():
                msg = "Included task BOLD is missing an events.tsv file; assign events or exclude this scan."
                s["errors"].append(msg)
                errors.append(f"{s.get('id', '?')}: {msg}")

        rel = s.get("bids_relpath") or ""
        if rel:
            seen_relpaths[rel].append(s)

    for rel, dup_items in seen_relpaths.items():
        if len(dup_items) > 1:
            msg = f"Duplicate BIDS output path: {rel}"
            for item in dup_items:
                item["errors"].append(msg)
            errors.append(msg)

    # Validate lesion mask if specified
    lesion_path_str = str(out.get("lesion_mask_path") or "").strip()
    if lesion_path_str:
        lp = Path(lesion_path_str)
        if not lp.is_file():
            errors.append(f"Lesion mask not found: {lp}")
        elif not (lp.name.endswith(".nii.gz") or lp.name.endswith(".nii")):
            errors.append(f"Lesion mask must be a .nii or .nii.gz file: {lp.name}")
        else:
            try:
                l_shape, _ = bids_schema.nifti_grid(lp)
                if len(l_shape) != 3:
                    errors.append(f"Lesion mask must be 3D, got shape {l_shape}")
                elif inc_t1ws:
                    t1_src = Path(inc_t1ws[0]["source_nifti"])
                    if t1_src.is_file() and not bids_schema.grids_match_header(lp, t1_src):
                        errors.append(
                            f"Lesion mask {lp.name} grid/affine does not match included T1w {t1_src.name}."
                        )
            except (OSError, ValueError) as exc:
                errors.append(f"Invalid lesion mask header ({lp.name}): {exc}")

    # Deduplicate top-level warnings while preserving order
    dedup_warnings: list[str] = []
    for w in warnings:
        if w not in dedup_warnings:
            dedup_warnings.append(w)

    out["warnings"] = dedup_warnings
    out["errors"] = errors
    out["can_stage"] = len(errors) == 0
    return out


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
            if repo_recipe is not None and repo_recipe.get("passes") != passes:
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
    # motor_events.py looks directly inside sourcedata/sub-<ID>/ses-<SES>/behavior/func/
    # using non-recursive globbing, so always stage those artifacts directly under func/.
    if any(pat.match(src.name) for pat in _AUX_FUNC_PATTERNS):
        return Path("func") / src.name

    rel: Path | None = None
    if behavior_input:
        try:
            rel = src.resolve().relative_to(Path(behavior_input).resolve())
        except ValueError:
            rel = None
    if rel is None and bids_input:
        parts = src.parts
        if "behavior" in parts:
            idx = len(parts) - 1 - parts[::-1].index("behavior")
            rel = Path(*parts[idx + 1 :]) if idx + 1 < len(parts) else Path(src.name)
    if rel is None:
        rel = Path(src.name)
    return rel


def stage_bids(
    plan: dict[str, Any],
    staging_root: str | Path,
    profile_id: str = "default",
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Build a self-contained, preflight-verified staged BIDS tree without mutating user originals."""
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

    # Build validated IntendedFor lists (relative to sub-<ID>/)
    task_intended_for = [
        f"ses-{ses}/{s['bids_relpath']}"
        for s in included_series
        if s["modality"] == "bold_task"
        and s.get("fmap_pairing") == "pepolar"
        and str(s.get("pe_direction") or "").strip() in VALID_PE_DIRECTIONS
    ]
    hcp_intended_for = [
        f"ses-{ses}/{s['bids_relpath']}"
        for s in included_series
        if s["modality"] == "bold_rest"
        and s.get("fmap_pairing") == "pepolar"
        and str(s.get("pe_direction") or "").strip() in VALID_PE_DIRECTIONS
    ]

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

        # Build clean JSON sidecar without mutating originals
        meta: dict[str, Any] = {}
        src_json = str(s.get("source_json") or "")
        if src_json and Path(src_json).is_file():
            meta = json.loads(Path(src_json).read_text(encoding="utf-8"))
        elif validated.get("mode") == "pre_bids" and validated.get("bids_input"):
            # Resolve inherited fields if sidecar was absent
            bids_in = Path(validated["bids_input"])
            bids_root = bids_in.parent.parent if bids_in.name.startswith("ses-") else (
                bids_in.parent if bids_in.name.startswith("sub-") else bids_in
            )
            meta = _resolve_bids_metadata(src_nii, bids_root)

        # Strip stale SDC linkage tags before writing validated IntendedFor
        meta.pop("IntendedFor", None)
        meta.pop("B0FieldIdentifier", None)
        meta.pop("B0FieldSource", None)

        if s["modality"] in ("bold_task", "bold_rest"):
            meta["TaskName"] = s["task"]
            if s.get("tr_s") and "RepetitionTime" not in meta:
                meta["RepetitionTime"] = s["tr_s"]
            if s.get("pe_direction"):
                meta["PhaseEncodingDirection"] = s["pe_direction"]
        elif s["modality"] == "fmap_task":
            if s.get("pe_direction"):
                meta["PhaseEncodingDirection"] = s["pe_direction"]
            if validated["fmap_summary"]["task_pair_valid"] and task_intended_for:
                meta["IntendedFor"] = list(task_intended_for)
        elif s["modality"] == "fmap_hcp":
            if s.get("pe_direction"):
                meta["PhaseEncodingDirection"] = s["pe_direction"]
            if validated["fmap_summary"]["hcp_pair_valid"] and hcp_intended_for:
                meta["IntendedFor"] = list(hcp_intended_for)

        dest_json = dest_nii.with_name(dest_nii.name[:-7] + ".json")
        dest_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        rawdata_files.append(str(dest_json.relative_to(rawdata_dir)))

        # Stage events files for bold_task
        if s["modality"] == "bold_task":
            ev_tsv_src = Path(s["matched_events_tsv"])
            ev_tsv_dest = dest_nii.with_name(dest_nii.name.replace("_bold.nii.gz", "_events.tsv"))
            shutil.copy2(ev_tsv_src, ev_tsv_dest)
            rawdata_files.append(str(ev_tsv_dest.relative_to(rawdata_dir)))

            ev_json_str = str(s.get("matched_events_json") or "").strip()
            if ev_json_str and Path(ev_json_str).is_file():
                ev_json_dest = dest_nii.with_name(dest_nii.name.replace("_bold.nii.gz", "_events.json"))
                shutil.copy2(Path(ev_json_str), ev_json_dest)
                rawdata_files.append(str(ev_json_dest.relative_to(rawdata_dir)))

    # Stage sourcedata behavioral artifacts
    _emit_progress(progress_cb, "stage", 0.80, "Staging sourcedata behavioral artifacts...")
    sourcedata_base = rawdata_dir / "sourcedata" / f"sub-{sub}" / f"ses-{ses}" / "behavior"
    sourcedata_count = 0
    for src_str in validated.get("sourcedata_files") or []:
        src = Path(src_str)
        if not src.is_file():
            continue
        rel = _sourcedata_relpath(
            src,
            str(validated.get("behavior_input") or ""),
            str(validated.get("bids_input") or ""),
        )
        dest = sourcedata_base / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        sourcedata_count += 1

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
        "sourcedata_count": sourcedata_count,
        "preflight": preflight,
    }
