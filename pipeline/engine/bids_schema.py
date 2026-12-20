"""Canonical BIDS schema, metadata templates, header readers, and safe TSV upserts.

Pure Python standard library only (no required third-party dependencies).
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import re
import struct
import uuid
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Canonical BIDS constants & templates
# ---------------------------------------------------------------------------

DATASET_DESCRIPTION: dict[str, Any] = {
    "Name": "fMRI Language Localizers",
    "BIDSVersion": "1.9.0",
    "DatasetType": "raw",
    "Authors": [],
    "GeneratedBy": [
        {
            "Name": "fMRIPipeline",
            "Version": "1.0.0",
        }
    ],
}

VALID_POPULATIONS = ("nnc", "stroke", "als", "other")
VALID_RESPONSE_HANDS = ("left", "right", "n/a")

PARTICIPANTS_JSON: dict[str, Any] = {
    "participant_id": {
        "Description": "Unique participant identifier (BIDS sub-<label>)",
    },
    "population": {
        "Description": "Participant cohort or clinical population",
        "Levels": {
            "nnc": "Neurologically normal control",
            "stroke": "Post-stroke participant",
            "als": "ALS participant",
            "other": "Other clinical or pilot participant",
        },
    },
    "session_date": {
        "Description": "Primary MRI acquisition date (YYYY-MM-DD)",
    },
    "response_hand": {
        "Description": "Hand used for in-scanner button-box responses",
        "Levels": {
            "left": "Left hand",
            "right": "Right hand",
        },
    },
    "note": {
        "Description": "Free-text acquisition or clinical notes",
    },
}

BIDSIGNORE = "._*\n**/._*\nsub-*/README.md\n"

KNOWN_TASKS: list[str] = [
    "almsemanticvisual",
    "almrhymevisual",
    "almsentencecompletion",
    "almwordgeneration",
    "readinglocalizer",
    "auditorylocalizer",
    "production",
    "syllableseq",
]

REST_TASK = "hcprest"
ALL_TASKS: list[str] = [*KNOWN_TASKS, REST_TASK]

TASK_BOLD_JSONS: dict[str, dict[str, str]] = {
    "almsemanticvisual": {
        "TaskName": "almsemanticvisual",
        "TaskDescription": (
            "Adaptive Language Mapping (ALM) visual semantic decision localizer "
            "contrasting semantic word-matching blocks against perceptual symbol-matching control blocks."
        ),
        "Instructions": (
            "Decide whether the pair of written words are semantically related (language blocks) "
            "or whether the pairs of symbol strings match (control blocks), and press the response button."
        ),
    },
    "almrhymevisual": {
        "TaskName": "almrhymevisual",
        "TaskDescription": (
            "Adaptive Language Mapping (ALM) visual rhyme judgment localizer "
            "contrasting phonological rhyming blocks against perceptual symbol-matching control blocks."
        ),
        "Instructions": (
            "Decide whether the pair of written words rhyme (language blocks) "
            "or whether the pairs of symbol strings match (control blocks), and press the response button."
        ),
    },
    "almsentencecompletion": {
        "TaskName": "almsentencecompletion",
        "TaskDescription": (
            "Adaptive Language Mapping (ALM) covert sentence completion localizer "
            "contrasting sentence completion blocks against perceptual control blocks."
        ),
        "Instructions": (
            "Silently complete each incomplete sentence with a sensible word during task blocks "
            "and view control stimuli without generating words during control blocks."
        ),
    },
    "almwordgeneration": {
        "TaskName": "almwordgeneration",
        "TaskDescription": (
            "Adaptive Language Mapping (ALM) covert word generation localizer "
            "contrasting category/letter word generation blocks against perceptual control blocks."
        ),
        "Instructions": (
            "Silently generate words matching the displayed cue during task blocks "
            "and passively view control stimuli during control blocks."
        ),
    },
    "readinglocalizer": {
        "TaskName": "readinglocalizer",
        "TaskDescription": (
            "EvLab visual reading language localizer contrasting meaningful sentences "
            "against pronounceable nonword sequences with an end-of-trial button-press probe."
        ),
        "Instructions": (
            "Read each sequence of words or nonwords silently as it appears word-by-word, "
            "and press the button when the hand icon probe is shown."
        ),
    },
    "auditorylocalizer": {
        "TaskName": "auditorylocalizer",
        "TaskDescription": (
            "Auditory language localizer contrasting intact spoken sentences "
            "against acoustically degraded speech and fixation baseline."
        ),
        "Instructions": (
            "Listen attentively to the spoken sentences and degraded speech clips "
            "while maintaining gaze on the central fixation cross."
        ),
    },
    "production": {
        "TaskName": "production",
        "TaskDescription": (
            "Production localizer (ProdLoc) contrasting sentence production, word production, "
            "nonword articulation, sentence reading, word-list reading, and visual event judgment."
        ),
        "Instructions": (
            "Follow each block cue to covertly or overtly produce sentences, name objects, "
            "articulate nonwords, read sentences or word lists, or judge indoor/outdoor scenes."
        ),
    },
    "syllableseq": {
        "TaskName": "syllableseq",
        "TaskDescription": (
            "Syllable sequencing localizer contrasting covert repetition of four-syllable sequences "
            "as a whole sequence versus repeating one syllable at a time against rest."
        ),
        "Instructions": (
            "Listen to the four spoken syllables and covertly repeat them either as a complete "
            "four-syllable sequence or one syllable at a time according to the block cue."
        ),
    },
    "hcprest": {
        "TaskName": "hcprest",
        "TaskDescription": (
            "HCP-style multiband resting-state functional MRI acquisition "
            "for intrinsic functional connectivity mapping."
        ),
        "Instructions": (
            "Rest quietly with eyes open fixating on the central crosshair, "
            "staying awake and keeping your head as still as possible."
        ),
    },
}

TASK_SPECS: dict[str, dict[str, Any]] = {
    "almsemanticvisual": {
        "title": "ALM semantic",
        "tr_s": 2.26,
        "tr_range_s": (1.8, 3.0),
        "nominal_duration_s": 400.0,
        "min_volumes": 50,
        "is_rest": False,
    },
    "almrhymevisual": {
        "title": "ALM rhyme",
        "tr_s": 2.26,
        "tr_range_s": (1.8, 3.0),
        "nominal_duration_s": 400.0,
        "min_volumes": 50,
        "is_rest": False,
    },
    "almsentencecompletion": {
        "title": "ALM sentence completion",
        "tr_s": 2.26,
        "tr_range_s": (1.8, 3.0),
        "nominal_duration_s": 240.0,
        "min_volumes": 50,
        "is_rest": False,
    },
    "almwordgeneration": {
        "title": "ALM word generation",
        "tr_s": 2.26,
        "tr_range_s": (1.8, 3.0),
        "nominal_duration_s": 240.0,
        "min_volumes": 50,
        "is_rest": False,
    },
    "readinglocalizer": {
        "title": "Reading localizer",
        "tr_s": 2.26,
        "tr_range_s": (1.8, 3.0),
        "nominal_duration_s": 360.0,
        "min_volumes": 50,
        "is_rest": False,
    },
    "auditorylocalizer": {
        "title": "Auditory localizer",
        "tr_s": 2.26,
        "tr_range_s": (1.8, 3.0),
        "nominal_duration_s": 350.0,
        "min_volumes": 50,
        "is_rest": False,
    },
    "production": {
        "title": "ProdLoc (production localizer)",
        "tr_s": 2.26,
        "tr_range_s": (1.8, 3.0),
        "nominal_duration_s": 540.0,
        "min_volumes": 50,
        "is_rest": False,
    },
    "syllableseq": {
        "title": "Syllable sequencing",
        "tr_s": 2.26,
        "tr_range_s": (1.8, 3.0),
        "nominal_duration_s": 360.0,
        "min_volumes": 50,
        "is_rest": False,
    },
    "hcprest": {
        "title": "HCP resting-state",
        "tr_s": 0.80,
        "tr_range_s": (0.72, 1.15),
        "nominal_duration_s": 390.4,
        "min_volumes": 50,
        "is_rest": True,
    },
}

_ALNUM_RE = re.compile(r"^[A-Za-z0-9]+$")
_VALID_PE_DIRS = frozenset({"i", "i-", "j", "j-", "k", "k-"})
_RAS_PE_LABELS = {
    "j-": "AP",
    "j": "PA",
    "i-": "RL",
    "i": "LR",
    "k-": "SI",
    "k": "IS",
}
_TOWARD_TO_PAIR = {
    "P": "AP",
    "A": "PA",
    "L": "RL",
    "R": "LR",
    "I": "SI",
    "S": "IS",
}
_OPPOSITE_DIR = {"L": "R", "R": "L", "P": "A", "A": "P", "I": "S", "S": "I"}


# ---------------------------------------------------------------------------
# Pure-Python NIfTI-1 / NIfTI-2 header inspection
# ---------------------------------------------------------------------------


def read_nifti_header_info(path: str | Path) -> dict[str, Any]:
    """Read shape, volume count, voxel spacing, and 4x4 affine from a NIfTI-1 or NIfTI-2 header.

    Supports both little-endian and big-endian headers as well as gzip-compressed
    (.nii.gz) and uncompressed (.nii) files using only Python stdlib.
    """
    nifti_path = Path(path)
    with nifti_path.open("rb") as raw_f:
        magic2 = raw_f.read(2)
    opener = gzip.open if magic2 == b"\x1f\x8b" else open
    with opener(nifti_path, "rb") as f:
        header = f.read(540)
    if len(header) < 348:
        raise ValueError(f"Truncated NIfTI header ({len(header)} bytes): {nifti_path}")

    for order in "<>":
        sizeof_hdr = struct.unpack(order + "i", header[:4])[0]
        if sizeof_hdr == 348:
            dims = struct.unpack(order + "8h", header[40:56])
            ndim = int(dims[0])
            if ndim < 1 or ndim > 7:
                raise ValueError(f"Invalid NIfTI-1 ndim={ndim}: {nifti_path}")
            shape = tuple(int(d) for d in dims[1 : 1 + ndim])
            nt = int(dims[4]) if ndim >= 4 else 1
            pixdim = struct.unpack(order + "8f", header[76:108])
            qform_code, sform_code = struct.unpack(order + "2h", header[252:256])
            if sform_code > 0:
                srow_x = struct.unpack(order + "4f", header[280:296])
                srow_y = struct.unpack(order + "4f", header[296:312])
                srow_z = struct.unpack(order + "4f", header[312:328])
                affine = (srow_x, srow_y, srow_z, (0.0, 0.0, 0.0, 1.0))
            elif qform_code > 0:
                qb, qc, qd, qx, qy, qz = struct.unpack(order + "6f", header[256:280])
                affine = _qform_to_affine(qb, qc, qd, qx, qy, qz, pixdim)
            else:
                affine = (
                    (float(pixdim[1]), 0.0, 0.0, 0.0),
                    (0.0, float(pixdim[2]), 0.0, 0.0),
                    (0.0, 0.0, float(pixdim[3]), 0.0),
                    (0.0, 0.0, 0.0, 1.0),
                )
            return {
                "version": 1,
                "endian": order,
                "ndim": ndim,
                "shape": shape,
                "n_volumes": nt,
                "pixdim": tuple(float(p) for p in pixdim[1 : 1 + ndim]),
                "affine": affine,
            }

        if sizeof_hdr == 540:
            if len(header) < 540:
                raise ValueError(f"Truncated NIfTI-2 header ({len(header)} bytes): {nifti_path}")
            dims = struct.unpack(order + "8q", header[16:80])
            ndim = int(dims[0])
            if ndim < 1 or ndim > 7:
                raise ValueError(f"Invalid NIfTI-2 ndim={ndim}: {nifti_path}")
            shape = tuple(int(d) for d in dims[1 : 1 + ndim])
            nt = int(dims[4]) if ndim >= 4 else 1
            pixdim = struct.unpack(order + "8d", header[104:168])
            qform_code, sform_code = struct.unpack(order + "2i", header[344:352])
            if sform_code > 0:
                srow_x = struct.unpack(order + "4d", header[400:432])
                srow_y = struct.unpack(order + "4d", header[432:464])
                srow_z = struct.unpack(order + "4d", header[464:496])
                affine = (srow_x, srow_y, srow_z, (0.0, 0.0, 0.0, 1.0))
            elif qform_code > 0:
                qb, qc, qd, qx, qy, qz = struct.unpack(order + "6d", header[352:400])
                affine = _qform_to_affine(qb, qc, qd, qx, qy, qz, pixdim)
            else:
                affine = (
                    (float(pixdim[1]), 0.0, 0.0, 0.0),
                    (0.0, float(pixdim[2]), 0.0, 0.0),
                    (0.0, 0.0, float(pixdim[3]), 0.0),
                    (0.0, 0.0, 0.0, 1.0),
                )
            return {
                "version": 2,
                "endian": order,
                "ndim": ndim,
                "shape": shape,
                "n_volumes": nt,
                "pixdim": tuple(float(p) for p in pixdim[1 : 1 + ndim]),
                "affine": affine,
            }

    raise ValueError(f"Invalid NIfTI sizeof_hdr in {nifti_path}")


def _qform_to_affine(
    qb: float,
    qc: float,
    qd: float,
    qx: float,
    qy: float,
    qz: float,
    pixdim: tuple[float, ...],
) -> tuple[tuple[float, float, float, float], ...]:
    a2 = max(0.0, 1.0 - (qb * qb + qc * qc + qd * qd))
    qa = math.sqrt(a2)
    qfac = -1.0 if pixdim[0] < 0 else 1.0
    sx, sy, sz = float(pixdim[1]), float(pixdim[2]), float(pixdim[3]) * qfac
    return (
        (
            (qa * qa + qb * qb - qc * qc - qd * qd) * sx,
            2.0 * (qb * qc - qa * qd) * sy,
            2.0 * (qb * qd + qa * qc) * sz,
            float(qx),
        ),
        (
            2.0 * (qb * qc + qa * qd) * sx,
            (qa * qa + qc * qc - qb * qb - qd * qd) * sy,
            2.0 * (qc * qd - qa * qb) * sz,
            float(qy),
        ),
        (
            2.0 * (qb * qd - qa * qc) * sx,
            2.0 * (qc * qd + qa * qb) * sy,
            (qa * qa + qd * qd - qb * qb - qc * qc) * sz,
            float(qz),
        ),
        (0.0, 0.0, 0.0, 1.0),
    )


def n_volumes(nifti: str | Path) -> int:
    """Return 4th-dimension volume count (1 for 3D) matching code/shift_events.n_volumes."""
    return int(read_nifti_header_info(nifti)["n_volumes"])


def nifti_shape_4d(nifti: str | Path) -> tuple[int, int, int, int]:
    """Return (nx, ny, nz, nt) from a NIfTI-1 or NIfTI-2 header."""
    info = read_nifti_header_info(nifti)
    shape = info["shape"]
    nx = int(shape[0]) if len(shape) >= 1 else 1
    ny = int(shape[1]) if len(shape) >= 2 else 1
    nz = int(shape[2]) if len(shape) >= 3 else 1
    nt = int(info["n_volumes"])
    return (nx, ny, nz, nt)


def nifti_grid(nifti: str | Path) -> tuple[tuple[int, ...], tuple[tuple[float, ...], ...]]:
    """Return (3D shape, 4x4 affine rows) matching code/lesion_seg.nifti_grid."""
    info = read_nifti_header_info(nifti)
    shape = info["shape"]
    spatial = tuple(int(d) for d in shape[: min(len(shape), 3)])
    return spatial, info["affine"]


def grids_match_header(path_a: str | Path, path_b: str | Path, atol: float = 1e-4) -> bool:
    """Compare NIfTI 3D spatial shape and affine using stdlib only."""
    shape_a, aff_a = nifti_grid(path_a)
    shape_b, aff_b = nifti_grid(path_b)
    if len(shape_a) != 3 or len(shape_b) != 3 or shape_a != shape_b:
        return False
    for ra, rb in zip(aff_a, aff_b):
        for va, vb in zip(ra, rb):
            if not (math.isfinite(va) and math.isfinite(vb) and abs(va - vb) <= atol):
                return False
    return True


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pe_axis_to_label(
    pe_direction: str,
    affine: tuple[tuple[float, ...], ...] | None = None,
) -> str:
    """Map BIDS PhaseEncodingDirection ('j-', 'j', 'i-', 'i', 'k-', 'k') to BIDS dir label.

    Uses the NIfTI affine's dominant RAS+ anatomical axis when available (matching
    code/check_hcp_rest.py), falling back to standard RAS+ defaults.
    """
    pe = (pe_direction or "").strip()
    if pe not in _VALID_PE_DIRS:
        return ""
    if affine is not None:
        col_idx = "ijk".index(pe[0])
        col = [float(affine[row][col_idx]) for row in range(3)]
        if all(math.isfinite(v) for v in col) and any(abs(v) > 1e-9 for v in col):
            dom_row = max(range(3), key=lambda r: abs(col[r]))
            pos_labels = ("R", "A", "S")
            neg_labels = ("L", "P", "I")
            axis_code = pos_labels[dom_row] if col[dom_row] >= 0 else neg_labels[dom_row]
            toward = _OPPOSITE_DIR[axis_code] if pe.endswith("-") else axis_code
            return _TOWARD_TO_PAIR.get(toward, _RAS_PE_LABELS[pe])
    return _RAS_PE_LABELS[pe]


# ---------------------------------------------------------------------------
# Subject / Session / Metadata normalization & validation
# ---------------------------------------------------------------------------


def normalize_subject_id(raw: str, *, uppercase: bool = True) -> str:
    """Normalize and validate a BIDS subject label (alphanumeric only, no 'sub-' prefix).

    Rejects path traversal, whitespace, hyphens/underscores, or empty labels.
    """
    if not isinstance(raw, str):
        raise ValueError(f"Invalid subject_id type: {type(raw).__name__}")
    cleaned = raw.strip()
    if cleaned.lower().startswith("sub-"):
        cleaned = cleaned[4:]
    if not cleaned:
        raise ValueError("subject_id must not be empty")
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned or not _ALNUM_RE.match(cleaned):
        raise ValueError(
            f"Invalid subject_id {raw!r}: must be alphanumeric only (e.g. 'P001', 'NNC005')"
        )
    return cleaned.upper() if uppercase else cleaned


def normalize_session_id(
    raw: str,
    *,
    default: str | None = "01",
    uppercase: bool = False,
) -> str:
    """Normalize and validate a BIDS session label (alphanumeric only, no 'ses-' prefix)."""
    if raw is None:
        raw = ""
    if not isinstance(raw, str):
        raise ValueError(f"Invalid session_id type: {type(raw).__name__}")
    cleaned = raw.strip()
    if not cleaned:
        if default is not None:
            cleaned = default
        else:
            raise ValueError("session_id must not be empty")
    if cleaned.lower().startswith("ses-"):
        cleaned = cleaned[4:]
    if not cleaned:
        raise ValueError("session_id must not be empty")
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned or not _ALNUM_RE.match(cleaned):
        raise ValueError(
            f"Invalid session_id {raw!r}: must be alphanumeric only (e.g. '01', '02')"
        )
    return cleaned.upper() if uppercase else cleaned


def normalize_population(raw: str, *, default: str = "stroke") -> str:
    """Validate and normalize cohort population label."""
    val = (raw or "").strip().lower()
    if not val:
        val = default
    if val not in VALID_POPULATIONS:
        raise ValueError(
            f"Invalid population {raw!r}: expected one of {', '.join(VALID_POPULATIONS)}"
        )
    return val


def normalize_response_hand(raw: str, *, default: str = "n/a") -> str:
    """Validate and normalize response_hand ('left', 'right', or 'n/a')."""
    val = (raw or "").strip().lower()
    if not val:
        val = default
    if val not in VALID_RESPONSE_HANDS:
        raise ValueError(
            f"Invalid response_hand {raw!r}: expected 'left', 'right', or 'n/a'"
        )
    return val


# ---------------------------------------------------------------------------
# Safe atomic TSV upsert helpers
# ---------------------------------------------------------------------------


def _atomic_write_text(dest: Path, text: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _upsert_tsv_row(
    tsv_path: Path,
    key_col: str,
    key_val: str,
    canonical_cols: list[str],
    updates: dict[str, str | None],
) -> Path:
    """Atomically upsert a single keyed row in a BIDS TSV, preserving other rows and columns."""
    existing_fields: list[str] = []
    rows: list[dict[str, str]] = []
    if tsv_path.is_file():
        with tsv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            existing_fields = list(reader.fieldnames or [])
            for row in reader:
                if row is None:
                    continue
                rows.append({k: ("" if v is None else str(v)) for k, v in row.items() if k is not None})

    fields: list[str] = []
    for col in [key_col, *existing_fields, *canonical_cols, *updates.keys()]:
        if col and col not in fields:
            fields.append(col)

    matched_idx: int | None = None
    for idx, row in enumerate(rows):
        if row.get(key_col, "").strip() == key_val:
            matched_idx = idx
            break

    if matched_idx is None:
        new_row = {col: "n/a" for col in fields}
        new_row[key_col] = key_val
        for col, val in updates.items():
            if val is not None and str(val).strip() != "":
                new_row[col] = str(val).strip()
            elif col not in new_row:
                new_row[col] = "n/a"
        rows.append(new_row)
    else:
        target = rows[matched_idx]
        for col in fields:
            if col not in target or target[col] == "":
                target[col] = "n/a"
        target[key_col] = key_val
        for col, val in updates.items():
            if val is not None:
                cleaned = str(val).strip()
                target[col] = cleaned if cleaned != "" else "n/a"

    # Ensure every row has all fields without losing existing values.
    normalized_rows: list[dict[str, str]] = []
    for row in rows:
        out_row = {}
        for col in fields:
            val = row.get(col)
            out_row[col] = "n/a" if val is None or val == "" else str(val)
        normalized_rows.append(out_row)

    lines: list[str] = ["\t".join(fields)]
    for row in normalized_rows:
        # Sanitize tabs/newlines inside values so TSV structure is never corrupted.
        vals = [row[col].replace("\t", " ").replace("\r", " ").replace("\n", " ") for col in fields]
        lines.append("\t".join(vals))
    content = "\n".join(lines) + "\n"
    _atomic_write_text(tsv_path, content)
    return tsv_path


def upsert_participants_tsv(
    rawdata_dir: str | Path,
    subject_id: str,
    *,
    population: str | None = None,
    session_date: str | None = None,
    response_hand: str | None = None,
    note: str | None = None,
    extra_fields: dict[str, str | None] | None = None,
) -> Path:
    """Safely upsert a participant row in `<rawdata_dir>/participants.tsv`."""
    sub = normalize_subject_id(subject_id, uppercase=False)
    updates: dict[str, str | None] = {}
    if population is not None:
        updates["population"] = normalize_population(population)
    if session_date is not None:
        updates["session_date"] = session_date.strip() or "n/a"
    if response_hand is not None:
        updates["response_hand"] = normalize_response_hand(response_hand)
    if note is not None:
        updates["note"] = note.strip() or "n/a"
    if extra_fields:
        for k, v in extra_fields.items():
            if k != "participant_id":
                updates[k] = v

    canonical = ["participant_id", "population", "session_date", "response_hand", "note"]
    return _upsert_tsv_row(
        Path(rawdata_dir) / "participants.tsv",
        key_col="participant_id",
        key_val=f"sub-{sub}",
        canonical_cols=canonical,
        updates=updates,
    )


def upsert_sessions_tsv(
    rawdata_dir: str | Path,
    subject_id: str,
    session_id: str,
    *,
    acq_time: str | None = None,
    response_hand: str | None = None,
    note: str | None = None,
    extra_fields: dict[str, str | None] | None = None,
) -> Path:
    """Safely upsert a session row in `<rawdata_dir>/sub-<ID>/sub-<ID>_sessions.tsv`."""
    sub = normalize_subject_id(subject_id, uppercase=False)
    ses = normalize_session_id(session_id, default=None)
    updates: dict[str, str | None] = {}
    if acq_time is not None:
        updates["acq_time"] = acq_time.strip() or "n/a"
    if response_hand is not None:
        updates["response_hand"] = normalize_response_hand(response_hand)
    if note is not None:
        updates["note"] = note.strip() or "n/a"
    if extra_fields:
        for k, v in extra_fields.items():
            if k != "session_id":
                updates[k] = v

    canonical = ["session_id", "acq_time", "response_hand", "note"]
    tsv_path = Path(rawdata_dir) / f"sub-{sub}" / f"sub-{sub}_sessions.tsv"
    return _upsert_tsv_row(
        tsv_path,
        key_col="session_id",
        key_val=f"ses-{ses}",
        canonical_cols=canonical,
        updates=updates,
    )


# ---------------------------------------------------------------------------
# Rawdata root bootstrap
# ---------------------------------------------------------------------------


def bootstrap_rawdata_root(rawdata_dir: str | Path) -> list[Path]:
    """Create missing canonical BIDS root metadata files without overwriting existing ones."""
    root = Path(rawdata_dir)
    root.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    def _write_if_missing(path: Path, text: str) -> None:
        if not path.exists():
            _atomic_write_text(path, text)
            created.append(path)

    _write_if_missing(
        root / "dataset_description.json",
        json.dumps(DATASET_DESCRIPTION, indent=2) + "\n",
    )
    _write_if_missing(
        root / "participants.json",
        json.dumps(PARTICIPANTS_JSON, indent=2) + "\n",
    )
    _write_if_missing(root / ".bidsignore", BIDSIGNORE)

    for task, payload in TASK_BOLD_JSONS.items():
        _write_if_missing(
            root / f"task-{task}_bold.json",
            json.dumps(payload, indent=2) + "\n",
        )

    return created
