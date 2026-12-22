#!/usr/bin/env python3
"""Automated stroke lesion segmentation, lesion metrics, QC figure and cortical surface projection.

Replicates the nnU-Net v2.3.1 inference pipeline of Truzman, Lambon Ralph & Halai (2026, Brain
Communications, fcag457; https://github.com/AjayHalai/Lesion-Segmentation-nnUNet):
  chronic (default): T1w -> Dataset013_ATLASv2, 3d_fullres + 3d_fullres_resenc (nnUNetPlans,
      nnUNetTrainer, folds 0-4, probabilities saved) -> nnUNetv2_ensemble ->
      nnUNetv2_apply_postprocessing -> mean foreground probability of the two architectures ->
      binary mask restricted to the SynthStrip brain mask of the N4-corrected T1w.
  acute (--acute): DWI trace (_0000) + ADC (_0001) -> Dataset110_SOOPDWI, same ensemble.
Two upstream path bugs are fixed: probabilities are read from <work>/MODEL_{1,2} of this case and the
brain mask is applied to the postprocessed prediction (<work>/PP), not to a stale top-level file.

Outputs in derivatives/lesion/sub-<label>/ (paths in JSON are relative to the project root):
  anat/sub-<label>_space-T1w_desc-nnunet_mask.nii.gz       binary uint8 (0/1), input T1w grid
  anat/sub-<label>_space-T1w_desc-nnunet_probseg.nii.gz    float32 mean probability of both models
  anat/sub-<label>_space-T1w_desc-synthstrip_mask.nii.gz   SynthStrip brain mask (for % brain)
  anat/sub-<label>_space-T1w_desc-{nnunet,reviewed}_metrics.json
  anat/sub-<label>_desc-lesion_qc.png                      three planes through the largest component
  surf/sub-<label>_hemi-{L,R}_space-fsnative_desc-lesion_mask.func.gii   ribbon projection, 0/1
  surf/sub-<label>_hemi-{L,R}_space-fsnative_desc-lesionFraction_stat-frac.func.gii  ribbon depth fraction
A human-edited anat/sub-<label>_space-T1w_desc-reviewed_mask.nii.gz always takes precedence and is
never written, moved or deleted by this pipeline.

Usage:
  lesion_seg.py run SUB [--t1w PATH] [--acute --dwi PATH --adc PATH] [--device auto|cuda|cpu]
                        [--threads N] [--no-brain-mask] [--dry-run]
  lesion_seg.py metrics SUB      recompute metrics and the QC figure for the active mask
  lesion_seg.py project SUB      project the active mask onto the fsnative white-pial ribbon
  lesion_seg.py check-models [--acute]
  lesion_seg.py active SUB       print the active mask and its source; exit 1 without one

Only the standard library is imported at module level, so host scripts (make_report.py,
preprocess.py) can read the outputs. NumPy, SciPy and Nibabel are imported where needed;
PyTorch, SimpleITK, ANTsPy and nipreps only inside the inference step.
"""

import argparse
from collections import namedtuple
import gzip
import hashlib
import json
import os
import pickle
import re
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT") or Path(__file__).resolve().parent.parent)
RAW = ROOT / "rawdata"
DERIV = ROOT / "derivatives"
SOFTWARE = Path(os.environ.get("SOFTWARE") or ROOT)
NNUNET_RESULTS = Path(os.environ.get("NNUNET_RESULTS") or SOFTWARE / "models" / "nnunet_lesion" / "results")
SYNTHSTRIP_MODEL = Path(os.environ.get("SYNTHSTRIP_MODEL")
                        or SOFTWARE / "models" / "nnunet_lesion" / "synthstrip.1.pt")

SCHEMA_VERSION = 1
NNUNET_VERSION = "2.3.1"
TRAINER = "nnUNetTrainer"
PLANS = "nnUNetPlans"
CONFIGS = ("3d_fullres", "3d_fullres_resenc")
FOLDS = (0, 1, 2, 3, 4)
CHECKPOINT = "checkpoint_final.pth"
MODELS = {
    "chronic": {"dataset": "Dataset013_ATLASv2", "modality": "T1w", "label": "nnU-Net ATLASv2"},
    "acute": {"dataset": "Dataset110_SOOPDWI", "modality": "DWI+ADC", "label": "nnU-Net SOOP-DWI"},
}
ENSEMBLE = "ensemble___" + "___".join(f"{TRAINER}__{PLANS}__{c}" for c in CONFIGS) + "___" + "_".join(map(str, FOLDS))
SMALL_CM3 = 20.0  # Truzman et al. (2026): agreement with manual tracing falls for smaller lesions
VERY_SMALL_CM3 = 10.0
SEED_FLAG_PCT = 25.0  # resting seeds with at least this much lesion overlap are flagged
BRAIN_MASK_CLIP_FRAC = 0.25  # warn/flag when SynthStrip removes >25% of predicted lesion voxels
MIDSAGITTAL_OFFSET_MM = 5.0  # flag when brain centroid |x_mid| > 5 mm from scanner x = 0
RIBBON_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)  # white -> pial
RIBBON_COLLAPSED_MM = 0.5  # collapsed cortical ribbon threshold (||pial - white|| < 0.5 mm)
RIBBON_BRIDGING_MM = 6.0  # cavity-bridging cortical ribbon threshold (||pial - white|| > 6.0 mm)
SUBCORTICAL_DEPTHS_MM = (1.5, 3.0)  # inward sampling depths (mm) from white along (white - pial)
QC_PROBSEG_CONTOUR_THR = 0.2  # sub-threshold probability contour overlay in QC PNG
MRIQC_T1W_KEYS = ("snr_total", "cnr", "efc", "fber", "fwhm_avg", "inu_med", "qi_1", "cjv")
LesionMask = namedtuple("LesionMask", "path source")


# ---------------------------------------------------------------- paths and small stdlib helpers

def lesion_dir(deriv, sub):
    return Path(deriv) / "lesion" / f"sub-{sub}"


def mask_path(deriv, sub, desc):
    """desc: nnunet, reviewed or synthstrip."""
    return lesion_dir(deriv, sub) / "anat" / f"sub-{sub}_space-T1w_desc-{desc}_mask.nii.gz"


def probseg_path(deriv, sub):
    return lesion_dir(deriv, sub) / "anat" / f"sub-{sub}_space-T1w_desc-nnunet_probseg.nii.gz"


def metrics_path(deriv, sub, source):
    return lesion_dir(deriv, sub) / "anat" / f"sub-{sub}_space-T1w_desc-{source}_metrics.json"


def qc_png_path(deriv, sub):
    return lesion_dir(deriv, sub) / "anat" / f"sub-{sub}_desc-lesion_qc.png"


def surface_path(deriv, sub, hemi):
    return lesion_dir(deriv, sub) / "surf" / f"sub-{sub}_hemi-{hemi}_space-fsnative_desc-lesion_mask.func.gii"


def surface_fraction_path(deriv, sub, hemi):
    return lesion_dir(deriv, sub) / "surf" / f"sub-{sub}_hemi-{hemi}_space-fsnative_desc-lesionFraction_stat-frac.func.gii"


def acute_path(deriv, sub, desc, suffix, ext=".nii.gz"):
    return lesion_dir(deriv, sub) / "dwi" / f"sub-{sub}_space-dwi_desc-{desc}_{suffix}{ext}"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def project_relative(path):
    """Path relative to the project root when inside it, else absolute."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def nifti_shape(path):
    """Spatial shape from a NIfTI-1 header, standard library only."""
    return nifti_grid(path)[0]


def nifti_grid(path):
    """(3D shape, 4x4 sform/qform affine rows) from a NIfTI-1 header, standard library only."""
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rb") as f:
        header = f.read(348)
    for order in "<>":
        if struct.unpack(order + "i", header[:4])[0] == 348:
            dims = struct.unpack(order + "8h", header[40:56])
            ndim = int(dims[0])
            shape = tuple(int(d) for d in dims[1:1 + min(ndim, 3)])
            qform_code, sform_code = struct.unpack(order + "2h", header[252:256])
            pixdim = struct.unpack(order + "8f", header[76:108])
            if sform_code > 0:
                srow_x = struct.unpack(order + "4f", header[280:296])
                srow_y = struct.unpack(order + "4f", header[296:312])
                srow_z = struct.unpack(order + "4f", header[312:328])
                affine = (srow_x, srow_y, srow_z, (0.0, 0.0, 0.0, 1.0))
            elif qform_code > 0:
                qb, qc, qd, qx, qy, qz = struct.unpack(order + "6f", header[256:280])
                a2 = max(0.0, 1.0 - (qb * qb + qc * qc + qd * qd))
                qa = a2 ** 0.5
                qfac = -1.0 if pixdim[0] < 0 else 1.0
                sx, sy, sz = pixdim[1], pixdim[2], pixdim[3] * qfac
                r = (
                    ((qa*qa + qb*qb - qc*qc - qd*qd)*sx, 2*(qb*qc - qa*qd)*sy, 2*(qb*qd + qa*qc)*sz, qx),
                    (2*(qb*qc + qa*qd)*sx, (qa*qa + qc*qc - qb*qb - qd*qd)*sy, 2*(qc*qd - qa*qb)*sz, qy),
                    (2*(qb*qd - qa*qc)*sx, 2*(qc*qd + qa*qb)*sy, (qa*qa + qd*qd - qb*qb - qc*qc)*sz, qz),
                    (0.0, 0.0, 0.0, 1.0),
                )
                affine = r
            else:
                affine = (
                    (pixdim[1], 0.0, 0.0, 0.0),
                    (0.0, pixdim[2], 0.0, 0.0),
                    (0.0, 0.0, pixdim[3], 0.0),
                    (0.0, 0.0, 0.0, 1.0),
                )
            return shape, affine
    raise ValueError(f"Not a NIfTI-1 image: {path}")


def grids_match_header(path_a, path_b, atol=1e-4):
    """Compare NIfTI-1 3D shape and spatial affine using stdlib only (for host scripts)."""
    shape_a, aff_a = nifti_grid(path_a)
    shape_b, aff_b = nifti_grid(path_b)
    if len(shape_a) != 3 or len(shape_b) != 3 or shape_a != shape_b:
        return False
    for ra, rb in zip(aff_a, aff_b):
        for va, vb in zip(ra, rb):
            if not (abs(va) < float("inf") and abs(vb) < float("inf") and abs(va - vb) <= atol):
                return False
    return True


def assert_matching_grid(img_a, img_b, label_a="image", label_b="reference", atol=1e-4):
    """Require finite, nonsingular, matching 3D spatial shapes and affines."""
    import numpy as np

    shape_a, shape_b = tuple(img_a.shape), tuple(img_b.shape)
    if len(shape_a) != 3 or len(shape_b) != 3 or shape_a != shape_b:
        raise ValueError(f"{label_a} shape {shape_a} differs from {label_b} {shape_b}")
    aff_a = np.asarray(img_a.affine, float)
    aff_b = np.asarray(img_b.affine, float)
    if not (np.isfinite(aff_a).all() and np.isfinite(aff_b).all()):
        raise ValueError(f"Non-finite affine in {label_a} or {label_b}")
    if abs(float(np.linalg.det(aff_a[:3, :3]))) <= 1e-6 or abs(float(np.linalg.det(aff_b[:3, :3]))) <= 1e-6:
        raise ValueError(f"Singular affine in {label_a} or {label_b}")
    if not np.allclose(aff_a, aff_b, rtol=0.0, atol=atol):
        raise ValueError(f"{label_a} affine differs from {label_b} affine")


def assert_binary_mask(data, label="mask"):
    """Require a finite 3D binary {0, 1} lesion mask (aligns pipeline, fMRIPrep ROI, and viewer)."""
    import numpy as np

    arr = np.asarray(data)
    if arr.ndim != 3:
        raise ValueError(f"{label}: expected a 3D binary mask, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{label}: lesion mask contains non-finite values")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError(
            f"{label}: lesion mask must use strict binary values 0 and 1 "
            "(binarize 0/255 or multi-label masks to 0/1 before running)"
        )
    return arr > 0


def validate_input_nifti(path, atol=1e-4):
    """Pre-flight validation of an input 3D NIfTI before nnU-Net inference.

    Requires a 3D volume, a finite nonsingular affine, and consistent sform/qform affines
    (within `atol`) whenever both sform_code and qform_code are > 0. Returns the loaded image.
    """
    import nibabel as nib
    import numpy as np

    path = Path(path)
    img = nib.load(path)
    if len(img.shape) != 3 or any(int(d) <= 0 for d in img.shape):
        raise ValueError(f"Expected 3D input image {path}, got shape {img.shape}")
    aff = np.asarray(img.affine, float)
    if aff.shape != (4, 4) or not np.isfinite(aff).all():
        raise ValueError(f"Non-finite affine in {path}")
    if abs(float(np.linalg.det(aff[:3, :3]))) <= 1e-6:
        raise ValueError(f"Singular affine in {path}")
    sform, scode = img.header.get_sform(coded=True)
    qform, qcode = img.header.get_qform(coded=True)
    if int(scode) > 0 and int(qcode) > 0:
        sform = np.asarray(sform, float)
        qform = np.asarray(qform, float)
        if not (np.isfinite(sform).all() and np.isfinite(qform).all()):
            raise ValueError(f"Non-finite sform or qform in {path}")
        if not np.allclose(sform, qform, rtol=0.0, atol=atol):
            max_diff = float(np.max(np.abs(sform - qform)))
            raise ValueError(f"sform/qform affine mismatch in {path} (max diff {max_diff:.6g} > {atol})")
    return img


def _stage_nifti_gz(src, dst):
    """Copy a gzipped NIfTI or gzip-compress an uncompressed .nii into dst."""
    src, dst = Path(src), Path(dst)
    with open(src, "rb") as fin:
        magic = fin.read(2)
    if magic == b"\x1f\x8b":
        shutil.copyfile(src, dst)
    else:
        with open(src, "rb") as fin, gzip.open(dst, "wb") as fout:
            shutil.copyfileobj(fin, fout)


def _stage_canonical(src, dst):
    """Write src as RAS+ (x, y, z axis order) by permuting and mirroring axes. No voxel is resampled."""
    import nibabel as nib
    import numpy as np

    img = nib.load(src)
    ornt = nib.orientations.io_orientation(img.affine)
    data = np.asanyarray(img.dataobj)  # scaled integers arrive as floating point and stay so
    nib.save(nib.Nifti1Image(nib.orientations.apply_orientation(data, ornt),
                             img.affine @ nib.orientations.inv_ornt_aff(ornt, img.shape), dtype=data.dtype), dst)


def _output_nifti(data, affine, reference_header, dtype):
    """Build a NIfTI image inheriting spatial header metadata from reference_header."""
    import nibabel as nib
    import numpy as np

    hdr = reference_header.copy()
    hdr.set_data_dtype(dtype)
    hdr.set_slope_inter(None, None)
    return nib.Nifti1Image(np.asarray(data, dtype=dtype), affine, hdr)


def default_t1w(sub, raw=None):
    """The structural reference preprocess.plan uses: the first sorted *_T1w.nii.gz."""
    anat = sorted((Path(raw or RAW) / f"sub-{sub}").glob("**/anat/*_T1w.nii.gz"))
    if not anat:
        raise FileNotFoundError(f"No T1w for sub-{sub}")
    return anat[0]


def active_lesion_mask(deriv, sub):
    """LesionMask(path, source) for the reviewed mask if present, else the nnU-Net mask, else None."""
    for source in ("reviewed", "nnunet"):
        path = mask_path(deriv, sub, source)
        if path.is_file():
            return LesionMask(path, source)
    return None


def active_lesion_metrics(deriv, sub):
    """Metrics of the active mask. `stale` is True when they no longer describe the mask on disk."""
    active = active_lesion_mask(deriv, sub)
    if active is None:
        return None
    path = metrics_path(deriv, sub, active.source)
    if not path.is_file():
        return {"schema_version": SCHEMA_VERSION, "subject": sub, "source": active.source,
                "mask_path": project_relative(active.path), "stale": True}
    metrics = json.loads(path.read_text())
    metrics["stale"] = metrics.get("mask_sha256") != sha256(active.path)
    return metrics


def extract_mriqc_t1w(deriv, sub, t1w=None):
    """MRIQC image quality metrics of the T1w (matching `t1w` exactly when given), {} without MRIQC."""
    hits = sorted((Path(deriv) / "mriqc").glob(f"sub-{sub}/**/anat/sub-{sub}_*T1w.json"))
    if t1w is not None:
        name = Path(t1w).name.replace(".nii.gz", ".json")
        hits = [h for h in hits if h.name == name]
    if not hits:
        return {}
    iqm = json.loads(hits[0].read_text())
    return {k: float(iqm[k]) for k in MRIQC_T1W_KEYS if isinstance(iqm.get(k), (int, float))}


def lesion_overlap_pct(region, lesion):
    """Percentage of a boolean vertex region covered by the lesion (NaN for an empty region)."""
    import numpy as np

    region = np.asarray(region, bool)
    n = int(region.sum())
    return float(100.0 * (region & np.asarray(lesion, bool)).sum() / n) if n else float("nan")


def lesion_columns(seed, lesion):
    """Resting-state QC columns of one seed: its lesion overlap and whether it reaches SEED_FLAG_PCT."""
    import math

    pct = lesion_overlap_pct(seed, lesion)
    if math.isnan(pct):
        return {"lesion_overlap_pct": None, "lesion_flagged": False}
    return {"lesion_overlap_pct": round(pct, 1), "lesion_flagged": bool(pct >= SEED_FLAG_PCT)}


# ---------------------------------------------------------------- nnU-Net replica

def build_nnunet_commands(in_dir, work, results, acute=False, device="cpu", npp=2, nps=2, np_=2):
    """[(step, argv)] of the upstream run_lesionseg.sh for one input folder."""
    dataset = MODELS["acute" if acute else "chronic"]["dataset"]
    work, ens = Path(work), Path(results) / dataset / "ensembles" / ENSEMBLE
    folds = [str(f) for f in FOLDS]
    steps = []
    for i, config in enumerate(CONFIGS, 1):
        steps.append((f"predict_{config}", [
            "nnUNetv2_predict", "-d", dataset, "-i", str(in_dir), "-o", str(work / f"MODEL_{i}"),
            "-f", *folds, "-tr", TRAINER, "-c", config, "-p", PLANS, "--save_probabilities",
            "-npp", str(npp), "-nps", str(nps), "-device", device]))
    steps.append(("ensemble", ["nnUNetv2_ensemble", "-i", str(work / "MODEL_1"), str(work / "MODEL_2"),
                               "-o", str(work / "ENSEMBLE"), "-np", str(np_)]))
    steps.append(("postprocessing", [
        "nnUNetv2_apply_postprocessing", "-i", str(work / "ENSEMBLE"), "-o", str(work / "PP"),
        "-np", str(np_), "-pp_pkl_file", str(ens / "postprocessing.pkl"), "-plans_json", str(ens / "plans.json")]))
    return steps


def check_models(results=None, synthstrip=None, acute=False, require_synthstrip=True):
    """Problems with the downloaded weights (empty when complete).

    Verifies SHA256SUMS (including coverage of all required model files) and synthstrip.sha256
    whenever those checksum manifests are present.
    """
    results = Path(results or NNUNET_RESULTS)
    synthstrip = Path(synthstrip or SYNTHSTRIP_MODEL)
    dataset = MODELS["acute" if acute else "chronic"]["dataset"]
    base = results / dataset
    problems = []
    required_files = []
    for config in CONFIGS:
        folder = base / f"{TRAINER}__{PLANS}__{config}"
        for name in ("dataset.json", "plans.json"):
            p = folder / name
            required_files.append(p)
            if not p.is_file():
                problems.append(f"missing {p}")
        for f in FOLDS:
            p = folder / f"fold_{f}" / CHECKPOINT
            required_files.append(p)
            if not p.is_file():
                problems.append(f"missing {p}")
        plans = folder / "plans.json"
        if plans.is_file():
            configs = json.loads(plans.read_text()).get("configurations", {})
            if config not in configs:
                problems.append(f"{plans} has no {config} configuration")
    for name in ("postprocessing.pkl", "plans.json"):
        p = base / "ensembles" / ENSEMBLE / name
        required_files.append(p)
        if not p.is_file():
            problems.append(f"missing {p}")
    if require_synthstrip:
        if not synthstrip.is_file():
            problems.append(f"missing SynthStrip model {synthstrip}")
        else:
            strip_sums = synthstrip.parent / "synthstrip.sha256"
            if strip_sums.is_file():
                matched = False
                for line in strip_sums.read_text().splitlines():
                    text = line.strip()
                    if not text or text.startswith("#"):
                        continue
                    parts = text.split(None, 1)
                    if len(parts) == 1 and re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
                        digest, name_ok = parts[0].lower(), True
                    elif len(parts) == 2:
                        digest = parts[0].lower()
                        rel_name = Path(parts[1].strip().lstrip("*")).name
                        name_ok = rel_name == synthstrip.name
                    else:
                        continue
                    if name_ok:
                        matched = True
                        if sha256(synthstrip) != digest:
                            problems.append(f"SHA-256 mismatch for {synthstrip}")
                        break
                if not matched:
                    problems.append(f"no checksum for {synthstrip.name} in {strip_sums}")
    sums = results / "SHA256SUMS"
    if sums.is_file():
        covered = set()
        for line in sums.read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                problems.append(f"malformed line in {sums}: {line!r}")
                continue
            digest, rel = parts
            rel = rel.strip().lstrip("*")
            rel_path = Path(rel)
            if not rel_path.parts or rel_path.parts[0] != dataset:
                continue
            target = (results / rel_path).resolve()
            covered.add(target)
            if not target.is_file():
                problems.append(f"missing {target} listed in {sums}")
            elif sha256(target) != digest.lower():
                problems.append(f"SHA-256 mismatch for {target}")
        for req in required_files:
            if req.resolve() not in covered:
                problems.append(f"required model file not listed in {sums}: {req}")
    return problems


def sitk_affine(spacing, origin, direction):
    """RAS affine of an image SimpleITK writes from (spacing, origin, direction), which are in LPS."""
    import numpy as np

    affine = np.eye(4)
    affine[:3, :3] = np.asarray(direction, float).reshape(3, 3) * np.asarray(spacing, float)[None, :]
    affine[:3, 3] = origin
    return np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine


def average_nnunet_probabilities(model_dirs, case, reference_shape=None):
    """Mean foreground probability of the two architectures, as (x, y, z) float32 data and affine.

    nnU-Net stores probabilities as (class, z, y, x), the order of sitk.GetArrayFromImage. Upstream
    writes class 1 with sitk.GetImageFromArray and reads it back with nibabel. The equivalent here is
    the (2, 1, 0) transpose with the affine built from the saved sitk_stuff.
    """
    import numpy as np

    probs, geometry = [], None
    for folder in model_dirs:
        folder = Path(folder)
        with np.load(folder / f"{case}.npz") as archive:
            probs.append(archive["probabilities"][1].astype(np.float32))
        with open(folder / f"{case}.pkl", "rb") as f:
            stuff = pickle.load(f)["sitk_stuff"]
        g = (tuple(stuff["spacing"]), tuple(stuff["origin"]), tuple(stuff["direction"]))
        if geometry is not None and not np.allclose(np.r_[g[0] + g[1] + g[2]], np.r_[geometry[0] + geometry[1] + geometry[2]]):
            raise ValueError(f"Model outputs disagree on geometry for {case}")
        geometry = geometry or g
    if probs[0].shape != probs[1].shape:
        raise ValueError(f"Model probability shapes differ: {probs[0].shape} vs {probs[1].shape}")
    mean = ((probs[0] + probs[1]) / 2).astype(np.float32)
    data = np.ascontiguousarray(mean.transpose(2, 1, 0))
    if reference_shape is not None and tuple(data.shape) != tuple(reference_shape)[:3]:
        raise ValueError(f"Probability map shape {data.shape} differs from the input {tuple(reference_shape)}")
    return data, sitk_affine(*geometry)


def brain_mask_prediction(prediction, brain):
    """Upstream mask_prediction.py: (pred * brain > 0) as uint8, plus the voxels this removed."""
    import numpy as np

    prediction = np.asarray(prediction)
    final = (prediction * np.asarray(brain) > 0).astype(np.uint8)
    return final, int((prediction > 0).sum() - final.sum())


def synthstrip_brain(image, folder, model, threads):
    """N4 (ants.abp_n4) then SynthStrip, as in upstream mask_prediction.py. Returns the mask path."""
    import ants

    image = Path(image).resolve()
    folder = Path(folder).resolve()
    model = Path(model).resolve()
    nu = folder / "T1_nu.nii.gz"
    ants.image_write(ants.abp_n4(ants.image_read(str(image))), str(nu))
    out, mask = folder / "T1_brain.nii.gz", folder / "T1_brain_mask.nii.gz"
    for tool in ("nipreps-synthstrip", "mri_synthstrip"):
        tool_path = shutil.which(tool)
        if tool_path:
            cmd = [tool_path, "-i", str(nu), "-o", str(out), "-m", str(mask), "--model", str(model)]
            if tool == "nipreps-synthstrip" and threads:
                cmd += ["-n", str(threads)]
            subprocess.run(cmd, check=True, cwd=str(folder))
            return mask
    try:
        from nipreps.synthstrip.wrappers.nipype import SynthStrip
    except ImportError:
        SynthStrip = None
    if SynthStrip is not None:
        result = SynthStrip(
            in_file=str(nu), out_file=str(out), out_mask=str(mask),
            model=str(model), num_threads=threads,
        ).run(cwd=str(folder))
        out_mask = Path(result.outputs.out_mask)
        return out_mask if out_mask.is_absolute() else (folder / out_mask)
    raise RuntimeError("SynthStrip unavailable: install nipreps-synthstrip or FreeSurfer mri_synthstrip")


def pick_device(device):
    if device != "auto":
        return device
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
        # Probe a tiny CUDA op so unsupported GPU architectures or broken --nv fall back cleanly.
        x = torch.zeros(1, device="cuda")
        _ = (x + 1).item()
        return "cuda"
    except Exception as exc:
        if not isinstance(exc, ImportError):
            print(f"WARNING: CUDA probe failed ({exc}); falling back to CPU", file=sys.stderr, flush=True)
        return "cpu"


# ---------------------------------------------------------------- metrics and QC figure

def compute_lesion_metrics(mask, affine, brain_volume_cm3=None, brain_mask=None):
    """Volume, % brain, hemisphere split and 26-connected components.

    When `brain_mask` is supplied (same 3D shape), the midsagittal split `x_mid` is computed from
    the brain centroid in scanner RAS (flagging |x_mid| > 5 mm). Otherwise defaults to x = 0.
    """
    import numpy as np
    from scipy import ndimage

    mask = assert_binary_mask(mask, "lesion mask")
    affine = np.asarray(affine, float)
    if not np.isfinite(affine).all() or abs(float(np.linalg.det(affine[:3, :3]))) <= 1e-6:
        raise ValueError("Lesion mask affine is non-finite or singular")
    voxel_mm3 = float(abs(np.linalg.det(affine[:3, :3])))
    count = int(mask.sum())
    volume = count * voxel_mm3
    ijk = np.argwhere(mask)
    x = ijk @ affine[0, :3] + affine[0, 3] if count else np.zeros(0)

    x_mid = 0.0
    hemisphere_basis = "scanner_ras_x"
    midsagittal_offset = False
    if brain_mask is not None:
        bmask = np.asarray(brain_mask) > 0
        if bmask.shape != mask.shape:
            raise ValueError(f"brain_mask shape {bmask.shape} differs from lesion mask shape {mask.shape}")
        b_count = int(bmask.sum())
        if b_count > 0:
            c_ijk = np.array([
                float(np.dot(bmask.sum(axis=(1, 2)), np.arange(bmask.shape[0]))),
                float(np.dot(bmask.sum(axis=(0, 2)), np.arange(bmask.shape[1]))),
                float(np.dot(bmask.sum(axis=(0, 1)), np.arange(bmask.shape[2]))),
            ], dtype=float) / b_count
            x_mid = float(c_ijk @ affine[0, :3] + affine[0, 3])
            if abs(x_mid) < 1e-12:
                x_mid = 0.0
            hemisphere_basis = "brain_centroid_ras_x"
            midsagittal_offset = abs(x_mid) > MIDSAGITTAL_OFFSET_MM

    labels, n = ndimage.label(mask, ndimage.generate_binary_structure(3, 3))
    components = []
    if n:
        sizes = np.bincount(labels.ravel())[1:]
        centroids = ndimage.center_of_mass(mask, labels, range(1, n + 1))
        for rank, k in enumerate(np.argsort(-sizes, kind="stable"), 1):
            c = np.asarray(centroids[k]) @ affine[:3, :3].T + affine[:3, 3]
            components.append({"id": rank, "voxel_count": int(sizes[k]),
                               "volume_cm3": round(float(sizes[k] * voxel_mm3 / 1000), 4),
                               "centroid_ras": [round(float(v), 2) for v in c]})
    cm3 = volume / 1000
    small, very_small = cm3 < SMALL_CM3, cm3 < VERY_SMALL_CM3
    flags = [name for name, on in (
        ("small_lesion_lt20cm3", small),
        ("very_small_lesion_lt10cm3", very_small),
        ("no_lesion_detected", count == 0),
        ("midsagittal_offset_gt5mm", midsagittal_offset),
    ) if on]
    return {
        "voxel_count": count,
        "volume_mm3": round(volume, 3),
        "volume_cm3": round(cm3, 4),
        "brain_volume_cm3": None if brain_volume_cm3 is None else round(float(brain_volume_cm3), 3),
        "pct_brain_volume": (round(100 * cm3 / brain_volume_cm3, 4) if brain_volume_cm3 else None),
        "hemisphere_cm3": {"left": round(float((x < x_mid).sum() * voxel_mm3 / 1000), 4),
                           "right": round(float((x >= x_mid).sum() * voxel_mm3 / 1000), 4)},
        "hemisphere_basis": hemisphere_basis,
        "hemisphere_x_mid_mm": round(x_mid, 3),
        "component_count": int(n),
        "components": components,
        "small_lesion_lt20cm3": bool(small),
        "very_small_lesion_lt10cm3": bool(very_small),
        "caution_flags": flags,
    }


def _png_bytes(rgb):
    """Minimal RGB PNG encoder, used when Pillow is unavailable."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[r].tobytes() for r in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


_BITMAP_GLYPHS = {
    "L": (
        "10000",
        "10000",
        "10000",
        "10000",
        "10000",
        "10000",
        "11111",
    ),
    "R": (
        "11110",
        "10001",
        "10001",
        "11110",
        "10100",
        "10010",
        "10001",
    ),
    "P": (
        "11110",
        "10001",
        "10001",
        "11110",
        "10000",
        "10000",
        "10000",
    ),
    "A": (
        "01110",
        "10001",
        "10001",
        "11111",
        "10001",
        "10001",
        "10001",
    ),
}


def _draw_bitmap_glyph(rgb8, char, top, left, color=(255, 255, 0), scale=2):
    """Paint a simple 5x7 bitmap orientation marker directly into an uint8 RGB canvas."""
    glyph = _BITMAP_GLYPHS.get(char)
    if glyph is None:
        return
    h, w, _ = rgb8.shape
    for r, row in enumerate(glyph):
        for c, bit in enumerate(row):
            if bit != "1":
                continue
            r0 = max(0, top + r * scale)
            r1 = min(h, r0 + scale)
            c0 = max(0, left + c * scale)
            c1 = min(w, c0 + scale)
            if r0 < r1 and c0 < c1:
                rgb8[r0:r1, c0:c1] = color


def render_lesion_qc_png(t1w, mask, out_png, title="", center_ras=None, panel_px=300,
                         probseg=None, prob_thr=QC_PROBSEG_CONTOUR_THR):
    """Axial, coronal and sagittal T1w slices with red lesion fill, yellow outline and optional probseg contour.

    t1w and mask are images (or paths) on the same grid, shown in RAS+ orientation (left on the
    left). Slices pass through center_ras (default: the largest component, else the image centre).
    When `probseg` is provided, draws a cyan sub-threshold contour at `probseg >= prob_thr` (default 0.2).
    """
    import nibabel as nib
    import numpy as np
    from scipy import ndimage

    t1_img = nib.load(t1w) if isinstance(t1w, (str, Path)) else t1w
    m_img = nib.load(mask) if isinstance(mask, (str, Path)) else mask
    assert_matching_grid(m_img, t1_img, "lesion mask", "reference T1w")
    assert_binary_mask(m_img.dataobj, "lesion mask")
    # Reorient arrays with the T1w's orientation so they stay voxel-aligned.
    ornt = nib.orientations.io_orientation(t1_img.affine)
    data = np.asarray(t1_img.dataobj, dtype=np.float32)
    data = nib.orientations.apply_orientation(data[..., 0] if data.ndim == 4 else data, ornt)
    les = np.asarray(m_img.dataobj) > 0
    les = nib.orientations.apply_orientation(les[..., 0] if les.ndim == 4 else les, ornt)
    subthr = None
    if probseg is not None:
        p_img = None
        if isinstance(probseg, (str, Path)):
            if Path(probseg).is_file():
                p_img = nib.load(probseg)
        else:
            p_img = probseg
        if p_img is not None:
            assert_matching_grid(p_img, t1_img, "probseg", "reference T1w")
            p_data = np.asarray(p_img.dataobj, dtype=np.float32)
            p_data = nib.orientations.apply_orientation(p_data[..., 0] if p_data.ndim == 4 else p_data, ornt)
            subthr = np.isfinite(p_data) & (p_data >= float(prob_thr))
    affine = t1_img.affine @ nib.orientations.inv_ornt_aff(ornt, t1_img.shape[:3])
    zooms = np.sqrt((affine[:3, :3] ** 2).sum(0))
    if center_ras is None and les.any():
        labels, n = ndimage.label(les, ndimage.generate_binary_structure(3, 3))
        biggest = np.argmax(np.bincount(labels.ravel())[1:]) + 1
        center = np.round(ndimage.center_of_mass(labels == biggest)).astype(int)
    elif center_ras is not None:
        center = np.round(np.linalg.inv(affine) @ np.r_[center_ras, 1])[:3].astype(int)
    else:
        center = np.asarray(data.shape) // 2
    center = np.clip(center, 0, np.asarray(data.shape) - 1)
    nonzero = data[data > 0]
    lo, hi = np.percentile(nonzero, [1, 99.5]) if nonzero.size else (0.0, 1.0)
    gray = np.clip((data - lo) / max(hi - lo, 1e-6), 0, 1)
    i, j, k = center
    planes = [
        ("axial", gray[:, :, k], les[:, :, k], subthr[:, :, k] if subthr is not None else None, zooms[[0, 1]]),
        ("coronal", gray[:, j, :], les[:, j, :], subthr[:, j, :] if subthr is not None else None, zooms[[0, 2]]),
        ("sagittal", gray[i, :, :], les[i, :, :], subthr[i, :, :] if subthr is not None else None, zooms[[1, 2]]),
    ]
    panels = []
    for _, g, m, s, (sx, sy) in planes:
        g, m = g.T[::-1], m.T[::-1]  # rows: superior/anterior up; columns: increasing x (or y)
        scale = panel_px / max(g.shape[0] * sy, g.shape[1] * sx)
        g = ndimage.zoom(g, (sy * scale, sx * scale), order=1)
        m = ndimage.zoom(m.astype(np.uint8), (sy * scale, sx * scale), order=0) > 0
        rgb = np.repeat(g[..., None], 3, axis=2)
        rgb[m] = 0.6 * rgb[m] + 0.4 * np.array([1.0, 0.1, 0.1])
        if s is not None:
            s = ndimage.zoom(s.T[::-1].astype(np.uint8), (sy * scale, sx * scale), order=0) > 0
            rgb[s & ~ndimage.binary_erosion(s)] = [0.0, 0.85, 1.0]
        rgb[m & ~ndimage.binary_erosion(m)] = [1.0, 0.85, 0.0]
        panels.append(np.clip(rgb, 0, 1))
    header, gap = 30, 6
    height = max(p.shape[0] for p in panels)
    width = sum(p.shape[1] for p in panels) + gap * (len(panels) - 1)
    canvas = np.zeros((height + header, width, 3))
    x = 0
    for p in panels:
        canvas[header + (height - p.shape[0]) // 2:header + (height - p.shape[0]) // 2 + p.shape[0],
               x:x + p.shape[1]] = p
        x += p.shape[1] + gap
    rgb8 = np.round(canvas * 255).astype(np.uint8)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        x = 0
        glyph_scale = 2 if panel_px >= 120 else 1
        glyph_w = 5 * glyph_scale
        for (name, *_), p in zip(planes, panels):
            left_lbl, right_lbl = ("L", "R") if name != "sagittal" else ("P", "A")
            _draw_bitmap_glyph(rgb8, left_lbl, header + 6, x + 6, scale=glyph_scale)
            _draw_bitmap_glyph(rgb8, right_lbl, header + 6, x + max(6, p.shape[1] - 6 - glyph_w), scale=glyph_scale)
            x += p.shape[1] + gap
        out_png.write_bytes(_png_bytes(rgb8))
        return out_png
    image = Image.fromarray(rgb8)
    draw = ImageDraw.Draw(image)
    draw.text((6, 8), title, fill=(255, 255, 255))
    x = 0
    for (name, *_), p in zip(planes, panels):
        draw.text((x + 4, header + 4), name + ("  L | R" if name != "sagittal" else "  P | A"), fill=(255, 255, 0))
        x += p.shape[1] + gap
    image.save(out_png)
    return out_png


def write_metrics(deriv, sub, source, mask_file, t1w, probseg_file=None, brain_volume_cm3=None,
                  brain_mask_voxels_removed=None, brain_masked=False, model="chronic", extra=None,
                  brain_mask_file=None):
    """Compute and write the metrics JSON of one mask. Returns the record."""
    import nibabel as nib
    import numpy as np

    mask_img = nib.load(mask_file)
    assert_binary_mask(mask_img.dataobj, str(mask_file))
    t1w = Path(t1w)
    if t1w.is_file():
        assert_matching_grid(mask_img, nib.load(t1w), str(mask_file), str(t1w))
    brain_mask_arr = None
    if brain_mask_file is not None and Path(brain_mask_file).is_file():
        b_img = nib.load(brain_mask_file)
        assert_matching_grid(b_img, mask_img, str(brain_mask_file), str(mask_file))
        brain_mask_arr = np.asarray(b_img.dataobj) > 0
    spec = MODELS[model]
    record = {
        "schema_version": SCHEMA_VERSION,
        "subject": sub,
        "source": source,
        "model_dataset": spec["dataset"],
        "nnunet_version": NNUNET_VERSION,
        "configs": list(CONFIGS),
        "folds": list(FOLDS),
        "plans": PLANS,
        "trainer": TRAINER,
        "modality": spec["modality"],
        "brain_masked": bool(brain_masked),
        "brain_mask_voxels_removed": brain_mask_voxels_removed,
        "input_t1w": project_relative(t1w),
        "input_t1w_sha256": sha256(t1w) if t1w.is_file() else None,
        "mask_path": project_relative(mask_file),
        "mask_sha256": sha256(mask_file),
        "probseg_path": project_relative(probseg_file) if probseg_file and Path(probseg_file).is_file() else None,
        "probseg_sha256": sha256(probseg_file) if probseg_file and Path(probseg_file).is_file() else None,
    }
    metrics_data = compute_lesion_metrics(
        mask_img.dataobj, mask_img.affine, brain_volume_cm3, brain_mask=brain_mask_arr
    )
    if brain_masked and brain_mask_voxels_removed is not None:
        pre_mask = metrics_data["voxel_count"] + int(brain_mask_voxels_removed)
        if pre_mask > 0 and (int(brain_mask_voxels_removed) / pre_mask) > BRAIN_MASK_CLIP_FRAC:
            metrics_data["caution_flags"].append("brain_mask_clipped_gt25pct")
    record.update(metrics_data)
    record["mriqc_t1w"] = extract_mriqc_t1w(deriv, sub, t1w) if model == "chronic" else {}
    record.update(extra or {})
    out = (metrics_path(deriv, sub, source) if model == "chronic"
           else acute_path(deriv, sub, source, "metrics", ".json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(record, indent=2))
    tmp.replace(out)
    return record


def brain_volume(deriv, sub):
    """SynthStrip brain volume (cm3) saved by `run`, or the value recorded in the nnU-Net metrics."""
    path = mask_path(deriv, sub, "synthstrip")
    if path.is_file():
        import nibabel as nib
        import numpy as np

        img = nib.load(path)
        return float((np.asarray(img.dataobj) > 0).sum() * abs(np.linalg.det(img.affine[:3, :3])) / 1000)
    auto = metrics_path(deriv, sub, "nnunet")
    return json.loads(auto.read_text()).get("brain_volume_cm3") if auto.is_file() else None


def metrics(sub, deriv=DERIV):
    """Refresh the reviewed-mask metrics (if a reviewed mask exists) and the QC figure of the active mask."""
    deriv = Path(deriv)
    active = active_lesion_mask(deriv, sub)
    if active is None:
        raise FileNotFoundError(f"No lesion mask for sub-{sub} under {lesion_dir(deriv, sub)}")
    auto_path = metrics_path(deriv, sub, "nnunet")
    auto = json.loads(auto_path.read_text()) if auto_path.is_file() else {}
    rev_path = metrics_path(deriv, sub, "reviewed")
    prev_rev = json.loads(rev_path.read_text()) if (active.source == "reviewed" and rev_path.is_file()) else {}

    if prev_rev and prev_rev.get("mask_sha256") != sha256(active.path):
        # The record describes an earlier drawing. This one reviews the current segmentation, if there is one.
        print(f"sub-{sub}: reviewed mask changed since its metrics were written; "
              + ("recording it as a review of the current nnU-Net mask" if auto else "refreshing its record"), flush=True)
        prev_rev = {} if auto else {"input_t1w": prev_rev.get("input_t1w")}

    if active.source == "reviewed" and prev_rev.get("input_t1w"):
        t1w = resolve(prev_rev["input_t1w"])
        expected_t1w_sha = prev_rev.get("input_t1w_sha256")
    else:
        t1w = resolve(auto["input_t1w"]) if auto.get("input_t1w") else default_t1w(sub)
        expected_t1w_sha = auto.get("input_t1w_sha256")
    if not t1w.is_file():
        raise FileNotFoundError(f"Source T1w not found: {t1w}; cannot validate mask grid or render QC figure")
    if expected_t1w_sha and sha256(t1w) != expected_t1w_sha:
        raise ValueError(f"Source T1w {t1w} changed since lesion segmentation (SHA-256 mismatch); "
                         + ("review the mask again on the current T1w" if active.source == "reviewed"
                            else f"rerun lesion_seg.py run {sub}"))

    probseg = probseg_path(deriv, sub)
    probseg_for_active = probseg if (probseg.is_file() and grids_match_header(probseg, active.path)) else None
    synthstrip_file = mask_path(deriv, sub, "synthstrip")
    brain_mask_for_active = (
        synthstrip_file
        if (synthstrip_file.is_file() and grids_match_header(synthstrip_file, active.path))
        else None
    )

    if active.source == "reviewed":
        reviewed_from = (
            prev_rev["reviewed_from_sha256"]
            if "reviewed_from_sha256" in prev_rev
            else auto.get("mask_sha256")
        )
        bvol = (
            brain_volume(deriv, sub)
            if brain_mask_for_active is not None
            else prev_rev.get("brain_volume_cm3")
        )
        record = write_metrics(
            deriv, sub, "reviewed", active.path, t1w, probseg_for_active, bvol,
            None, False, extra={"reviewed_from_sha256": reviewed_from},
            brain_mask_file=brain_mask_for_active,
        )
    else:
        brain_masked = auto.get("brain_masked", True)
        if brain_masked:
            brain = auto.get("brain_volume_cm3", brain_volume(deriv, sub))
        else:
            brain = None
            brain_mask_for_active = None
        record = write_metrics(
            deriv, sub, "nnunet", active.path, t1w, probseg_for_active, brain,
            auto.get("brain_mask_voxels_removed"), brain_masked,
            extra={k: auto[k] for k in ("device", "inference_axes", "nnunet_commands", "inputs_sha256",
                                        "brain_mask_path", "brain_mask_sha256") if k in auto},
            brain_mask_file=brain_mask_for_active,
        )
    label = "Reviewed" if active.source == "reviewed" else MODELS["chronic"]["label"]
    render_lesion_qc_png(
        t1w, active.path, qc_png_path(deriv, sub),
        f"sub-{sub}  lesion ({label}): {record['volume_cm3']:.2f} cm3, "
        f"{record['component_count']} component(s)",
        probseg=probseg_for_active,
    )
    print(f"sub-{sub}: {active.source} lesion {record['volume_cm3']:.2f} cm3"
          + (f" ({', '.join(record['caution_flags'])})" if record["caution_flags"] else ""), flush=True)
    return record


def run(sub, t1w=None, acute=False, dwi=None, adc=None, device="auto", threads=12, dry_run=False,
        deriv=DERIV, results=None, synthstrip=None, work=None, brain_mask=True):
    """Segment one subject with the upstream ensemble and write the derivative contract."""
    deriv = Path(deriv)
    results = Path(results or NNUNET_RESULTS)
    synthstrip = Path(synthstrip or SYNTHSTRIP_MODEL)
    model = "acute" if acute else "chronic"
    if acute:
        if not (dwi and adc):
            raise ValueError("--acute needs --dwi (trace) and --adc")
        inputs = [Path(dwi), Path(adc)]
    else:
        inputs = [Path(t1w) if t1w else default_t1w(sub)]
    case = f"sub-{sub}"
    work = Path(work or ROOT / "work" / "lesion" / case / model)
    device = pick_device(device)
    workers = min(max(1, int(threads)), 2)
    steps = build_nnunet_commands(work / "input", work, results, acute, device,
                                  npp=workers, nps=workers, np_=workers)
    omp_threads = str(max(1, int(threads))) if device == "cpu" else "2"
    env = {"nnUNet_raw": str(work / "nnUNet_raw"), "nnUNet_preprocessed": str(work / "nnUNet_preprocessed"),
           "nnUNet_results": str(results), "OPENBLAS_NUM_THREADS": "2", "GOTO_NUM_THREADS": "2",
           "OMP_NUM_THREADS": omp_threads, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    if dry_run:
        print(json.dumps({"subject": sub, "model": MODELS[model], "inputs": [str(p) for p in inputs],
                          "device": device, "brain_mask": bool(brain_mask), "env": env,
                          "commands": [c for _, c in steps],
                          "model_problems": check_models(results, synthstrip, acute, require_synthstrip=brain_mask)},
                         indent=2))
        return None
    problems = check_models(results, synthstrip, acute, require_synthstrip=brain_mask)
    if problems:
        raise FileNotFoundError("nnU-Net weights incomplete:\n  " + "\n  ".join(problems))
    for p in inputs:
        if not p.is_file():
            raise FileNotFoundError(p)
    import nibabel as nib
    import numpy as np

    reference = validate_input_nifti(inputs[0])
    if acute:
        second = validate_input_nifti(inputs[1])
        assert_matching_grid(second, reference, str(inputs[1]), str(inputs[0]))
        ds_json = results / MODELS[model]["dataset"] / f"{TRAINER}__{PLANS}__{CONFIGS[0]}" / "dataset.json"
        if ds_json.is_file():
            channels = json.loads(ds_json.read_text()).get("channel_names", {})
            if channels and len(channels) != len(inputs):
                raise ValueError(f"{ds_json} expects {len(channels)} channels, got {len(inputs)}")
    if work.exists():  # generated exclusively here; never clean an unmanaged folder
        if work.is_symlink() or not (work / ".generated").is_file():
            raise ValueError(f"Unmanaged lesion work folder {work}")
        shutil.rmtree(work)
    (work / "input").mkdir(parents=True)
    (work / ".generated").touch()
    # nnU-Net reads voxel axes and ignores the affine, and was trained on x, y, z volumes. A volume stored in
    # another axis order (e.g. sagittal slices first) is permuted for inference and the outputs are put back.
    # Mirrored axes alone are left as they are: the models were trained with mirroring.
    stored_ornt = nib.orientations.io_orientation(reference.affine)
    permuted = stored_ornt[:, 0].tolist() != [0, 1, 2]
    for channel, p in enumerate(inputs):
        (_stage_canonical if permuted else _stage_nifti_gz)(p, work / "input" / f"{case}_{channel:04d}.nii.gz")
    grid = nib.load(work / "input" / f"{case}_0000.nii.gz") if permuted else reference  # what the models see
    axes = {"stored": "".join(nib.aff2axcodes(reference.affine)), "used": "".join(nib.aff2axcodes(grid.affine))}
    if permuted:
        print(f"sub-{sub}: stored axes {axes['stored']} reordered to {axes['used']} for inference", flush=True)
    for step, argv in steps:
        print(f"=== {step}: {' '.join(argv)}", flush=True)
        subprocess.run(argv, check=True, env={**os.environ, **env})

    prob, prob_affine = average_nnunet_probabilities([work / "MODEL_1", work / "MODEL_2"], case, grid.shape)
    pred_img = nib.load(work / "PP" / f"{case}.nii.gz")
    assert_matching_grid(pred_img, grid, "postprocessed prediction", str(inputs[0]))
    if not (np.isfinite(prob).all() and float(prob.min()) >= 0.0 and float(prob.max()) <= 1.0001):
        raise ValueError("Averaged nnU-Net probabilities contain invalid values")
    if not np.allclose(prob_affine, pred_img.affine, rtol=0.0, atol=1e-4):
        raise ValueError("Probability map affine differs from postprocessed prediction affine")
    pred_arr = np.asarray(pred_img.dataobj)
    if brain_mask:
        brain_file = synthstrip_brain(work / "input" / f"{case}_0000.nii.gz", work, synthstrip, threads)
        brain_img = nib.load(brain_file)
        assert_matching_grid(brain_img, grid, "SynthStrip brain mask", str(inputs[0]))
        brain = np.asarray(brain_img.dataobj) > 0
        final, removed = brain_mask_prediction(pred_arr, brain)
        brain_cm3 = float(brain.sum() * abs(np.linalg.det(brain_img.affine[:3, :3])) / 1000)
        pre_mask_voxels = int((pred_arr > 0).sum())
        if pre_mask_voxels > 0 and (removed / pre_mask_voxels) > BRAIN_MASK_CLIP_FRAC:
            print(
                f"WARNING: sub-{sub}: SynthStrip brain mask removed {removed}/{pre_mask_voxels} "
                f"({100.0 * removed / pre_mask_voxels:.1f}%) predicted lesion voxels (>25%); "
                "inspect T1w or rerun with --no-brain-mask",
                file=sys.stderr, flush=True,
            )
    else:
        brain_img = None
        brain = None
        final = (pred_arr > 0).astype(np.uint8)
        removed = None
        brain_cm3 = None

    if acute:
        targets = {"mask": acute_path(deriv, sub, "nnunetacute", "mask"),
                   "probseg": acute_path(deriv, sub, "nnunetacute", "probseg")}
        if brain_mask:
            targets["brain"] = acute_path(deriv, sub, "synthstrip", "mask")
    else:
        targets = {"mask": mask_path(deriv, sub, "nnunet"), "probseg": probseg_path(deriv, sub)}
        if brain_mask:
            targets["brain"] = mask_path(deriv, sub, "synthstrip")

    def output(data, affine, dtype):
        if permuted:  # undo the reordering exactly, back onto the input's own grid
            to_stored = nib.orientations.ornt_transform(nib.orientations.io_orientation(grid.affine), stored_ornt)
            data, affine = nib.orientations.apply_orientation(data, to_stored), reference.affine
        return _output_nifti(data, affine, reference.header, dtype)

    # Stage final NIfTIs in target.parent before os.replace() to avoid cross-device EXDEV errors.
    outputs = [("mask", output(final, pred_img.affine, np.uint8)), ("probseg", output(prob, prob_affine, np.float32))]
    if brain_mask:
        outputs.append(("brain", output(brain.astype(np.uint8), brain_img.affine, np.uint8)))
    staged = []
    try:
        for key, nifti_img in outputs:
            target = targets[key]
            target.parent.mkdir(parents=True, exist_ok=True)
            stem = target.name[:-7] if target.name.endswith(".nii.gz") else target.stem
            tmp = target.with_name(f".{stem}.tmp-{os.getpid()}.nii.gz")
            nib.save(nifti_img, tmp)
            staged.append((tmp, target))
        for tmp, target in staged:
            os.replace(tmp, target)
    except Exception:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
        raise

    extra = {"device": device, "inference_axes": axes, "nnunet_commands": [c for _, c in steps],
             "inputs_sha256": {project_relative(p): sha256(p) for p in inputs}}
    if brain_mask:
        extra["brain_mask_path"] = project_relative(targets["brain"])
        extra["brain_mask_sha256"] = sha256(targets["brain"])
    if acute and brain_mask:
        extra["experimental_acute_brain_mask"] = True
    brain_mask_file = targets.get("brain") if brain_mask else None
    if acute:
        record = write_metrics(deriv, sub, "nnunetacute", targets["mask"], inputs[0], targets["probseg"],
                               brain_cm3, removed, brain_mask, model="acute", extra=extra,
                               brain_mask_file=brain_mask_file)
        render_lesion_qc_png(inputs[0], targets["mask"], acute_path(deriv, sub, "lesionacute", "qc", ".png"),
                             f"sub-{sub}  acute lesion (DWI trace): {record['volume_cm3']:.2f} cm3",
                             probseg=targets["probseg"])
    else:
        write_metrics(deriv, sub, "nnunet", targets["mask"], inputs[0], targets["probseg"], brain_cm3,
                      removed, brain_mask, extra=extra, brain_mask_file=brain_mask_file)
        record = metrics(sub, deriv)  # refreshes reviewed metrics and the QC figure of the active mask
    shutil.rmtree(work)  # the probability archives are large and fully summarized by the outputs
    mask_note = f"brain mask removed {removed} voxels" if brain_mask else "brain masking skipped (--no-brain-mask)"
    print(f"sub-{sub}: {mask_note}; outputs in {lesion_dir(deriv, sub)}", flush=True)
    return record


# ---------------------------------------------------------------- cortical surface projection

def itk_affine_ras(path):
    """4x4 RAS point map of a single ITK text affine (fixed -> moving, e.g. fMRIPrep T1w -> orig)."""
    import numpy as np

    transforms = []
    params_list = []
    fixed_list = []
    for raw_line in Path(path).read_text().splitlines():
        line = raw_line.strip()
        if line.startswith("Transform:"):
            transforms.append(line.split(":", 1)[1].strip())
        elif line.startswith("Parameters:"):
            params_list.append(np.array(line.split(":", 1)[1].split(), float))
        elif line.startswith("FixedParameters:"):
            fixed_list.append(np.array(line.split(":", 1)[1].split(), float))
    if len(transforms) != 1 or len(params_list) != 1 or len(fixed_list) != 1:
        raise ValueError(
            f"Unsupported transform {path}: expected a single ITK affine transform "
            f"(found {len(transforms)} Transform, {len(params_list)} Parameters, {len(fixed_list)} FixedParameters)"
        )
    xfm_type = transforms[0]
    if not re.fullmatch(r"(AffineTransform|MatrixOffsetTransformBase)(_(float|double)_3_3)?", xfm_type):
        raise ValueError(
            f"Unsupported ITK transform class {xfm_type!r} in {path}: "
            "expected AffineTransform or MatrixOffsetTransformBase"
        )
    params = params_list[0]
    if len(params) != 12 or not np.isfinite(params).all():
        raise ValueError(f"Invalid affine Parameters in {path}: expected 12 finite values")
    fixed = fixed_list[0]
    if len(fixed) != 3 or not np.isfinite(fixed).all():
        raise ValueError(f"Invalid FixedParameters in {path}: expected 3 finite values, got {len(fixed)}")
    a, t = params[:9].reshape(3, 3), params[9:]
    if abs(float(np.linalg.det(a))) <= 1e-6:
        raise ValueError(f"Singular affine matrix in {path}")
    lps = np.eye(4)
    lps[:3, :3] = a
    lps[:3, 3] = t + fixed - a @ fixed
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    ras = flip @ lps @ flip
    if not np.isfinite(ras).all():
        raise ValueError(f"Non-finite affine matrix in {path}")
    return ras


def _load_surface_pointset(path):
    """Load and validate the unique NIFTI_INTENT_POINTSET coordinate array from a GIFTI surface."""
    import nibabel as nib
    import numpy as np

    path = Path(path)
    gii = nib.load(path)
    pointset_intent = nib.nifti1.intent_codes["NIFTI_INTENT_POINTSET"]
    pointsets = [da for da in gii.darrays if da.intent == pointset_intent]
    if len(pointsets) != 1:
        raise ValueError(
            f"{path}: expected exactly one NIFTI_INTENT_POINTSET data array, found {len(pointsets)}"
        )
    da = pointsets[0]
    coords = np.asarray(da.data, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.isfinite(coords).all():
        raise ValueError(f"{path}: invalid pointset coordinates (shape {coords.shape})")
    if da.coordsys is not None:
        xform = np.asarray(da.coordsys.xform, dtype=float)
        if (xform.shape != (4, 4) or not np.isfinite(xform).all()
                or not np.allclose(xform[3], [0.0, 0.0, 0.0, 1.0], rtol=0.0, atol=1e-6)
                or abs(float(np.linalg.det(xform[:3, :3]))) <= 1e-6):
            raise ValueError(f"{path}: invalid or singular GIFTI coordsys transform")
        if not np.allclose(xform, np.eye(4), rtol=0.0, atol=1e-4):
            raise ValueError(f"{path}: non-identity GIFTI coordsys transform is unsupported")
    return coords


def project_lesion_to_surface(mask, affine, white, pial, fractions=RIBBON_FRACTIONS, t1w_to_mask=None,
                              return_details=False):
    """1.0 where any of the white -> pial sample points falls in the lesion (nearest voxel), else 0.0.

    white and pial are (n, 3) scanner RAS coordinates; t1w_to_mask optionally maps surface space into
    the mask's world space (e.g. fMRIPrep's from-orig_to-T1w transform for averaged T1ws).
    When `return_details=True`, returns a dict containing the binary `mask`, continuous depth
    `fraction`, local `ribbon_thickness_mm`, `ribbon_collapsed_vertices`, `ribbon_bridging_vertices`,
    `subcortical_undercutting_vertices`, and boolean `undercutting_mask`.
    """
    import numpy as np

    if not fractions:
        raise ValueError("fractions must be non-empty")
    mask = np.asarray(mask) > 0
    white, pial = np.asarray(white, float), np.asarray(pial, float)
    if white.shape != pial.shape or white.ndim != 2 or white.shape[1] != 3:
        raise ValueError(f"white {white.shape} and pial {pial.shape} must be matching (N, 3) arrays")
    world_to_voxel = np.linalg.inv(np.asarray(affine, float))
    if t1w_to_mask is not None:
        world_to_voxel = world_to_voxel @ np.asarray(t1w_to_mask, float)
    n_verts = len(white)
    hit_count = np.zeros(n_verts, np.int32)
    shape = np.asarray(mask.shape[:3])
    for f in fractions:
        points = white + f * (pial - white)
        ijk = np.round(points @ world_to_voxel[:3, :3].T + world_to_voxel[:3, 3]).astype(int)
        inside = ((ijk >= 0) & (ijk < shape)).all(1)
        hit_count[inside] += mask[tuple(ijk[inside].T)]
    hit = hit_count > 0
    if not return_details:
        return hit.astype(np.float32)

    fraction = (hit_count / float(len(fractions))).astype(np.float32)
    diff = pial - white
    thickness = np.linalg.norm(diff, axis=1)

    # Subcortical undercutting: sample 1.5 mm and 3.0 mm inward from white along (white - pial)
    # where the volumetric mask == 1 while the cortical ribbon mask == 0.
    undercutting = np.zeros(n_verts, bool)
    valid_dir = (~hit) & (thickness > 1e-6)
    if valid_dir.any():
        idx = np.flatnonzero(valid_dir)
        inward = -diff[idx] / thickness[idx, None]
        sub_hit = np.zeros(len(idx), bool)
        for depth_mm in SUBCORTICAL_DEPTHS_MM:
            pts = white[idx] + depth_mm * inward
            ijk = np.round(pts @ world_to_voxel[:3, :3].T + world_to_voxel[:3, 3]).astype(int)
            inside = ((ijk >= 0) & (ijk < shape)).all(1)
            sub_hit[inside] |= mask[tuple(ijk[inside].T)]
        undercutting[idx] = sub_hit

    near_lesion = hit | undercutting
    collapsed = int((near_lesion & (thickness < RIBBON_COLLAPSED_MM)).sum())
    bridging = int((near_lesion & (thickness > RIBBON_BRIDGING_MM)).sum())
    return {
        "mask": hit.astype(np.float32),
        "fraction": fraction,
        "ribbon_thickness_mm": thickness.astype(np.float32),
        "ribbon_collapsed_vertices": collapsed,
        "ribbon_bridging_vertices": bridging,
        "subcortical_undercutting_vertices": int(undercutting.sum()),
        "undercutting_mask": undercutting,
    }


def fmriprep_surface(deriv, sub, name):
    hits = sorted((Path(deriv) / "fmriprep").glob(f"sub-{sub}/**/anat/sub-{sub}*_{name}"))
    return next((h for h in hits if "_space-" not in h.name), None)


def _gifti_meta(img):
    from collections.abc import Mapping

    meta = img.meta
    return dict(meta) if isinstance(meta, Mapping) else dict(meta.metadata)  # nibabel >= 4 / older


def _make_gifti_meta(meta_dict):
    import nibabel as nib

    try:
        return nib.gifti.GiftiMetaData(meta_dict)
    except TypeError:  # nibabel < 4
        return nib.gifti.GiftiMetaData.from_dict(meta_dict)


def _save_gifti_atomic(values, meta_dict, out):
    import nibabel as nib

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    array = nib.gifti.GiftiDataArray(values, intent="NIFTI_INTENT_SHAPE", datatype="NIFTI_TYPE_FLOAT32")
    tmp = out.with_name(out.name.replace(".func.gii", f".tmp{os.getpid()}.func.gii"))
    try:
        nib.save(nib.gifti.GiftiImage(darrays=[array], meta=_make_gifti_meta(meta_dict)), tmp)
        tmp.replace(out)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def find_orig_to_t1w_xfm(deriv, sub, t1w):
    """Find the fMRIPrep orig->T1w ITK transform matching `t1w` (exact stem; error if ambiguous)."""
    stem = Path(t1w).name.removesuffix("_T1w.nii.gz")
    exact = sorted((Path(deriv) / "fmriprep").glob(f"sub-{sub}/**/anat/{stem}_from-orig_to-T1w_mode-image_xfm.txt"))
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise ValueError(f"Ambiguous orig->T1w transforms for {stem}: {exact}")
    all_xfms = sorted((Path(deriv) / "fmriprep").glob(f"sub-{sub}/**/anat/sub-{sub}*_from-orig_to-T1w_mode-image_xfm.txt"))
    if len(all_xfms) == 1:
        return all_xfms[0]
    if len(all_xfms) > 1:
        raise ValueError(f"Multiple orig->T1w transforms for sub-{sub}, none matching {stem}")
    return None


def _current_orig_to_t1w_xfm(deriv, sub, source):
    """Locate the current orig->T1w transform on disk for `sub`, using recorded input_t1w when available."""
    rev = metrics_path(deriv, sub, "reviewed")
    auto = metrics_path(deriv, sub, "nnunet")
    prov = json.loads(rev.read_text()) if (source == "reviewed" and rev.is_file()) else (
        json.loads(auto.read_text()) if auto.is_file() else {}
    )
    if prov.get("input_t1w"):
        return find_orig_to_t1w_xfm(deriv, sub, resolve(prov["input_t1w"]))
    all_xfms = sorted((Path(deriv) / "fmriprep").glob(f"sub-{sub}/**/anat/sub-{sub}*_from-orig_to-T1w_mode-image_xfm.txt"))
    if len(all_xfms) == 1:
        return all_xfms[0]
    if len(all_xfms) > 1:
        raise ValueError(f"Multiple orig->T1w transforms for sub-{sub}")
    return None


def project(sub, deriv=DERIV):
    """Write fsnative L/R lesion masks & depth fractions from the active volumetric mask.

    Returns lesion vertex counts per hemisphere {"L": int, "R": int}.
    """
    import nibabel as nib

    deriv = Path(deriv)
    active = active_lesion_mask(deriv, sub)
    if active is None:
        raise FileNotFoundError(f"No lesion mask for sub-{sub}")
    img = nib.load(active.path)
    assert_binary_mask(img.dataobj, str(active.path))
    rev = metrics_path(deriv, sub, "reviewed")
    auto = metrics_path(deriv, sub, "nnunet")
    prov = json.loads(rev.read_text()) if (active.source == "reviewed" and rev.is_file()) else (
        json.loads(auto.read_text()) if auto.is_file() else {})
    t1w = resolve(prov["input_t1w"]) if prov.get("input_t1w") else default_t1w(sub)
    if t1w.is_file():
        assert_matching_grid(img, nib.load(t1w), str(active.path), str(t1w))
    xfm = find_orig_to_t1w_xfm(deriv, sub, t1w)
    to_mask = itk_affine_ras(xfm) if xfm else None
    digest = sha256(active.path)
    xfm_digest = sha256(xfm) if xfm else ""
    counts = {}
    qc = {}
    for h in "LR":
        white, pial = (fmriprep_surface(deriv, sub, f"hemi-{h}_{s}.surf.gii") for s in ("white", "pial"))
        if white is None or pial is None:
            raise FileNotFoundError(f"No fsnative white/pial surfaces for sub-{sub} hemi-{h}")
        w, p = _load_surface_pointset(white), _load_surface_pointset(pial)
        if len(w) != len(p):
            raise ValueError(f"sub-{sub} hemi-{h}: white ({len(w)}) and pial ({len(p)}) vertex counts differ")
        details = project_lesion_to_surface(img.dataobj, img.affine, w, p, t1w_to_mask=to_mask, return_details=True)
        values = details["mask"]
        meta = {
            "LesionSource": active.source,
            "LesionMaskSHA256": digest,
            "RibbonFractions": ",".join(map(str, RIBBON_FRACTIONS)),
            "OrigToT1wTransform": project_relative(xfm) if xfm else "",
            "OrigToT1wTransformSHA256": xfm_digest,
            "WhiteSurfaceSHA256": sha256(white),
            "PialSurfaceSHA256": sha256(pial),
            "RibbonCollapsedVertices": str(details["ribbon_collapsed_vertices"]),
            "RibbonBridgingVertices": str(details["ribbon_bridging_vertices"]),
            "SubcorticalUndercuttingVertices": str(details["subcortical_undercutting_vertices"]),
        }
        _save_gifti_atomic(values, meta, surface_path(deriv, sub, h))
        _save_gifti_atomic(details["fraction"], meta, surface_fraction_path(deriv, sub, h))
        counts[h] = int(values.sum())
        qc[h] = {
            "collapsed": details["ribbon_collapsed_vertices"],
            "bridging": details["ribbon_bridging_vertices"],
            "undercutting": details["subcortical_undercutting_vertices"],
        }
    print(
        f"sub-{sub}: {active.source} lesion on {counts['L']} left and {counts['R']} right vertices "
        f"(ribbon QC L/R: collapsed={qc['L']['collapsed']}/{qc['R']['collapsed']}, "
        f"bridging={qc['L']['bridging']}/{qc['R']['bridging']}, "
        f"undercutting={qc['L']['undercutting']}/{qc['R']['undercutting']})",
        flush=True,
    )
    return counts


def active_surface_lesion_mask(deriv, sub, hemi):
    """Boolean fsnative lesion vertices, or None when no active lesion exists.

    Fails closed when an active volumetric lesion mask exists but its projection is missing or stale.
    """
    import nibabel as nib
    import numpy as np

    active = active_lesion_mask(deriv, sub)
    path = surface_path(deriv, sub, hemi)
    if active is None:
        if path.is_file():
            raise ValueError(f"Orphan lesion projection {path} without an active lesion mask")
        return None
    if not path.is_file():
        raise FileNotFoundError(
            f"Active {active.source} lesion mask exists for sub-{sub}, "
            f"but missing projection {path}: run lesion_seg.py project {sub}"
        )
    img = nib.load(path)
    meta = _gifti_meta(img)
    if meta.get("LesionMaskSHA256") != sha256(active.path) or meta.get("LesionSource") != active.source:
        raise ValueError(f"Stale lesion projection {path}: run lesion_seg.py project {sub}")
    for key, surf in (("WhiteSurfaceSHA256", f"hemi-{hemi}_white.surf.gii"),
                      ("PialSurfaceSHA256", f"hemi-{hemi}_pial.surf.gii")):
        recorded = meta.get(key)
        if recorded:
            surf_file = fmriprep_surface(deriv, sub, surf)
            if surf_file is not None and sha256(surf_file) != recorded:
                raise ValueError(f"Surface changed since lesion projection {path}: run lesion_seg.py project {sub}")
    recorded_xfm_sha = meta.get("OrigToT1wTransformSHA256")
    if recorded_xfm_sha:
        recorded_xfm = meta.get("OrigToT1wTransform")
        xfm_file = resolve(recorded_xfm) if recorded_xfm else None
        if xfm_file is None or not xfm_file.is_file():
            xfm_file = _current_orig_to_t1w_xfm(deriv, sub, active.source)
        if xfm_file is None or not xfm_file.is_file():
            raise ValueError(
                f"Missing orig->T1w transform recorded in lesion projection {path}: run lesion_seg.py project {sub}"
            )
        if sha256(xfm_file) != recorded_xfm_sha:
            raise ValueError(
                f"orig->T1w transform changed since lesion projection {path}: run lesion_seg.py project {sub}"
            )
    elif "OrigToT1wTransformSHA256" in meta:
        current_xfm = _current_orig_to_t1w_xfm(deriv, sub, active.source)
        if current_xfm is not None:
            raise ValueError(
                f"orig->T1w transform {current_xfm.name} present after lesion projection {path} "
                f"was generated without one: run lesion_seg.py project {sub}"
            )
    return np.asarray(img.darrays[0].data) > 0.5


def surface_lesion(deriv, sub, n_verts):
    """{hemi: boolean lesion vertices} for both hemispheres, or None without an active lesion."""
    masks = {h: active_surface_lesion_mask(deriv, sub, h) for h in "LR"}
    if all(m is None for m in masks.values()):
        return None
    for h, m in masks.items():
        if m is None or len(m) != n_verts[h]:
            raise ValueError(f"Lesion projection for sub-{sub} hemi-{h} does not match the surface")
    return masks


# ---------------------------------------------------------------- output verification

def verify_lesion_outputs(deriv, sub, fast=False, report=None):
    """Fail closed on inconsistent lesion derivatives. Silent for subjects without a lesion folder."""
    import nibabel as nib
    import numpy as np

    deriv = Path(deriv)
    folder = lesion_dir(deriv, sub)
    if not folder.is_dir():
        return None
    active = active_lesion_mask(deriv, sub)
    if active is None:
        if any((folder / "anat").glob("*")):
            raise ValueError(f"Lesion outputs without a mask in {folder / 'anat'}")
        return None
    record = active_lesion_metrics(deriv, sub)
    if record.get("stale"):
        raise ValueError(f"Lesion metrics do not describe {active.path}: run lesion_seg.py metrics {sub}")
    if record.get("schema_version") != SCHEMA_VERSION or record.get("source") != active.source:
        raise ValueError(f"Invalid lesion metrics for sub-{sub}")
    img = nib.load(active.path)
    data = assert_binary_mask(img.dataobj, str(active.path))
    if int(data.sum()) != record["voxel_count"]:
        raise ValueError(f"Lesion voxel count differs from {active.path}")
    t1w = resolve(record["input_t1w"])
    if t1w.is_file():
        assert_matching_grid(img, nib.load(t1w), str(active.path), str(t1w))
        if record.get("input_t1w_sha256") and sha256(t1w) != record["input_t1w_sha256"]:
            raise ValueError(f"Source T1w {t1w} changed since lesion metrics were recorded")
    prob = probseg_path(deriv, sub)
    if record.get("probseg_path") and not prob.is_file():
        raise FileNotFoundError(f"Metrics reference missing probability map {prob}")
    if prob.is_file() and (active.source == "nnunet" or record.get("probseg_path")):
        p = nib.load(prob)
        assert_matching_grid(p, img, str(prob), str(active.path))
        values = np.asarray(p.dataobj)
        if (values.dtype != np.float32 or not np.isfinite(values).all()
                or float(values.min()) < 0.0 or float(values.max()) > 1.0001):
            raise ValueError(f"Invalid probability map {prob}")
        if record.get("probseg_sha256") and sha256(prob) != record["probseg_sha256"]:
            raise ValueError(f"Probability map SHA-256 mismatch for {prob}")
    if active.source == "nnunet" and record.get("brain_masked"):
        brain = mask_path(deriv, sub, "synthstrip")
        if record.get("brain_mask_path") and not brain.is_file():
            raise FileNotFoundError(f"Metrics reference missing SynthStrip brain mask {brain}")
        if brain.is_file():
            b_img = nib.load(brain)
            assert_matching_grid(b_img, img, str(brain), str(active.path))
            assert_binary_mask(b_img.dataobj, str(brain))
            if record.get("brain_mask_sha256") and sha256(brain) != record["brain_mask_sha256"]:
                raise ValueError(f"SynthStrip brain mask SHA-256 mismatch for {brain}")
    if not qc_png_path(deriv, sub).is_file():
        raise FileNotFoundError(qc_png_path(deriv, sub))
    if not fast and fmriprep_surface(deriv, sub, "hemi-L_white.surf.gii") is not None:
        n = {h: len(_load_surface_pointset(fmriprep_surface(deriv, sub, f"hemi-{h}_white.surf.gii"))) for h in "LR"}
        if surface_lesion(deriv, sub, n) is None:
            raise FileNotFoundError(surface_path(deriv, sub, "L"))
        for h in "LR":
            frac_path = surface_fraction_path(deriv, sub, h)
            if frac_path.is_file():
                f_img = nib.load(frac_path)
                f_meta = _gifti_meta(f_img)
                if f_meta.get("LesionMaskSHA256") != sha256(active.path) or f_meta.get("LesionSource") != active.source:
                    raise ValueError(f"Stale lesion depth-fraction projection {frac_path}: run lesion_seg.py project {sub}")
                f_vals = np.asarray(f_img.darrays[0].data, float)
                if len(f_vals) != n[h] or not np.isfinite(f_vals).all() or float(f_vals.min()) < 0.0 or float(f_vals.max()) > 1.0:
                    raise ValueError(f"Invalid lesion depth-fraction projection {frac_path}")
    if report is not None and 'id="lesion"' not in Path(report).read_text():
        raise ValueError("Missing lesion section in the report")
    return record


# ---------------------------------------------------------------- command line

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="action", required=True)
    r = sub.add_parser("run")
    r.add_argument("subject")
    r.add_argument("--t1w")
    r.add_argument("--acute", action="store_true")
    r.add_argument("--dwi")
    r.add_argument("--adc")
    r.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    r.add_argument("--threads", type=int, default=12)
    r.add_argument("--no-brain-mask", action="store_true",
                   help="skip SynthStrip brain masking (e.g. if large cortical cavities are clipped)")
    r.add_argument("--dry-run", action="store_true")
    for name in ("metrics", "project", "active"):
        sub.add_parser(name).add_argument("subject")
    c = sub.add_parser("check-models")
    c.add_argument("--acute", action="store_true")
    args = ap.parse_args(argv)
    label = getattr(args, "subject", "").removeprefix("sub-")
    if args.action == "run":
        run(label, args.t1w, args.acute, args.dwi, args.adc, args.device, args.threads, args.dry_run,
            brain_mask=not args.no_brain_mask)
    elif args.action == "metrics":
        metrics(label)
    elif args.action == "project":
        project(label)
    elif args.action == "active":
        active = active_lesion_mask(DERIV, label)
        if active is None:
            return 1
        print(f"{active.source}\t{active.path}")
    else:
        problems = check_models(acute=args.acute)
        for p in problems:
            print(p, file=sys.stderr)
        print(("INCOMPLETE" if problems else "OK") + f": {NNUNET_RESULTS} and {SYNTHSTRIP_MODEL}")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
