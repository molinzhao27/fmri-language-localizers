"""Native lesion provenance, alignment and scanner-space research review flags."""
from functools import cached_property
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from brainsight_plan import finite_number, read_image, require
from brainsight_sources import find_lesion

_RAW_FLAG_TOKENS = {"small_lesion_lt20cm3", "very_small_lesion_lt10cm3", "no_lesion_detected"}


def _geometry_metrics(study, paths, source, metrics):
    """Geometry provenance (`input_t1w`): active metrics, or nnU-Net metrics for an unmeasured reviewed mask."""
    if metrics.get("input_t1w"):
        return metrics
    if source == "reviewed":
        fallback = paths["mask"].with_name(f"sub-{study.subject}_space-T1w_desc-nnunet_metrics.json")
        if fallback.is_file():
            study.inputs.append(fallback)
            study.hashes([fallback])
            data = json.loads(fallback.read_text())
            if isinstance(data, dict):
                return data
    return metrics


def _find_orig_to_t1w_xfm(study, original_name):
    """Match code/lesion_seg.py transform lookup within the selected fMRIPrep anat directory."""
    anat_dir = study.inputs[0].parent
    stem = original_name.removesuffix("_T1w.nii.gz") if original_name else ""
    if stem:
        exact = anat_dir / f"{stem}_from-orig_to-T1w_mode-image_xfm.txt"
        if exact.is_file():
            return exact
    candidates = sorted(
        p for p in anat_dir.glob(f"sub-{study.subject}*_from-orig_to-T1w_mode-image_xfm.txt")
        if p.is_file()
    )
    if len(candidates) == 1:
        return candidates[0]
    require(len(candidates) <= 1,
            f"Multiple orig->T1w transforms for sub-{study.subject} in {anat_dir.name}"
            + (f", none matching {stem}" if stem else ""))
    return None


def _mask_affine(study, image, geo_metrics):
    """Express raw T1 lesion voxels in preprocessed scanner RAS when an ITK map is available."""
    original = Path(geo_metrics.get("input_t1w") or "").name
    if original == study.inputs[0].name:
        return image.affine, None
    grid_matches = (image.shape == study.source_shape
                    and np.allclose(image.affine, study.source_affine, rtol=0, atol=1e-4))
    if not original.endswith("_T1w.nii.gz"):
        if grid_matches:
            return image.affine, None
        path = _find_orig_to_t1w_xfm(study, "")
        if path is None:
            return (image.affine,
                    "Lesion mask grid differs from preprocessed T1w and no orig->T1w ITK transform was found; "
                    "assuming lesion mask shares preprocessed T1w RAS.")
    else:
        path = _find_orig_to_t1w_xfm(study, original)
        if path is None:
            return (image.affine,
                    f"No orig->T1w ITK transform found for {original}; assuming lesion mask shares preprocessed T1w RAS.")
    study.inputs.append(path)
    study.hashes([path])
    # The fMRIPrep ITK resampling transform maps fixed T1w to moving orig in LPS.
    lines = path.read_text().splitlines()
    params = [line.split()[1:] for line in lines if line.startswith("Parameters:")]
    fixed = [line.split()[1:] for line in lines if line.startswith("FixedParameters:")]
    require(np.shape(params) == (1, 12) and np.shape(fixed) == (1, 3),
            f"Unsupported lesion transform: {path.name}")
    values = np.array(params[0], float)
    center = np.array(fixed[0], float)
    matrix = np.eye(4)
    matrix[:3, :3] = values[:9].reshape(3, 3)
    matrix[:3, 3] = values[9:] + center - matrix[:3, :3] @ center
    require(np.isfinite(matrix).all() and abs(np.linalg.det(matrix)) > 1e-6,
            f"Invalid lesion transform: {path.name}")
    flip = np.diag([-1., -1., 1., 1.])
    return np.linalg.solve(flip @ matrix @ flip, image.affine), None


def load_lesion(study):
    paths = find_lesion(study.deriv, study.subject)
    if not paths:
        return None
    study.inputs.extend(paths.values())
    hashes = study.hashes(paths.values())
    path = paths["mask"]
    source = "reviewed" if "_desc-reviewed_" in path.name else "nnunet"
    digest = hashes[study.source_key(path)]
    require("metrics" in paths,
            f"Missing lesion metrics for {path.name}. Recompute metrics before loading.")
    metrics = json.loads(paths["metrics"].read_text())
    require(isinstance(metrics, dict)
            and "mask_sha256" in metrics
            and metrics.get("subject") == study.subject
            and metrics.get("source") == source
            and metrics.get("mask_sha256") == digest,
            "Stale lesion metrics. Recompute for this mask.")
    image, data = read_image(path)
    require(all(n > 1 for n in image.shape) and np.all((data == 0) | (data == 1)),
            f"{path.name}: expected a 3D binary lesion mask")
    count = int(np.count_nonzero(data))
    mask = data.astype(np.uint8)
    geo_metrics = _geometry_metrics(study, paths, source, metrics)
    affine, xfm_warning = _mask_affine(study, image, geo_metrics)
    if image.shape != study.source_shape or not np.allclose(affine, study.source_affine, rtol=0, atol=1e-4):
        # Reject clipped lesions, including partial overlap. Check foreground centres
        # against the acquired voxel cells, not the padded oblique bounding box.
        transform = study.source_inverse @ affine
        for k in range(image.shape[2]):
            xy = np.argwhere(mask[:, :, k])
            if len(xy):
                points = apply_affine(transform, np.c_[xy, np.full(len(xy), k)])
                require(np.all(points >= -.5) and np.all(points <= np.array(study.source_shape) - .5),
                        f"{path.name}: lesion outside the source T1")
    if image.shape != study.ref.shape or not np.allclose(affine, study.ref.affine, rtol=0, atol=1e-4):
        mask = ndi.affine_transform(mask, np.linalg.solve(affine, study.ref.affine),
                                    output_shape=study.ref.shape, order=0, mode="grid-constant")
        require(not count or mask.any(), f"{path.name}: lesion lost during alignment")
    volume = metrics.get("volume_cm3", count * abs(float(np.linalg.det(image.affine[:3, :3]))) / 1000.)
    flags = metrics.get("caution_flags", [])
    model = metrics.get("model_dataset", "Dataset013_ATLASv2" if source == "nnunet" else None)
    require(finite_number(volume) and volume >= 0 and isinstance(flags, list)
            and all(isinstance(s, str) for s in flags) and (model is None or isinstance(model, str)),
            "Invalid lesion metrics")
    # The pipeline sets these before rounding volume_cm3 for publication.
    small = metrics.get("small_lesion_lt20cm3", volume < 20)
    very_small = metrics.get("very_small_lesion_lt10cm3", volume < 10)
    require(type(small) is bool and type(very_small) is bool, "Invalid lesion size flags")
    info = dict(source=source, mask_sha256=digest, volume_cm3=volume,
                small_lesion_lt20cm3=small, very_small_lesion_lt10cm3=very_small,
                caution_flags=flags, model_dataset=model)
    warnings = [f for f in flags if f not in _RAW_FLAG_TOKENS]
    if xfm_warning:
        warnings.append(xfm_warning)
    if not count:
        warnings.append("Empty lesion mask. Distance unavailable. Review the source anatomy.")
    elif small:
        warnings.append(f"Small lesion (<{10 if very_small else 20} cm³). Review mask boundaries.")
    warnings.append(
        "Review lesion and periventricular margins on T1. Voxel-center distances can overstate surface "
        "clearance by ~0.5 mm; the 5 mm flag does not establish safety."
    )
    return Lesion(paths, mask, study.ref.affine, info, warnings)


class Lesion:
    def __init__(self, paths, mask, affine, info, warnings):
        self.paths = paths
        self.mask = np.ascontiguousarray(mask)
        self.affine = affine
        self.info = info
        self.warnings = warnings

    @cached_property
    def distances(self):
        # Shared by all shallow Study.for_map views, allocated only for targeting.
        if not self.mask.any():
            return None
        return ndi.distance_transform_edt(self.mask == 0, sampling=nib.affines.voxel_sizes(self.affine))

    @cached_property
    def boundary(self):
        edge = self.mask.astype(bool) & ~ndi.binary_erosion(self.mask)
        return cKDTree(apply_affine(self.affine, np.argwhere(edge)))

    def sample(self, ras, voxel):
        inside = bool(self.mask[voxel])
        distance = None
        if self.distances is not None:
            distance = float(self.distances[voxel])
            # Curved/rotated grids have fractional coordinates. Avoid rounding a
            # near-threshold point across 5 mm or interpolating a distance field.
            if not inside and not np.allclose(ras, apply_affine(self.affine, voxel), rtol=0, atol=1e-7):
                distance = float(self.boundary.query(ras)[0])
        return dict(in_lesion=inside, distance_to_lesion_mm=distance)


def proximity_warnings(target, nodes):
    warnings = []
    for point in (target, *nodes):
        if point is not target and point["i"] == point["j"] == 0:
            continue
        distance = point.get("distance_to_lesion_mm")
        if distance is not None and distance <= 5.:
            label = "Target" if point is target else f"Grid node ({point['i']},{point['j']})"
            text = "inside lesion" if point["in_lesion"] else f"within 5 mm of lesion ({distance:.2f} mm)"
            warnings.append(f"{label} {text}.")
    return warnings
