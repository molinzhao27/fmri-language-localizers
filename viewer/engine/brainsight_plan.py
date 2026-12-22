#!/usr/bin/env python3
"""Prepare research drafts from native-space fMRIPrep and firstlevel outputs.

The Brainsight 2.5 writer takes native scanner RAS+ coordinates and a
1 mm working grid. Image-only bundles need no vendor installation.
"""

from collections import OrderedDict
from copy import copy
from dataclasses import dataclass
from functools import wraps
import argparse
import errno
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import unicodedata
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine
from scipy import ndimage as ndi

import brainsight_sources as src
from brainsight_catalog import THRESHOLD as DEFAULT_THRESHOLD
from brainsight_v20 import GRID_ATOL
from brainsight_trajectory import (
    DISK_WARNING, CorticalEnvelope, _compute_depth_mm, _wrap_degrees,
    axes_from_normal as trajectory_axes, brain_normal, curved_grid_nodes,
    optimize_trajectory, transport_frame,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DERIV = Path(os.environ.get("BRAINSIGHT_DERIVATIVES", ROOT.parent / "fmri/derivatives")).expanduser()
DEFAULT_MAP = "production/sprod_gt_evsem"
# The planning cutoff differs from the web viewer's resting-state display default.
DEFAULT_REST_THRESHOLD = .3
ANGLE_MODES = ("manual", "gyrus")
SITE_FIELDS = ("hemisphere", "vertex", "surface_vertex")
# Alignment is solved once at the centre. Contacts are measured separately at each node.
ANGLE_FIELDS = (
    "angle_mode", "coil_angle", "input_coil_angle", "gyrus_angle", "gyrus_coherence",
    "gyrus_trace", "gyrus_sign_score", "alignment_method", "alignment_status",
    "alignment_vertex", "alignment_hemisphere", "alignment_source",
)
CONTACT_FIELDS = (
    "trajectory_version", "contact_status", "angle_from_brain_deg", "tilt_deg",
    "min_skin_distance_mm", "disk_rise_mm",
)
POSE_FIELDS = (*ANGLE_FIELDS, *CONTACT_FIELDS, "trajectory_method", "scalp_ras", "depth_mm",
               "contact_warnings", "alignment_warnings")
# Shared order of the planning menu and the batch export catalog.
TASK_LABELS = {
    "production": "Production",
    "almsemanticvisual": "ALM Semantic",
    "almrhymevisual": "ALM Rhyme",
    "almsentencecompletion": "ALM Sentence Completion",
    "almwordgeneration": "ALM Word Generation",
    "readinglocalizer": "Reading",
    "auditorylocalizer": "Auditory",
    "syllableseq": "Syllable Seq",
    "syllablesequence": "Syllable Seq",
    "rest": "Rest FC",
}
LANDMARKS = ("Nasion", "Nose tip", "Left notch above tragus", "Right notch above tragus")
# FreeSurferColorLUT, aparc cortical labels. 1004/2004 are corpus callosum.
PARCELS = [
    "bankssts",
    "caudalanteriorcingulate",
    "caudalmiddlefrontal",
    "corpuscallosum",
    "cuneus",
    "entorhinal",
    "fusiform",
    "inferiorparietal",
    "inferiortemporal",
    "isthmuscingulate",
    "lateraloccipital",
    "lateralorbitofrontal",
    "lingual",
    "medialorbitofrontal",
    "middletemporal",
    "parahippocampal",
    "paracentral",
    "parsopercularis",
    "parsorbitalis",
    "parstriangularis",
    "pericalcarine",
    "postcentral",
    "posteriorcingulate",
    "precentral",
    "precuneus",
    "rostralanteriorcingulate",
    "rostralmiddlefrontal",
    "superiorfrontal",
    "superiorparietal",
    "superiortemporal",
    "supramarginal",
    "frontalpole",
    "temporalpole",
    "transversetemporal",
    "insula",
]
LABELS = {
    f"{h}-{name}": base + i
    for h, base in (("L", 1000), ("R", 2000))
    for i, name in enumerate(PARCELS, 1)
    if i != 4
}
NAMES = {v: k for k, v in LABELS.items()}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# Load a 3D NIfTI volume and verify native qform/sform agreement, mm units, and finite values.
def read_image(path, functional=False, allow_missing=False):
    img = nib.load(path)
    require(
        len(img.shape) == 3
        and np.isfinite(img.affine).all()
        and abs(np.linalg.det(img.affine[:3, :3])) > 1e-6,
        f"{path.name}: invalid volume or affine",
    )
    q, s = img.get_qform(coded=True), img.get_sform(coded=True)
    require(
        any(code for _, code in (q, s)) and all(code in (0, 1, 2) for _, code in (q, s)),
        f"{path.name}: missing native transform or template space",
    )
    if q[1] and s[1]:
        require(np.allclose(q[0], s[0], atol=1e-4, rtol=0), f"{path.name}: qform/sform conflict")
    # firstlevel's Nilearn maps inherit T1w mm but may lack a NIfTI units flag.
    units = img.header.get_xyzt_units()[0]
    require(units == "mm" or (functional and units == "unknown"), f"{path.name}: units {units}")
    a = img.get_fdata(dtype=np.float32)
    require(allow_missing or np.isfinite(a).all(), f"{path.name}: invalid intensities")
    return img, a


def same_grid(a, b):
    return a.shape == b.shape and np.allclose(a.affine, b.affine, atol=1e-4, rtol=0)


# Write a NIfTI-1 file with matching sform/qform and read it back to confirm exact storage.
def save_nii(path, data, ref):
    out = nib.Nifti1Image(data, ref.affine)
    out.header.set_xyzt_units("mm")
    for kind in ("sform", "qform"):
        getattr(out, "set_" + kind)(ref.affine, code=1)
    nib.save(out, path)
    check = nib.load(path)
    require(
        same_grid(ref, check)
        and np.allclose(check.get_sform(), check.get_qform(), rtol=0, atol=1e-4)
        and np.array_equal(np.asarray(check.dataobj), data),
        f"Write check failed for {path}",
    )


def _sanitize_name(name):
    text = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip()).strip("_-")[:80]


def finite_number(value):
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, bool) and np.isfinite(value))


def as_ras(ras):
    require(isinstance(ras, (list, tuple, np.ndarray)) and np.shape(ras) == (3,)
            and all(finite_number(x) for x in ras), "Invalid scanner RAS coordinate")
    return np.asarray(ras, dtype=float)


def validate_angle_mode(angle_mode):
    require(type(angle_mode) is str and angle_mode in ANGLE_MODES,
            "angle_mode must be 'manual' or 'gyrus'")


def same_coil_angle(angle, reference):
    """Compare signed or wrapped degrees without rounding the reviewed twist."""
    if not finite_number(angle) or not finite_number(reference):
        return False
    delta = math.remainder(float(angle) % 360. - float(reference) % 360., 360.)
    # Allow for one rounding step at a full turn on the inclusive boundary.
    return abs(delta) <= 1e-5 + math.ulp(360.)


def validate_grid(size, spacing, angle, curved=False, trajectory=False, *, angle_mode="manual"):
    validate_angle_mode(angle_mode)
    require(type(curved) is bool and type(trajectory) is bool, "curved and trajectory must be boolean")
    require(type(size) is int and size in (1, 3, 5) and finite_number(spacing) and 0 < spacing <= 30,
            "Use 1, 3 or 5 rows and spacing in (0, 30] mm")
    require(finite_number(angle), "Invalid grid angle")
    if angle_mode == "gyrus":
        require(trajectory, "angle_mode 'gyrus' requires trajectory=true")
        require(angle == 0., "Use angle 0 or omit angle for angle_mode 'gyrus'")
    require(size > 1 or trajectory or angle == 0, "A single marker has no orientation. Use angle 0 or add a grid.")


def validate_threshold(key, threshold):
    require(finite_number(threshold) and threshold > 0, "Use a positive display threshold")
    if key.startswith("rest/"):
        require(threshold <= 1.0, "Rest FC threshold must be in (0, 1]")


def planning_threshold(key, threshold=None):
    if threshold is None:
        return DEFAULT_REST_THRESHOLD if key.startswith("rest/") else DEFAULT_THRESHOLD
    validate_threshold(key, threshold)
    return float(threshold)


def ordered_task_keys(keys):
    order = {task: i for i, task in enumerate(TASK_LABELS)}

    def sort_key(key):
        task, contrast = key.split("/", 1)
        return order.get(task, len(order)), task, contrast

    return sorted(keys, key=sort_key)


def overlay_keys(study):
    """Only pooled task volumes and bilateral FC pairs can become live overlays."""
    return [*ordered_task_keys(study.maps), *("rest/" + seed for seed in sorted(study.rest_seeds))]


def _extra_maps(study, extra_overlays, include_all_overlays):
    """Validate every entry, keeping the first occurrence of each map key."""
    require(type(include_all_overlays) is bool, "include_all_overlays must be boolean")
    require(isinstance(extra_overlays, (list, tuple)), "extra_overlays must be a list of map keys or objects")
    if not extra_overlays and not include_all_overlays:
        return []
    available = {key: planning_threshold(key) for key in overlay_keys(study)}
    requested = {}
    for i, entry in enumerate(extra_overlays, 1):
        label = f"Extra overlay {i}"
        if isinstance(entry, dict):
            require(entry.keys() <= {"key", "threshold"}, f"{label}: expected only key and threshold")
            key, threshold = entry.get("key"), entry.get("threshold")
        else:
            key, threshold = entry, None
        require(isinstance(key, str) and key.strip(), f"{label}: expected a non-empty map key")
        require(key in available, f"{label}: unknown or unavailable map key {key!r} for sub-{study.subject}")
        try:
            requested.setdefault(key, planning_threshold(key, threshold))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"{label} ({key}): invalid threshold. {exc}") from exc
    # In all mode, explicit selections override cutoffs without reordering the catalog.
    keys = available if include_all_overlays else requested
    return [(key, requested.get(key, available[key]), key not in requested) for key in keys]


def axes_from_normal(normal, angle=0.0, *, coil_angle=None):
    """Legacy grid angle turns superiorly. Explicit coil_angle turns about outward Z."""
    if coil_angle is not None:
        require(angle == 0., "Specify only one angle")
        return trajectory_axes(normal, coil_angle)
    n = np.asarray(normal, dtype=float)
    require(n.shape == (3,) and np.isfinite(n).all() and np.linalg.norm(n) > 0, "Invalid normal")
    n = n / np.linalg.norm(n)
    x = np.array([0., -1., 0.]) + n[1] * n
    if np.linalg.norm(x) < 0.3:
        x = np.array([0., 0., 1.]) - n[2] * n
    x /= np.linalg.norm(x)
    tangent = np.cross(n, x)
    if tangent[2] < -1e-12:
        tangent = -tangent
    theta = np.deg2rad(float(angle))
    x = np.cos(theta) * x + np.sin(theta) * tangent
    return np.array([x, np.cross(n, x), n])


def plane(mask, point, coil_angle=0.0):
    """Local tangent of a blurred brain mask, for a flat review grid only."""
    require(np.isfinite(coil_angle), "Invalid grid angle")
    return axes_from_normal(brain_normal(mask, point), coil_angle)


def grid_frame(study, ijk, angle=0.0):
    return plane(study.brain, ijk, angle), "brain_mask_gradient_sigma9mm"


def plan_geometry(study, ras, size, spacing, coil_angle=0., curved=False, trajectory=False, *,
                  angle_mode="manual", site=None, region=None, preview=False):
    """Recompute geometry from anatomy for both the interactive pick and the draft."""
    validate_grid(size, spacing, coil_angle, curved, trajectory, angle_mode=angle_mode)
    curved = curved and size > 1
    pose = dict(curved=curved, trajectory=trajectory, trajectory_method="unoriented_marker",
                scalp_ras=None, depth_mm=None, angle_mode=angle_mode)
    if trajectory:
        try:
            pose.update(optimize_trajectory(study, ras, coil_angle, angle_mode=angle_mode,
                                            site=site, region=region))
        except ValueError as exc:
            # A missing brain gradient can still be previewed as a point. Surface
            # validation and stale-site errors must reach the caller unchanged.
            if size > 1 or not preview or not str(exc).startswith("No clear boundary"):
                raise
            pose.update(trajectory=False, axes=np.eye(3).tolist(), axes_method="unoriented_marker",
                        trajectory_method="unoriented_marker", angle_mode="manual",
                        geometry_fallback="No clear boundary for an automatic trajectory here; using point marker.")
        else:
            pose["axes_method"] = pose["trajectory_method"]
    elif size > 1 or preview:
        ijk = study.voxel(ras)
        try:
            axes, method = grid_frame(study, ijk, coil_angle)
        except ValueError:
            if size > 1:
                raise
            axes, method = np.eye(3), "unoriented_marker"
        else:
            if preview and not curved:
                pose["depth_mm"] = _compute_depth_mm(study, ijk, axes[2])
        pose.update(axes=axes.tolist(), axes_method=method)
    if size > 1 or pose["trajectory"]:
        pose["input_coil_angle"] = float(coil_angle)
        if not pose["trajectory"]:
            pose["coil_angle"] = float(coil_angle)
    if size > 1 and (curved or pose["trajectory"]):
        pose["nodes"] = curved_grid_nodes(study, ras, pose["axes"], size, spacing,
                                          curved=curved, trajectory=pose["trajectory"], center=pose)
    if study.lesion:
        pose.update(study.lesion.sample(ras, study.voxel(ras)))
        if size > 1:
            if "nodes" not in pose:
                flat = dict(ras=ras, size=size, spacing=spacing, axes=pose["axes"])
                pose["nodes"] = [dict(i=i, j=j, ras=point.tolist(), axes=pose["axes"],
                                      scalp_ras=None, depth_mm=pose["depth_mm"] if i == j == 0 else None,
                                      trajectory_method=pose["trajectory_method"])
                                 for i, j, point in grid_points(flat)]
            for node in pose["nodes"]:
                try:
                    voxel = study.voxel(node["ras"])
                except ValueError:
                    # Preserve out-of-volume preview diagnostics and draft rejection.
                    node.update(in_lesion=None, distance_to_lesion_mm=None)
                else:
                    node.update(study.lesion.sample(node["ras"], voxel))
    pose["warnings"] = geometry_warnings(pose, site=site)
    return pose


def geometry_warnings(pose, *, site=None):
    """Keep site, contact and alignment notices in order, including off-centre nodes."""
    warnings = list(site.get("warnings", ())) if site is not None else []
    if pose.get("geometry_fallback"):
        warnings.append(pose["geometry_fallback"])
    nodes = pose.get("nodes", [pose])
    raised = []
    for location in (pose, *pose.get("nodes", ())):
        # Keep the centre warning and each node's own record intact. Only
        # condense off-centre disk warnings in the combined review list.
        rise = location.get("disk_rise_mm")
        off_center = location.get("i") or location.get("j")
        for warning in location.get("contact_warnings", ()):
            if off_center and rise is not None and warning == DISK_WARNING.format(rise):
                raised.append(location)
            else:
                warnings.append(warning)
        if pose.get("angle_mode") == "gyrus":
            warnings.extend(location.get("alignment_warnings", ()))
    if raised:
        highest = max(raised, key=lambda node: node["disk_rise_mm"])
        index = (highest["i"], highest["j"])
        if len(raised) == 1:
            warnings.append(f"Grid node {index}. " + DISK_WARNING.format(highest["disk_rise_mm"]))
        else:
            warnings.append(f"Skin rises more than 2 mm above the 28 mm tangent disk at {len(raised)} "
                            f"off-centre grid nodes. Maximum rise {highest['disk_rise_mm']:.2f} mm "
                            f"at node {index}. Review coil access.")
    if pose["trajectory"]:
        missing = sum(node.get("scalp_ras") is None for node in nodes)
        if missing:
            warnings.append(f"Scalp contact unavailable at {missing} location(s). Review the brain-normal fallback.")
        steep = sum((node.get("angle_from_brain_deg") or 0.) > 30. for node in nodes)
        if steep:
            warnings.append(f"Steep scalp angle (>30°) at {steep} location(s) (possibly near ear/face). Verify coil access.")
    off_surface = sum(abs(node.get("envelope_residual_mm") or 0.) > 1.5 for node in nodes)
    if off_surface:
        warnings.append(f"Curved grid deviates >1.5 mm from cortical envelope at {off_surface} node(s).")
    if "in_lesion" in pose:
        from brainsight_lesion import proximity_warnings
        warnings.extend(proximity_warnings(pose, pose.get("nodes", [])))
    return list(dict.fromkeys(warnings))


def has_lesion_proximity(pose):
    """True when the target or any grid node lies inside or within 5 mm of the lesion."""
    for point in (pose, *pose.get("nodes", ())):
        if point is not pose and point.get("i") == 0 and point.get("j") == 0:
            continue
        if point.get("in_lesion") is True:
            return True
        distance = point.get("distance_to_lesion_mm")
        if distance is not None and distance <= 5.0:
            return True
    return False


def grid_points(grid):
    if "nodes" in grid:
        for node in grid["nodes"]:
            yield node["i"], node["j"], np.asarray(node["ras"])
        return
    r = grid["size"] // 2
    x, y, _ = np.array(grid["axes"])
    for j in range(-r, r + 1):
        for i in range(-r, r + 1):
            yield i, j, np.array(grid["ras"]) + grid["spacing"] * (i * x + j * y)


@dataclass(frozen=True)
class Volume:
    key: str
    data: np.ndarray
    runs: tuple
    files: tuple
    hashes: dict
    info: dict
    maximum: float


def cached(cache, key, limit, make):
    if key not in cache:
        value = make()
        if len(cache) >= limit:
            cache.popitem(last=False)
        cache[key] = value
    cache.move_to_end(key)
    return cache[key]


class Study:
    """Native scanner coordinates with a shared, 1 mm RAS+ analysis and export grid."""

    # Resolve native T1w and brain mask, resampling oblique or non-1 mm scans onto a 1 mm RAS+ grid.
    def __init__(self, subject, deriv=DEFAULT_DERIV, anat_session=None, *, anatomy_only=False):
        self.subject = subject.removeprefix("sub-")
        require(re.fullmatch("[A-Za-z0-9]+", self.subject), "Invalid participant label")
        self.deriv = src.resolve_derivatives(deriv)
        if anat_session is not None:
            require(re.fullmatch(r"ses-[A-Za-z0-9]+", anat_session), "Use ses-XX")
        options = src.find_t1_files(self.deriv, self.subject, anat_session)
        require(len(options) == 1, f"Found {len(options)} native T1s for sub-{self.subject}. "
                "Supply matching fMRIPrep anatomy or select --anat-session.")
        t1 = options[0]
        self.anat_session = src.extract_session(t1)
        meta = t1.with_name(t1.name[:-7] + ".json")
        require(meta.is_file(), "Need a full-head fMRIPrep T1 with SkullStripped=false")
        self.inputs = [t1, meta]
        self._digests = {}
        self._input_stamps = {}
        self.refhash = self.hashes(self.inputs)[self.source_key(t1)]
        require(json.loads(meta.read_text()).get("SkullStripped") is False,
                "Need a full-head fMRIPrep T1 with SkullStripped=false")
        original, data = read_image(t1)
        require(original.header["sform_code"] == 1, "Need a native scanner T1 sform")
        self.source_affine = original.affine.copy()
        self.source_shape = original.shape
        self.source_inverse = np.linalg.inv(self.source_affine)
        self.source_scale = 1. / np.linalg.norm(self.source_inverse[:3, :3], axis=1)
        self.resampled = not np.allclose(original.affine[:3, :3], np.eye(3), atol=GRID_ATOL, rtol=0)
        if self.resampled:
            # Bounding box of *voxel centres*. Use the same grid for viewing, labels and export.
            from nibabel.spaces import vox2out_vox
            shape, affine = vox2out_vox((original.shape, original.affine), (1., 1., 1.))
            require(np.prod(shape) < 256_000_000, "Implausible resampled scanner grid")
            affine = affine.astype(np.float32).astype(float)
            transform = self.source_inverse @ affine
            self.t1 = ndi.affine_transform(data, transform, output_shape=shape, order=1)
            self.ref = nib.Nifti1Image(self.t1, affine)
            self.ref.header.set_xyzt_units("mm")
            self.ref.set_sform(affine, 1)
            self.ref.set_qform(affine, 1)
        else:
            self.ref, self.t1 = original, data
        self.inv_affine = np.linalg.inv(self.ref.affine)
        mask_path = t1.with_name(t1.name.replace("preproc_T1w", "brain_mask"))
        self.brain = np.ascontiguousarray(self._aligned_labels(mask_path) > 0)
        require(self.brain.any(), "Empty brain mask")
        self.inputs.append(mask_path)
        self.source_cuts = ()
        if self.resampled:
            # Padding and oblique crop faces are invisible in the axis-aligned bounding box.
            from brainsight_skin import padding_planes
            self.source_cuts = padding_planes(data, .15 * float(np.median(self.t1[self.brain])))
        self.head_inputs_hash = self.hashes(self.inputs)
        from brainsight_lesion import load_lesion
        self.lesion = load_lesion(self)
        self.inputs_hash = self.hashes(self.inputs)
        self._head = None
        self._geometry_cache = {}
        self.has_atlas = False
        self.anatomy_only = True
        if not anatomy_only:
            self.load_cortex()

    def _aligned_labels(self, path, *, atlas=False):
        self.hashes([path])
        image, data = read_image(path)
        require(image.shape == self.source_shape and
                np.allclose(image.affine, self.source_affine, atol=1e-4, rtol=0),
                f"{path.name}: T1 grid mismatch")
        if atlas:
            require(np.array_equal(data, data.round()), "Interpolated atlas")
        if self.resampled:
            transform = self.source_inverse @ self.ref.affine
            return ndi.affine_transform(data, transform, output_shape=self.ref.shape, order=0)
        return data

    def load_cortex(self):
        """Upgrade an anatomy-only worker in place, retaining its skin and landmark work."""
        if not self.anatomy_only:
            return
        t1 = self.inputs[0]
        path = t1.with_name(t1.name.replace("preproc_T1w", "aparcaseg_dseg"))
        self.has_atlas = path.is_file()
        if self.has_atlas:
            self.labels = self._aligned_labels(path, atlas=True).astype(np.int32)
            self.inputs.append(path)
        else:
            self.labels = np.zeros(self.ref.shape, np.int16)
        lh = (self.labels >= 1001) & (self.labels <= 1035) & (self.labels != 1004)
        rh = (self.labels >= 2001) & (self.labels <= 2035) & (self.labels != 2004)
        self.cortex = lh | rh
        if self.has_atlas:
            require(lh.any() and rh.any() and ndi.center_of_mass(lh)[0] < ndi.center_of_mass(rh)[0],
                    "Missing or reversed cortical labels")
            require(self.brain[self.cortex].mean() > 0.95, "Cortex and brain mask disagree")
        present = set(np.unique(self.labels[self.cortex]))
        self.parcels = [k for k, v in LABELS.items() if v in present]
        self.task_versions = src.find_task_versions(self.deriv, self.subject)
        self.maps, self.surface_maps, self.models = src.select_task_maps(self.task_versions)
        self.rest_seeds = src.find_rest_seeds(self.deriv, self.subject)
        self.inputs_hash = self.hashes(self.inputs)
        self.volumes, self.overlays = OrderedDict(), OrderedDict()
        self.hemispheres = {}
        self._seed_masks = {}
        self._mesh_files = {}
        self.key = None
        self.anatomy_only = False

    def source_key(self, path):
        try:
            return path.relative_to(self.deriv).as_posix()
        except ValueError:
            return "freesurfer/" + "/".join(path.parts[-3:])

    def hashes(self, paths):
        for p in paths:
            if p not in self._digests:
                self._input_stamps.update(src.fingerprint([p]))
                self._digests[p] = sha(p)
        return {self.source_key(p): self._digests[p] for p in paths}

    @property
    def head(self):
        if self._head is None:
            from brainsight_head import Head
            self._head = Head(self)
        return self._head

    @property
    def cortical_envelope(self):
        # for_map makes shallow copies, sharing this anatomy-only cache.
        if "cortex" not in self._geometry_cache:
            self._geometry_cache["cortex"] = CorticalEnvelope(self)
        return self._geometry_cache["cortex"]

    def volume(self, key):
        require(self.has_atlas, "Cortical targeting requires the native aparcaseg atlas")
        return cached(self.volumes, key, 3, lambda: self._read_volume(key))

    # Resample a pooled task z-map onto the T1 grid and keep per-run transforms for evidence lookups.
    def _read_volume(self, key):
        if key.startswith("rest/"):
            from brainsight_cortex import rest_volume
            return rest_volume(self, self.deriv, key.split("/", 1)[1])
        require(key in self.maps, f"No matching native volume for {key}" if key in self.surface_maps
                else f"Unknown pooled map {key}")
        p = self.maps[key]
        files = [p, *src.run_files(p)]
        hashes = self.hashes(files)
        source, data = read_image(p, True)
        to_t1 = self.inv_affine @ source.affine
        vox = np.argwhere(data != 0)
        require(len(vox) > 100, "Empty map")
        overlap = ndi.map_coordinates(
            self.brain.view(np.uint8), apply_affine(to_t1, vox).T, order=0
        ).mean()
        require(overlap > 0.80, f"Only {overlap:.1%} of nonzero map voxels inside T1 brain mask")
        z = ndi.affine_transform(data, np.linalg.inv(to_t1), output_shape=self.ref.shape, order=1)
        require(np.count_nonzero(z[self.cortex]) > 0.65 * self.cortex.sum(), "Low cortical coverage")
        runs = []
        for run in files[1:]:
            img, values = read_image(run, True, allow_missing=True)
            values.flags.writeable = False
            runs.append((run, np.linalg.inv(img.affine) @ self.ref.affine, values))
        z.flags.writeable = False
        info = {
            "key": key, "model": self.models[key], "source": self.source_key(p),
            "map_kind": "task", "unit": "z", "source_shape": source.shape,
            "source_affine": source.affine.tolist(), "source_units": source.header.get_xyzt_units()[0],
            "nonzero_inside_brain": float(overlap),
        }
        return Volume(key, z, tuple(runs), tuple(files), hashes, info, float(z.max()))

    def select(self, key):
        """Compatibility for the batch and Tk planners. Worker requests use for_map."""
        volume = self.volume(key)
        self.key, self.z, self.runs = key, volume.data, volume.runs
        self.map_hash, self.map_info = volume.hashes, volume.info
        self.map_files, self.maximum = volume.files, volume.maximum

    def for_map(self, key):
        view = copy(self)
        view._head = self.head
        view.select(key)
        return view

    # Find connected suprathreshold clusters inside one aparc parcel, largest first.
    def components(self, region, threshold):
        require(region in self.parcels, "Unknown cortical parcel")
        validate_threshold(self.key, threshold)
        vox = np.argwhere(self.labels == LABELS[region])
        start = vox.min(0)
        crop = tuple(slice(a, b + 1) for a, b in zip(start, vox.max(0)))
        z = self.z[crop]
        ids, n = ndi.label((self.labels[crop] == LABELS[region]) & (z >= np.float64(threshold)))
        if not n:
            return []
        sizes = np.bincount(ids.ravel())
        peaks = ndi.maximum_position(z, ids, np.arange(1, n + 1))
        return [
            (int(sizes[i]), (start + peaks[i - 1]).tolist())
            for i in sorted(range(1, n + 1), key=lambda i: -sizes[i])
        ]

    def evidence(self, ijk):
        result = {}
        for path, transform, data in self.runs:
            value = float(ndi.map_coordinates(data, apply_affine(transform, ijk)[:, None],
                                              order=1, cval=np.nan)[0])
            result[path.name] = value if np.isfinite(value) else None
        return result

    def ras(self, ijk):
        return apply_affine(self.ref.affine, ijk).tolist()

    def source_margin_mm(self, ras, *, padding=False):
        """Signed physical distance to the nearest acquired face, also for oblique data."""
        p = apply_affine(self.source_inverse, ras)
        d = np.minimum(p, np.asarray(self.source_shape) - 1 - p) * self.source_scale
        margin = np.min(d, axis=-1)
        if padding:
            for axis, side, edge in self.source_cuts:
                margin = np.minimum(margin, side * (edge - p[..., axis]) * self.source_scale[axis])
        return margin

    def voxel(self, ras):
        point = as_ras(ras)
        p = apply_affine(self.inv_affine, point)
        require(np.all(p >= -1e-6) and np.all(p <= np.array(self.ref.shape) - 1 + 1e-6),
                "Point is outside the T1")
        if self.resampled:
            require(self.source_margin_mm(point) >= -GRID_ATOL, "Point is outside the source T1")
        return tuple(int(v) for v in np.rint(p))

    # Validate a candidate site and assemble its geometry, metadata, and run evidence.
    def draft(self, region, threshold, point=None, spacing=10.0, size=3, coil_angle=0.0,
              allow_below_threshold=False, name=None, site=None, *, curved=False, trajectory=False,
              angle_mode="manual", allow_lesion_proximity=False):
        validate_grid(size, spacing, coil_angle, curved, trajectory, angle_mode=angle_mode)
        validate_threshold(self.key, threshold)
        require(type(allow_below_threshold) is bool, "allow_below_threshold must be a boolean")
        require(type(allow_lesion_proximity) is bool, "allow_lesion_proximity must be a boolean")
        auto = point is None
        rest = self.key.startswith("rest/")
        if auto:
            require(region != "custom", "Custom region requires an explicit point")
            if rest:
                from brainsight_cortex import locate
                site = locate(self, self.key, threshold, peak=region)
                point = site["ijk"]
            else:
                point = self.peak(region, threshold, allow_below_threshold)
        require(len(point) == 3 and all(isinstance(v, (int, np.integer)) and not isinstance(v, bool)
                and 0 <= v < d for v, d in zip(point, self.ref.shape)), "Invalid voxel")
        ijk = tuple(int(v) for v in point)
        if region == "custom":
            sl = tuple(slice(max(0, c - 2), c + 3) for c in ijk)
            require(bool(self.brain[sl].any()), "Custom target must be on or adjacent to cortex")
        else:
            require(region in self.parcels and self.labels[ijk] == LABELS[region],
                    "Click inside the selected parcel")
        value = float(self.z[ijk])
        if rest and site is None:
            from brainsight_cortex import locate
            site = locate(self, self.key, threshold, ras=self.ras(ijk))
        if site is not None:
            require(tuple(site["ijk"]) == ijk, "Selection and voxel disagree")
            value = site["value"]
        if not allow_below_threshold:
            require(value >= threshold and float(self.z[ijk]) >= threshold
                    and (region != "custom" or self.cortex[ijk]), "Click within the highlighted functional ROI")
        item = {
            "map_hash": self.map_hash, "map_kind": self.map_info["map_kind"], "unit": self.map_info["unit"],
            "model": self.map_info["model"], "t1_sha256": self.refhash,
            "region": region, "ras": self.ras(ijk), "key": self.key, "threshold": threshold,
            "selection": ("region vertex peak" if rest else "largest component peak") if auto else "reviewer point",
            "z": None if rest else value, "value": value, "volume_value": float(self.z[ijk]),
            "run_z": self.evidence(ijk), "size": size, "spacing": spacing,
            "name": _sanitize_name(name) or region,
        }
        if rest:
            item.update(r=value, projection=self.map_info["method"])
        # Batch task peaks have no display site. Even manual trajectories can
        # report an advisory gyrus fit from the native surfaces and cortex mask.
        if site is not None or trajectory:
            from brainsight_cortex import display_files
            item["display_hash"] = self.hashes(display_files(self, self.key))
        if site is not None:
            for field in (*SITE_FIELDS, "surface_value", "snap_mm", "in_seed",
                          "threshold_disagreement", "surface_label", "volume_label"):
                item[field] = site[field]
        if allow_below_threshold:
            item["allow_below_threshold"] = True
        if allow_lesion_proximity:
            item["allow_lesion_proximity"] = True
        item.update(plan_geometry(self, item["ras"], size, spacing, coil_angle, curved, trajectory,
                                  angle_mode=angle_mode, site=site, region=region))
        if size > 1:
            for i, j, pt in grid_points(item):
                try:
                    self.voxel(pt)
                except ValueError as exc:
                    raise ValueError(f"{item['name']}: grid node ({i},{j}) RAS {pt.round(3).tolist()} "
                                     "is outside the T1") from exc
        if self.lesion and has_lesion_proximity(item) and not allow_lesion_proximity:
            raise ValueError(
                f"Target '{item['name']}' is inside or within 5 mm of the lesion; "
                "confirm lesion override before exporting."
            )
        return item

    def peak(self, region, threshold, allow_below=True):
        components = self.components(region, threshold)
        if components:
            return components[0][1]
        require(allow_below, f"No component in {region} at z ≥ {threshold:g}")
        vox = np.argwhere(self.labels == LABELS[region])
        require(len(vox), f"No voxels in {region}")
        return vox[int(np.argmax(self.z[tuple(vox.T)]))].tolist()


def grid_samples(study, item):
    """Shared exact-node readout and nearest-voxel membership for preview, QC and TSV."""
    rest = study.key.startswith("rest/")
    if rest:
        from brainsight_cortex import hemisphere, overlay
        h = item["hemisphere"]
        mesh = hemisphere(study, h)
        values = overlay(study, study.key)[0 if h == "L" else 1]
    threshold = item["threshold"]
    for k, (i, j, point) in enumerate(grid_points(item)):
        entry = {"i": i, "j": j, "ras": point.tolist(), "region": "-", "z": 0., "value": 0.,
                 "unit": study.map_info["unit"], "in_roi": False, "in_volume": False,
                 "volume_value": None, "volume_in_roi": False}
        if "nodes" in item:
            entry.update(item["nodes"][k])
        else:
            entry.update(axes=item["axes"], scalp_ras=None, depth_mm=None,
                         trajectory_method=item.get("trajectory_method", "unoriented_marker"))
        if i == j == 0:
            entry.update({k: item[k] for k in POSE_FIELDS if k in item})
        if item.get("trajectory"):
            # Transport preserves the centre's orientation along the surface,
            # but the local zero-angle reference changes with the node normal.
            _, y, z = np.asarray(entry["axes"])
            x0, y0, _ = trajectory_axes(z)
            entry["local_coil_angle"] = (item["coil_angle"] if i == j == 0 else
                                         _wrap_degrees(np.degrees(np.arctan2(-y @ x0, y @ y0))))
        try:
            v = study.voxel(point)
        except ValueError:
            yield entry
            continue
        if study.lesion and "in_lesion" not in entry:
            entry.update(study.lesion.sample(point, v))
        label = NAMES.get(int(study.labels[v]), "-")
        in_parcel = label == item["region"] or (item["region"] == "custom" and bool(study.cortex[v]))
        volume_value = float(study.z[v])
        if rest:
            # Report the surface readout separately from the 3 mm ribbon projection.
            # At the centre preserve the actual click even if the closest vertex differs.
            if (i, j) == (0, 0):
                idx = item["surface_vertex"]
                distance = np.linalg.norm(point - mesh.mid[idx])
            else:
                distance, idx = mesh.tree.query(point)
            entry.update(surface_vertex=int(idx), surface_distance_mm=float(distance))
            value = float(values[idx]) if np.isfinite(values[idx]) else 0.
            member = in_parcel and value >= threshold
        else:
            value = float(ndi.map_coordinates(study.z, apply_affine(study.inv_affine, point)[:, None],
                                              order=1, mode="nearest")[0])
            member = in_parcel and volume_value >= threshold
        entry.update(region=label, z=value, value=value, in_roi=bool(member), in_volume=True,
                     volume_value=volume_value, volume_in_roi=bool(in_parcel and volume_value >= threshold))
        yield entry


def check_landmarks(study, landmarks):
    """Check coordinate geometry. The export boundary additionally requires explicit verification."""
    from brainsight_head import validate_landmarks
    report = validate_landmarks(study, landmarks)
    require(not report["errors"] and (not landmarks or report["complete"]),
            "Mark all four landmarks or leave them for the navigator. " +
            " ".join(report["errors"] + [f"missing={report['missing']} unexpected={report['unexpected']}"]))


# Bundle Relink.command for native drafts, enforce private permissions, and write SHA256SUMS.
def write_checksums(folder):
    folder = Path(folder)
    folder.chmod(0o700)
    if (folder / "DRAFT.bsproj").is_file():
        relink = folder / "Relink.command"
        shutil.copy2(Path(__file__).with_name("Relink.command"), relink)
        relink.chmod(0o700)
    files = sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.name != "SHA256SUMS" and not p.name.startswith(".")
    )
    for p in files:
        p.chmod(0o700 if p.name == "Relink.command" else 0o600)
    checksums = folder / "SHA256SUMS"
    checksums.write_text("".join(f"{sha(p)}  {p.name}\n" for p in files))
    checksums.chmod(0o600)


def _remove_own_archive(path, created):
    """A competing writer may have replaced the path since our exclusive create."""
    try:
        if os.path.samestat(created, path.lstat()):
            path.unlink()
    except FileNotFoundError:
        pass


def _publish_exclusive(src: Path, dst: Path) -> os.stat_result:
    """Publish without overwriting dst and return the identity of the file we created."""
    source = src.stat()
    try:
        os.link(src, dst)
        return source
    except OSError as exc:
        if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM, errno.EXDEV, errno.EMLINK):
            raise
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(dst, flags, 0o600)
    created = os.fstat(fd)
    try:
        with os.fdopen(fd, "wb") as out, open(src, "rb") as inp:
            shutil.copyfileobj(inp, out)
            out.flush()
            os.fsync(out.fileno())
    except BaseException:
        _remove_own_archive(dst, created)
        raise
    return created


def package(folder):
    """Publish only checked files, with one enclosing directory for the navigator."""
    dest = folder.parent / (folder.name + ".zip")
    names = ["SHA256SUMS"]
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(Path(name).name == name and not (folder / name).is_symlink(), "Invalid bundle path")
        require(sha(folder / name) == digest, f"{name} has changed")
        names.append(name)
    published = None
    try:
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            archive = Path(tmp) / "transfer.zip"
            with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
                for name in names:
                    z.write(folder / name, folder.name + "/" + name)
            archive.chmod(0o600)
            with zipfile.ZipFile(archive) as z:
                require(z.testzip() is None, "Transfer archive failed its integrity check")
            published = _publish_exclusive(archive, dest)
        require(os.path.samestat(published, dest.lstat()), "Transfer archive was replaced")
    except BaseException:
        if published is not None:
            _remove_own_archive(dest, published)
        raise
    return dest


def _legacy_native_argument(function):
    """The Tk picker and older Python callers still pass native as a fifth positional argument."""
    @wraps(function)
    def compatible(study, items, landmarks, out, native=True, **options):
        return function(study, items, landmarks, out, native=native, **options)
    return compatible


@_legacy_native_argument
def export(study, items, landmarks, out, *, native=True, extra_overlays=(), include_all_overlays=False):
    """Validate inputs and publish a checked draft and transfer archive."""
    require(items, "Choose a cortical region and add a candidate first")
    extras = _extra_maps(study, extra_overlays, include_all_overlays)
    if landmarks:
        from brainsight_head import validate_landmarks
        report = validate_landmarks(study, landmarks)
        require(report["can_export"], " ".join(report["errors"] + report["warnings"]) or
                "Verify all four landmarks or omit them.")
        landmarks = report["landmarks"]
    else:
        landmarks = []
    out = Path(out).expanduser().absolute()
    require(not out.is_symlink() and not out.exists(), "Choose a new output directory. Existing drafts are never overwritten.")
    out = out.resolve()
    dest = out.with_name(out.name + ".zip")
    require(not dest.is_symlink() and not dest.exists(), "Transfer archive already exists")
    out.mkdir(mode=0o700, parents=True)
    out.chmod(0o700)
    try:
        meshes = _write(study, items, landmarks, out, native, extras=extras)
        if native:
            from brainsight_v20 import build
            build(out, meshes=meshes)
            require((out / "DRAFT.bsproj").is_file(), "Native writer did not produce DRAFT.bsproj")
        write_checksums(out)
        package(out)
        require(dest.is_file(), "Transfer archive was not created")
    except BaseException:
        # Only package() knows whether this export actually published the ZIP.
        shutil.rmtree(out)
        raise
    return out


# Write NIfTI volumes, QC images, grid.tsv, plan.json, and READ-ME.txt into the new draft folder.
def _write(study, items, landmarks, out, native=False, *, extras=()):
    from brainsight_picker import grid_png, review_png, landmark_png
    sub = "sub-" + study.subject
    anatomy = sub + "_T1w.nii"
    save_nii(out / anatomy, study.t1, study.ref)
    landmark_warnings = [f"{l['name']}: {w}" for l in landmarks for w in l.get("warnings", ())]
    extended = any(item.get("trajectory") or item.get("curved") for item in items)
    if extended:
        review = ("Auto-oriented scalp-normal trajectories and curved grids are research drafts.\n"
                  "A brain_normal fallback has no measured scalp contact. Verify each coil pose,\n"
                  "twist and accessibility in Brainsight 2.5 before stimulation.\n"
                  "No stimulation parameters are supplied.")
    else:
        review = "No coil position, orientation, stimulation parameters, or causal conclusion is supplied."
    plan = {
        "subject": study.subject, "anat_session": study.anat_session, "anatomy": anatomy,
        "overlays": [], "targets": [], "grids": [], "landmarks": landmarks,
        "warnings": landmark_warnings, "reconstructions": [],
        "status": ("RESEARCH DRAFT. Requires independent review. No registration. " + review if extended
                   else "RESEARCH DRAFT. Requires independent review. No coil poses or registration."),
        "frame": "native NIfTI scanner RAS+ mm", "affine": study.ref.affine.tolist(),
        "source_affine": study.source_affine.tolist(), "source_shape": study.source_shape,
        "resampled": study.resampled, "t1_sha256": study.refhash, "maps": [], "selection": [],
    }
    sources = set(study.inputs)
    expected = study.inputs_hash.copy()
    for i, landmark in enumerate(landmarks, 1):
        landmark_png(study, landmark, out / f"landmark_{i:02d}.png")

    def overlay(name, array, kind, lo, hi):
        file = sub + "_" + name + ".nii"
        save_nii(out / file, array, study.ref)
        plan["overlays"].append({"file": file, "name": name, "kind": kind, "min": lo, "max": hi})

    def track_inputs(view, item=None):
        sources.update(view.map_files)
        expected.update(view.map_hash)
        if view.map_info["map_kind"] == "rest" or (
                item is not None and ("display_hash" in item or item.get("trajectory"))):
            from brainsight_cortex import display_files
            files = display_files(view, view.key)
            display_hash = view.hashes(files)
            if item is not None:
                require(item.get("display_hash") == display_hash, "Stale surface inputs")
            sources.update(files)
            expected.update(display_hash)

    def write_map(view, name, threshold, *, extra=False):
        record = {**view.map_info, "threshold": threshold}
        if extra:
            record["extra"] = True
        unit = record["unit"]
        if view.maximum < threshold:
            # Preserve the source values without letting the navigator clamp
            # the cutoff and display subthreshold voxels.
            record["review_file"] = f"{sub}_{name}.nii"
            save_nii(out / record["review_file"], view.z, study.ref)
            plan["warnings"].append(
                f"{view.key}: no voxels reach {unit} ≥ {threshold:g}. "
                f"Saved {record['review_file']} for review without a live overlay.")
        else:
            # Moving down one float64 step at the peak cannot include another float32 voxel.
            low = threshold if threshold < view.maximum else float(np.nextafter(view.maximum, 0.))
            overlay(name, view.z, unit, low, view.maximum)
        plan["maps"].append(record)

    atlas = np.zeros(study.labels.shape, np.uint8)
    lines = ["index\tFreeSurfer_ID\tparcel"]
    lut = np.zeros(2036, np.uint8)
    for i, region in enumerate(study.parcels, 1):
        lut[LABELS[region]] = i
        lines.append(f"{i}\t{LABELS[region]}\t{region}")
    atlas[study.cortex] = lut[study.labels[study.cortex]]
    (out / "atlas.tsv").write_text("\n".join(lines) + "\n")
    overlay("aparc", atlas, "atlas", .5, len(study.parcels))
    nodes = ["grid\tcolumn\trow\tR_mm\tA_mm\tS_mm\taparc\tz\tin_functional_ROI\tbrainsight_node"
             "\tunit\tvalue\tvolume_value\tvolume_in_ROI"]
    if extended:
        nodes[0] += "\tscalp_R_mm\tscalp_A_mm\tscalp_S_mm\tdepth_mm\ttraj_Zx\ttraj_Zy\ttraj_Zz\tenvelope_residual_mm"
        nodes[0] += "\t" + "\t".join((*ANGLE_FIELDS, "local_coil_angle", *CONTACT_FIELDS,
                                      "traj_Yx", "traj_Yy", "traj_Yz"))
    if study.lesion:
        lesion = study.lesion
        filename = "lesion_mask.nii.gz"
        save_nii(out / filename, lesion.mask, study.ref)
        plan["overlays"].append(dict(file=filename, name="lesion_mask", kind="roi", min=0, max=1))
        plan["lesion"] = dict(lesion.info, mask_path=study.source_key(lesion.paths["mask"]),
                              file=filename, warnings=lesion.warnings.copy())
        plan["warnings"].extend(lesion.warnings)
        nodes[0] += "\tin_lesion\tdistance_to_lesion_mm"
    done = set()
    custom_rois = {}

    def write_target(n, item):
        key, threshold, region = item["key"], item["threshold"], item["region"]
        view = study.for_map(key)
        p = view.voxel(item["ras"])
        require(item["map_hash"] == view.map_hash and item["t1_sha256"] == study.refhash,
                "Stale map or T1. Reload.")
        rest = view.map_info["map_kind"] == "rest"
        require(item["map_kind"] == view.map_info["map_kind"], "Inconsistent map type")
        if region == "custom":
            sl = tuple(slice(max(0, c - 2), c + 3) for c in p)
            region_ok = bool(study.brain[sl].any())
        else:
            region_ok = region in LABELS and study.labels[p] == LABELS[region]
        require(np.allclose(study.ras(p), item["ras"], rtol=0, atol=1e-5) and region_ok
                and np.isclose(view.z[p], item["volume_value"]), "Stale selection")
        validate_threshold(key, threshold)
        curved, trajectory = item.get("curved", False), item.get("trajectory", False)
        angle_mode = item.get("angle_mode", "manual")
        site = None
        if trajectory and any(k in item for k in SITE_FIELDS):
            from brainsight_cortex import locate
            # Reuse the explicit click (including vertex zero). For a slice
            # pick the freshly located nearest vertex must still be the same.
            require(all(k in item for k in SITE_FIELDS), "Incomplete surface selection")
            site = locate(view, key, threshold, ras=item["ras"], region=region,
                          h=item["hemisphere"], vertex=item["vertex"])
            require(tuple(site["ijk"]) == p and all(site[k] == item[k] for k in SITE_FIELDS),
                    "Stale surface selection")
        input_angle = item.get("input_coil_angle", 0. if angle_mode == "gyrus" else item.get("coil_angle", 0.))
        expected_pose = plan_geometry(view, item["ras"], item["size"], item["spacing"],
                                      input_angle, curved, trajectory, angle_mode=angle_mode,
                                      site=site, region=region)
        if "axes" in expected_pose:
            require(same_coil_angle(item.get("coil_angle"), expected_pose["coil_angle"]),
                    "Stale coil_angle. Review the orientation again.")
            require(np.shape(item.get("axes")) == (3, 3)
                    and np.allclose(item["axes"], expected_pose["axes"], rtol=0, atol=1e-6)
                    and item.get("axes_method") == expected_pose["axes_method"], "Stale grid axes")
        else:
            require("axes" not in item and "coil_angle" not in item, "Unexpected orientation on a single marker")
        require(item.get("nodes") == expected_pose.get("nodes"), "Stale grid nodes")
        if trajectory:
            require(all(item.get(k) == expected_pose.get(k) for k in POSE_FIELDS if k != "coil_angle"),
                    "Stale trajectory")
        if study.lesion:
            for field in ("in_lesion", "distance_to_lesion_mm"):
                require(item.get(field) == expected_pose[field], "Stale lesion evaluation")
        # Publish the fresh authoritative recomputation even when the reviewed angle was
        # equivalent modulo a full turn or the input axes agreed within tolerance.
        warnings = list(dict.fromkeys([*item.get("warnings", ()), *expected_pose["warnings"]]))
        item = {**item, **expected_pose, "warnings": warnings}
        plan["selection"].append(item)
        require(item.get("allow_below_threshold") is True or
                (study.cortex[p] and float(view.z[p]) >= threshold and item["value"] >= threshold),
                "Click within the highlighted functional ROI")
        if study.lesion:
            if "allow_lesion_proximity" in item:
                require(type(item["allow_lesion_proximity"]) is bool,
                        "allow_lesion_proximity must be a boolean")
            if has_lesion_proximity(expected_pose) and item.get("allow_lesion_proximity") is not True:
                target_name = item.get("name") or region
                raise ValueError(
                    f"Target '{target_name}' is inside or within 5 mm of the lesion; "
                    "confirm lesion override before exporting."
                )
        track_inputs(view, item)
        if rest:
            from brainsight_cortex import overlay as surface_values
            vals = surface_values(view, key)[0 if item["hemisphere"] == "L" else 1]
            require(item["z"] is None and np.isclose(vals[item["surface_vertex"]], item["value"]),
                    "Stale rest FC vertex")
        else:
            require(np.isclose(view.z[p], item["z"]) and np.isclose(item["z"], item["value"]),
                    "Stale task value")
        ident = f"{n:02d}_" + (_sanitize_name(item.get("name")) or region)
        review_png(view, item, out / f"review_{ident}.png")
        if (key, threshold) not in done:
            write_map(view, f"{n:02d}_" + _sanitize_name(key), threshold)
            done.add((key, threshold))
        if region == "custom" and (key, threshold) in custom_rois:
            roi_name = custom_rois[key, threshold]
        else:
            mask = study.cortex if region == "custom" else study.labels == LABELS[region]
            roi = mask & (view.z >= np.float64(threshold))
            roi_name = "ROI_" + ident
            if region == "custom":
                roi_name = f"ROI_{n:02d}_all_cortex"
                custom_rois[key, threshold] = roi_name
            if not roi.any():
                plan["warnings"].append(f"Target {n} ({ident}): empty ROI at {item['unit']} ≥ {threshold:g}.")
            overlay(roi_name, roi.astype(np.uint8), "roi", 0, 1)
        plan["warnings"].extend(f"Target {n} ({ident}): {w}" for w in item.get("warnings", []))
        annotation = "trajectory" if trajectory else "marker"
        metadata = {k: item[k] for k in (POSE_FIELDS if trajectory else ANGLE_FIELDS) if k in item}
        if site is not None:
            metadata.update({k: site[k] for k in SITE_FIELDS})
        target = dict(name="DRAFT_" + ident, ras=item["ras"], roi=roi_name, annotation_type=annotation)
        target.update(metadata)
        if study.lesion:
            from brainsight_lesion import proximity_warnings
            for field in ("in_lesion", "distance_to_lesion_mm"):
                target[field] = expected_pose[field]
            plan["lesion"]["warnings"].extend(f"{ident}: {w}" for w in
                                               proximity_warnings(item, item.get("nodes", [])))
        if trajectory:
            target["axes"] = item["axes"]
        plan["targets"].append(target)
        if item["size"] > 1:
            grid = {k: item[k] for k in ("size", "spacing", "axes", "ras", "axes_method")}
            grid.update(name="GRID_" + ident, annotation_type=annotation, curved=curved)
            grid.update(metadata)
            if "nodes" in item:
                grid["nodes"] = item["nodes"]
            plan["grids"].append(grid)
            radius = grid["size"] // 2
            samples = list(grid_samples(view, item))
            for sample in samples:
                i, j = sample["i"], sample["j"]
                require(sample["in_volume"], f"Grid node ({i},{j}) RAS {sample['ras']} outside T1")
                row = [
                    grid["name"], str(i), str(j), *(f"{x:.4f}" for x in sample["ras"]), sample["region"],
                    "" if rest else f"{sample['value']:.6g}", str(int(sample["in_roi"])),
                    f"{grid['name']} ({i + radius + 1},{j + radius + 1})", sample["unit"],
                    f"{sample['value']:.9g}", f"{sample['volume_value']:.9g}", str(int(sample["volume_in_roi"])),
                ]
                if extended:
                    contact = sample["scalp_ras"] or [None] * 3
                    direction = sample["axes"][2] if trajectory else [None] * 3
                    row.extend("" if x is None else f"{x:.10g}"
                               for x in (*contact, sample["depth_mm"], *direction,
                                         sample.get("envelope_residual_mm")))
                    forward = sample["axes"][1] if trajectory else [None] * 3
                    row.extend("" if x is None else str(x) for x in (
                        *(item.get(k) for k in ANGLE_FIELDS), sample.get("local_coil_angle"),
                        *(sample.get(k) for k in CONTACT_FIELDS), *forward))
                if study.lesion:
                    distance = sample["distance_to_lesion_mm"]
                    row.extend([str(int(sample["in_lesion"])), "" if distance is None else f"{distance:.4f}"])
                nodes.append("\t".join(row))
            grid_png(view, item, out / f"grid_{ident}.png", samples)

    for n, item in enumerate(items, 1):
        try:
            write_target(n, item)
        except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"Target {n} ({item.get('name') or item['region']}): {exc}") from exc
    # A target may use several cutoffs. Never add its key again as an extra,
    # even if it only produced a review image.
    target_keys = {key for key, _ in done}
    index = 0
    for key, threshold, automatic in extras:
        if key in target_keys:
            continue
        try:
            view = study.for_map(key)
        except (ValueError, OSError, nib.filebasedimages.ImageFileError) as exc:
            if automatic and key.startswith("rest/"):
                plan["warnings"].append(f"Skipped unavailable resting-state overlay {key}: {exc}")
                continue
            raise ValueError(f"Extra overlay {key}: {exc}") from exc
        track_inputs(view)
        index += 1
        write_map(view, f"extra_{index:02d}_" + _sanitize_name(key), threshold, extra=True)
    (out / "grid.tsv").write_text("\n".join(nodes) + "\n")
    meshes = []
    if native:
        from brainsight_cortex import export_reconstructions
        from brainsight_v20 import reconstruction_metadata
        # v20 enables the first live functional map, even when every target is review-only.
        primary = next((o["name"] for o in plan["overlays"] if o["kind"] in ("z", "r")), "")
        extra_note = "Extra overlays start unchecked"
        if primary.startswith("extra_"):
            plan["warnings"].append(f"All target maps are review-only. Extra overlay {primary} starts enabled.")
            extra_note = "Other extra overlays start unchecked"
        meshes, surface_files, warnings = export_reconstructions(study)
        plan["reconstructions"] = reconstruction_metadata(meshes, nib.load(out / anatomy))
        plan["warnings"].extend(warnings)
        sources.update(surface_files)
        expected.update(study.hashes(surface_files))
    # Reopen every input, including surfaces used by batch exports without a display hash.
    plan["sources"] = {study.source_key(p): sha(p) for p in sorted(sources)}
    require(expected == plan["sources"], "Source files changed. Reload.")
    require(src.find_lesion(study.deriv, study.subject) == (study.lesion.paths if study.lesion else {}),
            "Lesion inputs changed. Reload.")
    plan["warnings"] = list(dict.fromkeys(plan["warnings"]))
    plan["images"] = {p.name: sha(p) for p in sorted(out.iterdir()) if p.name.endswith((".nii", ".nii.gz"))}
    if study.lesion:
        plan["lesion"]["export_sha256"] = plan["images"]["lesion_mask.nii.gz"]
    overridden = [t["name"] for t, item in zip(plan["targets"], plan["selection"])
                  if item.get("allow_below_threshold")]
    lesion_overridden = [
        t["name"] for t, item in zip(plan["targets"], plan["selection"])
        if study.lesion and has_lesion_proximity(item) and item.get("allow_lesion_proximity")
    ]
    plan["summary"] = {
        "subject": study.subject,
        "overrides": overridden,
        "lesion_overrides": lesion_overridden,
        "functional_overlays": sum(o["kind"] in ("z", "r") for o in plan["overlays"]),
        **{name: len(plan[name]) for name in ("targets", "grids", "landmarks", "overlays")},
    }
    (out / "plan.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    warning_block = ""
    if plan["warnings"]:
        warning_block = "\nWarnings:\n" + "".join(f"- {w}\n" for w in plan["warnings"])
    instructions = "Image-only bundle. Import the matching NIfTI volumes manually. No project or mesh is included."
    if native:
        embedded = ", ".join(mesh.name for mesh in meshes) or "none"
        instructions = f"""On the navigator run Relink.command before opening LOCAL-DRAFT.bsproj. If Swift is
unavailable, open a copy of DRAFT.bsproj and locate the images manually.
Relink images by exact filename if prompted. Check plan.json image hashes.
Embedded reconstructions in this bundle — {embedded}.
Brainsight 2.5 (v20) embeds the surfaces without persisting shouldBlend in SQLite,
so check surface/overlay display and enable Blend in overlays on the Brainsight 2.5
navigator in Targets or Session Perform. FreeSurfer Midthickness is recommended for
live functional overlays, especially projected resting-state r maps. Sampling at the
CSF boundary on FreeSurfer Pial can give values near zero. Use FreeSurfer Pial for
anatomical detail when available.
The first available functional overlay starts enabled. Paint ROIs start hidden.
{extra_note} in Brainsight's Overlays Inspector. Toggling
them updates both 2D MRI slices and the 3D FreeSurfer Midthickness and
FreeSurfer Pial surfaces when included and blending is enabled.
The separate reconstruction viewer can start with overlays hidden.
Brainsight samples volume overlays. Values can differ from the viewer's vertex data.
When included, Skin is a separate scalp surface; check blending and verify alignment before use."""
    if study.lesion:
        instructions += """
Lesion mask: lesion_mask.nii.gz is aligned to the exported T1w grid (and embedded
as a Paint ROI when a native draft is included). Verify lesion boundaries in all
three planes and check target/grid warnings in plan.json and distances in grid.tsv."""
    (out / "READ-ME.txt").write_text(f"""RESEARCH DRAFT  |  {sub}  |  Brainsight 2.5
Keep this folder together. T1 includes the face. Transfer only on approved systems.
{instructions}
Compare left/right and anatomical features at multiple slices with the source MRI.
Check each target against the NIfTI scanner RAS coordinates and atlas label in plan.json.
Atlas labels are in atlas.tsv. ROI masks use the positive display threshold, uncorrected.
Grid node names use one-based (column,row) coordinates starting at (1,1), as in
grid.tsv. Some nodes lie outside cortex or the ROI. Inspect each location.
Image landmarks entered: {len(landmarks)}. Confirm all four on the individual MRI and
perform and independently verify subject registration at the navigator every visit.
{review}
Stop if any file, alignment, landmark, grid or coordinate is ambiguous.{warning_block}
""")
    return meshes


# Reuse verified landmarks from a prior plan.json only when subject and T1 hash match.
def restore(study, path):
    saved = json.loads(Path(path).read_text())
    require(
        isinstance(saved, dict)
        and saved.get("subject") == study.subject
        and saved.get("t1_sha256") == study.refhash,
        "Saved plan belongs to a different participant or anatomy",
    )
    from brainsight_head import validate_landmarks
    report = validate_landmarks(study, saved.get("landmarks", []))
    require(report["complete"] and report["can_export"],
            "Saved landmarks are incomplete, unverified or invalid")
    return {
        l["name"]: {
            "ras": l["ras"],
            "source": l["source"],
            "detector_version": l["detector_version"],
        }
        for l in report["landmarks"]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject")
    parser.add_argument("--derivatives", type=Path, default=DEFAULT_DERIV)
    parser.add_argument(
        "--anat-session", help="Only if the selected T1 is the GLM reference, e.g. ses-01"
    )
    parser.add_argument("--map", default=DEFAULT_MAP, help="task/contrast or rest/seed")
    parser.add_argument("--overlay", action="append", default=[], metavar="KEY",
                        help="Include a task/contrast or rest/seed overlay with --region. Repeat for more.")
    parser.add_argument("--all-overlays", action="store_true",
                        help="Include all available task and resting-state overlays with --region")
    parser.add_argument("--list", action="store_true", help="List available maps and parcel names")
    parser.add_argument("--region", action="append", help="Repeat to batch draft largest-component peaks")
    parser.add_argument("--threshold", type=float, help="Defaults to z=3.1 or r=0.3")
    parser.add_argument("--size", type=int, choices=[1, 3, 5], default=3)
    parser.add_argument("--spacing", type=float, default=10)
    parser.add_argument("--trajectory", action="store_true", help="Draft oriented batch targets")
    parser.add_argument("--curved", action="store_true", help="Bend batch grids along the cortical envelope")
    parser.add_argument("--angle", type=float, default=0., help="Manual batch grid or trajectory angle in degrees")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--angle-mode", choices=ANGLE_MODES, default="manual",
                      help="Batch handle alignment. Gyrus mode enables trajectories.")
    mode.add_argument("--align-gyrus", dest="angle_mode", action="store_const", const="gyrus",
                      help="Shorthand for --angle-mode gyrus")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reuse-landmarks", type=Path, help="plan.json with exactly matching T1 hash")
    parser.add_argument("--images-only", action="store_true")
    parser.add_argument("--allow-lesion-proximity", action="store_true",
                        help="Confirm exporting batch targets inside or within 5 mm of the lesion")
    args = parser.parse_args()
    study = Study(args.subject, args.derivatives, args.anat_session)
    if args.list:
        print("\n".join(overlay_keys(study)), "\n", ", ".join(study.parcels))
        return
    if (args.overlay or args.all_overlays) and not args.region:
        parser.error("--overlay and --all-overlays require a batch export with --region")
    if args.allow_lesion_proximity and not args.region:
        parser.error("--allow-lesion-proximity requires a batch export with --region")
    if (args.trajectory or args.curved or args.angle or args.angle_mode == "gyrus") and not args.region:
        parser.error("Batch geometry options require --region")
    marks = restore(study, args.reuse_landmarks) if args.reuse_landmarks else {}
    args.threshold = planning_threshold(args.map, args.threshold)
    study.select(args.map)
    if args.region:
        require(args.out, "Supply --out with --region")
        items = [
            study.draft(r, args.threshold, spacing=args.spacing, size=args.size, coil_angle=args.angle,
                        curved=args.curved, trajectory=args.trajectory or args.angle_mode == "gyrus",
                        angle_mode=args.angle_mode, allow_lesion_proximity=args.allow_lesion_proximity)
            for r in args.region
        ]
        confirmed = [
            {
                "name": k,
                "ras": v["ras"],
                "verified": True,
                "source": v["source"],
                **({"detector_version": v["detector_version"]} if v.get("detector_version") is not None else {}),
            }
            if isinstance(v, dict)
            else {"name": k, "ras": v, "verified": True, "source": "manual"}
            for k, v in marks.items()
        ]
        print(export(study, items, confirmed, args.out, native=not args.images_only,
                     extra_overlays=args.overlay, include_all_overlays=args.all_overlays))
    else:
        from brainsight_picker import run

        run(study, args, marks)


if __name__ == "__main__":
    main()
