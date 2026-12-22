#!/usr/bin/env python3
"""Surface, BOLD overlay, slice rendering, and export bridge for Brainsight TMS Studio.

One-shot commands emit one JSON object. Serve processes one JSON object per line.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import redirect_stdout
import re
import struct
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageChops

ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import brainsight_plan as bp
from brainsight_plan import DEFAULT_MAP, LANDMARKS, NAMES, TASK_LABELS, Study, require
import brainsight_catalog as catalog
import brainsight_cortex as cortex
# Keep the original bridge helper imports available to older Python callers.
from brainsight_cortex import rest_volume as rest_volume, snap_to_cortex as _snap_to_cortex
from brainsight_demo import (cmd_demo, _save_gifti_surface as _save_gifti_surface,
                             _build_demo_hemisphere as _build_demo_hemisphere)
from brainsight_head import DETECTOR_VERSION, landmark_rows, validate_landmarks
from brainsight_skin import Skin
import brainsight_sources as sources
from brainsight_sources import (
    resolve_derivatives, find_freesurfer_file as _find_freesurfer_file,
    find_t1_files as _find_t1_files, extract_session as _extract_session,
    find_surface_file as _find_surface_file, find_rest_seeds as _find_rest_seeds,
    find_surface_task_maps as _find_surface_task_maps,
)
from brainsight_v20 import TEMPLATE as V20_TEMPLATE
from brainsight_trajectory import _compute_depth_mm as _compute_depth_mm

CONTRAST_TOKEN_LABELS = {
    "sprod": "Sentence Prod",
    "wprod": "Word Prod",
    "scomp": "Sentence Comp",
    "wcomp": "Word Comp",
    "evsem": "EvSem",
    "artic": "Articulation",
    "fix": "Fixation",
    "language": "Language",
    "control": "Control",
    "speech": "Speech",
    "comprehension": "Comprehension",
    "nonword": "Nonword",
    "word": "Word",
    "sentence": "Sentence",
    "intact": "Intact",
    "degraded": "Degraded",
}

def _cold_hot():
    """nilearn's cold_hot in 256 steps, the table of the 3D surface shader and its legend."""
    value = np.linspace(-1., 1., 256)
    x = np.abs(value)
    rgb = np.stack([.0416 + x * (1. - .0416) / .365079, (x - .365079) / (.746032 - .365079),
                    (x - .746032) / (1. - .746032)], axis=1)
    rgb[value < 0] = rgb[value < 0, ::-1]
    return np.rint(np.clip(rgb, 0., 1.) * 255.).astype(np.uint8)


COLD_HOT = _cold_hot()

# Radiological views: (key, title, h_axis, v_axis, fixed_axis, flip_x, (left, right, top, bottom))
RADIOLOGICAL_VIEWS = (
    ("axial", "Axial", 0, 1, 2, True, ("R", "L", "A", "P")),
    ("coronal", "Coronal", 0, 2, 1, True, ("R", "L", "S", "I")),
    ("sagittal", "Sagittal", 1, 2, 0, False, ("P", "A", "S", "I")),
)


def _has_v20_template() -> bool:
    return bool(V20_TEMPLATE.is_file())


def _human_task_label(task_id: str) -> str:
    low = task_id.lower()
    if low in TASK_LABELS:
        return TASK_LABELS[low]
    return re.sub(r"[_-]+", " ", task_id).strip().title() or task_id


def _human_contrast_label(contrast: str) -> str:
    if "_gt_" in contrast:
        left, right = contrast.split("_gt_", 1)
        return f"{_pretty_phrase(left)} > {_pretty_phrase(right)}"
    return _pretty_phrase(contrast)


def _pretty_phrase(text: str) -> str:
    parts = [p for p in text.split("_") if p]
    out = []
    for p in parts:
        out.append(CONTRAST_TOKEN_LABELS.get(p.lower(), p.capitalize()))
    return " ".join(out) if out else text



def _capabilities():
    template = _has_v20_template()
    return {"has_v20_template": template, "can_build_native": bool(
        template and sys.platform == "darwin" and shutil.which("swift"))}


def _study(args, *, anatomy_only=False):
    if hasattr(args, "_study"):
        return args._study
    return Study(args.subject, args.root, getattr(args, "anat_session", None), anatomy_only=anatomy_only)


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _map_hash(study, key):
    """Bind the Swift token to the same mesh, cortex mask and metric hashes as the draft."""
    files = cortex.display_files(study, key)
    return _digest([key, study.inputs_hash, study.map_hash, study.hashes(files)])


# Write to a temp file in the same directory and swap atomically.
def _atomic(path, write):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fp:
            write(fp)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


# Only rewrite the cache file when missing, symlinked, or its SHA-256 differs.
def _publish(path, data):
    checksum = hashlib.sha256(data).hexdigest()
    if path.is_symlink() or not path.is_file() or bp.sha(path) != checksum:
        _atomic(path, lambda fp: fp.write(data))
    return checksum


def _cache_dir(args, study):
    root = Path(args.cache).expanduser().resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    cache = root / ("sub-" + study.subject + ("_" + study.anat_session if study.anat_session else ""))
    cache.mkdir(mode=0o700, exist_ok=True)
    return cache


# Pack vertex/face counts followed by contiguous float32/uint32/int32 buffers for the viewer.
def _mesh_data(mesh, sulc=None, labels=None):
    v, f = len(mesh.verts), len(mesh.faces)
    parts = [struct.pack("<II", v, f)]
    for arr, dtype, shape in ((mesh.verts, "<f4", (v, 3)), (mesh.normals, "<f4", (v, 3)),
                              (mesh.faces, "<u4", (f, 3)), (sulc, "<f4", (v,)), (labels, "<i4", (v,))):
        if arr is not None:
            require(arr.shape == shape, "Invalid mesh buffer")
            parts.append(np.ascontiguousarray(arr, dtype=dtype).tobytes())
    return b"".join(parts)


def _descriptor(path, mesh, checksum):
    return {"path": str(path), "n_verts": len(mesh.verts), "n_faces": len(mesh.faces), "sha256": checksum}


def _read_skin(path, sha_path):
    """An invalid or interrupted cache entry is rebuilt from the anatomy."""
    if not path.is_file() or not sha_path.is_file() or path.is_symlink() or sha_path.is_symlink():
        return None
    data = path.read_bytes()
    if len(data) < 8 or sha_path.read_bytes().strip() != hashlib.sha256(data).hexdigest().encode():
        return None
    v, f = struct.unpack_from("<II", data)
    if not v or not f or len(data) != 8 + v * 24 + f * 12:
        return None
    verts = np.frombuffer(data, "<f4", v * 3, 8).reshape(v, 3).copy()
    normals = np.frombuffer(data, "<f4", v * 3, 8 + v * 12).reshape(v, 3).copy()
    faces = np.frombuffer(data, "<u4", f * 3, 8 + v * 24).reshape(f, 3)
    if (int(faces.max()) >= v or not np.isfinite(verts).all() or not np.isfinite(normals).all()
            or not np.allclose(np.linalg.norm(normals.astype(np.float64), axis=1), 1., atol=1e-5, rtol=0)):
        return None
    return Skin(verts, normals, faces.astype(np.int32))


# Reuse the cached skin binary on disk if its inputs and checksum match.
def _skin_info(study, cache):
    head = study.head
    inputs = [DETECTOR_VERSION, study.head_inputs_hash, study.ref.affine.tolist()]
    if study.lesion:
        # The symmetry frame that guides the nasal surface excludes the lesion.
        inputs.append(hashlib.sha256(study.lesion.mask).hexdigest())
    tag = _digest(inputs)
    path = cache / f"head_{tag[:24]}" / "skin.bin"
    sha_path = path.with_suffix(".sha256")
    if getattr(head, "descriptor", {}).get("path") == str(path) and path.is_file():
        if head.skin_stamp == sources.fingerprint([path, sha_path]):
            return head.descriptor
    if "mesh" not in head.__dict__:
        disk = _read_skin(path, sha_path)
        if disk is not None:
            head.mesh = disk
    mesh = head.mesh
    digest = _publish(path, _mesh_data(mesh))
    _publish(sha_path, (digest + "\n").encode())
    head.descriptor = {**_descriptor(path, mesh, digest), "t1_sha256": study.refhash,
                       "detector_version": DETECTOR_VERSION}
    head.skin_stamp = sources.fingerprint([path, sha_path])
    return head.descriptor


def _default_map_key(study):
    if DEFAULT_MAP in study.maps:
        return DEFAULT_MAP
    if study.maps:
        return next(iter(sorted(study.maps)))
    if study.rest_seeds:
        return "rest/" + min(study.rest_seeds)
    return min(study.surface_maps, default=None)


def _estimate_head_mask(study):
    return study.head.envelope.mask


# Scan fmriprep/sub-* for subjects with a preprocessed T1 and count available maps.
def cmd_discover(args):
    deriv = resolve_derivatives(args.root)
    subjects = []
    for folder in sorted((deriv / "fmriprep").glob("sub-*")):
        sub = folder.name[4:]
        if not folder.is_dir() or not re.fullmatch(r"[A-Za-z0-9]+", sub):
            continue
        t1s = _find_t1_files(deriv, sub)
        if not t1s:
            continue
        sessions = [_extract_session(t) for t in t1s]
        has_surfaces = any(all(_find_surface_file(deriv, sub, h, "pial", session) is not None
                               for h in "LR") for session in sessions if session is not None or len(t1s) == 1)
        _, _, models = sources.find_task_maps(deriv, sub)
        lesion_error = None
        try:
            has_lesion = bool(sources.find_lesion(deriv, sub))
        except ValueError as exc:
            has_lesion = True
            lesion_error = str(exc)
        entry = {"id": sub, "anat_session": sessions[0] if len(t1s) == 1 else None,
                 "anat_sessions": sorted(set(filter(None, sessions))), "has_surfaces": has_surfaces,
                 "has_lesion": has_lesion,
                 "task_count": len({k.split("/")[0] for k in models}), "map_count": len(models),
                 "rest_seed_count": len(_find_rest_seeds(deriv, sub))}
        if lesion_error:
            entry["lesion_error"] = lesion_error
        subjects.append(entry)
    return {"derivatives_root": str(deriv), "subjects": subjects, **_capabilities()}


def _task_list(study):
    grouped = {}
    for key in bp.ordered_task_keys(study.models):
        task, contrast = key.split("/", 1)
        grouped.setdefault(task, []).append({
            "key": key, "label": _human_contrast_label(contrast), "kind": "task",
            "has_volume": key in study.maps, "model": study.models[key],
            "unit": "z", "default_threshold": bp.DEFAULT_THRESHOLD,
        })
    tasks = [{"id": task, "label": _human_task_label(task), "contrasts": contrasts}
             for task, contrasts in grouped.items()]
    if study.rest_seeds:
        tasks.append({"id": "rest", "label": "Rest FC", "contrasts": [
            {"key": f"rest/{name}", "label": name.replace("_", " "), "kind": "rest",
             "has_volume": False, "model": "rest_fc", "unit": "r", "default_threshold": bp.DEFAULT_REST_THRESHOLD}
            for name in sorted(study.rest_seeds)]})
    return tasks


# Export hemisphere geometry, shading, labels, and vertex flags to content-addressed cache files.
def _cortex_info(study, h, mesh, cache):
    previous = study._mesh_files.get(h)
    if previous:
        path, stamp, descriptor = previous
        if (path.parent.parent == cache and not any(p.is_symlink() for p in stamp)
                and stamp == sources.fingerprint(stamp)):
            return descriptor
    data = _mesh_data(mesh, mesh.shading(), mesh.labels)
    flags = cortex.vertex_flags(study, h).tobytes()
    tag = hashlib.sha256(data)
    tag.update(flags)
    if study.lesion:
        lesion_data = cortex.lesion_vertices(study, h, mesh).tobytes()
        tag.update(lesion_data)
    path = cache / f"mesh_{tag.hexdigest()[:24]}" / f"mesh_{h}.bin"
    flags_path = path.with_name(f"flags_{h}.bin")
    _publish(flags_path, flags)
    descriptor = {**_descriptor(path, mesh, _publish(path, data)), "native": mesh.native,
                  "alignment_fraction": mesh.alignment, "flags_path": str(flags_path)}
    files = [path, flags_path]
    if study.lesion:
        lesion_path = path.with_name(f"lesion_{h}.bin")
        _publish(lesion_path, lesion_data)
        descriptor["lesion_path"] = str(lesion_path)
        files.append(lesion_path)
    study._mesh_files[h] = path, sources.fingerprint(files), descriptor
    return descriptor


# Load meshes, skin envelope, and map catalog for a subject.
def cmd_load(args):
    study = _study(args)
    cache = _cache_dir(args, study)
    warnings, meshes, vertices = [], {}, []
    for h in "LR":
        if not study.has_atlas and not _find_surface_file(study.deriv, study.subject, h, "pial", study.anat_session):
            continue
        mesh = cortex.hemisphere(study, h)
        if not mesh.native:
            warnings.append(f"{h}: no native pial surface. Approximate mesh for display only.")
        warnings.extend(mesh.warnings)
        meshes[h] = _cortex_info(study, h, mesh, cache)
        vertices.append(mesh.verts)
    if study.resampled:
        warnings.append("Resampled the native scanner T1 to an axis-aligned 1 mm RAS+ working grid.")
    if not study.has_atlas:
        warnings.append("No native aparcaseg atlas. Cortical targeting is unavailable.")
    if not hasattr(study, "center_ras"):
        study.center_ras = (np.vstack(vertices).mean(axis=0).astype(float).tolist() if vertices else
                            study.ras((np.array(study.ref.shape) - 1) / 2.))
    center = study.center_ras
    try:
        skin = _skin_info(study, cache)
    except ValueError as exc:
        warnings.append(str(exc))
        skin = None
    default = _default_map_key(study)
    return {"subject": study.subject, "anat_session": study.anat_session, "t1_sha256": study.refhash,
            "t1_shape": list(study.ref.shape), "affine": study.ref.affine.tolist(), "center_ras": center,
            "resampled": study.resampled, "meshes": meshes, "skin": skin, "has_atlas": study.has_atlas,
            "supports_gyrus_alignment": True,
            "parcel_names": {str(k): v for k, v in NAMES.items()}, "landmark_names": list(LANDMARKS),
            "tasks": _task_list(study), "default_map": default, "warnings": warnings,
            **catalog.lesion_metadata(study),
            "viewer": catalog.metadata(study, cortex.myelin(study)[1]), **_capabilities()}


# Write per-hemisphere overlay values and missing-data masks to cache files.
def cmd_overlay(args):
    study = _study(args)
    cache = _cache_dir(args, study)
    key = args.map
    version = cortex.viewer_version(study, key, getattr(args, "version", None))
    arrays = cortex.viewer_overlay(study, key, version)
    counts = None
    if version == "myelin":
        kind, unit, model, threshold = "myelin", "ratio", "myelin", 0.
        vmin, vmax = cortex.myelin(study)[1]
    elif version == "rest":
        # Legacy planning clients consume .3 here. The viewer uses viewer.rest.threshold.
        kind, unit, model, threshold = "rest", "r", "rest_fc", bp.DEFAULT_REST_THRESHOLD
        vmin, vmax = -catalog.REST_VMAX, catalog.REST_VMAX
    else:
        kind, unit, threshold = "task", "z", catalog.THRESHOLD
        model = "temporal_gls" if version in ("block", "blockVolume") else (
            "run_t" if version == "runT" else "legacy_ar1")
        vmin, vmax = -catalog.VMAX, catalog.VMAX
        if version == "surface":
            counts = cortex.run_counts(study, key.split("/", 1)[0])

    buffers = {}
    low, high = np.inf, -np.inf
    for h, raw in zip("LR", arrays):
        cortex_mask = (cortex.vertex_flags(study, h) & cortex.MEDIAL_WALL) == 0
        finite = np.isfinite(raw)
        values = np.where(finite & cortex_mask, raw, 0.).astype("<f4", copy=False)
        low, high = min(low, float(values.min())), max(high, float(values.max()))
        buffers["overlay_" + h] = values.tobytes()
        # The web viewer treats the medial wall separately from missing cortex.
        buffers["nodata_" + h] = (~finite & cortex_mask).astype(np.uint8).tobytes()
        if counts:
            buffers["partial_" + h] = ((counts[1][h] < counts[0]) & cortex_mask).astype(np.uint8).tobytes()
    tag = _digest([key, version, study.refhash, *[hashlib.sha256(b).hexdigest() for b in buffers.values()]])
    paths = {}
    for name, data in buffers.items():
        path = cache / f"overlay_{tag[:24]}" / f"{name}.bin"
        _publish(path, data)
        paths[name] = str(path)
    return {"key": key, "kind": kind, "unit": unit, "model": model, "version": version,
            "default_threshold": threshold, "default_vmax": vmax, "vmin": vmin,
            "min": low, "max": vmax if kind == "myelin" else high, **paths, "warnings": []}


def cmd_inspect(args):
    """Read the pial vertex directly. No snapping, target selection or file publication."""
    study = _study(args)
    h, vertex = args.hemisphere, args.vertex
    mesh = cortex.hemisphere(study, h)
    require(type(vertex) is int and 0 <= vertex < len(mesh.verts), f"Invalid {h} vertex {vertex}")
    key, sign = getattr(args, "map", None), getattr(args, "sign", 1)
    require(sign in (-1, 1), "Use sign 1 or -1")
    side = 0 if h == "L" else 1
    flags = int(cortex.vertex_flags(study, h)[vertex])
    medial = bool(flags & cortex.MEDIAL_WALL)
    rest = bool(key and key.startswith("rest/"))

    def value(arrays):
        raw = float(arrays[side][vertex])
        return raw if not medial and np.isfinite(raw) else None

    myelin, _ = cortex.myelin(study)
    ras = mesh.verts[vertex].tolist()
    lesion_info = {"in_lesion": None, "distance_to_lesion_mm": None}
    if study.lesion is not None:
        try:
            voxel = study.voxel(ras)
        except ValueError:
            pass
        else:
            lesion_info = study.lesion.sample(ras, voxel)
    result = {"hemisphere": h, "vertex": vertex, "ras": ras,
              "region": NAMES.get(int(mesh.labels[vertex])), "medial_wall": medial,
              "weak_signal": key != "myelin" and bool(flags & (cortex.REST_WEAK if rest else cortex.TASK_WEAK)),
              "values": [], "rest_r": None, "rest_no_data": False,
              "myelin": value(myelin) if myelin else None,
              **lesion_info}
    if rest:
        result["rest_r"] = value(cortex.viewer_overlay(study, key, "rest"))
        result["rest_no_data"] = result["rest_r"] is None
    elif key and key != "myelin":
        require(key in study.task_versions, f"Unknown task map {key}")
        for version in study.task_versions[key]:
            z = value(cortex.viewer_overlay(study, key, version))
            result["values"].append({"version": version, "label": sources.VERSIONS[version],
                                     "value": sign * z if z is not None else None, "no_data": z is None})
        counts = cortex.run_counts(study, key.split("/", 1)[0])
        if counts and not medial:
            result.update(surface_runs=int(counts[1][h][vertex]), runs=counts[0])
    return result


def _vertex(h, index):
    if isinstance(index, str):
        if ":" in index:
            side, index = index.split(":", 1)
            require(h is None or h == side, "Vertex and hemisphere disagree")
            h = side
        require(index.isdigit(), "Invalid vertex index")
        index = int(index)
    return h, index


# Locate the target site, build the preview grid, and flag any nodes outside the T1.
def cmd_pick(args):
    base = _study(args)
    key = args.map
    threshold = bp.planning_threshold(key, args.threshold)
    curved, trajectory = getattr(args, "curved", False), getattr(args, "trajectory", False)
    angle_mode, angle = getattr(args, "angle_mode", "manual"), getattr(args, "angle", 0.)
    bp.validate_grid(args.size, args.spacing, angle, curved, trajectory, angle_mode=angle_mode)
    study = base.for_map(key)
    h, vertex = _vertex(getattr(args, "hemisphere", None), getattr(args, "vertex", None))
    site = cortex.locate(study, key, threshold, ras=args.ras, peak=args.peak_in_region, h=h, vertex=vertex)
    geometry = bp.plan_geometry(study, site["ras"], args.size, args.spacing, angle, curved, trajectory,
                                angle_mode=angle_mode, site=site, region=site["region"], preview=True)
    spec = {**site, **geometry, "size": args.size, "spacing": args.spacing}
    points = list(bp.grid_samples(study, spec))
    outside = [[p["i"], p["j"]] for p in points if not p["in_volume"]]
    if outside:
        geometry["warnings"].append(f"{len(outside)} grid nodes outside the T1. Reduce size or spacing.")
    geometry.pop("nodes", None)
    # Flip UI angle sign when the flat default forward axis points inferiorly.
    sign = 1 if trajectory or bp.axes_from_normal(geometry["axes"][2])[1, 2] >= -1e-12 else -1
    return {**site, **geometry, "angle_sign": sign,
            "grid_points": points, "grid_in_volume": not outside, "nodes_outside": outside,
            "map_hash": _map_hash(study, key), "t1_sha256": study.refhash,
            "mismatch": site["label_mismatch"] or site["threshold_disagreement"]}


def _json_arg(value):
    if isinstance(value, (list, dict)):
        return value
    if isinstance(value, str) and value.lstrip().startswith(("[", "{")):
        return json.loads(value, parse_constant=_invalid_number)
    return json.loads(Path(value).expanduser().read_text(), parse_constant=_invalid_number)


def cmd_landmarks(args):
    study = _study(args, anatomy_only=True)
    result = {"t1_sha256": study.refhash}
    if getattr(args, "cache", None):
        # A fresh worker can fit proposals on the verified cached mesh.
        try:
            result["skin"] = _skin_info(study, _cache_dir(args, study))
        except ValueError:
            result["skin"] = None
    return {**result, **study.head.proposals}


def cmd_check_landmarks(args):
    return validate_landmarks(_study(args, anatomy_only=True), _json_arg(args.landmarks))


# Fit a slice into the target canvas while preserving aspect ratio.
def _slice_box(shape: tuple[int, int, int], h_axis: int, v_axis: int, width: int, height: int) -> tuple[int, int, int, int]:
    w0, h0 = shape[h_axis], shape[v_axis]
    scale = min(width / w0, height / h0)
    w = max(1, round(scale * w0))
    h = max(1, round(scale * h0))
    left = round((width - w) / 2)
    top = round((height - h) / 2)
    return int(left), int(top), int(w), int(h)


# Map T1 voxel indices (integer or continuous) to radiological pixel coordinates (origin top-left).
def _voxel_to_slice_pixel(
    shape: tuple[int, int, int],
    ijk: tuple[int | float, int | float, int | float],
    h_axis: int,
    v_axis: int,
    flip_x: bool,
    box: tuple[int, int, int, int],
) -> tuple[float, float]:
    left, top, w, h = box
    hx = (shape[h_axis] - 1 - ijk[h_axis]) if flip_x else ijk[h_axis]
    u = left + (hx + 0.5) * w / shape[h_axis]
    v = top + (shape[v_axis] - 1 - ijk[v_axis] + 0.5) * h / shape[v_axis]
    return float(u), float(v)


def _continuous_voxel(study, ras) -> tuple[tuple[int, int, int], tuple[float, float, float]]:
    point = bp.as_ras(ras)
    ijk = study.voxel(point)
    cont = tuple(float(c) for c in (study.inv_affine[:3, :3] @ point + study.inv_affine[:3, 3]))
    return ijk, cont


def slice_pixel_to_voxel(
    shape: tuple[int, int, int],
    ijk: list[int] | tuple[int, int, int],
    axes: list[int] | tuple[int, int, int],
    flip_x: bool,
    box: list[int] | tuple[int, int, int, int],
    u: float,
    v: float,
) -> list[int] | None:
    """Invert radiological slice pixel coordinates (u, v) back to T1 voxel (i, j, k)."""
    left, top, w, h = box
    if not (left <= u < left + w and top <= v < top + h):
        return None
    h_axis, v_axis, _ = axes
    hx = int(np.clip((u - left) * shape[h_axis] / w, 0, shape[h_axis] - 1))
    hy = int(np.clip((v - top) * shape[v_axis] / h, 0, shape[v_axis] - 1))
    out = list(ijk)
    out[h_axis] = (shape[h_axis] - 1 - hx) if flip_x else hx
    out[v_axis] = shape[v_axis] - 1 - hy
    return out


def _parse_landmarks_arg(raw):
    if not raw:
        return {}
    out = {}
    for row in landmark_rows(_json_arg(raw)):
        if row.get("ras") is not None:
            name = row.get("name")
            require(isinstance(name, str) and name.strip(), "Each landmark must specify a name")
            out[name] = row["ras"]
    return out


# Render axial, coronal, and sagittal PNG slices centered on the requested RAS point.
def cmd_slices(args):
    key = getattr(args, "map", None) or None
    base = _study(args, anatomy_only=not key)
    warnings = []
    show_overlay = bool(key) and (key.startswith("rest/") or key in base.maps)
    if key and not show_overlay:
        require(key in base.surface_maps, f"Unknown map {key}")
        warnings.append("No matching native volume. Showing anatomy only.")
    threshold = bp.planning_threshold(key, args.threshold) if key else None
    vmax = getattr(args, "vmax", None)
    require(vmax is None or bp.finite_number(vmax) and vmax > 0, "Use a positive colour-scale maximum")
    if vmax is None:
        vmax = catalog.REST_VMAX if key and key.startswith("rest/") else catalog.VMAX
    study = base.for_map(key) if show_overlay else base
    ijk, cont_ijk = _continuous_voxel(study, args.ras)
    ras = bp.as_ras(args.ras).tolist()
    landmarks = _parse_landmarks_arg(getattr(args, "landmarks", None))
    root = Path(args.out).expanduser().resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    out_dir = Path(tempfile.mkdtemp(prefix="slices_", dir=root))
    try:
        return _render_slices(base, study, key, threshold, vmax, ijk, cont_ijk, ras, landmarks, out_dir, show_overlay,
                              warnings, getattr(args, "show_lesion", True))
    except BaseException:
        shutil.rmtree(out_dir)
        raise


def _render_slices(base, study, key, threshold, vmax, ijk, cont_ijk, ras, landmarks, out_dir, show_overlay, warnings,
                   show_lesion=True):
    width = height = 384
    bg = "#08101a"
    if not hasattr(base, "window"):
        # Window T1 brightness to the 99.8th brain percentile.
        base.window = float(np.percentile(base.t1[base.brain], 99.8) * 1.1)
        if base.window <= 0:
            base.window = max(float(base.t1.max()), 1.)
    window = base.window

    font = ImageFont.load_default(size=13)
    result: dict = {
        "size": [width, height], "key": key, "threshold": threshold, "vmax": vmax if show_overlay else None,
        "warnings": warnings,
        "unit": study.map_info["unit"] if show_overlay else None, "has_overlay": show_overlay,
        "shape": [int(d) for d in study.ref.shape],
        "ijk": [int(c) for c in ijk],
        "ras": ras,
        "affine": study.ref.affine.tolist(),
    }

    for view_key, title, h_axis, v_axis, fixed_axis, flip_x, (lbl_l, lbl_r, lbl_t, lbl_b) in RADIOLOGICAL_VIEWS:
        def _cut(vol: np.ndarray) -> np.ndarray:
            idx = [slice(None), slice(None), slice(None)]
            idx[fixed_axis] = ijk[fixed_axis]
            arr = vol[tuple(idx)].T[::-1]
            if flip_x:
                arr = arr[:, ::-1]
            return arr

        gray = np.clip(_cut(study.t1) * 255.0 / window, 0, 255).astype(np.uint8)
        rgb = np.repeat(gray[:, :, None], 3, axis=2).astype(np.float32)

        if show_overlay:
            z_slice = _cut(study.z)
            # Threshold, scale and rounding of the surface shader, blended over the anatomy.
            high = np.abs(z_slice) > np.float32(threshold)
            if np.any(high):
                norm = np.clip((z_slice[high] + vmax) / (2. * vmax), 0., 1.)
                alpha = 0.72
                rgb[high] = (1.0 - alpha) * rgb[high] + alpha * COLD_HOT[np.floor(norm * 255. + .5).astype(int)]

        box = _slice_box(study.ref.shape, h_axis, v_axis, width, height)
        left, top, w, h = box
        img = Image.new("RGB", (width, height), bg)
        slice_img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR)
        if show_lesion and study.lesion:
            mask = Image.fromarray(_cut(study.lesion.mask) * 255).resize((w, h), Image.Resampling.NEAREST)
            outline = ImageChops.subtract(mask, mask.filter(ImageFilter.MinFilter(3)))
            slice_img.paste("#f00098", mask=mask.point(lambda pixel: pixel * .48))
            slice_img.paste("#ff27c1", mask=outline)
        img.paste(slice_img, (left, top))
        pen = ImageDraw.Draw(img)

        # Subtle crosshair with center gap at continuous in-plane voxel coordinates
        u, v = _voxel_to_slice_pixel(study.ref.shape, cont_ijk, h_axis, v_axis, flip_x, box)
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            pen.line((u + dx * 6, v + dy * 6, u + dx * 24, v + dy * 24), fill="#7ceeff", width=1)

        # Optional landmark dots if within +/- 3 slices of current fixed plane (continuous in-plane coords)
        for lm_name, lm_ras in landmarks.items():
            try:
                lm_ijk, lm_cont = _continuous_voxel(study, lm_ras)
            except ValueError:
                continue
            if abs(lm_ijk[fixed_axis] - ijk[fixed_axis]) <= 3:
                lu, lv = _voxel_to_slice_pixel(study.ref.shape, lm_cont, h_axis, v_axis, flip_x, box)
                pen.ellipse((lu - 4, lv - 4, lu + 4, lv + 4), fill="#ffd447", outline="#08101a", width=1)

        # Orientation labels
        for text, xx, yy, anchor in (
            (lbl_l, 8, height / 2, "lm"),
            (lbl_r, width - 8, height / 2, "rm"),
            (lbl_t, width / 2, 8, "mt"),
            (lbl_b, width / 2, height - 8, "mb"),
            (title, 8, 8, "lt"),
        ):
            pen.text((xx, yy), text, font=font, anchor=anchor, fill="#e8f1fa", stroke_width=2, stroke_fill=bg)

        out_path = out_dir / f"{view_key}.png"
        _atomic(out_path, lambda stream: img.save(stream, format="PNG", compress_level=1))
        result[view_key] = {
            "path": str(out_path),
            "box": list(box),
            "axes": [h_axis, v_axis, fixed_axis],
            "flip_x": flip_x,
            "labels": [lbl_l, lbl_r, lbl_t, lbl_b],
        }

    return result


# Validate one export target entry and verify its coordinates and source digest did not drift.
def _draft_target(study, entry):
    require(isinstance(entry, dict), "Each target must be an object")
    key = entry.get("key", entry.get("map"))
    require(isinstance(key, str) and key, "Specify the original map key for each target")
    require(entry.get("map", key) == key, "Conflicting map and key")
    view = study.for_map(key)
    threshold = bp.planning_threshold(key, entry.get("threshold"))
    size = entry.get("size", 3)
    spacing = entry.get("spacing", 10.)
    angle_mode = entry.get("angle_mode", "manual")
    bp.validate_angle_mode(angle_mode)
    angles = [entry[k] for k in ("angle", "coil_angle") if k in entry]
    require(all(bp.finite_number(a) for a in angles), "Invalid grid angle")
    if angle_mode == "manual":
        require(len(angles) < 2 or angles[0] == angles[1], "Conflicting angle and coil_angle")
    if "expected_coil_angle" in entry:
        require(bp.finite_number(entry["expected_coil_angle"]), "Invalid expected_coil_angle")
    # An automatic request may carry both a zero input and the reviewed twist.
    # Check each supplied value against the fresh result below.
    input_angle = angles[0] if angles and angle_mode == "manual" else 0.
    curved, trajectory = entry.get("curved", False), entry.get("trajectory", False)
    bp.validate_grid(size, spacing, input_angle, curved, trajectory, angle_mode=angle_mode)
    allow = entry.get("allow_below_threshold", False)
    require(type(allow) is bool, "allow_below_threshold must be an explicit boolean")
    allow_lesion = entry.get("allow_lesion_proximity", False)
    require(type(allow_lesion) is bool, "allow_lesion_proximity must be an explicit boolean")
    region = entry.get("region")
    ras = entry.get("ras")
    point = entry.get("point")
    h, vertex = _vertex(entry.get("hemisphere"), entry.get("vertex"))
    if point is not None:
        require(ras is None and len(point) == 3 and all(type(x) is int for x in point),
                "Use either a voxel point or a RAS coordinate")
        ras = view.ras(point)
    auto = ras is None and vertex is None
    require(not auto or region, "Each target must specify ras, point, vertex or region")
    site = cortex.locate(view, key, threshold, ras=ras, peak=region if auto else None,
                         h=h, vertex=vertex, region=region)
    if angle_mode == "gyrus" and "surface_vertex" in entry:
        expected_vertex = entry["surface_vertex"]
        require((expected_vertex is None or type(expected_vertex) is int)
                and expected_vertex == site["surface_vertex"],
                "Surface vertex changed during export. Re-pick the target.")
    if point is not None:
        require(site["ijk"] == list(point), "Target voxel shifted during export; re-pick the target.")
    elif entry.get("ras") is not None and entry.get("map_hash") is not None:
        require(np.allclose(site["ras"], bp.as_ras(ras), rtol=0, atol=1e-4),
                "Target coordinate shifted during export; re-pick the target.")
    source_digest = _map_hash(view, key)
    if entry.get("map_hash") is not None:
        require(entry["map_hash"] == source_digest, "Source files changed. Reload.")
    item = view.draft(site["region"], threshold, site["ijk"], spacing, size, input_angle,
                      allow, entry.get("name"), site=site, curved=curved, trajectory=trajectory,
                      angle_mode=angle_mode, allow_lesion_proximity=allow_lesion)
    if angle_mode == "gyrus":
        if "expected_coil_angle" in entry:
            require(bp.same_coil_angle(entry["expected_coil_angle"], item["coil_angle"]),
                    "Stale expected_coil_angle. Review the automatic angle again.")
        require(all(a == 0. or bp.same_coil_angle(a, item["coil_angle"]) for a in angles),
                "For angle_mode 'gyrus', angle must be zero or match the resolved coil_angle.")
    item["source_digest"] = source_digest
    if auto:
        item["selection"] = "region vertex peak" if key.startswith("rest/") else "largest component peak"
    return item


# Re-read inputs fresh from disk, validate targets/landmarks, and write the Brainsight export.
def cmd_export(args):
    # Never write from a warm map or an in-memory anatomy.
    study = Study(args.subject, args.root, getattr(args, "anat_session", None))
    try:
        req = _json_arg(args.request)
        require(isinstance(req, dict), "Expected an export request object")
        if "t1_sha256" in req:
            require(req["t1_sha256"] == study.refhash, "Source T1 changed. Reload.")
        require(req.get("subject", study.subject) == study.subject, "Export subject mismatch")
        require(req.get("anat_session", study.anat_session) == study.anat_session, "Export session mismatch")
        targets = req.get("targets")
        require(isinstance(targets, list) and targets, "Export request contains no targets")
        marks = req.get("landmarks", [])
        require(isinstance(marks, (dict, list)), "Invalid landmarks object")
        if marks:
            report = validate_landmarks(study, marks)
            require(report["can_export"], " ".join(report["errors"] + report["warnings"]))
        items = []
        for n, entry in enumerate(targets, 1):
            try:
                items.append(_draft_target(study, entry))
            except (ValueError, TypeError, OSError, KeyError, IndexError) as exc:
                name = (entry.get("name") or entry.get("region") or entry.get("key")) if isinstance(entry, dict) else None
                raise ValueError(f"Target {n} ({name or 'unnamed'}): {exc}") from exc
        baseline = getattr(args, "_baseline", {})
        require(all(p.is_file() and bp.sha(p) == digest for p, digest in baseline.items()),
                "Source files changed. Reload.")
        out = Path(args.out).expanduser()
        # The app generates second-resolution names. Explicitly named draft paths are never replaced.
        if re.fullmatch(r"Brainsight_sub-[A-Za-z0-9]+_\d{8}_\d{6}", out.name):
            candidate, i = out, 2
            while (candidate.is_symlink() or candidate.exists()
                   or candidate.with_name(candidate.name + ".zip").is_symlink()
                   or candidate.with_name(candidate.name + ".zip").exists()):
                candidate = out.with_name(out.name + f"_{i}")
                i += 1
            out = candidate
        folder = bp.export(study, items, marks, out, native=not args.images_only,
                           extra_overlays=req.get("extra_overlays", []),
                           include_all_overlays=req.get("include_all_overlays", False))
        plan = json.loads((folder / "plan.json").read_text())
        overridden = [t["name"] for t, item in zip(plan["targets"], items) if item.get("allow_below_threshold")]
        lesion_overridden = [
            t["name"] for t, item in zip(plan["targets"], plan["selection"])
            if study.lesion and bp.has_lesion_proximity(item) and item.get("allow_lesion_proximity")
        ]
        return {"folder": str(folder), "zip": str(folder.with_name(folder.name + ".zip")),
                "has_bsproj": (folder / "DRAFT.bsproj").is_file(), "warnings": plan["warnings"],
                "reconstructions": [r["name"] for r in plan.get("reconstructions", [])],
                "summary": {"subject": study.subject, "overrides": overridden,
                            "lesion_overrides": lesion_overridden,
                            "functional_overlays": sum(o["kind"] in ("z", "r") for o in plan["overlays"]),
                            **{name: len(plan[name]) for name in ("targets", "grids", "landmarks", "overlays")}}}
    finally:
        study._head = None



def cmd_ping(args):
    return {"version": 1, "ready": True}


def cmd_shutdown(args):
    return {"shutdown": True}


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def build_parser():
    parser = Parser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    def command(name, func, *, study=False):
        cmd = sub.add_parser(name, allow_abbrev=False)
        cmd.set_defaults(func=func)
        if study:
            cmd.add_argument("--root", required=True)
            cmd.add_argument("--subject", required=True)
            cmd.add_argument("--anat-session")
        return cmd

    command("ping", cmd_ping)
    command("shutdown", cmd_shutdown)
    command("serve", None)
    command("discover", cmd_discover).add_argument("--root", required=True)
    command("load", cmd_load, study=True).add_argument("--cache", required=True)
    ov = command("overlay", cmd_overlay, study=True)
    ov.add_argument("--map", required=True)
    ov.add_argument("--cache", required=True)
    ov.add_argument("--version", choices=tuple(sources.VERSIONS))
    inspect = command("inspect", cmd_inspect, study=True)
    inspect.add_argument("--hemisphere", "--hemi", required=True, choices=["L", "R"])
    inspect.add_argument("--vertex", required=True, type=int)
    inspect.add_argument("--map")
    inspect.add_argument("--sign", type=int, choices=(-1, 1), default=1)
    pick = command("pick", cmd_pick, study=True)
    pick.add_argument("--map", required=True)
    pick.add_argument("--ras", nargs=3, type=float)
    pick.add_argument("--peak-in-region")
    pick.add_argument("--hemisphere", "--hemi", choices=["L", "R"])
    pick.add_argument("--vertex")
    pick.add_argument("--threshold", type=float)
    pick.add_argument("--size", type=int, default=3)
    pick.add_argument("--spacing", type=float, default=10.)
    pick.add_argument("--angle", type=float, default=0.)
    pick.add_argument("--angle-mode", choices=bp.ANGLE_MODES, default="manual")
    for flag, opposite in (("curved", "flat"), ("trajectory", "marker-only")):
        group = pick.add_mutually_exclusive_group()
        group.add_argument("--" + flag, action="store_true")
        group.add_argument("--" + opposite, dest=flag, action="store_false")
    pick.set_defaults(curved=False, trajectory=False)
    command("landmarks", cmd_landmarks, study=True).add_argument("--cache")
    command("head", cmd_landmarks, study=True).add_argument("--cache", required=True)
    command("check_landmarks", cmd_check_landmarks, study=True).add_argument("--landmarks", required=True)
    sl = command("slices", cmd_slices, study=True)
    sl.add_argument("--map")
    sl.add_argument("--ras", nargs=3, type=float, required=True)
    sl.add_argument("--threshold", type=float)
    sl.add_argument("--vmax", type=float)
    sl.add_argument("--out", required=True)
    sl.add_argument("--landmarks")
    sl.add_argument("--show-lesion", action=argparse.BooleanOptionalAction, default=True)
    ex = command("export", cmd_export, study=True)
    ex.add_argument("--request", required=True)
    ex.add_argument("--out", required=True)
    ex.add_argument("--images-only", action="store_true")
    command("demo", cmd_demo).add_argument("--out", required=True)
    return parser


# Convert a JSON worker request dict into CLI flags for the shared argparse parser.
def _arguments(cmd, args):
    require(isinstance(cmd, str) and re.fullmatch("[a-z_]+", cmd) and cmd != "serve",
            "Invalid worker command")
    require(isinstance(args, dict), "args must be an object")
    argv = [cmd]
    for name, value in args.items():
        require(re.fullmatch("[a-z_]+", name) and name != "help", f"Invalid argument {name}")
        if cmd == "pick" and name == "angle_mode":
            bp.validate_angle_mode(value)
        if cmd == "pick" and name == "angle" and args.get("angle_mode") == "gyrus":
            require(bp.finite_number(value), "Invalid grid angle")
        if cmd == "slices" and name == "show_lesion":
            require(type(value) is bool, "show_lesion must be boolean")
            argv.append("--show-lesion" if value else "--no-show-lesion")
            continue
        if cmd == "pick" and name in ("curved", "trajectory"):
            require(type(value) is bool, f"{name} must be boolean")
            opposite = {"curved": "flat", "trajectory": "marker-only"}[name]
            argv.append("--" + (name if value else opposite))
            continue
        if value is None:
            continue
        flag = "--" + name.replace("_", "-")
        if name == "images_only":
            require(type(value) is bool, "images_only must be boolean")
            if value:
                argv.append(flag)
        elif name == "ras":
            require(isinstance(value, list) and len(value) == 3 and all(type(v) in (int, float) for v in value),
                    "ras must be an array of three numbers")
            argv.extend([flag, *(np.format_float_positional(float(v), trim="-") for v in value)])
        elif name in ("request", "landmarks") and isinstance(value, (dict, list)):
            argv.append(flag + "=" + json.dumps(value, allow_nan=False))
        else:
            require(type(value) in (str, int, float), f"Invalid {name}")
            argv.append(flag + "=" + str(value))
    return argv


class Worker:
    """One active study, with LRU volumes and overlays, and no shared selection state."""

    def __init__(self):
        self.parser = build_parser()
        self.study = self.identity = None
        self.stamp = {}
        self.inspection = None
        self.baseline = {}
        self.changed = False

    def _release(self):
        if self.study is not None:
            self.study._head = None  # break the head/study reference cycle on subject changes
        self.study = None
        self.stamp = {}
        self.inspection = None

    def run(self, cmd, args):
        a = self.parser.parse_args(_arguments(cmd, args))
        if not hasattr(a, "subject"):
            if cmd in ("demo", "shutdown"):
                self._release()
            return a.func(a)
        root = resolve_derivatives(a.root)
        identity = (root, a.subject.removeprefix("sub-"), a.anat_session)
        if identity != self.identity:
            self._release()
            self.identity, self.baseline, self.changed = identity, {}, False
        selection = (a.map, a.hemisphere) if cmd == "inspect" else None
        repeat = self.inspection is not None and self.inspection[0] == selection
        watch = self.inspection[1] if repeat else self.stamp
        if not repeat:
            self.inspection = None
        if self.study is not None and sources.fingerprint(watch) != watch:
            self._release()
            self.changed = True
        elif repeat:
            # The previous inspect warmed this hemisphere and all its versions.
            # This read only indexes memory, so there is no file I/O to recheck.
            a._study = self.study
            return a.func(a)
        if cmd == "export":
            require(not self.changed, "Source files changed. Reload.")
            a._baseline = self.baseline.copy()
            return a.func(a)
        anatomy_only = cmd in ("landmarks", "head", "check_landmarks") or (cmd == "slices" and not a.map)
        if self.study is None or (self.study.anatomy_only and not anatomy_only):
            if self.study is None:
                self.study = Study(a.subject, root, a.anat_session, anatomy_only=anatomy_only)
            else:
                try:
                    self.study.load_cortex()
                except Exception:
                    self._release()
                    raise
            self.stamp = sources.fingerprint(sources.watched_paths(self.study))
            # Preserve pre-read stamps to close the startup window while T1/masks are decoded.
            self.stamp.update(self.study._input_stamps)
        a._study = self.study
        result = a.func(a)
        for path, val in self.study._input_stamps.items():
            self.stamp.setdefault(path, val)
        if sources.fingerprint(self.stamp) != self.stamp:
            self._release()
            self.changed = True
            raise ValueError("Source files changed during request. Reload.")
        if cmd == "inspect":
            self.inspection = selection, sources.inspection_stamp(self.study, self.stamp, a.map)
        if cmd == "load":
            self.baseline, self.changed = {}, False
        if not self.changed:
            self.baseline.update(self.study._digests)
        return result


MAX_LINE_BYTES = 4 * 1024 * 1024


def _invalid_number(value):
    raise ValueError(f"Invalid JSON number {value}")


# Read one JSON request per line on stdin and write one JSON reply per line to the protocol stream.
def serve(stdin, protocol):
    worker = Worker()
    raw_stream = getattr(stdin, "buffer", stdin)
    while True:
        chunk = raw_stream.readline(MAX_LINE_BYTES + 1)
        if not chunk:
            return
        oversized = False
        if isinstance(chunk, bytes):
            if len(chunk) > MAX_LINE_BYTES:
                oversized = True
                while chunk and not chunk.endswith(b"\n"):
                    chunk = raw_stream.readline(MAX_LINE_BYTES)
        else:
            if len(chunk.encode("utf-8")) > MAX_LINE_BYTES:
                oversized = True
                while chunk and not chunk.endswith("\n"):
                    chunk = raw_stream.readline(MAX_LINE_BYTES)
        request_id, shutdown = None, False
        try:
            if oversized:
                raise ValueError(f"Request exceeds maximum line size ({MAX_LINE_BYTES} bytes)")
            line = chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
            request = json.loads(line, parse_constant=_invalid_number)
            require(isinstance(request, dict), "Expected a request object")
            require(type(request.get("id")) in (str, int), "Expected a string or integer id")
            request_id = request["id"]
            cmd = request.get("cmd")
            with redirect_stdout(sys.stderr):
                result = worker.run(cmd, request.get("args", {}))
            reply = json.dumps({"id": request_id, "ok": True, "result": result}, allow_nan=False)
            shutdown = cmd == "shutdown"
        except SystemExit as exc:
            code = exc.code
            if isinstance(code, str) and code:
                msg = code
            elif code in (None, 0):
                msg = "Worker exited unexpectedly"
            else:
                msg = f"Exited with status {code}"
            reply = json.dumps({"id": request_id, "ok": False, "error": msg}, allow_nan=False)
        except Exception as exc:
            if not isinstance(exc, ValueError):
                traceback.print_exc(file=sys.stderr)
            reply = json.dumps({"id": request_id, "ok": False, "error": str(exc) or type(exc).__name__},
                               allow_nan=False)
        print(reply, file=protocol, flush=True)
        if shutdown:
            return


def main(argv=None):
    try:
        args = build_parser().parse_args(argv)
        if args.command == "serve":
            # Keep both native writes to fd 1 and stray Python prints off the protocol stream.
            sys.stdout.flush()
            fd = sys.stdout.fileno()
            with os.fdopen(os.dup(fd), "w", encoding="utf-8", buffering=1) as protocol:
                os.dup2(sys.stderr.fileno(), fd)
                try:
                    serve(sys.stdin, protocol)
                finally:
                    sys.stdout.flush()
                    os.dup2(protocol.fileno(), fd)
        else:
            with redirect_stdout(sys.stderr):
                result = args.func(args)
            print(json.dumps(result, allow_nan=False))
        return 0
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
