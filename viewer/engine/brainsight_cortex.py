"""Validated native cortical meshes, overlays, vertex selection and FC ribbon projection."""
from __future__ import annotations

from dataclasses import dataclass
import itertools
from pathlib import Path
import warnings as _warnings

import nibabel as nib
from nibabel.affines import apply_affine
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from brainsight_plan import LABELS, NAMES, Study, Volume, as_ras, cached, read_image, require
import brainsight_skin
import brainsight_sources as src
from brainsight_v20 import Mesh, SURFACE_NAMES

# Compatibility for Python callers of the former export-only helper.
_largest_mesh_component = brainsight_skin._largest_mesh_component


def _area_weighted_normals(v, f):
    """Unit vertex normals and the unnormalized face vectors used to weight them."""
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros_like(v, dtype=np.float64)
    np.add.at(normals, f[:, 0], face_normals)
    np.add.at(normals, f[:, 1], face_normals)
    np.add.at(normals, f[:, 2], face_normals)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths = np.where(lengths > 1e-12, lengths, 1.0)
    normals /= lengths
    return normals, face_normals


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute area-weighted unit outward vertex normals; flip winding if inward."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32).copy()
    normals, face_normals = _area_weighted_normals(v, f)
    # Flip normals and triangle winding if exact signed volume is negative (inward winding).
    center = v.mean(axis=0)
    if len(f) and float(np.einsum("ij,ij->i", v[f[:, 0]] - center, face_normals).sum()) < 0.0:
        normals = -normals
        f = f[:, [0, 2, 1]]
    return normals.astype(np.float32), f.astype(np.int32)


def _compute_curvature_sulc(verts: np.ndarray, faces: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Estimate sulcal shading in [0, 1] from local normal-projected height over smoothed neighbors."""
    n = len(verts)
    if n == 0 or len(faces) == 0:
        return np.full(n, 0.5, dtype=np.float32)
    edges = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]],
        faces[:, [1, 0]],
        faces[:, [2, 1]],
        faces[:, [0, 2]],
    ])
    src = edges[:, 0]
    dst = edges[:, 1]
    deg = np.bincount(src, minlength=n).astype(np.float64)
    deg = np.where(deg > 0, deg, 1.0)
    # Four Laplacian smoothing passes approximate a local reference surface.
    smooth = verts.astype(np.float64).copy()
    for _ in range(4):
        acc = np.zeros_like(smooth)
        np.add.at(acc, src, smooth[dst])
        smooth = 0.5 * smooth + 0.5 * (acc / deg[:, None])
    height = np.sum((verts.astype(np.float64) - smooth) * normals.astype(np.float64), axis=1)
    lo, hi = np.percentile(height, [2.0, 98.0])
    if hi - lo < 1e-6:
        return np.full(n, 0.5, dtype=np.float32)
    shading = np.clip((height - lo) / (hi - lo), 0.0, 1.0)
    return shading.astype(np.float32)


# Record the actual GIFTI/FreeSurfer shading inputs, including a fallback
# morphometry file if the preferred GIFTI cannot supply usable values.
def _load_sulcal_shading(study, hemi, vertex_count, files):
    path = src.find_surface_file(study.deriv, study.subject, hemi, "sulc", study.anat_session)
    fs_hemi = hemi.lower() + "h"
    for native in (True, False):
        if not native:
            path = src.find_freesurfer_file(study.deriv, study.subject, f"surf/{fs_hemi}.sulc",
                                           study.anat_session, vertex_count)
        if path is None:
            continue
        study.hashes([path])
        files.append(path)
        try:
            values = _read_shape_gii(path) if native else nib.freesurfer.read_morph_data(str(path))
        except (ValueError, OSError, nib.filebasedimages.ImageFileError):
            continue
        sulc = np.asarray(values, dtype=np.float64)
        if len(sulc) == vertex_count and np.isfinite(sulc).all():
            # Positive in sulcal fundi in both native formats.
            scale = max(0.5 * float(np.std(sulc)), 1e-6)
            return np.clip(0.70 - 0.13 * np.tanh(sulc / scale), 0., 1.).astype(np.float32)
    return None


TASK_WEAK, MEDIAL_WALL, REST_WEAK = 1, 2, 4


# Build per-vertex bitmask for medial wall and low BOLD/rest signal (<40% coverage).
def vertex_flags(study, h):
    mesh = hemisphere(study, h)
    if mesh.flags is not None:
        return mesh.flags
    n = len(mesh.verts)
    cortex = mesh.cortex_mask
    if cortex is None:
        cortex = (mesh.labels != 0 if mesh.native and (study.has_atlas or np.any(mesh.labels))
                  else np.ones(n, dtype=bool))
    flags = (~cortex).astype(np.uint8) * MEDIAL_WALL
    if mesh.native:
        for kind, bit in (("boldSignal", TASK_WEAK), ("restSignal", REST_WEAK)):
            path = src.metric_path(study, h, kind)
            if path.is_file():
                ratio = _read_shape_gii(path)
                require(len(ratio) == n, f"{path.name}: vertex count mismatch")
                flags[cortex & (ratio < .4)] |= bit
    flags.flags.writeable = False
    mesh.flags = flags
    return flags


# Assign Desikan-Killiany parcel IDs from FreeSurfer .annot, or sample the volume atlas inward along normals.
def _load_aparc_labels(
    study: Study,
    hemi: str,
    verts: np.ndarray,
    normals: np.ndarray,
    midthickness_verts: np.ndarray | None,
) -> tuple[np.ndarray, Path | None]:
    n = len(verts)
    fs_hemi = "lh" if hemi == "L" else "rh"
    annot_path = src.find_freesurfer_file(study.deriv, study.subject, f"label/{fs_hemi}.aparc.annot",
                                             study.anat_session, n)
    if annot_path is not None:
        try:
            study.hashes([annot_path])
            annot_ids, _, annot_names = nib.freesurfer.read_annot(str(annot_path))
            if len(annot_ids) == n:
                lut = np.zeros(len(annot_names), dtype=np.int32)
                for idx, raw_name in enumerate(annot_names):
                    name = raw_name.decode("utf-8", errors="ignore") if isinstance(raw_name, bytes) else str(raw_name)
                    lut[idx] = LABELS.get(f"{hemi}-{name}", 0)
                out = np.zeros(n, dtype=np.int32)
                valid = (annot_ids >= 0) & (annot_ids < len(lut))
                out[valid] = lut[annot_ids[valid]]
                if np.any(out > 0):
                    return out, annot_path
        except (ValueError, IndexError, OSError):
            pass

    inv_aff = np.linalg.inv(study.ref.affine)
    shape = np.array(study.labels.shape, dtype=int)
    valid_min, valid_max = (1001, 1035) if hemi == "L" else (2001, 2035)
    # Exclude corpus callosum (1004/2004) from cortical labels.
    cc_id = 1004 if hemi == "L" else 2004

    def _sample_pts(pts: np.ndarray) -> np.ndarray:
        ijk = np.rint(apply_affine(inv_aff, pts)).astype(int)
        ijk = np.clip(ijk, 0, shape - 1)
        vals = study.labels[ijk[:, 0], ijk[:, 1], ijk[:, 2]].astype(np.int32)
        ok = (vals >= valid_min) & (vals <= valid_max) & (vals != cc_id)
        return np.where(ok, vals, 0).astype(np.int32)

    if midthickness_verts is not None and len(midthickness_verts) == n:
        out = _sample_pts(midthickness_verts)
    else:
        out = _sample_pts(verts - 1.0 * normals)

    missing = out == 0
    if np.any(missing):
        for depth in (2.0, 0.5, 0.0, 3.0):
            if not np.any(missing):
                break
            fill = _sample_pts(verts[missing] - depth * normals[missing])
            out[missing] = fill
            missing = out == 0
    return out, None


def _volume_centre(meta):
    """FreeSurfer's c_ras, the scanner position of the tkRAS origin, or None when not recorded.

    mris_convert writes it for tkRAS and --to-scanner output alike. fMRIPrep zeroes or drops it
    after converting to scanner RAS.
    """
    try:
        value = np.array([float(meta[f"VolGeomC_{axis}"]) for axis in "RAS"])
    except (KeyError, TypeError, ValueError):
        return None
    return value if np.isfinite(value).all() else None


# Overlap with the undilated ribbon separates frames a few mm apart, where the 80% check cannot.
# On folded template cortex a 2 mm shift costs 12% and 4.5 mm costs 45%. Aligned cortex gains
# nothing from any shift, even with eroded, lesioned or missing labels.
RIBBON_GAIN = .05
_LATTICE = np.arange(-8., 9., 2.)
_SHIFTS = np.array([d for d in itertools.product(_LATTICE, repeat=3) if np.dot(d, d) <= 64.])


def _displacement(mid, ribbon, inv_affine):
    """Find a 2 to 8 mm translation that puts materially more vertices in the ribbon, or None."""
    vox = apply_affine(inv_affine, mid[::max(1, len(mid) // 8000)])

    def fraction(shift):
        ijk = np.rint(vox + inv_affine[:3, :3] @ shift).astype(int)
        ijk = ijk[np.all((ijk >= 0) & (ijk < ribbon.shape), axis=1)]
        return np.count_nonzero(ribbon[tuple(ijk.T)]) / len(vox)

    scores = [fraction(shift) for shift in _SHIFTS]
    now, best = scores[len(scores) // 2], int(np.argmax(scores))  # the middle shift is zero
    return (_SHIFTS[best], now, scores[best]) if scores[best] >= now + RIBBON_GAIN else None


# Read vertices, triangles, any non-identity coordinate transform, GIFTI space codes and c_ras.
def _read_gifti_surface_with_space(path):
    gii = nib.load(str(path))
    coords = None
    faces = None
    coords_darray = None
    for da in gii.darrays:
        if da.intent == nib.nifti1.intent_codes["NIFTI_INTENT_POINTSET"]:
            require(coords is None, f"Multiple point arrays in {path.name}")
            coords = np.asarray(da.data, dtype=np.float32)
            coords_darray = da
        elif da.intent == nib.nifti1.intent_codes["NIFTI_INTENT_TRIANGLE"]:
            require(faces is None, f"Multiple triangle arrays in {path.name}")
            faces = np.asarray(da.data)
    require(coords is not None and faces is not None, f"Invalid GIFTI surface: {path.name}")
    require(coords.ndim == 2 and coords.shape[1] == 3, f"Bad vertex array in {path.name}")
    require(faces.ndim == 2 and faces.shape[1] == 3, f"Bad triangle array in {path.name}")

    require(0 < len(coords) <= np.iinfo(np.int32).max // 3 and np.isfinite(coords).all()
            and len(faces) > 0 and faces.dtype.kind in "iu"
            and faces.min() >= 0 and faces.max() < len(coords), f"Bad geometry in {path.name}")
    transform = None
    xformspace = 0
    dataspace = 0
    if coords_darray.coordsys is not None:
        xformspace = int(coords_darray.coordsys.xformspace)
        dataspace = int(coords_darray.coordsys.dataspace)
        matrix = np.asarray(coords_darray.coordsys.xform, dtype=float)
        require(matrix.shape == (4, 4) and np.isfinite(matrix).all()
                and np.array_equal(matrix[3], [0., 0., 0., 1.])
                and np.linalg.slogdet(matrix[:3, :3])[0] in (-1., 1.),
                f"Invalid transform in {path.name}: expected a finite, nonsingular affine")
        if not np.allclose(matrix, np.eye(4), atol=1e-5):
            transform = matrix
    return coords, faces.astype(np.int32, copy=False), transform, xformspace, dataspace, _volume_centre(coords_darray.meta)


# Subdivide a unit icosahedron to build a spherical mesh for the fallback surface.
def _icosphere(subdivisions: int = 4) -> tuple[np.ndarray, np.ndarray]:
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=np.int32,
    )
    for _ in range(subdivisions):
        mid_cache: dict[tuple[int, int], int] = {}
        new_verts = list(verts)
        new_faces = []

        def midpoint(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key in mid_cache:
                return mid_cache[key]
            m = 0.5 * (new_verts[a] + new_verts[b])
            m /= np.linalg.norm(m)
            idx = len(new_verts)
            new_verts.append(m)
            mid_cache[key] = idx
            return idx

        for a, b, c in faces:
            ab = midpoint(int(a), int(b))
            bc = midpoint(int(b), int(c))
            ca = midpoint(int(c), int(a))
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        verts = np.asarray(new_verts, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int32)
    return verts, faces


def _fallback_hemi_mesh(study: Study, hemi: str) -> tuple[np.ndarray, np.ndarray]:
    """Build a smooth fallback hemisphere mesh directly from the brain mask if pial.surf.gii is absent."""
    mask = ((study.labels >= 1001) & (study.labels <= 1035)) if hemi == "L" else ((study.labels >= 2001) & (study.labels <= 2035))
    vox = np.argwhere(mask)
    require(len(vox) > 0, f"No cortical voxels for hemisphere {hemi}")
    ras_pts = apply_affine(study.ref.affine, vox)
    center = ras_pts.mean(axis=0)
    dirs, faces = _icosphere(3)
    inv_aff = np.linalg.inv(study.ref.affine)
    shape = np.array(study.ref.shape, dtype=int)
    # Raycast outward from hemisphere centroid through brain mask
    hemi_mask = study.brain.copy()
    mid_x = int(round(ndi.center_of_mass(study.brain)[0]))
    mid_x = int(np.clip(mid_x, 1, shape[0] - 2))
    if hemi == "L":
        hemi_mask[mid_x:, :, :] = False
    else:
        hemi_mask[:mid_x, :, :] = False
    if not hemi_mask.any():
        hemi_mask = study.brain
    steps = np.linspace(0.0, 95.0, 191)
    verts = np.empty_like(dirs)
    for idx, d in enumerate(dirs):
        pts = center[None, :] + steps[:, None] * d[None, :]
        ijk = np.rint(apply_affine(inv_aff, pts)).astype(int)
        inb = np.all((ijk >= 0) & (ijk < shape), axis=1)
        ijk_c = np.clip(ijk, 0, shape - 1)
        inside = inb & hemi_mask[ijk_c[:, 0], ijk_c[:, 1], ijk_c[:, 2]]
        hit = np.nonzero(inside)[0]
        r = steps[hit[-1]] if len(hit) else 10.0
        verts[idx] = center + r * d
    return verts.astype(np.float32), faces.astype(np.int32)



@dataclass
class Hemisphere:
    verts: np.ndarray
    normals: np.ndarray
    faces: np.ndarray
    mid: np.ndarray
    labels: np.ndarray
    tree: cKDTree
    files: tuple
    native: bool
    measured_mid: bool
    alignment: float | None
    sulc: np.ndarray | None = None
    flags: np.ndarray | None = None
    white: np.ndarray | None = None
    mid_method: str | None = None
    cortex_mask: np.ndarray | None = None
    warnings: tuple = ()

    def shading(self):
        if self.sulc is None:
            self.sulc = _compute_curvature_sulc(self.verts, self.faces, self.normals)
        return self.sulc


# Load and cache a hemisphere mesh, verifying its alignment with the ipsilateral cortical atlas.
def hemisphere(study, h):
    require(h in ("L", "R"), "Use hemisphere L or R")
    if h in study.hemispheres:
        return study.hemispheres[h]

    def surface(kind):
        return src.find_surface_file(study.deriv, study.subject, h, kind, study.anat_session)

    pial = surface("pial")
    files = []
    alignment = None
    measured = False
    mid_method = None
    sulc = None
    white = cortex_mask = None
    warnings = []
    if pial is None:
        require(study.has_atlas, f"No native cortical mesh or atlas for hemisphere {h}")
        verts, faces = _fallback_hemi_mesh(study, h)
        normals, faces = _compute_vertex_normals(verts, faces)
        mid = verts - normals
    else:
        files.append(pial)
        study.hashes([pial])
        verts, faces, transform, xformspace, dataspace, c_ras = _read_gifti_surface_with_space(pial)

        def inner_surface(path):
            inner, other_faces, other_transform, _, _, other_c_ras = _read_gifti_surface_with_space(path)
            require(len(inner) == len(verts) and np.array_equal(faces, other_faces),
                    f"{h} pial and inner surface topology mismatch")
            require((transform is None and other_transform is None) or
                    (transform is not None and other_transform is not None and
                     np.allclose(transform, other_transform, atol=1e-4)), f"{h} surface transforms differ")
            require(c_ras is None or other_c_ras is None or np.allclose(c_ras, other_c_ras, atol=.01),
                    f"{h} surfaces record different c_ras values and may be in different coordinate frames")
            return inner

        mid_path, white_path = surface("midthickness"), surface("white")
        if mid_path or white_path:
            # The planner continues to use the measured mid surface when available.
            inner_paths = [p for p in (mid_path, white_path) if p is not None]
            files.extend(inner_paths)
            study.hashes(inner_paths)
            if white_path:
                white = inner_surface(white_path)
            mid = inner_surface(mid_path) if mid_path else 0.5 * (verts + white)
            measured = True
            mid_method = "midthickness" if mid_path else "pial_white_average"
        else:
            normals, faces = _compute_vertex_normals(verts, faces)
            mid = verts - normals
        if study.has_atlas:
            # Fitting in the field of view alone cannot distinguish scanner RAS from tkRAS.
            mask = study.cortex & ((study.labels < 2000) if h == "L" else (study.labels >= 2000))
            near = ndi.binary_dilation(mask, iterations=1)

            def fraction(points, envelope):
                vox = apply_affine(study.inv_affine, points)
                return float(ndi.map_coordinates(envelope.view(np.uint8), vox.T, order=0).mean())

            alignment = fraction(mid, near)
            move = transform if xformspace in (0, 1, 2) else None
            # c_ras alone leaves the frame open, because mris_convert --to-scanner keeps it.
            from_c_ras = move is None and dataspace != 1 and c_ras is not None and np.any(np.abs(c_ras) > 1e-3)
            if from_c_ras:
                move = nib.affines.from_matvec(np.eye(3), c_ras)
            if move is not None:
                # Apply the GIFTI transform when it improves alignment or resolves a valid sub-mm c_ras shift.
                candidate_verts = apply_affine(move, verts).astype(np.float32)
                # A display-only inward offset is one scanner mm even if the file uses scaled units.
                candidate = (apply_affine(move, mid).astype(np.float32) if measured
                             else candidate_verts - _compute_vertex_normals(candidate_verts, faces)[0])
                score = fraction(candidate, near)
                apply_xform = score > alignment and alignment < 0.8
                if score >= 0.8 and alignment >= 0.8:
                    distance = np.max(np.linalg.norm(candidate - mid, axis=1))
                    # Both frames pass, so compare them against the undilated cortical ribbon and the header.
                    exact_alignment = fraction(mid, mask)
                    exact_score = fraction(candidate, mask)
                    if from_c_ras:
                        # Move stored coordinates only on clear evidence.
                        apply_xform = exact_score >= exact_alignment + RIBBON_GAIN
                        if distance >= 1. and abs(exact_score - exact_alignment) < RIBBON_GAIN:
                            warnings.append(
                                f"{h} surface frame is uncertain by {distance:.1f} mm. The file records c_ras "
                                f"{np.round(c_ras, 1).tolist()} but not whether it is already applied, and both fit the "
                                "cortical ribbon about equally well. It was not added. Check the surface outline on the T1.")
                    elif distance >= 1.:
                        # A tkRAS transform translates by exactly c_ras. Any other recorded value,
                        # such as the zero left by fMRIPrep, means the transform is already applied.
                        apply_xform = (dataspace != 1 and np.allclose(move[:3, 3], c_ras, atol=.01)
                                       if c_ras is not None else dataspace != xformspace)
                        settled = (dataspace == 1 or c_ras is not None or xformspace in (1, 2)) and (
                            exact_score >= exact_alignment if apply_xform else exact_alignment >= exact_score)
                        if not settled:
                            require(exact_alignment >= exact_score + RIBBON_GAIN,
                                    f"Ambiguous scanner RAS transform for {h} surface")
                            apply_xform = False
                            warnings.append(
                                f"{h} surface: the GIFTI transform would move it {distance:.1f} mm and was not applied, "
                                f"because the stored coordinates fit the cortical ribbon better ({exact_alignment:.0%} "
                                f"against {exact_score:.0%}). Check the surface outline on the T1.")
                    else:
                        # Resolve sub-mm non-identity transforms.
                        apply_xform = (score > alignment
                                       or (score == alignment and exact_score > exact_alignment)
                                       or (xformspace in (1, 2) and dataspace != xformspace
                                           and score >= alignment and exact_score >= exact_alignment))
                if apply_xform:
                    verts = candidate_verts
                    if white is not None:
                        white = apply_affine(move, white).astype(np.float32)
                    mid, alignment = candidate, score
                    require(all(np.isfinite(points).all() for points in (verts, mid, white) if points is not None),
                            f"Invalid transformed {h} surface coordinates")
            require(alignment >= 0.8, f"{h} surface alignment failed. Only {alignment:.1%} of "
                    "midthickness vertices near ipsilateral cortex (need 80%).")
            displaced = _displacement(mid, mask, study.inv_affine)
            if displaced:
                shift, now, best = displaced
                warnings.append(
                    f"{h} surface may be displaced by about {np.linalg.norm(shift):.0f} mm. Moving it "
                    f"{', '.join(f'{x:+.0f}' for x in shift)} mm (right, anterior, superior) would raise its overlap "
                    f"with the cortical ribbon from {now:.0%} to {best:.0%}. Check the surface outline on the T1 and "
                    "the coordinate frame of the file before you use any target.")
        elif transform is not None:
            raise ValueError("A native atlas is required to resolve the GIFTI transform")
        elif dataspace != 1 and c_ras is not None and np.any(np.abs(c_ras) > 1e-3):
            warnings.append(f"{h} surface frame is unknown. The file records c_ras {np.round(c_ras, 1).tolist()} and "
                            "no native atlas is available to tell whether it is already applied.")
        # These distances are in scanner mm. A shared scaling transform can turn
        # plausible file-space separations into grossly displaced outer surfaces.
        if white is not None:
            require(np.percentile(np.linalg.norm(verts - white, axis=1), 95) < 12.,
                    f"{h} pial and white surfaces disagree")
        if measured:
            require(np.percentile(np.linalg.norm(verts - mid, axis=1), 95) < 6.,
                    f"{h} pial and midthickness surfaces disagree")
        if study.has_atlas:
            # Allow one extra voxel at the outer grey matter/CSF boundary.
            pial_alignment = fraction(verts, ndi.binary_dilation(near))
            require(pial_alignment >= .8, f"{h} pial surface alignment failed. Only {pial_alignment:.1%} "
                    "of pial vertices near ipsilateral cortex (need 80%).")
        normals, faces = _compute_vertex_normals(verts, faces)
        # Bind viewer shading to the selection even when export uses a fresh Study.
        # No sulcal scalars are baked into the embedded, blendable mesh.
        sulc = _load_sulcal_shading(study, h, len(verts), files)
        # Bind medial-wall exclusions even for a cold pick or batch export
        # that never requests the viewer's vertex flag buffers.
        mask_path = surface("cortex")
        if mask_path:
            study.hashes([mask_path])
            files.append(mask_path)
            cortex_mask = _read_shape_gii(mask_path) > 0
            require(len(cortex_mask) == len(verts), f"{mask_path.name}: vertex count mismatch")
    labels, annot = _load_aparc_labels(study, h, verts, normals, mid)
    if annot:
        files.append(annot)
    mesh = Hemisphere(verts, normals, faces, mid, labels, cKDTree(mid), tuple(files),
                      pial is not None, measured, alignment, sulc=sulc, white=white, mid_method=mid_method,
                      cortex_mask=cortex_mask, warnings=tuple(warnings))
    study.hemispheres[h] = mesh
    return mesh


def _has_native_pial(study, h):
    if h in study.hemispheres:
        return study.hemispheres[h].native
    return src.find_surface_file(study.deriv, study.subject, h, "pial", study.anat_session) is not None


def _native_hemispheres(study):
    """Use the same geometry and provenance for a cold pick, a warm viewer and a fresh export."""
    return {h: hemisphere(study, h) for h in "LR" if _has_native_pial(study, h)}


def export_reconstructions(study):
    """Collect native bilateral surfaces, their input paths and availability warnings.

    Ranges are zero-based, half-open and refer to the concatenated L then R
    buffers. Display-only surrogate hemispheres never enter a project.
    """
    meshes, warnings = [], []
    native = _native_hemispheres(study)
    files = {p for mesh in native.values() for p in mesh.files}

    def bilateral(kind):
        points, faces, normals, ranges = [], [], [], {}
        nv = nf = 0
        for h in "LR":
            mesh = native[h]
            if kind == "cortex_midthickness":
                verts = mesh.mid
                vn, tri = _compute_vertex_normals(verts, mesh.faces)
                require(np.array_equal(tri, mesh.faces), f"{h} midthickness winding disagrees with pial")
                method = mesh.mid_method
            else:
                verts, vn, tri, method = mesh.verts, mesh.normals, mesh.faces, "pial"
            ranges[h] = dict(vertex_range=[nv, nv + len(verts)], face_range=[nf, nf + len(tri)], method=method)
            points.append(verts)
            normals.append(vn)
            faces.append(tri.astype(np.int64) + nv)
            nv += len(verts)
            nf += len(tri)
        # The atlas and working grid establish the native GIFTI coordinate frame.
        sources = {**study.inputs_hash, **study.hashes(sorted(files))}
        return Mesh(SURFACE_NAMES[kind], kind, np.concatenate(points), np.concatenate(faces),
                    np.concatenate(normals), ranges, sources)

    missing = [h for h in "LR" if h not in native]
    if missing:
        warnings.append("FreeSurfer Midthickness and FreeSurfer Pial omitted. Missing native pial surface "
                        f"for {', '.join(missing)}. Approximate hemispheres are for display only.")
    else:
        unmeasured = [h for h in "LR" if not native[h].measured_mid]
        if unmeasured:
            warnings.append("FreeSurfer Midthickness omitted. Missing measured midthickness or white "
                            f"surface for {', '.join(unmeasured)}.")
        else:
            meshes.append(bilateral("cortex_midthickness"))
        meshes.append(bilateral("cortex_pial"))

    try:
        skin = study.head.mesh
        require(skin is not None, "No usable scalp mesh")
    except ValueError as exc:
        warnings.append(f"Skin reconstruction unavailable. {exc}")
    else:
        meshes.append(Mesh(SURFACE_NAMES["skin"], "skin", skin.verts, skin.faces, skin.normals,
                           sources=study.head_inputs_hash))
    return meshes, files, warnings


def _read_shape_gii(path):
    gii = nib.load(path)
    require(len(gii.darrays) == 1, f"Expected one shape array in {path.name}")
    return np.asarray(gii.darrays[0].data, dtype=np.float32).ravel()


# Load bilateral surface metric GIFTIs and verify vertex counts (and [-1, 1] bounds for rest r).
def _surface_overlay(study, key, pair, *, rest=False):
    study.hashes(pair)
    arrays = []
    for index, h in enumerate("LR"):
        require(_has_native_pial(study, h), f"{key}: missing native {h} pial surface")
        mesh = hemisphere(study, h)
        if rest:
            require(mesh.measured_mid, f"{key}: missing native {h} midthickness or white surface")
        values = _read_shape_gii(pair[index])
        require(len(values) == len(mesh.verts), f"{key}: {h} vertex count mismatch")
        if rest:
            finite = values[np.isfinite(values)]
            require(len(finite) > 0 and np.max(np.abs(finite)) <= 1.00001,
                    f"{key}: {h} has no valid correlations or r outside [-1, 1]")
        values.flags.writeable = False
        arrays.append(values)
    return tuple(arrays)


# Fetch surface overlay directly or trilinearly sample a volume map onto midthickness.
def _make_overlay(study, key):
    if key.startswith("rest/"):
        seed = key.split("/", 1)[1]
        require(seed in study.rest_seeds, f"Unknown resting-state seed map: {key}")
        return _surface_overlay(study, key, study.rest_seeds[seed], rest=True)
    require(key in study.maps or key in study.surface_maps, f"Unknown task map {key}")
    if key in study.surface_maps:
        return _surface_overlay(study, key, study.surface_maps[key])
    arrays = []
    for h in "LR":
        vox = apply_affine(study.inv_affine, hemisphere(study, h).mid)
        values = ndi.map_coordinates(study.volume(key).data, vox.T, order=1)
        values.flags.writeable = False
        arrays.append(values)
    return tuple(arrays)


def overlay(study, key):
    # Preserve missing values here so a medial wall never wins a negative-valued peak.
    return cached(study.overlays, key, 8, lambda: _make_overlay(study, key))


def myelin(study):
    """Return a validated bilateral pair and the web viewer's common display range."""
    if not hasattr(study, "_myelin"):
        paths = [src.metric_path(study, h, "myelin") for h in "LR"]
        result = (None, None)
        if all(p.is_file() for p in paths) and all(
                src.find_surface_file(study.deriv, study.subject, h, "pial", study.anat_session) for h in "LR"):
            arrays = tuple(_read_shape_gii(path) for path in paths)
            if all(len(a) == len(hemisphere(study, h).verts) for a, h in zip(arrays, "LR")):
                finite = np.concatenate([a[np.isfinite(a)] for a in arrays])
                if finite.size:
                    limits = np.percentile(finite.astype(float), [2, 98])
                    result = arrays, np.round(limits, 2).tolist()
        study._myelin = result
    return study._myelin


def run_counts(study, task):
    """Optional run coverage for AR(1) surfaces, separate from missing values."""
    if not hasattr(study, "_run_counts"):
        study._run_counts = {}
    if task not in study._run_counts:
        path = src.coverage_path(study, task)
        counts = None
        if path.is_file():
            with np.load(path, allow_pickle=False) as archive:
                if "runs" in archive:
                    counts = int(archive["runs"]), {h: archive[h] for h in "LR"}
                    for h, a in counts[1].items():
                        require(a.shape == (len(hemisphere(study, h).verts),), "Run count vertex mismatch")
        study._run_counts[task] = counts
    return study._run_counts[task]


def _volume_mask(study, task, version, path, image, data):
    # The processing tree has full GLS estimates. The review Mac receives only
    # the web report's compressed masks, including in-mask z scores equal to 0.
    runs = path.parent / "runs.npz"
    coverage = src.coverage_path(study, task)
    if version == "blockVolume" and runs.is_file():
        with np.load(runs, allow_pickle=False) as archive:
            mask = archive["mask"]
            if "affine" in archive:
                require(np.allclose(archive["affine"], image.affine, atol=1e-4), f"{task}: GLS mask affine mismatch")
    elif coverage.is_file():
        with np.load(coverage, allow_pickle=False) as archive:
            if version not in archive:
                return np.isfinite(data) & (data != 0)
            require(np.allclose(archive[version + "_affine"], image.affine, atol=1e-4),
                    f"{task}: coverage affine mismatch")
            mask = archive[version]
    else:
        return np.isfinite(data) & (data != 0)
    require(mask.shape == image.shape, f"{task}: coverage mask grid mismatch")
    return mask


def _sample_volume(mesh, image, data, mask):
    """Nilearn depth sampling on the original map grid, without a Nilearn dependency."""
    if mesh.white is None:
        points = mesh.mid[:, None, :]
    else:
        # Sample 6 evenly spaced depths from pial to white matter and average valid hits.
        steps = np.linspace(0., 1., 6)[None, :, None]
        points = mesh.verts[:, None, :] + steps * (mesh.white - mesh.verts)[:, None, :]
    valid_vox = np.asarray(mask, dtype=bool) & np.isfinite(data)
    if not valid_vox.any():
        values = np.full(len(points), np.nan, np.float32)
        values.flags.writeable = False
        return values
    clean_data = np.where(valid_vox, data, 0.0).astype(np.float32)
    vox = apply_affine(np.linalg.inv(image.affine), points)
    valid = ((vox >= 0) & (vox <= np.asarray(image.shape) - 1)).all(axis=-1)
    grid = [np.arange(size) for size in image.shape]

    def sample(array):
        interp = RegularGridInterpolator(grid, array, bounds_error=False, fill_value=np.nan)
        values = interp(vox)
        keep = valid & np.isfinite(values)
        n = keep.sum(axis=1)
        return np.divide(np.where(keep, values, 0.).sum(axis=1), n,
                         out=np.full(len(n), np.nan), where=n > 0)

    # Normalize by mask coverage and drop vertices with less than 50% in-mask support.
    coverage = sample(valid_vox.astype(np.float32))
    raw = sample(clean_data)
    values = np.divide(raw, coverage, out=np.full(len(raw), np.nan, np.float32), where=coverage >= .5)
    values.flags.writeable = False
    return values


def _volume_overlay(study, key, version, path):
    image, data = read_image(path, functional=True, allow_missing=True)
    mask = _volume_mask(study, key.split("/", 1)[0], version, path, image, data)
    return tuple(_sample_volume(hemisphere(study, h), image, data, mask) for h in "LR")


# Pick the requested map version or the highest-priority model available for this key.
def viewer_version(study, key, version=None):
    if key == "myelin" or key.startswith("rest/"):
        require(version is None, "--version only applies to task maps")
        return "myelin" if key == "myelin" else "rest"
    maps = study.task_versions.get(key)
    require(maps, f"Unknown task map {key}")
    if version is not None:
        require(version in maps, f"{key}: unavailable version {version}")
        return version
    # Preserve GLS over AR(1), and native surface over volume within each model.
    return next(v for v in ("block", "blockVolume", "surface", "smoothed", "runT", "unsmoothed") if v in maps)


def viewer_overlay(study, key, version):
    """Cache display versions independently from the planner's immutable selection."""
    if version == "myelin":
        arrays, _ = myelin(study)
        require(arrays is not None, "No matching bilateral myelin maps")
        return arrays
    if version == "rest":
        return overlay(study, key)
    source = study.task_versions[key][version]
    if isinstance(source, tuple):
        if source == study.surface_maps.get(key):
            return overlay(study, key)
        return cached(study.overlays, (key, version), 8, lambda: _surface_overlay(study, key, source))
    if (study.has_atlas and source == study.maps.get(key) and key not in study.surface_maps
            and all(hemisphere(study, h).white is None for h in "LR")):
        return overlay(study, key)  # Legacy midthickness sampling and volume LRU.
    return cached(study.overlays, (key, version), 8, lambda: _volume_overlay(study, key, version, source))


def seed_mask_path(study):
    sub = "sub-" + study.subject
    return study.deriv / "rest" / sub / f"{sub}_seed_masks.npz"


# Check whether a cortical vertex lies inside the resting-state seed mask.
def seed_membership(study, seed, h, vertex):
    path = seed_mask_path(study)
    if not path.is_file():
        return None
    # The pipeline's two unsuffixed original language seeds are both left-sided.
    seed_h = seed[-1] if seed.endswith(("_L", "_R")) else (
        "L" if seed in ("lang_ifg", "lang_ptemp") else None)
    if seed_h and h != seed_h:
        return False
    if seed not in study._seed_masks:
        with np.load(path, allow_pickle=False) as archive:
            if seed not in archive:
                return None
            mask = np.asarray(archive[seed], dtype=bool)
        study._seed_masks[seed] = mask
    mask = study._seed_masks[seed]
    require(mask.ndim == 1 and len(mask) == len(hemisphere(study, h).mid), "Seed mask vertex count mismatch")
    return bool(mask[vertex])


def rest_volume(study, deriv, seed):
    """Project an FC pair only onto ipsilateral labelled cortex within 3 mm of midthickness."""
    require(study.deriv == src.resolve_derivatives(deriv), "Rest FC derivatives root mismatch")
    key = f"rest/{seed}"
    pair = overlay(study, key)
    files = list(study.rest_seeds[seed])
    data = np.zeros(study.ref.shape, dtype=np.float32)
    coverage = {}
    for h, values in zip("LR", pair):
        mesh = hemisphere(study, h)
        files.extend(mesh.files)
        mask = study.cortex & ((study.labels < 2000) if h == "L" else (study.labels >= 2000))
        voxels = np.argwhere(mask)
        distance, idx = mesh.tree.query(apply_affine(study.ref.affine, voxels), distance_upper_bound=3.)
        within = np.isfinite(distance)
        val = values[idx[within]]
        coverage[h] = float(np.isfinite(val).sum() / len(voxels))
        require(coverage[h] > 0, f"{key}: no mapped {h} cortical voxels")
        data[tuple(voxels[within].T)] = np.where(np.isfinite(val), val, 0.)
    if seed_mask_path(study).is_file():
        files.append(seed_mask_path(study))
    info = {"key": key, "map_kind": "rest", "unit": "r", "model": "rest_fc",
            "source": [study.source_key(p) for p in study.rest_seeds[seed]],
            "method": "ipsilateral nearest midthickness, cortical ribbon <3 mm, missing to zero",
            "coverage": coverage}
    data.flags.writeable = False
    return Volume(key, data, (), tuple(files), study.hashes(files), info, float(data.max()))


def _adjacency(mesh):
    """Build a symmetric boolean graph so shared edges occur only once."""
    if not hasattr(mesh, "_adjacency"):
        a = mesh.faces.ravel()
        b = mesh.faces[:, [1, 2, 0]].ravel()
        graph = csr_matrix((np.ones(len(a), bool), (a, b)), shape=(len(mesh.mid),) * 2)
        mesh._adjacency = graph.maximum(graph.T)
    return mesh._adjacency


def _alignment_geometry(mesh):
    """Cache metric geometry on measured mid, or on native pial itself."""
    if not hasattr(mesh, "_alignment_geometry"):
        # Without an inner surface, mesh.mid is a synthetic display offset.
        tree = mesh.tree if mesh.measured_mid else cKDTree(mesh.verts)
        points = tree.data
        normals, cross = _area_weighted_normals(points, mesh.faces)
        # A cross product has twice the face area, shared among three vertices.
        share = np.linalg.norm(cross, axis=1) / 6.
        area = sum(np.bincount(ids, weights=share, minlength=len(points)) for ids in mesh.faces.T)
        graph = _adjacency(mesh).astype(float)
        rows = np.repeat(np.arange(len(points)), np.diff(graph.indptr))
        graph.data[:] = np.linalg.norm(points[rows] - points[graph.indices], axis=1)
        mesh._alignment_geometry = tree, normals.astype(np.float32), area, graph
    return mesh._alignment_geometry


def _handle_polarity(study, h, z, handle, warnings):
    """Choose a sign using the unpitched head frame, or scanner RAS if unavailable."""
    from brainsight_head import MAX_MSP_RMS

    try:
        frame = getattr(getattr(study, "head", None), "frame", None)
    except ValueError:  # A small brain mask may not support a symmetry fit.
        frame = None
    if frame is not None and getattr(frame, "rms", 0.) > MAX_MSP_RMS:
        frame = None
    if frame is None:
        right, anterior, superior = np.eye(3)
        warnings.append("Head symmetry unavailable. Handle preference uses scanner RAS axes.")
    else:
        right = np.asarray(frame.x, dtype=float)
        require(right.shape == (3,) and abs(np.linalg.norm(right) - 1.) < 1e-6 and abs(right[1]) < 1.,
                "Invalid head symmetry axis")
        anterior, superior = brainsight_skin.unpitched_axes(right)
    side = -1. if h == "L" else 1.
    pref = -anterior + .25 * side * right - .25 * superior
    pref -= (pref @ z) * z
    length = np.linalg.norm(pref)
    if length < .25:
        # Primary preference nearly aligns with z (posterior temporo-occipital singularity cone).
        # Use a deterministic secondary tangent axis so small normal perturbations never flip 180°.
        ambiguous_sign = True
        secondary = -superior - ((-superior) @ z) * z
        sec_len = np.linalg.norm(secondary)
        if sec_len <= 1e-12:
            secondary = side * right - ((side * right) @ z) * z
            sec_len = np.linalg.norm(secondary)
        sec_score = float(handle @ (secondary / sec_len)) if sec_len > 1e-12 else 0.
        if sec_score < 0. or (sec_score == 0. and tuple(handle) < tuple(-handle)):
            handle = -handle
        score = 0.
    else:
        score = float(handle @ (pref / length))
        if score < 0. or (score == 0. and tuple(handle) < tuple(-handle)):
            handle = -handle
        ambiguous_sign = abs(score) < .10
    if ambiguous_sign:
        warnings.append("Gyrus handle polarity is ambiguous. Review the direction or flip by 180°.")
    if handle @ anterior >= 0.:
        warnings.append("The suggested handle points anteriorly. Review face and coil access.")
    return handle, min(1., abs(score))


def _alignment_site(study, p, site, region):
    """Resolve the selected side and vertex without using the sign of scanner R."""
    site = {} if site is None else site
    require(isinstance(site, dict), "Invalid cortical selection")
    h, vertex = site.get("hemisphere"), site.get("surface_vertex")
    require(h in (None, "L", "R"), "Use hemisphere L or R")
    if vertex is not None:
        require(h is not None and isinstance(vertex, (int, np.integer)) and not isinstance(vertex, bool)
                and vertex >= 0, "Invalid surface vertex or hemisphere")
        vertex = int(vertex)
    if site.get("vertex") is not None:
        require(type(site["vertex"]) is int and site["vertex"] == vertex, "Stale clicked surface vertex")
    if site.get("ras") is not None:
        require(np.allclose(as_ras(site["ras"]), p, rtol=0., atol=1e-6), "Stale cortical selection")
    if site.get("ijk") is not None:
        require(tuple(site["ijk"]) == study.voxel(p), "Selection and voxel disagree")
    region = region if region is not None else site.get("region")
    if region is not None and region != "custom":
        require(isinstance(region, str) and region.startswith(("L-", "R-")), "Invalid cortical region")
        require(h is None or h == region[0], "Selection and region hemispheres disagree")
        h = region[0]
    if hasattr(study, "labels"):
        label = NAMES.get(int(study.labels[study.voxel(p)]))
        if label is not None:
            require(h is None or h == label[0], "Selection and cortical label hemispheres disagree")
            h = label[0]
    return h, vertex


def align_coil_to_gyrus(study, p_target, z_axis, *, site=None, region=None):
    """Fit one handle line to a connected, ipsilateral 10 mm cortical patch."""
    from brainsight_trajectory import _wrap_degrees, axes_from_normal

    p = as_ras(p_target)
    frame = axes_from_normal(z_axis, 0.)
    x0, y0, z = frame
    h, vertex = _alignment_site(study, p, site, region)
    warnings = []
    result = dict(gyrus_angle=None, gyrus_coherence=None, gyrus_trace=None, gyrus_sign_score=None,
                  alignment_method="mid_normal_tensor_v1", alignment_status="unavailable",
                  alignment_vertex=vertex, alignment_hemisphere=h, alignment_source=None,
                  alignment_warnings=warnings)

    def fallback(reason, status="unavailable"):
        result["alignment_status"] = status
        warnings.append(f"Gyrus alignment unavailable. {reason}")
        return result

    if h is None:
        return fallback("No ipsilateral cortical label or selected hemisphere.")
    if not hasattr(study, "hemispheres") or not _has_native_pial(study, h):
        return fallback(f"No native {h} cortical surface.")
    mesh = hemisphere(study, h)  # Preserve native topology and scanner alignment errors.
    require(mesh.native, "Native cortical surface changed during selection. Reload.")
    if mesh.files:
        require(all(stamp is not None and study._input_stamps.get(path) == stamp
                    for path, stamp in src.fingerprint(mesh.files).items()),
                "Source files changed. Reload.")
    if mesh.measured_mid:
        averaged = mesh.mid_method in ("pial_white_average", "pial_white_mid")
        result["alignment_source"] = "pial_white_mid" if averaged else "midthickness"
    else:
        result.update(alignment_source="pial", alignment_method="pial_normal_tensor_v1")
    tree, normals, area, graph = _alignment_geometry(mesh)
    if vertex is None:
        vertex = int(tree.query(p)[1])
        result["alignment_vertex"] = vertex
    require(vertex < tree.n, f"Invalid {h} surface vertex {vertex}")
    cortex = mesh.cortex_mask if mesh.cortex_mask is not None else mesh.labels != 0
    if not cortex[vertex] or np.linalg.norm(tree.data[vertex] - p) > 3. + 1e-6:
        return fallback("The selected site needs a cortical vertex within 3 mm.")

    # A path of length <=10 mm cannot leave the Euclidean ball. Restrict the
    # graph before Dijkstra to exclude the medial wall and disconnected banks.
    ids = np.sort(tree.query_ball_point(tree.data[vertex], 10.))
    ids = ids[cortex[ids]]
    distance = dijkstra(graph[ids][:, ids], indices=np.searchsorted(ids, vertex), limit=10.)
    keep = np.isfinite(distance)
    ids, distance = ids[keep], distance[keep]
    weights = area[ids] * np.exp(-distance**2 / 50.)
    total = weights.sum()
    require(total > 0. and np.isfinite(total), "Invalid cortical patch area")
    n_eff = total**2 / (weights @ weights)
    # Retain projection magnitude. Opposite walls reinforce the same line,
    # while normals almost parallel to Z contribute very little evidence.
    projected = normals[ids] @ frame[:2].T
    tensor = projected.T @ (weights[:, None] * projected) / total
    eigen, vectors = np.linalg.eigh(tensor)
    trace = float(eigen.sum())
    coherence = float(np.clip((eigen[1] - eigen[0]) / trace, 0., 1.)) if trace > 0. else 0.
    result.update(gyrus_coherence=coherence, gyrus_trace=trace)
    if n_eff < 10.:
        return fallback("Fewer than 10 effective cortical samples.", "low_coherence")
    if trace < .05:
        return fallback("Projected cortical normals have too little energy (trace < 0.05).", "low_coherence")
    if coherence < .30:
        return fallback("Low coherence of the gyrus direction (< 0.30).", "low_coherence")

    handle = vectors[:, -1] @ frame[:2]
    handle, score = _handle_polarity(study, h, z, handle / np.linalg.norm(handle), warnings)
    y = -handle
    angle = _wrap_degrees(np.degrees(np.arctan2(-y @ x0, y @ y0)))
    require(np.linalg.norm(axes_from_normal(z, angle)[1] - y) <= 1e-9, "Invalid gyrus handle rotation")
    result.update(gyrus_angle=angle, gyrus_sign_score=score,
                  alignment_status="ambiguous_sign" if score < .10 else "ok")
    return result


def _same_bank(mesh, vertex, candidates):
    """A spatial neighbour across a fold may be distant along the surface.

    Require the candidate's closest mid-surface vertex to be reachable through
    local triangle edges without leaving the 4 mm neighbourhood of the click.
    """
    nearest = mesh.tree.query(candidates)[1]
    if np.all(nearest == vertex):
        return np.ones(len(candidates), bool)
    graph = _adjacency(mesh)
    allowed = set(mesh.tree.query_ball_point(mesh.mid[vertex], 4.))
    pending = [vertex]
    found = {vertex}
    while pending:
        v = pending.pop()
        for u in graph.indices[graph.indptr[v]:graph.indptr[v + 1]]:
            if u not in found and u in allowed:
                found.add(u)
                pending.append(u)
    return np.array([v in found for v in nearest])


# Snap a coordinate to the nearest eligible cortical voxel within max_dist_mm on the same sulcal bank.
def snap_to_cortex(study, ras, max_dist_mm=3., h=None, mesh=None, vertex=None, parcel=None):
    p = study.voxel(ras)
    # Measure from voxel centre when snapping a slice/RAS coordinate without a vertex
    # so re-submitting the returned voxel centre is strictly idempotent.
    pos = apply_affine(study.inv_affine, ras) if vertex is not None else np.asarray(p, dtype=float)
    radius = int(np.ceil(max_dist_mm))
    lo = np.maximum(np.array(p) - radius, 0)
    crop = tuple(slice(a, b + radius + 1) for a, b in zip(lo, p))
    labels = study.labels[crop]
    eligible = study.cortex[crop].copy()
    if h:
        eligible &= (labels < 2000) if h == "L" else (labels >= 2000)
    if parcel is not None:
        eligible &= labels == parcel
    cand = np.argwhere(eligible) + lo
    distances = np.linalg.norm(cand - pos, axis=1)
    order = np.argsort(distances)
    valid = cand[order[distances[order] <= max_dist_mm + 1e-6]]
    if vertex is not None and len(valid):
        valid = valid[_same_bank(mesh, vertex, apply_affine(study.ref.affine, valid))]
    if len(valid):
        return tuple(int(v) for v in valid[0])
    require(h is None and parcel is None and vertex is None,
            "No cortex on the selected hemisphere and bank in the same parcel within 3 mm")
    sl = tuple(slice(max(0, c - 2), c + 3) for c in p)
    require(study.brain[sl].any(), "Custom target must be on or adjacent to cortex")
    return p


def locate(study, key, threshold, *, ras=None, peak=None, h=None, vertex=None, region=None):
    """Resolve a surface or slice click without changing its requested map, side or parcel."""
    rest = key.startswith("rest/")
    require(h in (None, "L", "R"), "Use hemisphere L or R")
    require((peak is not None) != (ras is not None or vertex is not None),
            "Supply a click (--ras or --hemisphere and --vertex) or --peak-in-region")
    if peak is not None:
        require(peak in study.parcels, f"Unknown cortical parcel: {peak}")
        require(h is None or h == peak[0], "Peak and hemisphere disagree")
        h = peak[0]
        if rest:
            values = overlay(study, key)[0 if h == "L" else 1]
            valid = (hemisphere(study, h).labels == LABELS[peak]) & np.isfinite(values)
            require(valid.any(), f"No finite r vertices in {peak}")
            vertex = int(np.argmax(np.where(valid, values, -np.inf)))
        else:
            ijk = tuple(study.peak(peak, threshold))
            ras = study.ras(ijk)

    if vertex is not None:
        require(h is not None, "--vertex requires --hemisphere L or R")
        mesh = hemisphere(study, h)
        require(type(vertex) is int and 0 <= vertex < len(mesh.mid), f"Invalid {h} vertex {vertex}")
        require(mesh.native, "Vertex picking requires a native surface")
        parcel = int(mesh.labels[vertex])
        require(parcel in NAMES, "No cortical parcel at this surface vertex")
        click = mesh.mid[vertex]
        if ras is not None:
            point = as_ras(ras)
            require(min(np.linalg.norm(point - click), np.linalg.norm(point - mesh.verts[vertex])) <= 6.,
                    "Click and chosen vertex do not agree")
        ijk = snap_to_cortex(study, click, h=h, mesh=mesh, vertex=vertex, parcel=parcel)
    elif peak is None:
        click = ras
        if region == "custom":
            p = study.voxel(ras)
            sl = tuple(slice(max(0, c - 2), c + 3) for c in p)
            require(study.brain[sl].any(), "Custom target must be on or adjacent to cortex")
            ijk = p
        else:
            parcel = None
            if region:
                require(region in LABELS, f"Unknown cortical parcel: {region}")
                parcel = LABELS[region]
                label = NAMES.get(int(study.labels[study.voxel(ras)]))
                require(label is None or label == region, f"Expected {region}, found {label}")
            ijk = snap_to_cortex(study, ras, h=h, parcel=parcel)
    else:
        click = ras
    snapped = study.ras(ijk)
    volume_label = NAMES.get(int(study.labels[ijk]), "custom")
    if region and region != "custom":
        require(region == volume_label, f"Expected {region}, found {volume_label}")
    chosen = region or volume_label
    if h is None and volume_label != "custom":
        h = volume_label[0]
    if rest:
        require(h and volume_label != "custom", "Rest FC targets require a labelled cortical voxel")
    projected = float(study.z[ijk])
    surface_value = surface_label = index = None
    in_seed = None
    warnings = []
    if h and _has_native_pial(study, h):
        mesh = hemisphere(study, h)
        warnings.extend(mesh.warnings)
        if vertex is not None:
            index = vertex
        else:
            query_tree = mesh.tree if mesh.measured_mid else _alignment_geometry(mesh)[0]
            index = int(query_tree.query(snapped)[1])
        surface_label = NAMES.get(int(mesh.labels[index]))
        # A task peak or slice pick is defined by its volume. Comparing it to a
        # bilateral overlay is optional, while rest and vertex picks stay strict.
        other = "R" if h == "L" else "L"
        if rest or vertex is not None or _has_native_pial(study, other):
            raw = float(overlay(study, key)[0 if h == "L" else 1][index])
            if np.isfinite(raw):
                surface_value = raw
        elif key in study.surface_maps:
            warnings.append(f"Surface comparison unavailable. Missing native {other} pial surface.")
        if rest:
            require(surface_value is not None, "No finite r at the selected vertex")
            in_seed = seed_membership(study, key[5:], h, index)
            if in_seed:
                warnings.append("Target is inside the seed mask. Its correlation includes the seed itself.")
            elif in_seed is None:
                reason = ("the seed mask file has no entry for this seed" if seed_mask_path(study).is_file()
                          else "the seed mask file is missing")
                warnings.append(f"Seed membership is unknown because {reason}; the peak may lie inside the seed.")
    value = surface_value if rest else projected
    disagree = bool(surface_value is not None and (projected >= threshold) != (surface_value >= threshold))
    if disagree:
        warnings.append("Surface and volume values are on opposite sides of the threshold.")
    mismatch = surface_label is not None and surface_label != volume_label
    if mismatch:
        warnings.append("Surface and volume parcels differ.")
    member = bool(study.cortex[ijk] and value >= threshold)
    volume_member = bool(study.cortex[ijk] and projected >= threshold)
    return {
        "key": key, "threshold": threshold, "model": study.map_info["model"],
        "map_kind": "rest" if rest else "task", "unit": "r" if rest else "z",
        "ras": snapped, "ijk": list(ijk), "hemisphere": h, "vertex": vertex,
        "surface_vertex": index, "snap_mm": float(np.linalg.norm(np.array(snapped) - click)),
        "surface_label": surface_label, "volume_label": volume_label, "label_mismatch": mismatch,
        "region": chosen, "z": value, "value": value, "rest_r": value if rest else None,
        "surface_value": surface_value, "volume_value": projected,
        "z_surface": None if rest else surface_value, "z_volume": None if rest else projected,
        "volume_map": None if rest else key, "run_z": study.evidence(ijk),
        "in_roi": member, "volume_in_roi": volume_member, "requires_override": not (member and volume_member),
        "threshold_disagreement": disagree, "in_seed": in_seed, "warnings": warnings,
    }


def display_files(study, key):
    """Bind a selection to the same native geometry regardless of request order."""
    native = _native_hemispheres(study)
    files = [p for mesh in native.values() for p in mesh.files]
    if len(native) == 2:
        files.extend(study.surface_maps.get(key, ()))
    return files


def lesion_vertices(study, h, mesh, *, warnings=None):
    """Use fsnative GIFTI only when provenance metadata matches and agrees with scanner-RAS volume projection."""
    lesion = study.lesion
    projected = _project_lesion(study, mesh)
    path = lesion.paths.get(h)
    if path and mesh.native:
        image = nib.load(path)
        # Require explicit, matching provenance metadata so untagged or stale GIFTIs never override a new mask.
        if (image.meta.get("LesionMaskSHA256") != lesion.info["mask_sha256"]
                or image.meta.get("LesionSource") != lesion.info["source"]):
            return projected
        require(len(image.darrays) == 1, f"{path.name}: expected one lesion array")
        values = image.darrays[0].data
        require(values.shape in ((len(mesh.verts),), (len(mesh.verts), 1))
                and np.all((values == 0) | (values == 1)), f"{path.name}: invalid binary vertex mask")
        gifti = values.ravel().astype(np.uint8)
        g_sum, p_sum = int(gifti.sum()), int(projected.sum())
        if g_sum or p_sum:
            dice = (2.0 * int((gifti & projected).sum())) / (g_sum + p_sum)
            if dice < 0.5:
                msg = (f"{path.name}: {h} surface lesion GIFTI disagrees with scanner-RAS volume "
                       f"projection (Dice={dice:.3f} < 0.50); falling back to volume projection.")
                if warnings is not None and msg not in warnings:
                    warnings.append(msg)
                if hasattr(lesion, "warnings") and msg not in lesion.warnings:
                    lesion.warnings.append(msg)
                _warnings.warn(msg, UserWarning, stacklevel=2)
                return projected
        return gifti
    return projected


def _project_lesion(study, mesh):
    result = np.zeros(len(mesh.verts), np.uint8)
    inner = mesh.white if mesh.white is not None else (mesh.mid - 1.5 * mesh.normals)
    for fraction in (0., .25, .5, .75, 1.):
        points = inner + fraction * (mesh.verts - inner)
        voxels = apply_affine(study.inv_affine, points)
        result |= ndi.map_coordinates(study.lesion.mask, voxels.T, order=0, mode="grid-constant")
    return result
