"""Synthetic full head and paired functional data for reproducible, private tests."""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np

from brainsight_cortex import _compute_vertex_normals, _icosphere
from brainsight_plan import LANDMARKS


SHAPE = (192, 244, 232)
OFFSET = np.array([-96., -114., -112.])


# Write mesh vertices and triangle faces as a GIFTI surface file.
def _save_gifti_surface(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    d_verts = nib.gifti.GiftiDataArray(
        np.asarray(verts, dtype=np.float32),
        intent="NIFTI_INTENT_POINTSET",
        datatype="NIFTI_TYPE_FLOAT32",
    )
    d_faces = nib.gifti.GiftiDataArray(
        np.asarray(faces, dtype=np.int32),
        intent="NIFTI_INTENT_TRIANGLE",
        datatype="NIFTI_TYPE_INT32",
    )
    gii = nib.gifti.GiftiImage(darrays=[d_verts, d_faces])
    nib.save(gii, str(path))


def _build_demo_hemisphere(hemi: str, subdiv: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a realistic folded-like synthetic cortical hemisphere mesh in native RAS+ mm."""
    unit_v, faces = _icosphere(subdiv)
    ux, uy, uz = unit_v[:, 0], unit_v[:, 1], unit_v[:, 2]

    # The oblate medial wall follows the labelled ribbon along the fissure.
    side = -1 if hemi == "L" else 1
    medial_blend = np.maximum(0., side * ux)
    x = side * (2.1 + 54.1 * medial_blend)
    y = 70.0 * uy
    z = 5.0 + 56.0 * uz

    # Smooth multi-frequency gyral/sulcal undulations (strongest on lateral/dorsal cortex)
    fold_mask = np.clip(medial_blend * 1.4, 0.0, 1.0)
    folds = (
        1.8 * np.sin(0.22 * y + 0.14 * z)
        + 1.3 * np.cos(0.18 * y - 0.25 * z + 0.12 * x)
        + 0.9 * np.sin(0.32 * x + 0.28 * y - 0.18 * z)
    ) * fold_mask

    # Displace slightly along outward direction from hemisphere center
    base = np.stack([x, y, z], axis=1)
    center = np.array([-26.0 if hemi == "L" else 26.0, 0.0, 5.0])
    radial = base - center[None, :]
    rlen = np.linalg.norm(radial, axis=1, keepdims=True)
    rdir = radial / np.maximum(rlen, 1e-6)

    pial = (base + np.clip(folds, -2.5, 1.2)[:, None] * rdir).astype(np.float32)
    mid = (pial - 1.5 * rdir).astype(np.float32)
    mid[medial_blend == 0, 0] = 3. * side
    _, faces = _compute_vertex_normals(pial, faces)
    return pial, mid, faces


def phantom(ear_y=-12.):
    """Analytical surfaces. Truth is specified here and never read by detection."""
    shape = SHAPE
    rx, ry, rz = [q.astype(np.float32) + float(o) for q, o in
                  zip(np.ogrid[tuple(slice(d) for d in shape)], OFFSET)]
    x = np.abs(rx)
    head = (rx / 72)**2 + (ry / 92)**2 + ((rz - 5) / 88)**2 <= 1
    face = (rx / 58)**2 + ((ry - 20) / 80)**2 + ((rz + 40) / 62)**2 <= 1
    head |= face & (rz < 9)
    head |= (rx / 22)**2 + ((ry - 86) / 8)**2 + ((rz - 24) / 10)**2 <= 1
    # The descending bridge joins a rounded tip. The saddle is recessed below the glabella.
    t = np.clip((12 - rz) / 34., 0, 1)
    ridge = 86 + 28 * t**1.3
    width = 5 + 9 * t
    head |= (x <= width) & (ry >= 60) & (ry <= ridge - 4 * (x / width)**2) & (rz <= 12) & (rz >= -22)
    head |= (rx / 12)**2 + ((ry - 104) / 10)**2 + ((rz + 22) / 7)**2 <= 1
    head &= ~((x < 9) & (ry > 85 + 0.22 * (rz - 12)**2) & (rz > 8) & (rz < 17))
    # Pinna, flared helix, concha, a root attached posteriorly, and a short tragus.
    dy, dz = ry - ear_y, rz + 18
    lat = x - (69 + 0.36 * np.maximum(-dy - 4, 0))
    contour = ((dy + 14) / 16)**2 + ((dz - 8) / 32)**2
    plate = (np.abs(lat - 6) <= 2.2) & (contour <= 1)
    rim = (np.abs(lat - 6) <= 3.0) & (contour <= 1) & (contour >= .76)
    concha = (((dy + 6) / 9)**2 + ((dz - 2) / 11)**2 <= 1) & (np.abs(lat - 3) <= 4)
    root = (x > 63) & (lat < 7) & (dy < -6) & (dy > -20) & (np.abs(dz) < 14)
    tragus = (((dy - 6) / 3.5)**2 + (dz / 5)**2 <= 1) & (x > 65) & (x < 75)
    head |= (plate | rim) & ~concha | root | tragus
    head &= ~((x > 70) & (((dy - 6) / 3.5)**2 + ((dz - 7) / 2.8)**2 < 1))
    canal = (dy**2 + dz**2 <= 3.5**2) & (x > 54) & (x < 81)
    head &= ~canal
    brain_r2 = (rx / 58.)**2 + (ry / 72.)**2 + ((rz - 5.) / 58.)**2
    brain = (brain_r2 <= 1.) & (x >= 1.5)
    wm = (brain_r2 <= .72) & (x >= 4.5)
    cortex_ribbon = brain & ~wm
    t1 = np.zeros(shape, np.float32)
    t1[head] = 110.
    t1[head & ~brain & (brain_r2 <= 1.22)] = 28.
    t1[cortex_ribbon] = 158.
    t1[wm] = 215.
    truth = dict(zip(LANDMARKS, [[0., 85., 12.], [0., 114., -22.],
                                [-70., ear_y + 6., -11.], [70., ear_y + 6., -11.]]))
    canals = {"L": [-69., ear_y, -18.], "R": [69., ear_y, -18.]}

    # Partition cortical ribbon into realistic FreeSurfer aparc parcels
    labels = np.zeros(shape, dtype=np.int16)
    for hemi_mask, base in ((cortex_ribbon & (rx < 0), 1000), (cortex_ribbon & (rx >= 0), 2000)):
        # Default fallback parcel (superiorfrontal / lateraloccipital)
        labels[hemi_mask & (ry >= 0)] = base + 28   # superiorfrontal
        labels[hemi_mask & (ry < 0)] = base + 11    # lateraloccipital
        # Posterior parietal
        labels[hemi_mask & (ry >= -55) & (ry < -18) & (rz >= 18)] = base + 8   # inferiorparietal
        # Supramarginal
        labels[hemi_mask & (ry >= -42) & (ry < -16) & (rz >= 2) & (rz < 26)] = base + 31  # supramarginal
        # Postcentral
        labels[hemi_mask & (ry >= -30) & (ry < -14) & (rz >= 10)] = base + 22  # postcentral
        # Precentral (speech motor & hand/dorsal motor)
        labels[hemi_mask & (ry >= -14) & (ry <= 10) & (rz >= 8)] = base + 24   # precentral
        # IFG: parsopercularis & parstriangularis
        labels[hemi_mask & (ry > 10) & (ry <= 28) & (rz >= -4) & (rz <= 28)] = base + 18  # parsopercularis
        labels[hemi_mask & (ry > 28) & (ry <= 48) & (rz >= -4) & (rz <= 26)] = base + 20  # parstriangularis
        # Temporal: superiortemporal & middletemporal
        labels[hemi_mask & (ry >= -46) & (ry <= 18) & (rz >= -14) & (rz < 10)] = base + 30  # superiortemporal
        labels[hemi_mask & (ry >= -52) & (ry <= 18) & (rz < -14)] = base + 15               # middletemporal

    return t1, brain, labels, truth, canals


# Write a complete synthetic fMRIPrep, firstlevel, and resting-state derivatives tree for sub-DEMO.
def cmd_demo(args: argparse.Namespace, *, subdivisions=4) -> dict:
    out_root = Path(args.out).expanduser().resolve()
    deriv = out_root / "derivatives"
    anat_dir = deriv / "fmriprep" / "sub-DEMO" / "ses-01" / "anat"
    func_dir = deriv / "firstlevel" / "sub-DEMO"
    anat_dir.mkdir(parents=True, exist_ok=True)
    func_dir.mkdir(parents=True, exist_ok=True)

    t1, brain, labels, truth, canals = phantom()
    shape = SHAPE
    affine = np.eye(4)
    affine[:3, 3] = OFFSET

    def _save_t1_nii(path: Path, data: np.ndarray) -> None:
        img = nib.Nifti1Image(data, affine)
        img.header.set_xyzt_units("mm")
        img.set_qform(affine, code=1)
        img.set_sform(affine, code=1)
        nib.save(img, str(path))

    t1_path = anat_dir / "sub-DEMO_ses-01_desc-preproc_T1w.nii.gz"
    _save_t1_nii(t1_path, t1)
    (anat_dir / "sub-DEMO_ses-01_desc-preproc_T1w.json").write_text('{"SkullStripped": false}\n')
    _save_t1_nii(anat_dir / "sub-DEMO_ses-01_desc-brain_mask.nii.gz", brain.astype(np.uint8))
    _save_t1_nii(anat_dir / "sub-DEMO_ses-01_desc-aparcaseg_dseg.nii.gz", labels)

    # Generate cortical surfaces
    surf_paths = {}
    for hemi in ("L", "R"):
        pial, mid, faces = _build_demo_hemisphere(hemi, subdiv=subdivisions)
        pial_path = anat_dir / f"sub-DEMO_ses-01_hemi-{hemi}_pial.surf.gii"
        mid_path = anat_dir / f"sub-DEMO_ses-01_hemi-{hemi}_midthickness.surf.gii"
        _save_gifti_surface(pial_path, pial, faces)
        _save_gifti_surface(mid_path, mid, faces)
        surf_paths[hemi] = str(pial_path)

    # Generate 2 synthetic BOLD task maps on a 2 mm native grid
    f_aff = affine @ np.diag([2.0, 2.0, 2.0, 1.0])
    f_shape = tuple(d // 2 for d in shape)
    fx, fy, fz = (q.astype(np.float32) for q in np.ogrid[tuple(slice(d) for d in f_shape)])
    frx = fx * 2.0 + affine[0, 3]
    fry = fy * 2.0 + affine[1, 3]
    frz = fz * 2.0 + affine[2, 3]
    f_brain = brain[::2, ::2, ::2]

    def _blob(cx: float, cy: float, cz: float, amp: float, sigma: float = 9.0) -> np.ndarray:
        d2 = (frx - cx) ** 2 + (fry - cy) ** 2 + (frz - cz) ** 2
        return amp * np.exp(-d2 / (2.0 * sigma ** 2))

    # Map 1: production/sprod_gt_evsem (strong L-precentral, L-parsopercularis, L-superiortemporal)
    z_prod = np.where(f_brain, 0.4, 0.0).astype(np.float32)
    z_prod += (
        _blob(-48.0, -2.0, 26.0, 7.6, 8.5)   # L-precentral speech motor / 55b
        + _blob(-46.0, 18.0, 12.0, 6.2, 8.0)  # L-parsopercularis
        + _blob(-52.0, -22.0, -2.0, 5.8, 8.5) # L-superiortemporal
        + _blob(48.0, -2.0, 24.0, 4.1, 7.5)   # R-precentral bilateral motor
    ) * f_brain

    # Map 2: almsemanticvisual/language_gt_control (strong L-parstriangularis, L-parsopercularis, L-middletemporal)
    z_lang = np.where(f_brain, 0.35, 0.0).astype(np.float32)
    z_lang += (
        _blob(-44.0, 36.0, 10.0, 8.1, 8.5)   # L-parstriangularis
        + _blob(-46.0, 18.0, 12.0, 6.5, 8.0)  # L-parsopercularis
        + _blob(-50.0, -28.0, -20.0, 7.2, 9.0) # L-middletemporal
        + _blob(-52.0, -24.0, 0.0, 5.5, 8.0)   # L-superiortemporal
    ) * f_brain

    def _save_func(name: str, arr: np.ndarray) -> None:
        img = nib.Nifti1Image(arr.astype(np.float32), f_aff)
        img.header.set_xyzt_units("mm")
        img.set_qform(f_aff, code=1)
        img.set_sform(f_aff, code=1)
        nib.save(img, str(func_dir / name))

    maps_created = [
        ("production/sprod_gt_evsem", "sub-DEMO_task-production_contrast-sprod_gt_evsem", z_prod),
        ("almsemanticvisual/language_gt_control", "sub-DEMO_task-almsemanticvisual_contrast-language_gt_control", z_lang),
    ]
    for _, prefix, arr in maps_created:
        _save_func(f"{prefix}_stat-z.nii.gz", arr)
        _save_func(f"{prefix}_ses-01_run-01_stat-z.nii.gz", arr * 0.85)
        _save_func(f"{prefix}_ses-01_run-02_stat-z.nii.gz", arr * 0.92)

    # Correlation data deliberately differ from both task maps.
    rest = deriv / "rest" / "sub-DEMO"
    rest.mkdir(mode=0o700, parents=True, exist_ok=True)
    for h in "LR":
        mid = nib.load(anat_dir / f"sub-DEMO_ses-01_hemi-{h}_midthickness.surf.gii").darrays[0].data
        centre = np.array([-50. if h == "L" else 50., -4., 24.])
        dist = np.linalg.norm(mid - centre, axis=1)
        vals = (.85 if h == "L" else .55) * np.exp(-.5 * (dist / 14.)**2) - .08
        path = rest / f"sub-DEMO_seed-55b_L_hemi-{h}_space-fsnative_desc-fc_stat-r.shape.gii"
        da = nib.gifti.GiftiDataArray(vals.astype(np.float32), intent="NIFTI_INTENT_SHAPE")
        nib.save(nib.gifti.GiftiImage(darrays=[da]), path)
        if h == "L":
            np.savez_compressed(rest / "sub-DEMO_seed_masks.npz", **{"55b_L": dist <= 8.})
    return {
        "landmark_truth": truth, "canal_truth": canals,
        "derivatives_root": str(deriv),
        "subject": "DEMO",
        "maps": [m[0] for m in maps_created] + ["rest/55b_L"],
        "surfaces": surf_paths,
    }
