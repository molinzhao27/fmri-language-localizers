"""Shared native-space anatomical regions for task and resting-state estimates."""

import os
from pathlib import Path

import numpy as np
from nibabel.freesurfer import read_annot, read_geometry
from scipy.spatial import cKDTree

import firstlevel as fl


# Locate a subject's FreeSurfer output folder (preferring sub-{sub}, matching fsnative vertex parity if needed)
def freesurfer_dir(sub):
    fs_root = fl.FMRIPREP / "sourcedata" / "freesurfer"
    cands = []
    seen = set()
    for cand in [fs_root / f"sub-{sub}", fs_root / f"sub-{sub}_ses-01"] + sorted(fs_root.glob(f"sub-{sub}_*")):
        if cand not in seen and (cand / "label" / "lh.aparc.annot").exists():
            seen.add(cand)
            cands.append(cand)
    if not cands:
        return None
    if len(cands) > 1:
        ref_surf = fl.anat_file(sub, "hemi-L_white.surf.gii")
        if ref_surf is not None:
            try:
                import nibabel as nib

                n_ref = len(nib.load(ref_surf).darrays[0].data)
                for cand in cands:
                    white = cand / "surf" / "lh.white"
                    if white.exists() and len(read_geometry(white)[0]) == n_ref:
                        return cand
            except Exception:
                pass
    return cands[0]


def _fsaverage_sphere(fs_root, fh):
    """Locate fsaverage sphere surface in fMRIPrep FreeSurfer dir, $FREESURFER_HOME, or atlases/fsaverage."""
    cands = [fs_root / "fsaverage" / "surf" / f"{fh}.sphere"]
    fs_home = os.environ.get("FREESURFER_HOME")
    if fs_home:
        cands.append(Path(fs_home) / "subjects" / "fsaverage" / "surf" / f"{fh}.sphere")
    cands.append(fl.ROOT / "atlases" / "fsaverage" / "surf" / f"{fh}.sphere")
    for path in cands:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Missing fsaverage sphere ({fh}.sphere); checked: " + ", ".join(str(p) for p in cands)
    )


def regions(sub, hemi):
    """Native anatomical ROIs, plus group HCP labels when their fsaverage atlas is available."""
    fh = hemi.lower() + "h"
    d = freesurfer_dir(sub)
    if d is None:
        raise FileNotFoundError(f"No FreeSurfer directory found for sub-{sub}")
    lab, _, names = read_annot(d / "label" / f"{fh}.aparc.annot")
    names = [x.decode() for x in names]
    idx_of = {name: i for i, name in enumerate(names)}
    w, f = read_geometry(d / "surf" / f"{fh}.white")
    p, _ = read_geometry(d / "surf" / f"{fh}.pial")
    mid = (p + w) / 2
    # Compute per-vertex surface area (one-third of each adjacent triangle)
    triangles = np.linalg.norm(np.cross(mid[f[:, 1]] - mid[f[:, 0]], mid[f[:, 2]] - mid[f[:, 0]]), axis=1) / 2
    area = np.bincount(f.ravel(), np.repeat(triangles / 3, 3), len(mid))
    # Split MTG/STG at the anterior-posterior plane of the ventral postcentral-SMG border,
    # falling back deterministically to each gyrus's median Y coordinate if the border is empty.
    pc_id, smg_id = idx_of.get("postcentral"), idx_of.get("supramarginal")
    if pc_id is not None and smg_id is not None:
        border = np.unique(f[(lab[f] == pc_id).any(1) & (lab[f] == smg_id).any(1)])
    else:
        border = np.array([], dtype=int)
    masks = {"precentral": (lab == idx_of["precentral"]) if "precentral" in idx_of else np.zeros(len(lab), bool)}
    if len(border):
        cutoff = float(mid[border[mid[border, 2] <= np.percentile(mid[border, 2], 20)], 1].mean())
        for name, key in [("middletemporal", "pMTG"), ("superiortemporal", "pSTG")]:
            gyrus = (lab == idx_of[name]) if name in idx_of else np.zeros(len(lab), bool)
            masks[key] = gyrus & (mid[:, 1] < cutoff)
    else:
        for name, key in [("middletemporal", "pMTG"), ("superiortemporal", "pSTG")]:
            gyrus = (lab == idx_of[name]) if name in idx_of else np.zeros(len(lab), bool)
            if gyrus.any():
                cutoff = float(np.median(mid[gyrus, 1]))
                masks[key] = gyrus & (mid[:, 1] < cutoff)
            else:
                masks[key] = np.zeros(len(lab), bool)
    # Project fsaverage HCP-MMP1 parcels onto the native surface via nearest spherical vertex
    atlas_path = fl.ROOT / "atlases" / "HCP-MMP1" / f"{fh}.HCP-MMP1.annot"
    if atlas_path.exists():
        atlas, _, labels = read_annot(atlas_path)
        ref, _ = read_geometry(_fsaverage_sphere(d.parent, fh))
        reg, _ = read_geometry(d / "surf" / f"{fh}.sphere.reg")

        def unit(a):
            return a / np.linalg.norm(a, axis=1)[:, None]

        idx = cKDTree(unit(ref)).query(unit(reg))[1]
        for key in ["55b", "6v"]:
            masks[key] = atlas[idx] == labels.index(f"{hemi}_{key}_ROI".encode())
        masks["55b_in_precentral"] = masks["55b"] & masks["precentral"]
    return masks, area
