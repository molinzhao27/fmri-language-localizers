"""Shared native-space anatomical regions for task and resting-state estimates."""

import numpy as np
from nibabel.freesurfer import read_annot, read_geometry
from scipy.spatial import cKDTree

import firstlevel as fl


# Locate a subject's FreeSurfer output folder (preferring ses-01 if multi-session)
def freesurfer_dir(sub):
    fs_root = fl.FMRIPREP / "sourcedata" / "freesurfer"
    for cand in [fs_root / f"sub-{sub}_ses-01", fs_root / f"sub-{sub}"] + sorted(fs_root.glob(f"sub-{sub}_*")):
        if (cand / "label" / "lh.aparc.annot").exists():
            return cand
    return None


def regions(sub, hemi):
    """Native anatomical ROIs, plus group HCP labels when their fsaverage atlas is available."""
    fh = hemi.lower() + "h"
    d = freesurfer_dir(sub)
    lab, _, names = read_annot(d / "label" / f"{fh}.aparc.annot")
    names = [x.decode() for x in names]
    w, f = read_geometry(d / "surf" / f"{fh}.white")
    p, _ = read_geometry(d / "surf" / f"{fh}.pial")
    mid = (p + w) / 2
    # Compute per-vertex surface area (one-third of each adjacent triangle)
    triangles = np.linalg.norm(np.cross(mid[f[:, 1]] - mid[f[:, 0]], mid[f[:, 2]] - mid[f[:, 0]]), axis=1) / 2
    area = np.bincount(f.ravel(), np.repeat(triangles / 3, 3), len(mid))
    # Split MTG/STG at the anterior-posterior plane of the ventral postcentral-SMG border
    border = np.unique(
        f[(lab[f] == names.index("postcentral")).any(1) & (lab[f] == names.index("supramarginal")).any(1)]
    )
    masks = {"precentral": lab == names.index("precentral")}
    if len(border):
        cutoff = mid[border[mid[border, 2] <= np.percentile(mid[border, 2], 20)], 1].mean()
        for name, key in [("middletemporal", "pMTG"), ("superiortemporal", "pSTG")]:
            masks[key] = (lab == names.index(name)) & (mid[:, 1] < cutoff)
    # Project fsaverage HCP-MMP1 parcels onto the native surface via nearest spherical vertex
    atlas_path = fl.ROOT / "atlases" / "HCP-MMP1" / f"{fh}.HCP-MMP1.annot"
    if atlas_path.exists():
        atlas, _, labels = read_annot(atlas_path)
        ref, _ = read_geometry(d.parent / "fsaverage" / "surf" / f"{fh}.sphere")
        reg, _ = read_geometry(d / "surf" / f"{fh}.sphere.reg")

        def unit(a):
            return a / np.linalg.norm(a, axis=1)[:, None]

        idx = cKDTree(unit(ref)).query(unit(reg))[1]
        for key in ["55b", "6v"]:
            masks[key] = atlas[idx] == labels.index(f"{hemi}_{key}_ROI".encode())
        masks["55b_in_precentral"] = masks["55b"] & masks["precentral"]
    return masks, area
