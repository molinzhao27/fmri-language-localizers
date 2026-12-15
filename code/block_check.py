"""ProdLoc block estimates and conservative visit-level sign sensitivity.

Never permute photographs or mirror positions as if randomized. Whole visits are
the sign units. With two visits the two-sided resolution cannot beat 0.5.
These are exploratory diagnostics conditional on independent symmetric visit errors.
"""

from itertools import product
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.freesurfer import read_annot, read_geometry
from nilearn.glm.first_level import make_first_level_design_matrix, run_glm
from nilearn.glm.contrasts import compute_contrast, expression_to_contrast_vector
from scipy.spatial import cKDTree

import firstlevel as fl
import resting_state as rs
import surface_glm as sg
from validate import OUT, session_of


def regions(sub, hemi):
    """Native anatomical ROIs, plus group HCP labels when their fsaverage atlas is available."""
    fh = hemi.lower() + "h"
    d = rs.freesurfer_dir(sub)
    lab, _, names = read_annot(d / "label" / f"{fh}.aparc.annot")
    names = [x.decode() for x in names]
    w, f = read_geometry(d / "surf" / f"{fh}.white")
    p, _ = read_geometry(d / "surf" / f"{fh}.pial")
    mid = (p + w) / 2
    triangles = np.linalg.norm(np.cross(mid[f[:, 1]] - mid[f[:, 0]], mid[f[:, 2]] - mid[f[:, 0]]), axis=1) / 2
    area = np.bincount(f.ravel(), np.repeat(triangles / 3, 3), len(mid))
    border = np.unique(
        f[(lab[f] == names.index("postcentral")).any(1) & (lab[f] == names.index("supramarginal")).any(1)]
    )
    masks = {"precentral": lab == names.index("precentral")}
    if len(border):
        cutoff = mid[border[mid[border, 2] <= np.percentile(mid[border, 2], 20)], 1].mean()
        for name, key in [("middletemporal", "pMTG"), ("superiortemporal", "pSTG")]:
            masks[key] = (lab == names.index(name)) & (mid[:, 1] < cutoff)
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


def sign_check(values):
    """Columns are the full ROI × contrast family. Same sign per visit across all columns."""
    if not np.isfinite(values).all():
        raise ValueError("Unbalanced family of visit effects")
    n = len(values)
    if n < 2:
        return np.full(values.shape[1], np.nan)
    signs = (
        np.asarray(list(product([-1.0, 1.0], repeat=n)))
        if n <= 14
        else np.random.default_rng(0).choice([-1.0, 1.0], (10000, n))
    )
    scale = np.maximum(np.linalg.norm(values, axis=0), 1e-12)
    observed = abs(values.sum(0)) / scale
    maxima = (abs(signs @ values) / scale).max(axis=1)
    add = int(n > 14)
    return ((maxima[:, None] >= observed - 1e-10).sum(0) + add) / (len(signs) + add)


CONTRASTS = {
    "sprod_gt_fix": ("sprod", None),
    "artic_gt_fix": ("artic", None),
    "sprod_gt_evsem": ("sprod", "evsem"),
    "sprod_gt_wprod": ("sprod", "wprod"),
    "artic_gt_wcomp": ("artic", "wcomp"),
}


def check(sub):
    runs = fl.runs_for(sub, "production")
    if not runs:
        return
    spec = fl.TASKS["production"]
    out = OUT / f"sub-{sub}"
    out.mkdir(parents=True, exist_ok=True)
    blocks = []
    for h in "LR":
        masks, area = regions(sub, h)
        cortex = nib.load(fl.anat_file(sub, f"hemi-{h}_desc-cortex_mask.label.gii")).darrays[0].data > 0
        valid = cortex.copy()
        matrices = []
        for b in runs:
            raw = np.stack([d.data for d in nib.load(sg.surface_run(b, h)).darrays], axis=1)
            avg = raw.mean(1)
            ok = cortex & (avg > 0.1 * np.median(avg[cortex & (avg > 0)]))
            valid &= ok
            matrices.append(100 * (raw / np.where(ok, avg, 1)[:, None] - 1))
        keys = list(masks)
        weights = np.array([masks[k] * area * valid for k in keys])
        if np.any(weights.sum(1) == 0):
            raise ValueError(f"No usable cortex for {sub} {h} in a production ROI")
        weights /= weights.sum(1)[:, None]
        for b, raw in zip(runs, matrices):
            y = (weights[:, valid] @ raw[valid]).T
            tr, sr = fl.timing(b)
            ev = fl.task_events(b, spec["conditions"], model_presses=True)
            ix = ev.trial_type.isin(spec["labels"])
            ids = list(ev.loc[ix, "trial_type"])
            names = [f"b{i:02d}" for i in range(len(ids))]
            ev.loc[ix, "trial_type"] = names
            stem = b.name.split("_space-")[0]
            conf, _ = fl.confounds_for(b.parent / f"{stem}_desc-confounds_timeseries.tsv")
            x = make_first_level_design_matrix(
                (np.arange(len(y)) + sr) * tr,
                ev,
                hrf_model=fl.HRF_MODEL,
                drift_model="cosine",
                high_pass=fl.high_pass(spec),
                add_regs=conf.to_numpy(),
                add_reg_names=list(conf.columns),
            )
            if np.linalg.matrix_rank(x.to_numpy()) != x.shape[1]:
                raise ValueError(f"Block design rank failure for {stem}")
            labs, res = run_glm(y, x.to_numpy(), noise_model=fl.NOISE_MODEL)
            for i, (name, condition) in enumerate(zip(names, ids)):
                con = compute_contrast(labs, res, expression_to_contrast_vector(name, list(x.columns)))
                for key, beta, var in zip(keys, con.effect.ravel(), con.variance.ravel()):
                    blocks.append(
                        dict(
                            visit=session_of(b) or "unspecified",
                            run=stem,
                            hemi=h,
                            region=key,
                            position=i + 1,
                            condition=condition,
                            onset=ev.loc[ev.trial_type == name, "onset"].iloc[0],
                            beta_pct=beta,
                            variance=var,
                        )
                    )
        del matrices
    df = pd.DataFrame(blocks)
    df.to_csv(out / f"sub-{sub}_blocks.tsv", sep="\t", index=False)
    cols = ["hemi", "region", "visit", "run"]
    means = df.groupby(cols + ["condition"]).beta_pct.mean().unstack()
    effects = pd.DataFrame({k: means[a] - (means[b] if b else 0.0) for k, (a, b) in CONTRASTS.items()})
    effects.to_csv(out / f"sub-{sub}_block_runs.tsv", sep="\t")
    visits = effects.groupby(cols[:3]).mean().unstack("visit").stack(level=0, future_stack=True)
    visits.index.names = ["hemi", "region", "contrast"]
    values = visits.to_numpy().T
    visits["positive_visits"] = (values > 0).sum(0)
    visits["visits"] = len(values)
    visits["family_sign_p"] = sign_check(values)
    visits.to_csv(out / f"sub-{sub}_block_visits.tsv", sep="\t", float_format="%.5f")


if __name__ == "__main__":
    for label in sys.argv[1:]:
        check(label.removeprefix("sub-"))
