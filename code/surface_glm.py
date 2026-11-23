#!/usr/bin/env python3
"""Task models fit on each subject's own cortical surface, smoothed along the surface.

The volume models in firstlevel.py smooth in 3D, which blurs signal across the two banks of a
sulcus (for example from the precentral gyrus into the postcentral gyrus across the central
sulcus). Here each run's BOLD is taken on the subject's own surface (fMRIPrep's fsnative output:
averaged through the cortical thickness at every vertex), smoothed with a 5 mm FWHM kernel along
the midthickness surface, and fit with exactly the volume model's settings: the same events,
confounds, SPM HRF, cosine high-pass, AR(1) noise model, signal scaling and fixed effects across
runs. Vertices with no BOLD signal (outside the field of view) are left out.

Inputs: derivatives/fmriprep*/sub-*/**/func/*_hemi-{L,R}_space-fsnative_bold.func.gii
Outputs in derivatives/firstlevel/sub-*/:
  <stem>_hemi-{L,R}_space-fsnative_desc-surfsmooth_stat-z.shape.gii (NaN = no data)

Usage: surface_glm.py [SUBJECT ...]
"""

import sys
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import sparse

import firstlevel as fl
import surface_figures as sf

SUFFIX = "space-fsnative_desc-surfsmooth_stat-z.shape.gii"


def surface_run(bold, hemi):
    """The fsnative GIFTI for a T1w-space BOLD run, from any fMRIPrep output folder."""
    name = bold.name.split("_space-")[0] + f"_hemi-{hemi}_space-fsnative_bold.func.gii"
    hits = sorted(fl.ROOT.glob(f"derivatives/fmriprep*/{bold.parent.relative_to(fl.FMRIPREP)}/{name}"))
    return hits[0] if hits else None


def smoother(sub, hemi, fwhm):
    """Sparse operator for one half-neighbour averaging step, and how many steps give `fwhm`."""
    mid = nib.load(sf.anat(sub, f"hemi-{hemi}_midthickness.surf.gii"))
    verts, faces = mid.darrays[0].data.astype(np.float64), mid.darrays[1].data.astype(np.int64)
    n = len(verts)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    adj = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    adj = ((adj + adj.T) > 0).astype(np.float64)
    step = sparse.diags(1 / np.maximum(np.asarray(adj.sum(1)).ravel(), 1)) @ adj
    step = (0.5 * sparse.identity(n) + 0.5 * step).tocsr()
    if fwhm <= 0:
        return step, 0
    sq = np.mean(np.sum((verts[edges[:, 0]] - verts[edges[:, 1]]) ** 2, 1))
    iters = max(1, int(round((fwhm / 2.3548) ** 2 / (sq / 4))))  # each step adds about edge^2 / 4 per axis
    # Calibrate on this mesh: measure the kernel's width from single-vertex impulses and rescale
    # (variance grows linearly with the number of steps).
    impulses = sparse.csc_matrix((np.ones(100), (np.random.default_rng(0).choice(n, 100, replace=False),
                                                 np.arange(100))), shape=(n, 100))
    x = impulses.toarray()
    for _ in range(iters):
        x = step @ x
    centres = verts[impulses.indices]
    r2 = ((verts[:, None, :] - centres[None]) ** 2).sum(-1)
    measured = np.median(2.3548 * np.sqrt((x * r2).sum(0) / x.sum(0) / 2))  # 2D Gaussian: E[r^2] = 2 sigma^2
    return step, max(1, int(round(iters * (fwhm / measured) ** 2)))


def smooth(data, valid, step, iters):
    """Smooth (vertices x time) along the surface, using only vertices with data."""
    v = np.where(valid[:, None], data, 0.0)
    w = valid.astype(np.float64)
    for _ in range(iters):
        v, w = step @ v, step @ w
    return np.where(valid[:, None], v / np.maximum(w, 1e-12)[:, None], 0.0)


def fit_subject(sub):
    from nilearn.glm.contrasts import compute_contrast, expression_to_contrast_vector
    from nilearn.glm.first_level import make_first_level_design_matrix, run_glm

    out = fl.OUT / f"sub-{sub}"
    out.mkdir(parents=True, exist_ok=True)
    smoothers = {h: smoother(sub, h, fl.SMOOTHING_FWHM) for h in "LR"}
    cortex_masks = {}
    for h in "LR":
        mask_path = sf.anat(sub, f"hemi-{h}_desc-cortex_mask.label.gii")
        cortex_masks[h] = np.asarray(nib.load(mask_path).darrays[0].data) > 0 if mask_path else None
    for task, spec in fl.TASKS.items():
        needed = fl.contrast_conditions(spec)
        model_presses = spec.get("model_presses", False)
        bolds = [b for b in fl.runs_for(sub, task)
                 if not needed - set(fl.task_events(b, spec["conditions"], model_presses=model_presses)["trial_type"])]
        if not bolds:
            continue
        if any(surface_run(b, h) is None for b in bolds for h in "LR"):
            print(f"sub-{sub} {task}: no fsnative BOLD; run fMRIPrep with --output-spaces fsnative", flush=True)
            continue
        trs = {round(fl.timing(b)[0], 3) for b in bolds}
        if len(trs) > 1:
            raise ValueError(f"sub-{sub} {task}: runs differ in TR {sorted(trs)}; fit them as separate tasks")
        for hemi in "LR":
            step, iters = smoothers[hemi]
            cortex = cortex_masks[hemi]
            totals, valid_all = {}, None
            for bold in bolds:
                t_r, slice_ref = fl.timing(bold)
                y = np.column_stack([d.data for d in nib.load(surface_run(bold, hemi)).darrays]).astype(np.float64)
                mean = y.mean(1)
                ref = (cortex if cortex is not None else np.ones(len(mean), bool)) & (mean > 0)
                valid = mean > 0.1 * np.median(mean[ref])
                if cortex is not None:
                    valid &= cortex  # exclude medial wall before smoothing so it never bleeds into cortex
                valid_all = valid if valid_all is None else valid_all & valid
                y = smooth(y, valid, step, iters)
                mean = y.mean(1)
                y = 100 * (y / np.where(valid, mean, 1)[:, None] - 1)  # nilearn's signal scaling
                conf, _ = fl.confounds_for(Path(str(bold).split("_space-")[0] + "_desc-confounds_timeseries.tsv"))
                frames = t_r * (np.arange(y.shape[1]) + slice_ref)
                ev = fl.task_events(bold, spec["conditions"], model_presses=model_presses)
                X = make_first_level_design_matrix(frames, ev, hrf_model=fl.HRF_MODEL, drift_model="cosine",
                                                   high_pass=fl.high_pass(spec), add_regs=conf.to_numpy(),
                                                   add_reg_names=list(conf.columns))
                labels, results = run_glm(y[valid].T, X.to_numpy(), noise_model=fl.NOISE_MODEL)
                for name, expr in fl.all_contrasts(spec).items():
                    con = compute_contrast(labels, results, expression_to_contrast_vector(expr, list(X.columns)))
                    totals.setdefault(name, []).append((con, valid))
            for name, runs in totals.items():
                z = np.full(len(valid_all), np.nan)
                # fixed effects over runs, restricted to vertices with data in every run
                cons = []
                for con, valid in runs:
                    keep = valid_all[valid]
                    cons.append(con.__class__(effect=con.effect[..., keep], variance=con.variance[..., keep],
                                              dim=con.dim, dof=con.dof, stat_type=con.stat_type))
                total = cons[0]
                for c in cons[1:]:
                    total = total + c
                z[valid_all] = total.z_score()
                stem = f"sub-{sub}_task-{task}_contrast-{name}_hemi-{hemi}_{SUFFIX}"
                nib.save(nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(z.astype(np.float32))]), out / stem)
        print(f"sub-{sub} {task}: {len(bolds)} run(s) fit on the surface "
              f"({fl.SMOOTHING_FWHM:g} mm FWHM, {smoothers['L'][1]}/{smoothers['R'][1]} smoothing steps)", flush=True)


def main():
    warnings.filterwarnings("ignore")
    subjects = [s.removeprefix("sub-") for s in sys.argv[1:]] or sorted(
        p.name[4:] for p in (fl.ROOT / "rawdata").glob("sub-*") if p.is_dir())
    for sub in subjects:
        if sf.anat(sub, "hemi-L_midthickness.surf.gii") is None:
            print(f"sub-{sub}: no FreeSurfer surfaces, skipped", flush=True)
            continue
        fit_subject(sub)


if __name__ == "__main__":
    main()
