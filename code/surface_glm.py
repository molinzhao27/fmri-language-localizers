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
import re
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import sparse

import firstlevel as fl
import lesion_seg
import surface_figures as sf

SUFFIX = "space-fsnative_desc-surfsmooth_stat-z.shape.gii"
_FWHM_FACTOR = float(np.sqrt(8.0 * np.log(2.0)))


def surface_run(bold, hemi):
    """The fsnative GIFTI for a T1w-space BOLD run, from any fMRIPrep output folder."""
    name = bold.name.split("_space-")[0] + f"_hemi-{hemi}_space-fsnative_bold.func.gii"
    if (bold.parent / name).is_file():
        return bold.parent / name
    hits = sorted(fl.ROOT.glob(f"derivatives/fmriprep*/{bold.parent.relative_to(fl.FMRIPREP)}/{name}"))
    if hits and any(not p.samefile(hits[0]) for p in hits[1:]):
        raise ValueError(f"Ambiguous fsnative inputs for {name}: {hits}")
    return hits[0] if hits else None


def mesh_smoother(verts, faces, fwhm):
    """Calibrate a diffusion kernel with shortest-path distances on the triangle mesh.

    Graph distance approximates cortical distance. Each centre's row kernel is propagated
    on its own independent local patch via `step.T` and measured with an area-weighted
    Gaussian-equivalent second moment.
    """
    n = len(verts)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    i, j = np.unique(np.sort(edges, axis=1), axis=0).T
    lengths = np.linalg.norm(verts[i] - verts[j], axis=1)
    graph = sparse.csr_matrix((lengths, (i, j)), shape=(n, n))
    adj = graph.copy()
    adj.data[:] = 1.0
    adj = adj + adj.T
    step = sparse.diags(1.0 / np.maximum(np.asarray(adj.sum(1)).ravel(), 1.0)) @ adj
    step = (0.5 * sparse.identity(n) + 0.5 * step).tocsr()
    if fwhm <= 0:
        return step, 0, 0.0
    # Per-vertex barycentric surface area (one-third of each adjacent triangle)
    tri_area = 0.5 * np.linalg.norm(
        np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]]),
        axis=1,
    )
    vert_area = np.bincount(faces.ravel(), weights=np.repeat(tri_area / 3.0, 3), minlength=n)
    centres = np.random.default_rng(0).choice(n, min(n, 100), replace=False)
    # Compute each centre's local patch independently so overlapping patches never zero leaked mass.
    d = sparse.csgraph.dijkstra(graph, directed=False, indices=centres, limit=max(20.0, 4.0 * fwhm))
    step_t = step.T.tocsr()
    patches = []
    for m, centre in enumerate(centres):
        p_idx = np.flatnonzero(np.isfinite(d[m]))
        local_t = step_t[p_idx][:, p_idx]
        x = np.zeros(len(p_idx), dtype=np.float64)
        x[np.searchsorted(p_idx, centre)] = 1.0
        patches.append([local_t, x, d[m, p_idx] ** 2, vert_area[p_idx]])
    previous = 0.0
    for k in range(1, 101):
        widths = []
        for entry in patches:
            x = entry[0] @ entry[1]
            entry[1] = x
            weights = x * entry[3]
            denom = float(weights.sum())
            if denom > 0:
                m2 = float((weights * entry[2]).sum()) / denom
            else:
                m2 = float((x * entry[2]).sum()) / max(float(x.sum()), 1e-30)
            widths.append(_FWHM_FACTOR * np.sqrt(m2 / 2.0))
        width = float(np.median(widths))
        if width >= fwhm:
            return (step, k - 1, previous) if fwhm - previous < width - fwhm else (step, k, width)
        previous = width
    raise ValueError(f"Kernel did not reach {fwhm:g} mm after 100 steps")


# Build a subject- and hemisphere-specific mesh diffusion smoother
def smoother(sub, hemi, fwhm):
    mid = nib.load(sf.anat(sub, f"hemi-{hemi}_midthickness.surf.gii"))
    step, iters, width = mesh_smoother(mid.darrays[0].data.astype(float), mid.darrays[1].data, fwhm)
    print(f"{sub} {hemi} kernel measured {width:.3f} mm along mesh edges ({iters} steps)", flush=True)
    return step, iters


def pooled_z(runs):
    """Sum fixed effects within each distinct pattern of available runs."""
    valid = np.stack([v for _, v in runs], axis=1)
    z = np.full(len(valid), np.nan, dtype=np.float32)
    patterns, groups = np.unique(valid, axis=0, return_inverse=True)
    groups = groups.ravel()
    for k, pattern in enumerate(patterns):
        if not pattern.any():
            continue
        selected = groups == k
        total = None
        for j in np.flatnonzero(pattern):
            con, mask = runs[j]
            keep = selected[mask]
            c = con.__class__(effect=con.effect[..., keep], variance=con.variance[..., keep],
                              dim=con.dim, dof=con.dof, stat_type=con.stat_type)
            total = c if total is None else total + c
        z[selected] = total.z_score()
    return z


def smooth(data, valid, step, iters):
    """Smooth (vertices x time) along the surface, using only vertices with data."""
    v = np.where(valid[:, None], data, 0.0)
    w = valid.astype(np.float64)
    for _ in range(iters):
        v, w = step @ v, step @ w
    return np.where(valid[:, None], v / np.maximum(w, 1e-12)[:, None], 0.0)


# Fit surface-smoothed fsnative GLMs for all tasks and save per-run contrast estimates
def fit_subject(sub):
    from nilearn.glm.contrasts import compute_contrast, expression_to_contrast_vector
    from nilearn.glm.first_level import make_first_level_design_matrix, run_glm

    out = fl.OUT / f"sub-{sub}"
    out.mkdir(parents=True, exist_ok=True)
    estimates = out / "estimates"
    estimates.mkdir(exist_ok=True)
    smoothers = {h: smoother(sub, h, fl.SMOOTHING_FWHM) for h in "LR"}
    deriv = fl.derivatives_dir()
    cortex_masks, lesion_masks = {}, {}
    for h in "LR":
        mask_path = sf.anat(sub, f"hemi-{h}_desc-cortex_mask.label.gii")
        cortex = np.asarray(nib.load(mask_path).darrays[0].data) > 0 if mask_path else None
        cortex_masks[h] = cortex
        lesion = lesion_seg.active_surface_lesion_mask(deriv, sub, h)
        if lesion is not None and cortex is not None and len(lesion) != len(cortex):
            raise ValueError(f"Lesion projection for sub-{sub} hemi-{h} does not match the surface")
        lesion_masks[h] = lesion

    for task, spec in fl.TASKS.items():
        model_presses = spec.get("model_presses", False)
        bolds = fl.usable_runs(sub, task)
        if not bolds:
            continue
        surf_paths = {(b, h): surface_run(b, h) for b in bolds for h in "LR"}
        if any(p is None for p in surf_paths.values()):
            raise FileNotFoundError(f"sub-{sub} {task}: missing fsnative inputs")
        run_info = []
        for b in bolds:
            t_r, slice_ref = fl.timing(b)
            conf, _ = fl.confounds_for(Path(str(b).split("_space-")[0] + "_desc-confounds_timeseries.tsv"))
            ev = fl.task_events(b, spec["conditions"], model_presses=model_presses)
            run_info.append((b, t_r, slice_ref, conf, ev))
        trs = {round(t_r, 3) for _, t_r, _, _, _ in run_info}
        if len(trs) > 1:
            raise ValueError(f"sub-{sub} {task}: runs differ in TR {sorted(trs)}; fit them as separate tasks")

        visits = {}
        for i, b in enumerate(bolds):
            visit = re.search(r"_(ses-[a-zA-Z0-9]+)_", b.name)
            visits.setdefault(visit[1] if visit else "unspecified", []).append(i)

        for hemi in "LR":
            step, iters = smoothers[hemi]
            cortex = cortex_masks[hemi]
            if cortex is None:
                raise ValueError(f"Missing cortical mask for {sub} {hemi}")
            lesion = lesion_masks[hemi] if lesion_masks[hemi] is not None else np.zeros(len(cortex), dtype=bool)
            totals = {}
            coverage = np.zeros(len(cortex), dtype=np.int32)
            # Deterministic cortical vertex sample saved for downstream temporal/AR calibration
            ids = np.random.default_rng(42 + int(hemi == "R")).choice(
                np.flatnonzero(cortex), min(4096, int(cortex.sum())), replace=False
            )
            for bold, t_r, slice_ref, conf, ev in run_info:
                y = np.column_stack([d.data for d in nib.load(surf_paths[bold, hemi]).darrays]).astype(np.float64)
                steady = fl.steady_state_mask(conf, y.shape[1])
                finite = np.isfinite(y).all(1)
                std_ok = np.zeros(len(y), dtype=bool)
                if finite.any():
                    std_ok[finite] = y[finite].std(1) > 1e-8
                    if steady.sum() > 1:
                        std_ok[finite] &= y[finite][:, steady].std(1) > 1e-8
                mean = np.full(len(y), np.nan, dtype=np.float64)
                if finite.any():
                    mean[finite] = y[finite][:, steady].mean(1)
                # Mask out medial wall, lesion, non-finite/zero-variance, and low-signal dropout vertices
                ref = cortex & ~lesion & finite & (mean > 0)
                if not ref.any():
                    raise ValueError(f"No positive cortical reference vertices for {bold.name} hemi-{hemi}")
                valid = cortex & ~lesion & finite & std_ok & (mean > 0.1 * np.median(mean[ref]))
                if not valid.any():
                    raise ValueError(f"No valid cortical vertices for {bold.name} hemi-{hemi}")
                coverage += valid
                y = smooth(y, valid, step, iters)
                mean_sm = y[:, steady].mean(1)
                y = 100.0 * (y / np.where(valid, mean_sm, 1.0)[:, None] - 1.0)  # nilearn's signal scaling
                frames = t_r * (np.arange(y.shape[1]) + slice_ref)
                X = make_first_level_design_matrix(frames, ev, hrf_model=fl.HRF_MODEL, drift_model="cosine",
                                                   high_pass=fl.high_pass(spec), add_regs=conf.to_numpy(),
                                                   add_reg_names=list(conf.columns))
                if len(X) != y.shape[1] or np.linalg.matrix_rank(X.to_numpy()) != X.shape[1]:
                    raise ValueError(f"Invalid design for {bold.name}")
                run = bold.name.split("_space-")[0]
                np.savez(estimates / f"{run}_hemi-{hemi}_sample.npz", indices=ids, valid=valid[ids], y=y[ids])
                labels, results = run_glm(y[valid].T, X.to_numpy(), noise_model=fl.NOISE_MODEL, random_state=0)
                for name, expr in fl.all_contrasts(spec).items():
                    con = compute_contrast(labels, results, expression_to_contrast_vector(expr, list(X.columns)))
                    totals.setdefault(name, []).append((con, valid))
                    if name in spec["contrasts"]:
                        np.savez(estimates / f"{run}_hemi-{hemi}_{name}.npz",
                                 valid=valid, effect=con.effect.ravel(), variance=con.variance.ravel(), dof=con.dof)
                del results, y
            # Record how many runs had valid signal at each vertex
            counts = estimates / f"sub-{sub}_task-{task}_hemi-{hemi}_desc-runs.shape.gii"
            nib.save(
                nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(coverage, intent="NIFTI_INTENT_SHAPE")]),
                counts,
            )
            for name, runs in totals.items():
                z = pooled_z(runs)
                if name in spec["contrasts"]:
                    for visit, which in visits.items():
                        sz = pooled_z([runs[i] for i in which])
                        sz[coverage != len(bolds)] = np.nan  # identical support for visit comparisons
                        path = estimates / f"sub-{sub}_{visit}_task-{task}_contrast-{name}_hemi-{hemi}_stat-z.shape.gii"
                        nib.save(
                            nib.gifti.GiftiImage(darrays=[
                                nib.gifti.GiftiDataArray(sz.astype(np.float32), intent="NIFTI_INTENT_ZSCORE")
                            ]),
                            path,
                        )
                stem = f"sub-{sub}_task-{task}_contrast-{name}_hemi-{hemi}_{SUFFIX}"
                nib.save(
                    nib.gifti.GiftiImage(darrays=[
                        nib.gifti.GiftiDataArray(z.astype(np.float32), intent="NIFTI_INTENT_ZSCORE")
                    ]),
                    out / stem,
                )
        print(f"sub-{sub} {task}: {len(bolds)} run(s) fit on the surface "
              f"({fl.SMOOTHING_FWHM:g} mm FWHM, {smoothers['L'][1]}/{smoothers['R'][1]} smoothing steps)", flush=True)


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    subjects = [s.removeprefix("sub-") for s in sys.argv[1:]] or sorted(
        p.name[4:] for p in (fl.ROOT / "rawdata").glob("sub-*") if p.is_dir())
    for sub in subjects:
        if sf.anat(sub, "hemi-L_midthickness.surf.gii") is None:
            raise FileNotFoundError(f"sub-{sub}: missing FreeSurfer surfaces")
        fit_subject(sub)


if __name__ == "__main__":
    main()
