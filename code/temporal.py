"""Refit smoothed maps and stress-test the block-scale GLS model.

Usage: temporal.py SUBJECT [--task TASK] [--domain volume|surface]
"""

import argparse
import itertools
import json

import calibration as cal
import firstlevel as fl
import nibabel as nib
import numpy as np
import pandas as pd
import surface_figures as sf
import surface_glm as sg
import temporal_model as tm
import validate as val
from nilearn.glm.contrasts import expression_to_contrast_vector
from nilearn.glm.first_level import make_first_level_design_matrix
from nilearn.glm.first_level.first_level import mean_scaling
from nilearn.glm.first_level.hemodynamic_models import compute_regressor
from nilearn.image import resample_to_img
from nilearn.masking import apply_mask, unmask
from scipy.stats import norm

SEED = 805619
DRAWS = 500
NOMINAL = norm.sf(fl.Z_THRESHOLD)


# Build each run's design matrix, contrasts, and individual-block regressors.
def designs(sub, task):
    spec = fl.TASKS[task]
    runs = [val.Run(b) for b in fl.runs_for(sub, task)]
    keep = list(spec["labels"])
    cond = {k: spec["conditions"][k] for k in keep}
    pos, neg = cal.SPECS[task]
    if neg is None:
        cond["control"] = ["control_match", "control_mismatch"] if pos == "language" else ["control"]
    mp = spec.get("model_presses", False)
    for r in runs:
        t = r.tr * (np.arange(r.n) + r.slice_ref)
        x = make_first_level_design_matrix(
            t,
            fl.task_events(r.bold, spec["conditions"], model_presses=mp),
            hrf_model=fl.HRF_MODEL,
            high_pass=fl.high_pass(spec),
            add_regs=r.confounds.to_numpy(),
            add_reg_names=list(r.confounds),
        )
        r.x = x.to_numpy()
        r.contrasts = fl.all_contrasts(spec)
        r.c = np.stack([expression_to_contrast_vector(expr, list(x)) for expr in r.contrasts.values()])
        pool = val.split_merged(fl.blocks(r.events, cond))
        r.b = np.column_stack(
            [
                compute_regressor(([a], [b], [1.0]), "spm", t)[0][:, 0]
                for a, b in zip(pool.onset, pool.duration)
            ]
        )
        r.labels = pool.trial_type.to_numpy()
        r.groups = {
            label: r.b[:, r.labels == label]
            for label in sorted(set(r.labels))
            if (r.labels == label).sum() >= 2
        }
        r.key = r.bold.name.split("_space-")[0]
        r.visit = val.session_of(r.bold) or "unknown"
    return runs, cond


# Yield synthetic null regressors by shuffling block labels within each run.
def stress_designs(task, runs, cond, seed, n):
    spec = fl.TASKS[task]
    nuisance = {k: v for k, v in spec["conditions"].items() if k not in spec["labels"]}
    rng = np.random.default_rng(seed)
    for _ in range(n):
        draw = []
        for r in runs:
            t = r.tr * (np.arange(r.n) + r.slice_ref)
            ev = val.shuffled(
                r,
                cond,
                list(spec["labels"]),
                cal.SPECS[task],
                rng,
                nuisance,
                spec.get("model_presses", False),
            )
            null = ev[ev.trial_type == "null"]
            draw.append(
                compute_regressor(null[["onset", "duration", "modulation"]].to_numpy().T, fl.HRF_MODEL, t)[0]
            )
        yield draw


def stress(runs, draws, folds):
    """Evaluate both tails on the same common-support locations as the original check."""
    rows = []
    for j, draw in enumerate(draws):
        scores = []
        dfs = []
        for fold in folds:
            fits = []
            for r, u in zip(runs, draw):
                op = tm.operators(
                    np.column_stack([r.x, u]),
                    r.b,
                    np.r_[np.zeros(r.x.shape[1]), 1, 0],
                    r.W[fold],
                    r.groups.values(),
                )
                fits.append(tm.fit(op, r.samples[fold]))
            _, _, df, z = tm.combine(fits)
            scores.extend(z[0])
            dfs.extend(df[0])
        z = np.array(scores)
        rows.append(
            {
                "draw": j,
                "n": len(z),
                "positive": (z > fl.Z_THRESHOLD).mean(),
                "negative": (z < -fl.Z_THRESHOLD).mean(),
                "sd": z.std(),
                "mean": z.mean(),
                "median_df": np.median(dfs),
                "maximum": z.max(),
                "minimum": z.min(),
            }
        )
    return pd.DataFrame(rows)


# Load surface BOLD, mask low-signal vertices, smooth along cortex, and convert to % signal change.
def surface_series(r, h, cortex, kernel):
    y = np.column_stack([d.data for d in nib.load(sg.surface_run(r.bold, h)).darrays]).astype(float)
    mean = y.mean(1)
    valid = cortex & (mean > 0.1 * np.median(mean[cortex & (mean > 0)]))
    y = sg.smooth(y, valid, *kernel)
    return 100 * (y / np.where(valid, y.mean(1), 1)[:, None] - 1).T, valid


def load_runs(sub, task, domain, runs, kernels):
    """Train on one spatial half and apply to the other. Shared physiology can span both."""
    if domain == "volume":
        mask = val.joint_mask(runs)
        idx = np.load(val.OUT / f"sub-{sub}" / f"sub-{sub}_task-{task}_volume_mask_indices.npy")
        xyz = np.column_stack(np.where(np.asarray(mask.dataobj) > 0))
        # Split volume into left/right folds at the median x-coordinate.
        coord = nib.affines.apply_affine(mask.affine, xyz)[:, 0]
        split = coord < np.median(coord)
        for r in runs:
            img = r.img
            if img.shape[:3] != mask.shape or not np.allclose(img.affine, mask.affine):
                img = resample_to_img(img, mask, force_resample=True, copy_header=True)
            r.y = mean_scaling(apply_mask(img, mask))[0]
            del img
            val.smoothed_image.cache_clear()
            r.samples = [r.y[:, idx[split[idx] == j]] for j in range(2)]
        return mask, [np.flatnonzero(split == j) for j in range(2)]
    for r in runs:
        r.samples = []
        r.parts = []
    # Surface folds use the left and right hemispheres.
    for h in "LR":
        cortex = nib.load(sf.anat(sub, f"hemi-{h}_desc-cortex_mask.label.gii")).darrays[0].data > 0
        if h not in kernels:
            kernels[h] = sg.smoother(sub, h, fl.SMOOTHING_FWHM)
        common = cortex.copy()
        for r in runs:
            y, valid = surface_series(r, h, cortex, kernels[h])
            common &= valid
            r.parts.append(y)
        for r in runs:
            with np.load(fl.OUT / f"sub-{sub}" / "estimates" / f"{r.key}_hemi-{h}_sample.npz") as s:
                ids = s["indices"]
                use = common[ids]
                sample = r.parts[-1][:, ids[use]]
                np.testing.assert_allclose(sample, s["y"][use].T, atol=1e-6)
                r.samples.append(sample)
            r.parts[-1] = r.parts[-1][:, common]
        if h == "L":
            left = common
        else:
            right = common
    for r in runs:
        r.y = np.column_stack(r.parts)
        del r.parts
    return (left, right), [np.arange(left.sum()), np.arange(left.sum(), left.sum() + right.sum())]


# Save a masked 1D data vector back to a NIfTI volume or L/R GIFTI pair.
def write_map(root, name, data, mask, domain):
    if domain == "volume":
        nib.save(unmask(data.astype("f4"), mask), root / f"{name}.nii.gz")
    else:
        start = 0
        for h, common in zip("LR", mask):
            z = np.full(len(common), np.nan, dtype="f4")
            z[common] = data[start : start + common.sum()]
            start += common.sum()
            nib.save(
                nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(z)]),
                root / f"{name}_hemi-{h}.shape.gii",
            )


# Fit cross-fitted block GLS per run, combine across runs, and run shuffled-block stress tests.
def analyze(sub, task, domain, kernels):
    runs, cond = designs(sub, task)
    if not runs:
        return
    print("Fitting", sub, task, domain, flush=True)
    maps = fl.OUT / f"sub-{sub}" / "temporal" / domain / task
    checks = val.OUT / f"sub-{sub}" / "temporal" / domain / task
    for p in (maps, checks):
        p.mkdir(exist_ok=True, parents=True)
    mask, folds = load_runs(sub, task, domain, runs, kernels)
    details = []
    for r in runs:
        r.W = []
        e = np.empty((len(r.c), r.y.shape[1]))
        v = np.empty_like(e)
        for j, sites in enumerate(folds):
            # Fit covariance weights on the opposite spatial fold to avoid overfitting.
            W, w = tm.whitening(r.x, r.samples[1 - j], r.groups.values())
            r.W.append(W)
            op = tm.operators(r.x, r.b, r.c, W, r.groups.values())
            for i in range(0, len(sites), 8192):
                ids = sites[i : i + 8192]
                e[:, ids], v[:, ids], df = tm.fit(op, r.y[:, ids])
            if j and df != details[-1]["df"]:
                raise ValueError("Inconsistent block rank across spatial folds")
            details.append(
                {
                    "run": r.key,
                    "fold": j,
                    "train_sites": r.samples[1 - j].shape[1],
                    "test_sites": len(sites),
                    "blocks": r.b.shape[1],
                    "df": df,
                    "design_rank": r.x.shape[1],
                    "weights": w.tolist(),
                    "block_components": list(r.groups),
                }
            )
        r.fit = (e, v, df)
        del r.y
    (checks / "model.json").write_text(json.dumps(details, indent=2))
    # Preserve run-specific effect and variance without silently changing coverage.
    support = (
        {"mask": mask.get_fdata().astype(bool), "affine": mask.affine}
        if domain == "volume"
        else dict(zip("LR", mask))
    )
    np.savez(
        maps / "runs.npz",
        runs=[r.key for r in runs],
        names=list(runs[0].contrasts),
        effect=np.stack([r.fit[0] for r in runs]),
        variance=np.stack([r.fit[1] for r in runs]),
        df=[r.fit[2] for r in runs],
        **support,
    )
    summary = []
    difference = []
    for k, name in enumerate(runs[0].contrasts):
        fits = [(e[k], v[k], d) for e, v, d in [r.fit for r in runs]]
        _effect, _var, df, z = tm.combine(fits)
        write_map(maps, name + "_stat-z", z, mask, domain)
        run_count = None
        if len(fits) > 1:
            run_z = tm.run_z([e for e, _, _ in fits])
            write_map(maps, name + "_run-t_stat-z", run_z, mask, domain)
            run_count = int((run_z > fl.Z_THRESHOLD).sum())
        summary.append(
            {
                "contrast": name,
                "n": len(z),
                "positive": (z > fl.Z_THRESHOLD).sum(),
                "negative": (z < -fl.Z_THRESHOLD).sum(),
                "run_t_positive": run_count,
                "peak": z.max(),
                "median_df": np.median(df),
            }
        )
        # Within-visit pairwise differences check whether error bars match run-to-run variation.
        for i, j in itertools.combinations(range(len(runs)), 2):
            if runs[i].visit != runs[j].visit:
                continue
            b, v, d = fits[j]
            diff = tm.combine([fits[i], (-b, v, d)])[3]
            difference.append(
                {
                    "contrast": name,
                    "first": runs[i].key,
                    "second": runs[j].key,
                    "fraction": (abs(diff) > norm.isf(0.025)).mean(),
                    "rms": np.sqrt(np.mean(diff**2)),
                }
            )
    pd.DataFrame(summary).to_csv(checks / "summary.tsv", sep="\t", index=False)
    if difference:
        pd.DataFrame(difference).to_csv(checks / "agreement.tsv", sep="\t", index=False)
    for r in runs:
        del r.fit
    for seed, n in [(0, val.N_PERMUTATIONS), (SEED, DRAWS)]:
        tab = stress(runs, stress_designs(task, runs, cond, seed, n), range(2))
        tab.to_csv(checks / f"draws-{seed}.tsv", sep="\t", index=False)
        print(task, domain, seed, tab.positive.mean() / NOMINAL, tab.negative.mean() / NOMINAL, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("subject")
    p.add_argument("--task", choices=list(fl.TASKS))
    p.add_argument("--domain", choices=["volume", "surface"])
    args = p.parse_args()
    kernels = {}
    for task in [args.task] if args.task else fl.TASKS:
        for domain in [args.domain] if args.domain else ["volume", "surface"]:
            analyze(args.subject.removeprefix("sub-"), task, domain, kernels)
