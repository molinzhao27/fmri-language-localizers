"""Refit smoothed maps and stress-test the block-scale GLS model.

Usage: temporal.py SUBJECT [--task TASK] [--domain volume|surface]
"""

import argparse
import itertools
import json

import calibration as cal
import firstlevel as fl
import lesion_seg
import nibabel as nib
import numpy as np
import pandas as pd
import surface_figures as sf
import surface_glm as sg
import temporal_model as tm
import validate as val
from nilearn.glm.contrasts import expression_to_contrast_vector
from nilearn.glm.first_level import make_first_level_design_matrix
from nilearn.glm.first_level.hemodynamic_models import compute_regressor
from nilearn.image import resample_to_img
from nilearn.masking import apply_mask, unmask
from scipy.ndimage import gaussian_filter
from scipy.stats import norm

SEED = 805619
DRAWS = 500
NOMINAL = norm.sf(fl.Z_THRESHOLD)


def _usable_runs(sub, task):
    """Return runs for (sub, task) containing all contrast conditions (filtering truncated runs)."""
    getter = getattr(fl, "usable_runs", None)
    if getter is not None:
        return list(getter(sub, task))
    spec = fl.TASKS[task]
    needed = fl.contrast_conditions(spec)
    mp = spec.get("model_presses", False)
    return [
        b
        for b in fl.runs_for(sub, task)
        if not (needed - set(fl.task_events(b, spec["conditions"], model_presses=mp)["trial_type"]))
    ]


def _steady_mask(r):
    """Boolean mask of steady-state frames (excluding non_steady_state_outlier* columns)."""
    nss = [c for c in r.confounds.columns if c.startswith("non_steady_state_outlier")]
    if not nss:
        return np.ones(r.n, dtype=bool)
    steady = ~(r.confounds[nss].to_numpy() > 0).any(axis=1)
    if not steady.any():
        raise ValueError(f"All frames marked non-steady-state in {r.key}")
    return steady


def _scale_steady_state(data, steady):
    """Percent signal change relative to steady-state mean, filtering non-finite/constant sites."""
    data = np.asarray(data, dtype=np.float64)
    finite = np.isfinite(data).all(axis=0)
    mean = np.where(finite, data[steady].mean(axis=0), np.nan)
    valid = finite & (mean > 0) & (data[steady].std(axis=0) > 1e-8) & (data.std(axis=0) > 1e-8)
    y = 100.0 * (data / np.where(valid, mean, 1.0)[None, :] - 1.0)
    valid &= np.isfinite(y).all(axis=0) & (y[steady].std(axis=0) > 1e-8) & (y.std(axis=0) > 1e-8)
    return y, valid


def _volume_lesion_mask(sub, ref_mask):
    """Active volumetric stroke lesion mask resampled onto ref_mask's grid, or None."""
    deriv = fl.ROOT / "derivatives"
    active = lesion_seg.active_lesion_mask(deriv, sub)
    if active is None:
        return None
    les_img = nib.load(active.path)
    les_data = lesion_seg.assert_binary_mask(les_img.dataobj, str(active.path)).astype(np.uint8)
    affine = np.asarray(les_img.affine, dtype=float)
    rev = lesion_seg.metrics_path(deriv, sub, "reviewed")
    auto = lesion_seg.metrics_path(deriv, sub, "nnunet")
    prov = (
        json.loads(rev.read_text())
        if (active.source == "reviewed" and rev.is_file())
        else (json.loads(auto.read_text()) if auto.is_file() else {})
    )
    t1w = lesion_seg.resolve(prov["input_t1w"]) if prov.get("input_t1w") else None
    if t1w is None:
        try:
            t1w = lesion_seg.default_t1w(sub)
        except FileNotFoundError:
            t1w = None
    if t1w is not None:
        xfm = lesion_seg.find_orig_to_t1w_xfm(deriv, sub, t1w)
        if xfm is not None:
            affine = np.linalg.inv(lesion_seg.itk_affine_ras(xfm)) @ affine
    aligned = nib.Nifti1Image(les_data, affine)
    if aligned.shape == ref_mask.shape and np.allclose(aligned.affine, ref_mask.affine, atol=1e-3):
        return les_data > 0
    resampled = resample_to_img(
        aligned, ref_mask, interpolation="nearest", force_resample=True, copy_header=True
    )
    return np.asarray(resampled.dataobj) > 0.5


def _smooth_volume_masked(img, keep, brain, fwhm):
    """Normalized Gaussian smoothing within `keep` (excluding lesion), returning (n_trs, n_brain)."""
    voxel_sizes = np.sqrt((np.asarray(img.affine, dtype=float)[:3, :3] ** 2).sum(axis=0))
    sigma = fwhm / (np.sqrt(8.0 * np.log(2.0)) * voxel_sizes)
    weight = gaussian_filter(keep.astype(np.float64), sigma=sigma)
    denom = np.maximum(weight[brain], 1e-12)[:, None]
    dataobj = img.dataobj
    n_trs = img.shape[3]
    out = np.empty((n_trs, int(brain.sum())), dtype=np.float64)
    for start in range(0, n_trs, 32):
        stop = min(start + 32, n_trs)
        chunk = np.asarray(dataobj[..., start:stop], dtype=np.float64)
        chunk = np.where(keep[..., None], chunk, 0.0)
        smoothed = gaussian_filter(chunk, sigma=(sigma[0], sigma[1], sigma[2], 0.0))
        out[start:stop] = (smoothed[brain] / denom).T
    return out


def _interleaved_volume_folds(xyz):
    """Symmetric 3D checkerboard spatial folds balanced identically across L and R hemispheres."""
    split = (xyz[:, 0] + xyz[:, 1] + xyz[:, 2]) & 1
    if not np.any(split == 0) or not np.any(split == 1):
        split = np.arange(len(xyz)) & 1
    return split


# Build each run's design matrix, contrasts, and individual-block regressors.
def designs(sub, task):
    spec = fl.TASKS[task]
    runs = [val.Run(b) for b in _usable_runs(sub, task)]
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
        r.x_cols = list(x.columns)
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
    labels = list(spec["labels"])
    contrast_pair = cal.SPECS[task]
    mp = spec.get("model_presses", False)
    rng = np.random.default_rng(seed)
    pre_checks = []
    for r in runs:
        t = r.tr * (np.arange(r.n) + r.slice_ref)
        groups = list(r.groups.values())
        ws = list(r.W) if getattr(r, "W", None) else [None]
        checks = [
            (r.x, r.b, groups, None) if W is None else (W @ r.x, W @ r.b, [W @ g for g in groups], W)
            for W in ws
        ]
        pre_checks.append((t, checks))
    for _ in range(n):
        draw = []
        for r, (t, checks) in zip(runs, pre_checks):
            for _attempt in range(200):
                ev = val.shuffled(r, cond, labels, contrast_pair, rng, nuisance, mp)
                null = ev[ev.trial_type == "null"]
                u = compute_regressor(
                    null[["onset", "duration", "modulation"]].to_numpy().T, fl.HRF_MODEL, t
                )[0]
                if u.ndim == 1:
                    u = u[:, None]
                if not np.isfinite(u).all():
                    continue
                c = np.r_[np.zeros(r.x.shape[1]), 1.0, np.zeros(u.shape[1] - 1)]
                try:
                    for wx, wb, wg, W in checks:
                        wu = u if W is None else (W @ u)
                        op = tm.operators(np.column_stack([wx, wu]), wb, c, None, wg)
                        if op[1].shape[0] < 2:
                            raise ValueError("Insufficient residual block degrees of freedom")
                    draw.append(u)
                    break
                except ValueError:
                    continue
            else:
                raise ValueError(f"Could not draw a full-rank block permutation with df >= 2 for {r.key}")
        yield draw


def stress(runs, draws, folds):
    """Evaluate both tails on the common-support locations using pre-whitened per-fold matrices."""
    folds = list(folds)
    pre = {
        fold: [
            (
                r.W[fold] @ r.x,
                r.W[fold] @ r.b,
                [r.W[fold] @ g for g in r.groups.values()],
                r.W[fold] @ r.samples[fold],
            )
            for r in runs
        ]
        for fold in folds
    }
    rows = []
    for j, draw in enumerate(draws):
        scores = []
        dfs = []
        for fold in folds:
            fits = []
            for r, u, (wx, wb, wg, wy) in zip(runs, draw, pre[fold]):
                u2 = u[:, None] if u.ndim == 1 else u
                wu = r.W[fold] @ u2
                c = np.r_[np.zeros(wx.shape[1]), 1.0, np.zeros(wu.shape[1] - 1)]
                op = tm.operators(np.column_stack([wx, wu]), wb, c, None, wg)
                if op[1].shape[0] < 2:
                    raise ValueError(f"Insufficient residual block df on draw {j}")
                fits.append(tm.fit(op, wy))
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


# Load surface BOLD, exclude lesion/dropout/constant vertices before smoothing, and scale to steady-state % change.
def surface_series(r, h, cortex, kernel, lesion=None):
    y = np.column_stack([d.data for d in nib.load(sg.surface_run(r.bold, h)).darrays]).astype(float)
    steady = _steady_mask(r)
    support = cortex & ~lesion if lesion is not None else cortex
    finite = np.isfinite(y).all(axis=1)
    mean = np.where(finite, y[:, steady].mean(axis=1), np.nan)
    ref = support & finite & (mean > 0)
    if not ref.any():
        raise ValueError(f"No valid cortical vertices in {r.key} hemi-{h}")
    valid = ref & (mean > 0.1 * np.median(mean[ref])) & (y[:, steady].std(axis=1) > 1e-8)
    y = sg.smooth(y, valid, *kernel)
    sm_finite = valid & np.isfinite(y).all(axis=1)
    sm_mean = np.where(sm_finite, y[:, steady].mean(axis=1), np.nan)
    valid = sm_finite & (sm_mean > 0) & (y[:, steady].std(axis=1) > 1e-8) & (y.std(axis=1) > 1e-8)
    psc = 100.0 * (y / np.where(valid, sm_mean, 1.0)[:, None] - 1.0)
    valid &= np.isfinite(psc).all(axis=1) & (psc[:, steady].std(axis=1) > 1e-8) & (psc.std(axis=1) > 1e-8)
    return psc.T, valid


def load_runs(sub, task, domain, runs, kernels):
    """Split both hemispheres into symmetric interleaved spatial folds, excluding active lesions."""
    if domain == "volume":
        base_mask = val.joint_mask(runs)
        base_brain = np.asarray(base_mask.dataobj) > 0
        lesion_vol = _volume_lesion_mask(sub, base_mask)
        keep_brain = base_brain & ~lesion_vol if lesion_vol is not None else base_brain.copy()
        if not keep_brain.any():
            raise ValueError(f"No non-lesioned volume voxels remain for sub-{sub} {task}")
        work_mask = nib.Nifti1Image(keep_brain.astype(np.uint8), base_mask.affine, base_mask.header)
        valid_runs = []
        for r in runs:
            if lesion_vol is not None and lesion_vol.any():
                raw_img = nib.load(r.bold)
                if raw_img.shape[:3] != work_mask.shape or not np.allclose(
                    raw_img.affine, work_mask.affine, atol=1e-3
                ):
                    raw_img = resample_to_img(raw_img, work_mask, force_resample=True, copy_header=True)
                data = _smooth_volume_masked(raw_img, ~lesion_vol, keep_brain, fl.SMOOTHING_FWHM)
                del raw_img
            else:
                img = r.img
                if img.shape[:3] != work_mask.shape or not np.allclose(
                    img.affine, work_mask.affine, atol=1e-3
                ):
                    img = resample_to_img(img, work_mask, force_resample=True, copy_header=True)
                data = apply_mask(img, work_mask).astype(np.float64, copy=False)
                del img
                val.smoothed_image.cache_clear()
            r.y, valid_r = _scale_steady_state(data, _steady_mask(r))
            valid_runs.append(valid_r)
        valid_all = np.logical_and.reduce(valid_runs)
        if not valid_all.any():
            raise ValueError(f"No valid volume voxels remain for sub-{sub} {task}")
        brain = np.zeros_like(base_brain)
        brain[keep_brain] = valid_all
        mask = nib.Nifti1Image(brain.astype(np.uint8), base_mask.affine, base_mask.header)
        for r in runs:
            r.y = r.y[:, valid_all]
        xyz = np.column_stack(np.where(brain))
        split = _interleaved_volume_folds(xyz)
        idx_path = val.OUT / f"sub-{sub}" / f"sub-{sub}_task-{task}_volume_mask_indices.npy"
        if idx_path.is_file():
            keep_in_base = brain[base_brain]
            old_to_new = np.full(int(base_brain.sum()), -1, dtype=int)
            old_to_new[keep_in_base] = np.arange(int(keep_in_base.sum()))
            raw_idx = np.load(idx_path)
            in_range = (raw_idx >= 0) & (raw_idx < len(old_to_new))
            mapped = old_to_new[raw_idx[in_range]]
            idx = mapped[mapped >= 0]
        else:
            n_vox = int(brain.sum())
            idx = np.sort(np.random.default_rng(42).choice(n_vox, min(n_vox, 8192), replace=False))
        folds = [np.flatnonzero(split == j) for j in range(2)]
        sample_folds = [idx[split[idx] == j] for j in range(2)]
        if any(len(f) == 0 for f in folds) or any(len(s) == 0 for s in sample_folds):
            raise ValueError(f"Empty spatial fold for sub-{sub} {task} volume")
        for r in runs:
            r.samples = [r.y[:, sf_idx] for sf_idx in sample_folds]
        return mask, folds

    for r in runs:
        r.parts = []
    commons = {}
    sample_positions = {}
    deriv = fl.ROOT / "derivatives"
    for h in "LR":
        cortex = nib.load(sf.anat(sub, f"hemi-{h}_desc-cortex_mask.label.gii")).darrays[0].data > 0
        lesion = lesion_seg.active_surface_lesion_mask(deriv, sub, h)
        if lesion is not None and len(lesion) != len(cortex):
            raise ValueError(f"Lesion projection for sub-{sub} hemi-{h} does not match surface")
        support = cortex & ~lesion if lesion is not None else cortex
        if h not in kernels:
            kernels[h] = sg.smoother(sub, h, fl.SMOOTHING_FWHM)
        common = support.copy()
        for r in runs:
            y, valid = surface_series(r, h, cortex, kernels[h], lesion=lesion)
            common &= valid
            r.parts.append(y)
        if not common.any():
            raise ValueError(f"No valid non-lesioned cortical vertices for sub-{sub} {task} hemi-{h}")
        common_ids = np.flatnonzero(common)
        sample_file = fl.OUT / f"sub-{sub}" / "estimates" / f"{runs[0].key}_hemi-{h}_sample.npz"
        if sample_file.is_file():
            with np.load(sample_file) as s:
                ids = s["indices"]
            kept_ids = ids[common[ids]]
            sample_positions[h] = np.searchsorted(common_ids, kept_ids)
        else:
            n_h = len(common_ids)
            sample_positions[h] = np.sort(
                np.random.default_rng(42 + int(h == "R")).choice(n_h, min(4096, n_h), replace=False)
            )
        for r in runs:
            r.parts[-1] = r.parts[-1][:, common]
        commons[h] = common
    left, right = commons["L"], commons["R"]
    n_left, n_right = int(left.sum()), int(right.sum())
    # Symmetric interleaved index parity within each hemisphere: fold 0 and fold 1 each cover
    # 50% of L cortex and 50% of R cortex so whitening has no laterality bias or unilateral lesion leak.
    split = np.concatenate([np.arange(n_left) & 1, np.arange(n_right) & 1])
    sample_pos = np.concatenate([sample_positions["L"], n_left + sample_positions["R"]])
    folds = [np.flatnonzero(split == j) for j in range(2)]
    sample_folds = [sample_pos[split[sample_pos] == j] for j in range(2)]
    if any(len(f) == 0 for f in folds) or any(len(s) == 0 for s in sample_folds):
        raise ValueError(f"Empty spatial fold for sub-{sub} {task} surface")
    for r in runs:
        r.y = np.column_stack(r.parts)
        del r.parts
        r.samples = [r.y[:, sf_idx] for sf_idx in sample_folds]
    return (left, right), folds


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
            if not len(sites):
                raise ValueError(f"Empty spatial fold {j} for {r.key}")
            if r.samples[1 - j].shape[1] == 0:
                raise ValueError(f"Empty covariance training fold {1 - j} for {r.key}")
            # Fit covariance weights on the opposite spatial fold to avoid overfitting.
            W, w = tm.whitening(r.x, r.samples[1 - j], r.groups.values(), tr=r.tr)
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
                    "tr": r.tr,
                    "fold_scheme": "symmetric_interleaved",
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
