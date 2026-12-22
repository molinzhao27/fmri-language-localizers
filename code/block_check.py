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
from nilearn.glm.first_level import make_first_level_design_matrix, run_glm
from nilearn.glm.first_level.hemodynamic_models import compute_regressor
from nilearn.glm.contrasts import compute_contrast, expression_to_contrast_vector

import firstlevel as fl
import lesion_seg
from native_regions import regions
import surface_glm as sg
from validate import OUT, session_of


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
    # Max-statistic across all ROI x contrast columns controls family-wise error over the table.
    maxima = (abs(signs @ values) / scale).max(axis=1)
    add = int(n > 14)
    return ((maxima[:, None] >= observed - 1e-10).sum(0) + add) / (len(signs) + add)


# A block counts only if at least half of its usual length was scanned. The scan can end inside a run's
# last block, and every block gets the same weight in its condition's mean, so one that was barely seen
# can set the sign of a whole visit. The response needs about 12 s to level off: with 16 of a ProdLoc
# block's 32 s the estimate is as precise as with all of it, with 8 s its variance is over 3 times larger
# and with 6 s over 40 times.
MIN_BLOCK_SCANNED = 0.5


def scanned_blocks(blks, scan_end):
    """(seconds of each block inside the scan, whether that is enough to estimate it)."""
    seconds = np.minimum(blks["onset"] + blks["duration"], scan_end) - blks["onset"].clip(lower=0)
    return seconds, seconds >= MIN_BLOCK_SCANNED * blks["duration"].median()


CONTRASTS = {
    "sprod_gt_fix": ("sprod", None),
    "artic_gt_fix": ("artic", None),
    "sprod_gt_evsem": ("sprod", "evsem"),
    "sprod_gt_wprod": ("sprod", "wprod"),
    "artic_gt_wcomp": ("artic", "wcomp"),
}


# Fit separate per-block betas in native production ROIs and compute visit-level sign p-values.
def check(sub):
    runs = fl.usable_runs(sub, "production")
    if not runs:
        return
    spec = fl.TASKS["production"]
    out = OUT / f"sub-{sub}"
    out.mkdir(parents=True, exist_ok=True)
    deriv = fl.derivatives_dir()
    blocks = []
    for h in "LR":
        masks, area = regions(sub, h)
        cortex_path = fl.anat_file(sub, f"hemi-{h}_desc-cortex_mask.label.gii")
        if cortex_path is None:
            raise FileNotFoundError(f"Missing cortical mask for sub-{sub} hemi-{h}")
        cortex = nib.load(cortex_path).darrays[0].data > 0
        lesion = lesion_seg.active_surface_lesion_mask(deriv, sub, h)
        if lesion is not None and len(lesion) != len(cortex):
            raise ValueError(f"Lesion projection for sub-{sub} hemi-{h} does not match the surface")
        not_lesion = ~lesion if lesion is not None else np.ones(len(cortex), dtype=bool)
        valid = cortex & not_lesion
        matrices, run_confs = [], []
        for b in runs:
            surf_path = sg.surface_run(b, h)
            if surf_path is None:
                raise FileNotFoundError(f"Missing fsnative BOLD for {b.name} hemi-{h}")
            raw = np.stack([d.data for d in nib.load(surf_path).darrays], axis=1).astype(np.float64)
            stem = b.name.split("_space-")[0]
            conf, _ = fl.confounds_for(b.parent / f"{stem}_desc-confounds_timeseries.tsv")
            steady = fl.steady_state_mask(conf, raw.shape[1])
            finite = np.isfinite(raw).all(1)
            avg = np.full(len(raw), np.nan, dtype=np.float64)
            if finite.any():
                avg[finite] = raw[finite][:, steady].mean(1)
            ref = cortex & not_lesion & finite & (avg > 0)
            if not ref.any():
                raise ValueError(f"No positive cortical reference vertices for {stem} hemi-{h}")
            ok = cortex & not_lesion & finite & (avg > 0.1 * np.median(avg[ref]))
            valid &= ok
            matrices.append(100.0 * (raw / np.where(ok, avg, 1.0)[:, None] - 1.0))
            run_confs.append(conf)
        keys = list(masks)
        # Area-weight cortical vertices within each ROI, restricted to vertices valid in all runs.
        weights = np.array([masks[k] * area * valid for k in keys])
        if np.any(weights.sum(1) == 0):
            raise ValueError(f"No usable cortex for {sub} {h} in a production ROI")
        weights /= weights.sum(1)[:, None]
        for b, raw, conf in zip(runs, matrices, run_confs):
            y = (weights[:, valid] @ raw[valid]).T
            if len(conf) != len(y):
                raise ValueError(f"Confounds length ({len(conf)}) != BOLD frames ({len(y)}) for {b.name}")
            tr, sr = fl.timing(b)
            ev = fl.task_events(b, spec["conditions"], model_presses=True)
            ix = ev.trial_type.isin(spec["labels"])
            ids = list(ev.loc[ix, "trial_type"])
            # Give each task block a unique label so the GLM estimates one beta per block.
            names = [f"b{i:02d}" for i in range(len(ids))]
            ev.loc[ix, "trial_type"] = names
            stem = b.name.split("_space-")[0]
            frames = (np.arange(len(y)) + sr) * tr
            seconds, enough = scanned_blocks(ev[ix], len(y) * tr)
            onsets = list(ev.loc[ix, "onset"])
            nuisance = conf
            for i in np.flatnonzero(~enough):
                # Keep the response it did evoke out of the other estimates. No derivative: over one or
                # two frames the two columns are the same. In the last frame there may be no response, or
                # a motion spike has taken that frame out already.
                start, dur = ev.loc[ix].iloc[i][["onset", "duration"]]
                cut = compute_regressor(([start], [dur], [1.0]), "spm", frames)[0][:, 0]
                if np.linalg.matrix_rank(np.column_stack([nuisance, cut])) > np.linalg.matrix_rank(nuisance):
                    nuisance = nuisance.assign(**{f"cut_block_{i + 1:02d}": cut})
            left_out = [names[i] for i in np.flatnonzero(~enough)]
            x = make_first_level_design_matrix(
                frames,
                ev[~ev.trial_type.isin(left_out)],
                hrf_model=fl.HRF_MODEL,
                drift_model="cosine",
                high_pass=fl.high_pass(spec),
                add_regs=nuisance.to_numpy(),
                add_reg_names=list(nuisance.columns),
            )
            if np.linalg.matrix_rank(x.to_numpy()) != x.shape[1]:
                raise ValueError(f"Block design rank failure for {stem}")
            labs, res = run_glm(y, x.to_numpy(), noise_model=fl.NOISE_MODEL, random_state=0)
            for i, (name, condition) in enumerate(zip(names, ids)):
                if name in left_out:
                    betas = variances = np.full(len(keys), np.nan)
                    if h == "L":
                        print(f"WARNING: {stem}: leaving out block {i + 1} ({condition}), only {seconds.iloc[i]:.1f} s scanned",
                              file=sys.stderr, flush=True)
                else:
                    con = compute_contrast(labs, res, expression_to_contrast_vector(name, list(x.columns)))
                    betas, variances = con.effect.ravel(), con.variance.ravel()
                for key, beta, var in zip(keys, betas, variances):
                    blocks.append(
                        dict(
                            visit=session_of(b) or "unspecified",
                            run=stem,
                            hemi=h,
                            region=key,
                            position=i + 1,
                            condition=condition,
                            onset=onsets[i],
                            scanned_s=round(float(seconds.iloc[i]), 1),
                            used="no" if name in left_out else "yes",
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
    visits["visits"] = np.isfinite(values).sum(0)
    # A visit whose only block of a condition was left out has no estimate there: no p for that row.
    complete = np.isfinite(values).all(0)
    visits["family_sign_p"] = np.nan
    if complete.any():
        visits.loc[complete, "family_sign_p"] = sign_check(values[:, complete])
    visits["excluded_blocks"] = len(df[df.used == "no"][["run", "position"]].drop_duplicates())
    visits.to_csv(out / f"sub-{sub}_block_visits.tsv", sep="\t", float_format="%.5f")


if __name__ == "__main__":
    for label in sys.argv[1:]:
        check(label.removeprefix("sub-"))
