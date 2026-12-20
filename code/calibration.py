"""Common volume/surface synthetic-contrast diagnostic. No inference from these draws."""

import numpy as np
import pandas as pd
from nilearn.glm.contrasts import compute_contrast, expression_to_contrast_vector
from nilearn.glm.first_level import make_first_level_design_matrix, run_glm
import firstlevel as fl
import validate as val


# Task contrast pairs (positive, negative or None for vs baseline) used for shuffled-block tests.
SPECS = {
    "readinglocalizer": ("sentence", "nonword"),
    "auditorylocalizer": ("intact", "degraded"),
    "almsemanticvisual": ("language", None),
    "almrhymevisual": ("language", None),
    "almsentencecompletion": ("task", None),
    "almwordgeneration": ("task", None),
    "production": ("sprod", "wprod"),
    "syllableseq": ("repeat_sequence", "repeat_unit"),
}


MAX_SHUFFLE_RETRIES = 50


def _build_design(run, ev, spec):
    return make_first_level_design_matrix(
        run.tr * (np.arange(run.n) + run.slice_ref),
        ev,
        hrf_model=fl.HRF_MODEL,
        high_pass=fl.high_pass(spec),
        drift_model="cosine",
        add_regs=run.confounds.to_numpy(),
        add_reg_names=list(run.confounds.columns),
    )


# Fit draw -1 (real contrast) and N_PERMUTATIONS shuffled-block contrasts on sampled series.
def diagnostic(task, runs, series, noise, domain="volume"):
    spec = fl.TASKS[task]
    pos, neg = SPECS[task]
    keep = list(spec["labels"])
    cond = {k: spec["conditions"][k] for k in keep}
    nuisance = {k: v for k, v in spec["conditions"].items() if k not in keep}
    if neg is None:
        cond["control"] = ["control_match", "control_mismatch"] if pos == "language" else ["control"]
    mp = spec.get("model_presses", False)
    needed = fl.contrast_conditions(spec)
    rng = np.random.default_rng(0)
    entries = []
    if len(series) != len(runs) or not runs:
        raise ValueError("Missing calibration series")
    if val.N_PERMUTATIONS < 1:
        raise ValueError(f"N_PERMUTATIONS must be >= 1, got {val.N_PERMUTATIONS}")
    for j in range(-1, val.N_PERMUTATIONS):
        total = None
        for run, y in zip(runs, series):
            # Draw -1 fits the real task contrast; draws 0..N-1 fit shuffled-block null contrasts.
            if j < 0:
                ev = fl.task_events(run.bold, spec["conditions"], model_presses=mp)
                missing = sorted(needed - set(ev["trial_type"]))
                if missing:
                    raise ValueError(
                        f"Truncated calibration run {run.bold.name} for {task}: missing {', '.join(missing)}"
                    )
                expr = pos if neg is None else f"{pos} - {neg}"
                dm = _build_design(run, ev, spec)
                if np.linalg.matrix_rank(dm.to_numpy()) != dm.shape[1]:
                    raise ValueError(f"Rank deficient calibration model {task} draw {j}")
            else:
                expr = "null"
                dm = None
                for _attempt in range(MAX_SHUFFLE_RETRIES):
                    ev = val.shuffled(run, cond, keep, (pos, neg), rng, nuisance, mp)
                    cand = _build_design(run, ev, spec)
                    if np.linalg.matrix_rank(cand.to_numpy()) == cand.shape[1]:
                        dm = cand
                        break
                if dm is None:
                    raise ValueError(
                        f"Rank deficient calibration model {task} draw {j} after {MAX_SHUFFLE_RETRIES} retries"
                    )
            labs, res = run_glm(y, dm.to_numpy(), noise_model=noise, random_state=0)
            con = compute_contrast(labs, res, expression_to_contrast_vector(expr, list(dm.columns)))
            total = con if total is None else total + con
            del res, labs
        z = total.z_score()
        if not np.isfinite(z).all():
            raise ValueError(f"Nonfinite calibration scores for {task}")
        pos_rate = float((z > fl.Z_THRESHOLD).mean())
        neg_rate = float((z < -fl.Z_THRESHOLD).mean())
        entries.append(
            dict(
                draw=j,
                n=len(z),
                fraction=pos_rate,
                neg_tail=neg_rate,
                two_sided=pos_rate + neg_rate,
                maximum=float(z.max()),
                minimum=float(z.min()),
            )
        )
        if (j + 1) % 25 == 0:
            print(domain, task, noise, j + 1, flush=True)
    draws = pd.DataFrame(entries)
    frac = draws.fraction.to_numpy()[1:]
    neg_frac = draws.neg_tail.to_numpy()[1:]
    ratio = frac.mean() / val.NOMINAL
    neg_ratio = neg_frac.mean() / val.NOMINAL
    z_thr = f"{fl.Z_THRESHOLD:g}"
    unit = "sampled voxels" if domain == "volume" else "sampled vertices"
    row = dict(
        check=f"null: {task} ({noise})" if domain == "volume" else f"surface null: {task} ({noise})",
        result="WARN" if max(ratio, neg_ratio) > val.NULL_PASS_RATIO else "PASS",
        detail=(
            f"shuffled mean {100 * frac.mean():.2f}% (median {100 * np.median(frac):.2f}%) of "
            f"{len(z)} {unit} z>{z_thr} = {ratio:.1f}x nominal (95th pct {100 * np.quantile(frac, 0.95):.2f}%, "
            f"{len(frac)} draws; neg tail z<-{z_thr} {100 * neg_frac.mean():.2f}% = {neg_ratio:.1f}x), "
            f"actual {100 * draws.fraction.iloc[0]:.2f}%"
        ),
    )
    return row, draws
