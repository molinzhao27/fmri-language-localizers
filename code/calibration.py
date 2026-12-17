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
    rng = np.random.default_rng(0)
    entries = []
    if len(series) != len(runs) or not runs:
        raise ValueError("Missing calibration series")
    for j in range(-1, val.N_PERMUTATIONS):
        total = None
        for run, y in zip(runs, series):
            # Draw -1 fits the real task contrast; draws 0..N-1 fit shuffled-block null contrasts.
            if j < 0:
                ev = fl.task_events(run.bold, spec["conditions"], model_presses=mp)
                expr = pos if neg is None else f"{pos} - {neg}"
            else:
                ev = val.shuffled(run, cond, keep, (pos, neg), rng, nuisance, mp)
                expr = "null"
            dm = make_first_level_design_matrix(
                run.tr * (np.arange(run.n) + run.slice_ref),
                ev,
                hrf_model=fl.HRF_MODEL,
                high_pass=fl.high_pass(spec),
                drift_model="cosine",
                add_regs=run.confounds.to_numpy(),
                add_reg_names=list(run.confounds.columns),
            )
            if np.linalg.matrix_rank(dm.to_numpy()) != dm.shape[1]:
                raise ValueError(f"Rank deficient calibration model {task} draw {j}")
            labs, res = run_glm(y, dm.to_numpy(), noise_model=noise, random_state=0)
            con = compute_contrast(labs, res, expression_to_contrast_vector(expr, list(dm.columns)))
            total = con if total is None else total + con
            del res, labs
        z = total.z_score()
        if not np.isfinite(z).all():
            raise ValueError(f"Nonfinite calibration scores for {task}")
        entries.append(dict(draw=j, n=len(z), fraction=(z > fl.Z_THRESHOLD).mean(), maximum=z.max()))
        if (j + 1) % 25 == 0:
            print(domain, task, noise, j + 1, flush=True)
    draws = pd.DataFrame(entries)
    frac = draws.fraction.to_numpy()[1:]
    ratio = frac.mean() / val.NOMINAL
    unit = "sampled voxels" if domain == "volume" else "sampled vertices"
    row = dict(
        check=f"null: {task} ({noise})" if domain == "volume" else f"surface null: {task} ({noise})",
        result="WARN" if ratio > val.NULL_PASS_RATIO else "PASS",
        detail=f"shuffled mean {100 * frac.mean():.2f}% (median {100 * np.median(frac):.2f}%) of "
        f"{len(z)} {unit} z>3.1 = {ratio:.1f}x nominal (95th pct {100 * np.quantile(frac, 0.95):.2f}%, "
        f"{len(frac)} draws), actual {100 * draws.fraction.iloc[0]:.2f}%",
    )
    return row, draws
