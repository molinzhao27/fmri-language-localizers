"""Refit matched real/synthetic designs on a fixed bilateral sample. Compare all visit pairs."""

from itertools import combinations
import sys
import warnings
import numpy as np
import pandas as pd
import nibabel as nib

import firstlevel as fl
import validate as val
import calibration


# Compute spatial correlation and thresholded Dice overlap between every pair of visits.
def compare(sub, task, name, visits, est):
    def data(ses):
        return np.concatenate(
            [
                nib.load(est / f"sub-{sub}_{ses}_task-{task}_contrast-{name}_hemi-{h}_stat-z.shape.gii")
                .darrays[0]
                .data
                for h in "LR"
            ]
        )

    for a, b in combinations(visits, 2):
        x, y = data(a), data(b)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        p, q = x > fl.Z_THRESHOLD, y > fl.Z_THRESHOLD
        denom = p.sum() + q.sum()
        yield dict(
            task=task,
            contrast=name,
            first=a,
            second=b,
            n=len(x),
            spatial_r=np.corrcoef(x, y)[0, 1],
            dice=2 * (p & q).sum() / denom if denom else np.nan,
        )


# Run surface shuffled-block calibration on sampled bilateral vertices and cross-visit overlap checks.
def check(sub):
    out = val.OUT / f"sub-{sub}"
    out.mkdir(parents=True, exist_ok=True)
    est = fl.OUT / f"sub-{sub}" / "estimates"
    rows, pairs = [], []
    for task, spec in fl.TASKS.items():
        bolds = fl.runs_for(sub, task)
        if not bolds:
            continue
        visits = sorted(set(val.session_of(b) or "unspecified" for b in bolds))
        for name in spec["contrasts"]:
            pairs.extend(compare(sub, task, name, visits, est))
        if task not in calibration.SPECS:
            continue
        runs = [val.Run(b) for b in bolds]
        series = [[] for _ in runs]
        for h in "LR":
            samples = []
            for b in bolds:
                run = b.name.split("_space-")[0]
                with np.load(est / f"{run}_hemi-{h}_sample.npz") as f:
                    samples.append(dict(f))
            if not all(np.array_equal(s["indices"], samples[0]["indices"]) for s in samples):
                raise ValueError("Changed surface vertex sample")
            # Keep only vertices valid across every run of the task.
            valid = np.logical_and.reduce([s["valid"] for s in samples])
            if valid.sum() < 50:
                raise ValueError("Insufficient valid vertices")
            for row, s in zip(series, samples):
                row.append(s["y"][valid].T)
        result, draws = calibration.diagnostic(
            task, runs, [np.column_stack(y) for y in series], fl.NOISE_MODEL, "surface"
        )
        rows.append(result)
        draws.to_csv(out / f"sub-{sub}_task-{task}_surface_draws.tsv", sep="\t", index=False)
        print(result, flush=True)
    pd.DataFrame(rows).to_csv(out / f"sub-{sub}_surface_calibration.tsv", sep="\t", index=False)
    if pairs:
        pd.DataFrame(pairs).to_csv(out / f"sub-{sub}_visits.tsv", sep="\t", index=False, float_format="%.4f")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="The following conditions contain events with null duration.*")
    for label in sys.argv[1:]:
        check(label.removeprefix("sub-"))
