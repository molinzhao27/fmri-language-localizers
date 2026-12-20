"""Repeatability on identical surface vertices, independent of the shuffled-block diagnostic."""

import itertools
import sys

import firstlevel as fl
import numpy as np
import pandas as pd
import temporal_model as tm
import validate as val
from scipy.stats import norm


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


# Compare across-visit overlap (Dice, r) and within-visit run agreement on shared surface vertices.
def comparison(sub):
    first = fl.OUT / f"sub-{sub}"
    output = val.OUT / f"sub-{sub}" / "temporal"
    rows = []
    repeat = []
    for task, spec in fl.TASKS.items():
        bolds = _usable_runs(sub, task)
        if len(bolds) < 2:
            continue
        stems = [p.name.split("_space-")[0] for p in bolds]
        visits = [val.session_of(p) or "unknown" for p in bolds]
        with np.load(first / "temporal" / "surface" / task / "runs.npz") as archive:
            masks = {h: archive[h] for h in "LR"}
            if list(archive["runs"]) != stems:
                raise ValueError("Input order mismatch")
            e, v, d = archive["effect"], archive["variance"], archive["df"]
            for name in spec["contrasts"]:
                k = list(archive["names"]).index(name)
                # Load legacy AR(1) estimates restricted to the same common surface mask.
                old = []
                for stem in stems:
                    lr = []
                    for h, mask in masks.items():
                        with np.load(first / "estimates" / f"{stem}_hemi-{h}_{name}.npz") as a:
                            if np.any(mask & ~a["valid"]):
                                raise ValueError("Unmatched surface coverage")
                            keep = mask[a["valid"]]
                            lr.append((a["effect"][keep], a["variance"][keep], float(a["dof"])))
                    if lr[0][2] != lr[1][2]:
                        raise ValueError("Inconsistent legacy surface df")
                    old.append((np.hstack([x[0] for x in lr]), np.hstack([x[1] for x in lr]), lr[0][2]))
                current = [(e[i, k], v[i, k], d[i]) for i in range(len(bolds))]
                # Pool runs within each visit to measure across-visit repeatability.
                grouped = {
                    visit: tm.combine([current[i] for i, vst in enumerate(visits) if vst == visit])
                    for visit in sorted(set(visits))
                }
                for first_visit, second_visit in itertools.combinations(grouped, 2):
                    x, y = grouped[first_visit], grouped[second_visit]
                    a, b = x[3] > fl.Z_THRESHOLD, y[3] > fl.Z_THRESHOLD
                    total = a.sum() + b.sum()
                    repeat.append(
                        {
                            "task": task,
                            "contrast": name,
                            "first": first_visit,
                            "second": second_visit,
                            "sites": len(a),
                            "first_positive": a.sum(),
                            "second_positive": b.sum(),
                            "both": (a & b).sum(),
                            "dice": 2 * (a & b).sum() / total if total else np.nan,
                            "effect_r": np.corrcoef(x[0], y[0])[0, 1],
                            "z_r": np.corrcoef(x[3], y[3])[0, 1],
                        }
                    )
                # Fraction of vertices where two same-visit runs disagree beyond their 95% interval (~5% expected).
                for i, j in itertools.combinations(range(len(bolds)), 2):
                    if visits[i] != visits[j]:
                        continue
                    row = {
                        "task": task,
                        "contrast": name,
                        "first": stems[i],
                        "second": stems[j],
                        "n": e.shape[2],
                    }
                    for model, fits in [("legacy_ar1", old), ("block_gls", current)]:
                        b, var, df = fits[j]
                        z = tm.combine([fits[i], (-b, var, df)])[3]
                        row[model] = (abs(z) > norm.isf(0.025)).mean()
                    rows.append(row)
    if repeat:
        pd.DataFrame(repeat).to_csv(output / "across_visits.tsv", sep="\t", index=False)
    if rows:
        pd.DataFrame(rows).to_csv(output / "matched_agreement.tsv", sep="\t", index=False)


if __name__ == "__main__":
    comparison(sys.argv[1].removeprefix("sub-"))
