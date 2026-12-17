"""Negative-control challenge. Replay actual task designs on separate resting scans.

The sampling rate, TE and distortion are different. This is a cross-protocol
stress test only. Use unfiltered preprocessed rest apart from antialiasing,
discard the startup and edges, retain actual task nuisance columns so each
model has exactly its original design. No matched-task null is implied.
"""

import argparse
from fractions import Fraction

import firstlevel as fl
import nibabel as nib
import numpy as np
import pandas as pd
import resting_state as rs
import surface_figures as sf
import surface_glm as sg
import temporal
import temporal_model as tm
import validate as val
from nilearn.glm.contrasts import compute_contrast
from nilearn.glm.first_level import run_glm
from scipy.signal import resample_poly


# Sample up to 4096 cortical vertices from a rest run, smooth, convert to % change, and resample to task TR.
def sample(sub, path, h, kernel, tr):
    cortex = nib.load(sf.anat(sub, f"hemi-{h}_desc-cortex_mask.label.gii")).darrays[0].data > 0
    img = nib.load(path)
    data = np.column_stack([a.data for a in img.darrays])
    del img
    m = data.mean(1)
    valid = cortex & (m > 0.4 * np.median(m[cortex & (m > 0)]))
    ids = np.random.default_rng(888 + int(h == "R")).choice(
        np.flatnonzero(cortex), min(4096, cortex.sum()), replace=False
    )
    # Process time chunks to bound peak memory.
    y = np.vstack(
        [sg.smooth(data[:, j : j + 128], valid, *kernel)[ids].T for j in range(0, data.shape[1], 128)]
    )
    del data
    # Drop startup frames and edge transients after polyphase resampling to the task TR.
    y = y[10:]
    y = 100 * (y / np.where(valid[ids], y.mean(0), np.nan) - 1)
    rate = Fraction(rs.run_tr(path) / tr).limit_denominator(10000)
    return resample_poly(y, rate.numerator, rate.denominator, axis=0, padtype="line")[10:-10]


# Fit legacy AR(1), cross-hemisphere block GLS, and run-t on resting segments.
def evaluate(runs, parts):
    old = None
    fits = []
    for r, pair in zip(runs, parts):
        y = np.column_stack(pair)
        labels, results = run_glm(y, r.x, noise_model="ar1", random_state=0)
        con = compute_contrast(labels, results, r.c[0])
        old = con if old is None else old + con
        both = []
        for j in range(2):
            W, _ = tm.whitening(r.x, pair[1 - j], r.groups.values())
            both.append(tm.fit(tm.operators(r.x, r.b, r.c[0], W), pair[j]))
        if both[0][2] != both[1][2]:
            raise ValueError("Inconsistent block rank")
        fits.append((np.hstack([b for b, v, d in both]), np.hstack([v for b, v, d in both]), both[0][2]))
    yield "legacy_ar1", old.z_score()
    yield "block_gls", tm.combine(fits)[3].ravel()
    if len(runs) > 1:
        yield "run_t", tm.run_z([b for b, v, d in fits]).ravel()


# Slice rest scans into non-overlapping task-length windows and score each model.
def run(sub):
    scans = rs.rest_runs(sub)
    if not scans:
        return
    designs = {task: temporal.designs(sub, task)[0] for task in fl.TASKS if fl.runs_for(sub, task)}
    if not designs:
        return
    kernels = {h: sg.smoother(sub, h, fl.SMOOTHING_FWHM) for h in "LR"}
    rows = []
    for tr in sorted({r.tr for runs in designs.values() for r in runs}):
        recordings = [[sample(sub, path, h, kernels[h], tr) for path, h in zip(scan, "LR")] for scan in scans]
        # Same vertex identities across acquisitions, strong signal in every scan.
        for j in (0, 1):
            valid = np.logical_and.reduce([np.isfinite(pair[j]).all(0) for pair in recordings])
            for pair in recordings:
                pair[j] = pair[j][:, valid]
        for task, runs in designs.items():
            if any(r.tr != tr for r in runs):
                continue
            # Each task run fits entirely inside one recording. Never concatenate
            # across a phase-encoding switch or reuse a segment within a task.
            parts = []
            sources = []
            for scan, pair in zip(scans, recordings):
                start = 0
                while start + runs[len(parts)].n <= min(map(len, pair)):
                    end = start + runs[len(parts)].n
                    parts.append([y[start:end] for y in pair])
                    sources.append(scan[0].name.split("_hemi-")[0] + f"@{start}")
                    start = end
                    if len(parts) < len(runs):
                        continue
                    for name, z in evaluate(runs, parts):
                        if not np.isfinite(z).all():
                            raise ValueError("Nonfinite negative control")
                        rows.append(
                            {
                                "segments": ",".join(sources),
                                "task": task,
                                "contrast": next(iter(runs[0].contrasts)),
                                "method": name,
                                "n": len(z),
                                "positive": (z > fl.Z_THRESHOLD).mean(),
                                "negative": (z < -fl.Z_THRESHOLD).mean(),
                                "sd": z.std(),
                            }
                        )
                    parts = []
                    sources = []
            print(
                "Rest challenge",
                task,
                len([r for r in rows if r["task"] == task and r["method"] == "block_gls"]),
                flush=True,
            )
    if rows:
        root = val.OUT / f"sub-{sub}" / "temporal"
        root.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(root / "rest_challenge.tsv", sep="\t", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("subject")
    run(p.parse_args().subject.removeprefix("sub-"))
