"""Negative-control challenge. Replay actual task designs on separate resting scans.

The sampling rate, TE and distortion are different. This is a cross-protocol
stress test only. Use unfiltered preprocessed rest apart from antialiasing,
discard the startup and edges, retain actual task nuisance columns so each
model has exactly its original design. No matched-task null is implied.
"""

import argparse
from fractions import Fraction

import firstlevel as fl
import lesion_seg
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

_UNSET = object()


def _startup_frames(path, n_trs):
    """Number of leading startup frames to discard (at least 10, covering any NSS outliers)."""
    n_drop = 10
    stem = path.name.split("_hemi-")[0]
    tsv = path.parent / f"{stem}_desc-confounds_timeseries.tsv"
    if tsv.is_file():
        conf = pd.read_csv(tsv, sep="\t")
        nss = [c for c in conf.columns if c.startswith("non_steady_state_outlier")]
        if nss and len(conf) == n_trs:
            flagged = np.flatnonzero((conf[nss].to_numpy() > 0).any(axis=1))
            if flagged.size:
                n_drop = max(n_drop, int(flagged[-1]) + 1)
    return n_drop


def _valid_vertices(data, cortex, lesion=None):
    """Valid cortical vertices after startup trimming, excluding lesion, dropout, and constant sites."""
    support = cortex & ~lesion if lesion is not None else cortex
    finite = np.isfinite(data).all(axis=1)
    m = np.where(finite, data.mean(axis=1), np.nan)
    ref = support & finite & (m > 0)
    if not ref.any():
        raise ValueError("No valid non-lesioned cortical vertices in rest scan")
    return ref & (m > 0.4 * np.median(m[ref])) & (data.std(axis=1) > 1e-8)


def _rate(src_tr, dst_tr):
    """(up, down, frames to trim at each edge) for resampling from src_tr to dst_tr."""
    rate = Fraction(src_tr / dst_tr).limit_denominator(100)
    up, down = rate.numerator, rate.denominator
    return up, down, max(10, int(np.ceil(10 * max(up, down) / down)))


def usable_scans(sub, scans, designs):
    """The scans that are also in the resting-state maps and long enough for at least one task run."""
    table = rs.OUT / f"sub-{sub}" / f"sub-{sub}_rest_runs.tsv"
    reasons = {}
    if table.is_file():
        runs = pd.read_csv(table, sep="\t", keep_default_na=False)
        if "status" in runs:
            reasons = {r.run: r.note for r in runs[runs.status == "skipped"].itertuples()}
    usable = []
    for scan in scans:
        name = scan[0].name.split("_hemi-")[0]
        reason = reasons.get(name)
        if reason is None:
            src_tr, n = rs.run_tr(scan[0]), len(nib.load(scan[0]).darrays)
            n -= _startup_frames(scan[0], n)
            fits = False
            for runs in designs.values():
                up, down, trim = _rate(src_tr, round(runs[0].tr, 3))
                fits |= n > 0 and -(-n * up // down) - 2 * trim >= min(r.n for r in runs)
            reason = None if fits else "shorter than every task run"
        if reason is None:
            usable.append(scan)
        else:
            print(f"NOTE: the rest challenge leaves out {name}: {reason}", flush=True)
    return usable


def resample_series(y, src_tr, dst_tr):
    """Polyphase-resample (n_trs, n_sites) from src_tr to dst_tr with bounded filter order & edge trim."""
    up, down, trim = _rate(src_tr, dst_tr)
    out = resample_poly(y, up, down, axis=0, padtype="line")
    if len(out) <= 2 * trim:
        raise ValueError(f"Resampled rest series too short ({len(out)} <= {2 * trim})")
    return out[trim:-trim]


def _extract_psc(path, cortex, lesion, kernel, ids):
    """Drop startup frames, compute valid mask excluding lesion, smooth in chunks, return % change."""
    img = nib.load(path)
    data = np.column_stack([a.data for a in img.darrays]).astype(float)
    del img
    n_drop = _startup_frames(path, data.shape[1])
    if data.shape[1] <= n_drop:
        raise ValueError(f"Rest scan {path.name} has too few frames ({data.shape[1]} <= {n_drop})")
    data = data[:, n_drop:]
    valid = _valid_vertices(data, cortex, lesion)
    if ids is None:
        valid_idx = np.flatnonzero(valid)
        ids = np.random.default_rng(888 + int("_hemi-R_" in path.name)).choice(
            valid_idx, min(4096, len(valid_idx)), replace=False
        )
    # Process time chunks to bound peak memory.
    y = np.vstack(
        [sg.smooth(data[:, j : j + 128], valid, *kernel)[ids].T for j in range(0, data.shape[1], 128)]
    )
    del data
    y_mean = y.mean(axis=0)
    ok = valid[ids] & np.isfinite(y).all(axis=0) & (y_mean > 0) & (y.std(axis=0) > 1e-8)
    return 100.0 * (y / np.where(ok, y_mean, np.nan) - 1.0)


# Sample up to 4096 valid non-lesioned cortical vertices, smooth, convert to % change, and resample to task TR.
def sample(sub, path, h, kernel, tr, ids=None, lesion=_UNSET, cortex=None):
    if cortex is None:
        cortex = nib.load(sf.anat(sub, f"hemi-{h}_desc-cortex_mask.label.gii")).darrays[0].data > 0
    if lesion is _UNSET:
        lesion = lesion_seg.active_surface_lesion_mask(fl.ROOT / "derivatives", sub, h)
    if lesion is not None and len(lesion) != len(cortex):
        raise ValueError(f"Lesion projection for sub-{sub} hemi-{h} does not match surface")
    y = _extract_psc(path, cortex, lesion, kernel, ids)
    return resample_series(y, rs.run_tr(path), tr)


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
            W, _ = tm.whitening(r.x, pair[1 - j], r.groups.values(), tr=r.tr)
            both.append(tm.fit(tm.operators(r.x, r.b, r.c[0], W, r.groups.values()), pair[j]))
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
    designs = {}
    for task in fl.TASKS:
        task_runs = temporal.designs(sub, task)[0]
        if task_runs:
            designs[task] = task_runs
    if not designs:
        return
    scans = usable_scans(sub, scans, designs)
    if not scans:
        print(f"NOTE: sub-{sub} has no usable resting scan, so there is no rest challenge", flush=True)
        return
    deriv = fl.ROOT / "derivatives"
    kernels = {h: sg.smoother(sub, h, fl.SMOOTHING_FWHM) for h in "LR"}
    cortex = {
        h: nib.load(sf.anat(sub, f"hemi-{h}_desc-cortex_mask.label.gii")).darrays[0].data > 0 for h in "LR"
    }
    lesion = {h: lesion_seg.active_surface_lesion_mask(deriv, sub, h) for h in "LR"}
    for h in "LR":
        if lesion[h] is not None and len(lesion[h]) != len(cortex[h]):
            raise ValueError(f"Lesion projection for sub-{sub} hemi-{h} does not match surface")

    # Pass 1: determine the valid non-lesioned cortical intersection across all rest scans
    # after dropping startup frames, then sample ids strictly from that intersection.
    valid_common = {h: (cortex[h] & ~lesion[h]) if lesion[h] is not None else cortex[h].copy() for h in "LR"}
    for scan in scans:
        for path, h in zip(scan, "LR"):
            img = nib.load(path)
            data = np.column_stack([a.data for a in img.darrays]).astype(float)
            del img
            n_drop = _startup_frames(path, data.shape[1])
            valid_common[h] &= _valid_vertices(data[:, n_drop:], cortex[h], lesion[h])
            del data
    ids = {}
    for h in "LR":
        valid_idx = np.flatnonzero(valid_common[h])
        if not len(valid_idx):
            raise ValueError(f"No common valid non-lesioned rest vertices for sub-{sub} hemi-{h}")
        ids[h] = np.random.default_rng(888 + int(h == "R")).choice(
            valid_idx, min(4096, len(valid_idx)), replace=False
        )

    # Pass 2: smooth and extract sampled % signal change once per scan, then resample per task TR.
    base_recordings = [
        [(_extract_psc(path, cortex[h], lesion[h], kernels[h], ids[h]), rs.run_tr(path)) for path, h in zip(scan, "LR")]
        for scan in scans
    ]
    rows = []
    # Runs of a task share their TR to 1 ms (firstlevel.py refuses others); headers can differ by less.
    for tr in sorted({round(r.tr, 3) for runs in designs.values() for r in runs}):
        recordings = [[resample_series(y, src_tr, tr) for y, src_tr in pair] for pair in base_recordings]
        # Same vertex identities across acquisitions, finite non-constant signal in every scan.
        for j in (0, 1):
            valid = np.logical_and.reduce(
                [np.isfinite(pair[j]).all(0) & (pair[j].std(0) > 1e-8) for pair in recordings]
            )
            if not np.any(valid):
                raise ValueError(f"No valid resampled rest vertices for sub-{sub} TR={tr}")
            for pair in recordings:
                pair[j] = pair[j][:, valid]
        for task, runs in designs.items():
            if round(runs[0].tr, 3) != tr:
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
