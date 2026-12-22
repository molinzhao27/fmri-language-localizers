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


def vertex_areas(sub):
    """Concatenated L+R per-vertex midthickness surface area (mm^2), or None if surfaces are absent."""
    areas = []
    for h in "LR":
        mid_path = fl.anat_file(sub, f"hemi-{h}_midthickness.surf.gii")
        if mid_path is not None:
            gii = nib.load(mid_path)
            verts = gii.darrays[0].data.astype(np.float64)
            faces = gii.darrays[1].data.astype(np.int64)
        else:
            w_path = fl.anat_file(sub, f"hemi-{h}_white.surf.gii")
            p_path = fl.anat_file(sub, f"hemi-{h}_pial.surf.gii")
            if w_path is None or p_path is None:
                return None
            wg, pg = nib.load(w_path), nib.load(p_path)
            verts = 0.5 * (wg.darrays[0].data.astype(np.float64) + pg.darrays[0].data.astype(np.float64))
            faces = wg.darrays[1].data.astype(np.int64)
        tri = 0.5 * np.linalg.norm(
            np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]]),
            axis=1,
        )
        areas.append(np.bincount(faces.ravel(), weights=np.repeat(tri / 3.0, 3), minlength=len(verts)))
    return np.concatenate(areas)


def _safe_corr(x, y):
    if len(x) < 2:
        return np.nan
    dx = x - x.mean()
    dy = y - y.mean()
    sx = float(np.dot(dx, dx))
    sy = float(np.dot(dy, dy))
    if sx <= 0.0 or sy <= 0.0 or not (np.isfinite(sx) and np.isfinite(sy)):
        return np.nan
    return float(np.dot(dx, dy) / np.sqrt(sx * sy))


def _weighted_corr(x, y, w):
    if w is None or len(x) < 2:
        return np.nan
    w = np.asarray(w, dtype=np.float64)
    pos = np.isfinite(w) & (w > 0)
    if pos.sum() < 2:
        return np.nan
    x, y, w = x[pos], y[pos], w[pos]
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        return np.nan
    mx = float(np.dot(w, x) / w_sum)
    my = float(np.dot(w, y) / w_sum)
    dx, dy = x - mx, y - my
    vx = float(np.dot(w, dx * dx))
    vy = float(np.dot(w, dy * dy))
    if vx <= 0.0 or vy <= 0.0 or not (np.isfinite(vx) and np.isfinite(vy)):
        return np.nan
    return float(np.dot(w, dx * dy) / np.sqrt(vx * vy))


def _safe_dice(p, q, w=None):
    if len(p) == 0:
        return np.nan
    if w is None:
        denom = int(p.sum()) + int(q.sum())
        return float(2 * (p & q).sum() / denom) if denom > 0 else np.nan
    w = np.asarray(w, dtype=np.float64)
    pos = np.isfinite(w) & (w > 0)
    if not pos.any():
        return np.nan
    p, q, w = p[pos], q[pos], w[pos]
    denom = float(w[p].sum() + w[q].sum())
    return float(2.0 * w[p & q].sum() / denom) if denom > 0.0 else np.nan


# Compute unweighted and area-weighted spatial correlation and thresholded Dice overlap between visit pairs.
def compare(sub, task, name, visits, est, area=None):
    def data(ses):
        return np.concatenate(
            [
                nib.load(est / f"sub-{sub}_{ses}_task-{task}_contrast-{name}_hemi-{h}_stat-z.shape.gii")
                .darrays[0]
                .data
                for h in "LR"
            ]
        )

    if area is None and len(visits) >= 2:
        area = vertex_areas(sub)
    for a, b in combinations(visits, 2):
        xa, ya = np.asarray(data(a), dtype=np.float64), np.asarray(data(b), dtype=np.float64)
        ok = np.isfinite(xa) & np.isfinite(ya)
        x, y = xa[ok], ya[ok]
        w = area[ok] if (area is not None and len(area) == len(ok)) else None
        p, q = x > fl.Z_THRESHOLD, y > fl.Z_THRESHOLD
        yield dict(
            task=task,
            contrast=name,
            first=a,
            second=b,
            n=int(len(x)),
            spatial_r=_safe_corr(x, y),
            area_weighted_r=_weighted_corr(x, y, w),
            dice=_safe_dice(p, q),
            area_weighted_dice=_safe_dice(p, q, w),
        )


# Run surface shuffled-block calibration on sampled bilateral vertices and cross-visit overlap checks.
def check(sub):
    out = val.OUT / f"sub-{sub}"
    out.mkdir(parents=True, exist_ok=True)
    est = fl.OUT / f"sub-{sub}" / "estimates"
    rows, pairs = [], []
    areas = vertex_areas(sub)
    for task, spec in fl.TASKS.items():
        bolds = fl.usable_runs(sub, task)
        if not bolds:
            continue
        visits = sorted(set(val.session_of(b) or "unspecified" for b in bolds))
        for name in spec["contrasts"]:
            pairs.extend(compare(sub, task, name, visits, est, area=areas))
        if task not in calibration.SPECS:
            continue
        usable, bolds = bolds, val.block_runs(sub, task)
        if not bolds:
            rows.append(dict(check=f"surface null: {task} ({fl.NOISE_MODEL})", result="SKIP",
                             detail="too few blocks to shuffle in every usable run"))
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
        if len(bolds) < len(usable):
            result["detail"] += f"; {len(usable) - len(bolds)} of {len(usable)} usable runs left out (too few blocks)"
        rows.append(result)
        draws.to_csv(out / f"sub-{sub}_task-{task}_surface_draws.tsv", sep="\t", index=False)
        print(result, flush=True)
    pd.DataFrame(rows, columns=["check", "result", "detail"]).to_csv(
        out / f"sub-{sub}_surface_calibration.tsv", sep="\t", index=False
    )
    if pairs:
        pd.DataFrame(pairs).to_csv(out / f"sub-{sub}_visits.tsv", sep="\t", index=False, float_format="%.4f")


def main(argv=None):
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", message="The following conditions contain events with null duration.*")
    args = sys.argv[1:] if argv is None else list(argv)
    if not args or any(a in ("-h", "--help") for a in args):
        msg = "Usage: surface_validation.py SUBJECT [SUBJECT ...]"
        if args:
            print(msg)
            return 0
        print(msg, file=sys.stderr)
        return 2
    for label in args:
        check(label.removeprefix("sub-"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
