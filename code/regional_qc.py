"""Measure stimulus balance, signal coverage and sensitivity to registration shifts.

This one-dimensional grey-white contrast probe cannot estimate true localization error.
Never apply the maximizing shift to the maps. Masks come only from anatomical labels.
With a stroke lesion projection (lesion_seg.py), lesion_pct is the area-weighted percentage of parcel cortex in the lesion.
"""

import argparse
from collections import Counter, defaultdict
import json
import re
import warnings

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from block_check import regions
import firstlevel as fl
import lesion_seg
import resting_state as rest
import surface_glm as sg
from validate import OUT, session_of


# Audit production photo reuse, condition transitions, and 4-item display formatting per visit.
def balance(runs):
    visits = defaultdict(list)
    for bold in runs:
        visits[session_of(bold) or "unspecified"].append(bold)
    if len(visits) > 1:
        visits["pooled"] = runs
    for visit, bolds in visits.items():
        stimuli = defaultdict(list)
        neighbors = set()
        for bold in bolds:
            ev = fl.events_for(bold)
            if "stim_id" not in ev:
                break
            for condition, t in ev.groupby("trial_type"):
                stimuli[condition].extend(t.stim_id.dropna().astype(str))
            blocks = fl.task_events(bold, fl.TASKS["production"]["conditions"])
            names = list(blocks[blocks.trial_type.isin(fl.TASKS["production"]["labels"])].trial_type)
            neighbors.update(tuple(sorted((a, b))) for a, b in zip(names, names[1:]) if a != b)
        else:
            shared = Counter(stimuli["sprod"]) & Counter(stimuli["evsem"])
            counts = {}
            for k in ["artic", "wcomp"]:
                n = [len(re.split(r"\s{2,}", s.strip())) for s in stimuli[k]]
                counts[k + "_four_items"] = f"{n.count(4)}/{len(n)}"
            yield dict(
                visit=visit,
                sentence_photos=len(stimuli["sprod"]),
                judgment_photos=len(stimuli["evsem"]),
                matched_photos=sum(shared.values()),
                neighbor_pairs=len(neighbors),
                **counts,
            )


# Find the peak gray-white contrast shift with parabolic sub-step refinement.
def profile(scores, shifts):
    i = int(np.argmax(scores))
    peak = float(shifts[i])
    edge = i == 0 or i == len(scores) - 1
    if not edge:
        a, b, c = scores[i - 1 : i + 2]
        denom = a - 2 * b + c
        if denom != 0 and np.isfinite(denom):
            peak += 0.5 * (shifts[1] - shifts[0]) * (a - c) / denom
    return peak, edge


# fMRIPrep's BOLD-to-T1w registration, newest naming first (25.x adds the desc entity).
BOLD_TO_T1W = (
    "from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt",
    "from-boldref_to-T1w_mode-image_xfm.txt",
    "from-scanner_to-T1w_mode-image_xfm.txt",
)


# Rotate the signed phase-encoding axis vector from raw BOLD scanner RAS into T1w RAS space.
def pe_axis_in_t1w(bold, raw_dir, stem, pe, boldref_img):
    if not pe or pe[0] not in "ijk" or pe[1:] not in ("", "-"):
        raise ValueError(f"Invalid or missing phase encoding direction for {stem}: {pe!r}")
    sign = -1.0 if pe.endswith("-") else 1.0
    pe_idx = "ijk".index(pe[0])
    # PhaseEncodingDirection names a raw voxel axis; the resampled boldref no longer has those axes.
    raw_path = next((p for p in (raw_dir / f"{stem}_bold.nii.gz", raw_dir / f"{stem}_bold.nii") if p.is_file()), None)
    if raw_path is None:
        raise FileNotFoundError(f"{stem}: raw BOLD missing in {raw_dir}; cannot orient the phase-encoding axis")
    raw_dirs = directions(nib.load(raw_path).affine, f"raw BOLD of {stem}")
    raw_axis = sign * raw_dirs[:, pe_idx]

    for name in BOLD_TO_T1W:
        xfm_path = bold.parent / f"{stem}_{name}"
        if xfm_path.is_file():
            # The file maps T1w points to BOLD points (ITK pulls the moving image), so invert it.
            axis = np.linalg.inv(lesion_seg.itk_affine_ras(xfm_path)[:3, :3]) @ raw_axis
            return axis / float(np.linalg.norm(axis))

    # Without the registration the raw axis is only a stand-in, and only when both grids share the scanner
    # axes: every direction of one is then a direction of the other, up to order and sign (within 1 degree).
    cosines = np.abs(directions(boldref_img.affine, f"boldref of {stem}").T @ raw_dirs)
    if cosines.max(axis=0).min() < np.cos(np.radians(1.0)):
        raise FileNotFoundError(
            f"{stem}: no {stem}_{BOLD_TO_T1W[0]} (or older name) in {bold.parent}, and the raw BOLD and "
            "T1w-space grids are oriented differently; the phase-encoding axis in T1w space is unknown"
        )
    warnings.warn(
        f"{stem}: no BOLD-to-T1w transform; using the raw phase-encoding axis without the registration",
        UserWarning,
        stacklevel=2,
    )
    return raw_axis


# Unit RAS direction of each voxel axis.
def directions(affine, what):
    axes = np.asarray(affine, dtype=float)[:3, :3]
    zooms = np.linalg.norm(axes, axis=0)
    if not np.isfinite(axes).all() or (zooms <= 0).any():
        raise ValueError(f"Degenerate affine: {what}")
    return axes / zooms


# Probe gray-white BOLD contrast along the phase-encoding axis and measure weak-signal area.
def spatial(sub, runs, h):
    masks, area = regions(sub, h)
    cortex = nib.load(fl.anat_file(sub, f"hemi-{h}_desc-cortex_mask.label.gii")).darrays[0].data > 0
    masks["cortex"] = cortex
    lesion = lesion_seg.active_surface_lesion_mask(fl.derivatives_dir(), sub, h)
    if lesion is not None and len(lesion) != len(cortex):
        raise ValueError(f"Lesion projection does not match the hemi-{h} surface")
    white, pial = [
        nib.load(fl.anat_file(sub, f"hemi-{h}_{s}.surf.gii")).darrays[0].data.astype(float)
        for s in ("white", "pial")
    ]
    depth = np.linalg.norm(pial - white, axis=1)
    normal = (pial - white) / np.maximum(depth, 1e-6)[:, None]
    # Mid-cortex sample point (gm) and 1.5 mm subcortical white-matter reference (wm).
    gm = white + np.minimum(1, depth / 2)[:, None] * normal
    wm = white - 1.5 * normal
    signal_path = rest.OUT / f"sub-{sub}" / f"sub-{sub}_hemi-{h}_desc-restSignal.shape.gii"
    rs = nib.load(signal_path).darrays[0].data if signal_path.exists() else None
    shifts = np.arange(-7, 7.01, 0.5)
    zero = len(shifts) // 2
    for b in runs:
        stem = b.name.split("_space-")[0]
        image = nib.load(str(b).replace("desc-preproc_bold", "boldref"))
        data, inv = image.get_fdata(), np.linalg.inv(image.affine)
        raw = fl.ROOT / "rawdata" / b.parent.relative_to(fl.FMRIPREP)
        pe = json.loads((raw / f"{stem}_bold.json").read_text()).get("PhaseEncodingDirection")
        axis = pe_axis_in_t1w(b, raw, stem, pe, image)

        def sample(points):
            return map_coordinates(
                data,
                (points @ inv[:3, :3].T + inv[:3, 3]).T,
                order=1,
                mode="constant",
                cval=np.nan,
            )

        # Evaluate contrast across shifts; mask vertices with out-of-FOV NaNs or non-positive signals
        # across any shift to avoid +/-2.0 FOV boundary spikes and negative-BSpline blowups.
        scores = np.full((len(shifts), len(gm)), np.nan, dtype=float)
        valid_shifts = np.ones(len(gm), dtype=bool)
        for idx, s in enumerate(shifts):
            gray, white_signal = sample(gm + axis * s), sample(wm + axis * s)
            ok_s = np.isfinite(gray) & np.isfinite(white_signal) & (gray > 0) & (white_signal > 0)
            valid_shifts &= ok_s
            scores[idx, ok_s] = 2.0 * (gray[ok_s] - white_signal[ok_s]) / (gray[ok_s] + white_signal[ok_s])

        ref_raw = sample(gm)
        ref_pos = cortex & np.isfinite(ref_raw) & (ref_raw > 0)
        if not ref_pos.any():
            raise ValueError(f"No positive cortical boldref signal for {stem} hemi-{h}")
        ref = ref_raw / float(np.median(ref_raw[ref_pos]))

        surf_path = sg.surface_run(b, h)
        if surf_path is None:
            raise FileNotFoundError(f"Missing fsnative BOLD for {b.name} hemi-{h}")
        ts = np.stack([d.data for d in nib.load(surf_path).darrays]).astype(float)
        conf_tsv = b.parent / f"{stem}_desc-confounds_timeseries.tsv"
        if conf_tsv.is_file():
            steady = fl.steady_state_mask(pd.read_csv(conf_tsv, sep="\t"), ts.shape[0])
        else:
            warnings.warn(
                f"{stem}: confounds TSV missing; using all frames for mean BOLD",
                UserWarning,
                stacklevel=2,
            )
            steady = np.ones(ts.shape[0], dtype=bool)
        mean = ts[steady].mean(0)
        sig_pos = cortex & np.isfinite(mean) & (mean > 0)
        if not sig_pos.any():
            raise ValueError(f"No positive cortical BOLD signal for {stem} hemi-{h}")
        signal = mean / float(np.median(mean[sig_pos]))

        for key, mask in masks.items():
            m = mask & cortex
            if not m.any():
                continue
            area_sum = float(area[m].sum())

            def pct(low):
                return float(100.0 * area[m & low].sum() / area_sum) if area_sum > 0 else np.nan

            keep = m & (depth > 1.5) & valid_shifts
            for subset, ok in [
                ("all", keep),
                ("reference_aligned", keep & np.isfinite(ref) & (ref > 0.7) & (np.abs(normal @ axis) > 0.5)),
                ("timeseries_aligned", keep & np.isfinite(signal) & (signal > 0.7) & (np.abs(normal @ axis) > 0.5)),
            ]:
                if ok.sum() < 15:
                    continue
                vals = np.nanmedian(scores[:, ok], axis=1)
                if not np.isfinite(vals).all():
                    continue
                peak, edge = profile(vals, shifts)
                yield dict(
                    run=stem,
                    pe=pe,
                    hemi=h,
                    region=key,
                    subset=subset,
                    vertices=int(ok.sum()),
                    shift_mm=peak,
                    at_limit=edge,
                    contrast_zero=float(vals[zero]),
                    improvement=float(vals.max() - vals[zero]),
                    weak_task_pct=pct(signal < 0.4),
                    weak_rest_pct=pct(rs < 0.4) if rs is not None else np.nan,
                    missing_rest_pct=pct(rs <= 0.1) if rs is not None else np.nan,
                    **({} if lesion is None else {"lesion_pct": pct(lesion)}),
                )


# Write stimulus-balance (for production) and spatial alignment/coverage tables for one subject.
def check(sub, task="production"):
    if task not in fl.TASKS:
        raise ValueError(f"Unknown task: {task}")
    runs = fl.usable_runs(sub, task)
    if not runs:
        return
    out = OUT / f"sub-{sub}"
    out.mkdir(parents=True, exist_ok=True)
    if task == "production":
        stimuli = pd.DataFrame(balance(runs))
        if len(stimuli):
            stimuli.to_csv(out / f"sub-{sub}_stimuli.tsv", sep="\t", index=False)
    rows = pd.DataFrame(row for h in "LR" for row in spatial(sub, runs, h))
    spatial_path = out / (
        f"sub-{sub}_spatial.tsv" if task == "production" else f"sub-{sub}_task-{task}_spatial.tsv"
    )
    if len(rows):
        rows.to_csv(spatial_path, sep="\t", index=False, float_format="%.4g")
        print(
            f"{sub} ({task}) checked {len(rows)} regional profiles. "
            f"Search limit reached in {int(rows.at_limit.sum())}."
        )
    else:
        print(f"{sub} ({task}) checked 0 regional profiles.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("subjects", nargs="+", help="participant label(s), with or without sub- prefix")
    ap.add_argument(
        "--task",
        default="production",
        choices=sorted(fl.TASKS),
        help="task to inspect (default: production)",
    )
    args = ap.parse_args(argv)
    for arg in args.subjects:
        check(arg.removeprefix("sub-"), task=args.task)


if __name__ == "__main__":
    main()
