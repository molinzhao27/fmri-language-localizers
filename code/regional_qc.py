"""Measure production stimulus balance, signal coverage and sensitivity to registration shifts.

This one-dimensional grey-white contrast probe cannot estimate true localization error.
Never apply the maximizing shift to the maps. Masks come only from anatomical labels.
With a stroke lesion projection (lesion_seg.py), lesion_pct is the percentage of parcel vertices in the lesion.
"""

from collections import Counter, defaultdict
import json
import re
import sys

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
    i = np.argmax(scores)
    peak = shifts[i]
    edge = i == 0 or i == len(scores) - 1
    if not edge:
        a, b, c = scores[i - 1 : i + 2]
        if a - 2 * b + c != 0:
            peak += 0.5 * (shifts[1] - shifts[0]) * (a - c) / (a - 2 * b + c)
    return peak, edge


# Probe gray-white BOLD contrast along the phase-encoding axis and measure weak-signal area.
def spatial(sub, runs, h):
    masks, area = regions(sub, h)
    cortex = nib.load(fl.anat_file(sub, f"hemi-{h}_desc-cortex_mask.label.gii")).darrays[0].data > 0
    masks["cortex"] = cortex
    lesion = lesion_seg.active_surface_lesion_mask(fl.ROOT / "derivatives", sub, h)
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
        if not pe:
            raise ValueError(f"No phase encoding direction for {stem}")
        axis = nib.load(raw / f"{stem}_bold.nii.gz").affine[:3, "ijk".index(pe[0])]
        axis /= np.linalg.norm(axis)

        def sample(points):
            return map_coordinates(data, (points @ inv[:3, :3].T + inv[:3, 3]).T, order=1)

        scores = []
        for s in shifts:
            gray, white_signal = sample(gm + axis * s), sample(wm + axis * s)
            scores.append(2 * (gray - white_signal) / np.maximum(gray + white_signal, 1e-6))
        ref = sample(gm)
        ref = ref / np.median(ref[cortex])
        scores = np.asarray(scores)
        mean = np.stack([d.data for d in nib.load(sg.surface_run(b, h)).darrays]).mean(0)
        signal = mean / np.median(mean[cortex & (mean > 0)])
        for key, mask in masks.items():
            m = mask & cortex
            if not m.any():
                continue

            def pct(low):
                return 100 * area[m & low].sum() / area[m].sum()

            keep = m & (depth > 1.5)
            for subset, ok in [
                ("all", keep),
                ("reference_aligned", keep & (ref > 0.7) & (np.abs(normal @ axis) > 0.5)),
                ("timeseries_aligned", keep & (signal > 0.7) & (np.abs(normal @ axis) > 0.5)),
            ]:
                if ok.sum() < 15:
                    continue
                vals = scores[:, ok].mean(1)
                peak, edge = profile(vals, shifts)
                yield dict(
                    run=stem,
                    hemi=h,
                    region=key,
                    subset=subset,
                    vertices=ok.sum(),
                    shift_mm=peak,
                    at_limit=edge,
                    contrast_zero=vals[zero],
                    improvement=vals.max() - vals[zero],
                    weak_task_pct=pct(signal < 0.4),
                    weak_rest_pct=pct(rs < 0.4) if rs is not None else np.nan,
                    missing_rest_pct=pct(rs <= 0.1) if rs is not None else np.nan,
                    **({} if lesion is None else {"lesion_pct": lesion_seg.lesion_overlap_pct(m, lesion)}),
                )


# Write production stimulus-balance and spatial alignment/coverage tables for one subject.
def check(sub):
    runs = fl.runs_for(sub, "production")
    if not runs:
        return
    out = OUT / f"sub-{sub}"
    out.mkdir(parents=True, exist_ok=True)
    stimuli = pd.DataFrame(balance(runs))
    if len(stimuli):
        stimuli.to_csv(out / f"sub-{sub}_stimuli.tsv", sep="\t", index=False)
    rows = pd.DataFrame(row for h in "LR" for row in spatial(sub, runs, h))
    rows.to_csv(out / f"sub-{sub}_spatial.tsv", sep="\t", index=False, float_format="%.4g")
    print(f"{sub} checked {len(rows)} regional profiles. Search limit reached in {rows.at_limit.sum()}.")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        check(arg.removeprefix("sub-"))
