#!/usr/bin/env python3
"""Single-subject GLMs for every localizer, in each subject's native (T1w) space.

Inputs: fMRIPrep outputs (derivatives/fmriprep) and onset-shifted events (derivatives/events,
from shift_events.py). Consecutive trials of one condition are merged into a block regressor.
Outputs, per subject and task, in derivatives/firstlevel/sub-*/: a z-map per contrast (fixed
effects across runs), per-run z-maps when there are several runs, the same maps fitted without
smoothing (desc-unsmoothed), slice figures, and a summary.tsv with suprathreshold extent,
laterality and run-to-run / task-to-task overlap.

Usage: firstlevel.py [--check-design] [SUBJECT ...]
  --check-design  build design matrices from the raw BOLD lengths and events only (no fMRIPrep
                  outputs needed) and print condition timing and design rank.
"""

import argparse
import json
import os
import re
import sys
import warnings
from itertools import combinations
from pathlib import Path

import motor_events
import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.affines import apply_affine

ROOT = Path(os.environ.get("PROJECT") or Path(__file__).resolve().parent.parent)
FMRIPREP = ROOT / "derivatives" / "fmriprep"
EVENTS = ROOT / "derivatives" / "events"
OUT = ROOT / "derivatives" / "firstlevel"

SMOOTHING_FWHM = 5.0
HIGH_PASS_S = 128  # default cutoff period; a task can set its own ("high_pass_s") to suit its block timing
HRF_MODEL = "spm + derivative"  # temporal derivative absorbs small (~1-2 s) HRF latency shifts across regions/patients
NOISE_MODEL = "ar1"
FD_SPIKE_MM = 0.9
Z_THRESHOLD = 3.1  # nominal one-sided Gaussian display threshold, empirically uncalibrated

# Conditions not listed are left unmodelled and form the implicit baseline.
# "contrasts" are the named maps that get a row in the summary table, figures and per-run maps.
# "labels" names the conditions that can be compared and "baseline" the unmodelled one (key, name):
# pairs() lists every pair of them, and each pair's z-map is written for the 3D viewer.
TASKS = {
    "readinglocalizer": {
        "title": "Reading localizer",
        "model_presses": True,
        "conditions": {"sentence": ["sentence"], "nonword": ["nonword"]},
        "contrasts": {"sentence_gt_nonword": "sentence - nonword"},
        "labels": {"sentence": "sentences", "nonword": "nonwords"},
        "baseline": ("fix", "fixation"),
    },
    "auditorylocalizer": {
        "title": "Auditory localizer",
        "conditions": {"intact": ["intact"], "degraded": ["degraded"]},
        "contrasts": {"intact_gt_degraded": "intact - degraded"},
        "labels": {"intact": "intact speech", "degraded": "degraded speech"},
        "baseline": ("fix", "fixation"),
    },
    "almsemanticvisual": {
        "title": "ALM semantic",
        "conditions": {"language": ["language_match", "language_mismatch"]},
        "contrasts": {"language_gt_control": "language"},
        "labels": {"language": "language blocks"},
        "baseline": ("control", "control blocks"),
        "model_presses": True,
    },
    "almrhymevisual": {
        "title": "ALM rhyme",
        "conditions": {"language": ["language_match", "language_mismatch"]},
        "contrasts": {"language_gt_control": "language"},
        "labels": {"language": "language blocks"},
        "baseline": ("control", "control blocks"),
        "model_presses": True,
    },
    "almsentencecompletion": {
        "title": "ALM sentence completion",
        "conditions": {"task": ["task"]},
        "contrasts": {"task_gt_control": "task"},
        "labels": {"task": "sentence completion blocks"},
        "baseline": ("control", "control blocks"),
    },
    "almwordgeneration": {
        "title": "ALM word generation",
        "conditions": {"task": ["task"]},
        "contrasts": {"task_gt_control": "task"},
        "labels": {"task": "word generation blocks"},
        "baseline": ("control", "control blocks"),
    },
    "production": {
        "title": "ProdLoc (production localizer)",
        # The 2 s instruction before each block is logged inside the row before it (the previous
        # block's last trial, or a fixation period); instruction_screens() splits it out so it gets
        # its own nuisance regressor.
        "conditions": {c: [c] for c in ["sprod", "wprod", "artic", "scomp", "wcomp", "evsem", "instruction"]},
        # The block order is mirrored, so a condition's two blocks in a run can be ~250 s apart: at a
        # 128 s cutoff the drift terms absorb most of their signal (check with --check-design).
        "high_pass_s": 256,
        "model_presses": True,
        "contrasts": {
            "sprod_gt_wprod": "sprod - wprod",
            "wprod_gt_artic": "wprod - artic",
            "sprod_gt_scomp": "sprod - scomp",
            "scomp_gt_wcomp": "scomp - wcomp",
            # Production against a visual control: nonwords vs read word lists
            # (item counts can differ), event description vs judgment (photo sets may differ by visit).
            "artic_gt_wcomp": "artic - wcomp",
            "sprod_gt_evsem": "sprod - evsem",
            "sprod_gt_fix": "sprod",
            "artic_gt_fix": "artic",
            "wprod_gt_fix": "wprod",
            "speech_gt_comprehension": "(sprod + wprod + artic) / 3 - (scomp + wcomp) / 2",
        },
        "labels": {"sprod": "sentence production", "wprod": "word production", "artic": "nonword articulation",
                   "scomp": "sentence reading", "wcomp": "word-list reading",
                   "evsem": "event judgment (indoor/outdoor)"},
        "baseline": ("fix", "fixation"),
    },
    "syllableseq": {
        "title": "Syllable sequencing",
        # Four heard syllables repeated covertly, as a whole sequence after the fourth or one at a
        # time. A block is a 1 s cue sign, 1 s of silence and two 4 s trials, then 10 s of rest;
        # the cue gets its own nuisance regressor so it doesn't contaminate the rest baseline.
        "conditions": {"repeat_sequence": ["repeat_sequence"], "repeat_unit": ["repeat_unit"], "cue": ["cue"]},
        "contrasts": {"sequence_gt_unit": "repeat_sequence - repeat_unit",
                      "sequence_gt_rest": "repeat_sequence", "unit_gt_rest": "repeat_unit"},
        "labels": {"repeat_sequence": "whole sequence", "repeat_unit": "one syllable at a time"},
        "baseline": ("rest", "rest"),
    },
}

# Core language contrasts compared with each other for cross-task overlap.
LANGUAGE_CONTRASTS = [
    ("readinglocalizer", "sentence_gt_nonword"),
    ("auditorylocalizer", "intact_gt_degraded"),
    ("almsemanticvisual", "language_gt_control"),
    ("almrhymevisual", "language_gt_control"),
    ("almsentencecompletion", "task_gt_control"),
    ("almwordgeneration", "task_gt_control"),
    ("production", "sprod_gt_wprod"),
]

# FreeSurfer Desikan-Killiany labels (left = 1000 + n, right = 2000 + n).
LANGUAGE_ROIS = {
    "IFG": [18, 19, 20],          # pars opercularis, orbitalis, triangularis
    "MFG": [3, 27],               # caudal and rostral middle frontal
    "temporal": [1, 15, 30, 33],  # bankssts, middle/superior temporal, temporal pole
    "SMG": [31],                  # supramarginal
    "precentral": [24],
    "insula": [35],
}
# Areas for surgical planning, reported per hemisphere but kept out of LI_all.
PLANNING_ROIS = {
    "temporal_lobe": [1, 6, 7, 9, 15, 16, 30, 33, 34],  # all Desikan-Killiany temporal labels
}
PRECENTRAL = 24  # its ventral half (below the gyrus's median height) holds the face/larynx motor areas

# 6 motion parameters, their first derivatives, and top 5 aCompCor components
CONFOUNDS = [f"{p}{a}" for p in ("trans_", "rot_") for a in "xyz"]
CONFOUNDS += [c + "_derivative1" for c in CONFOUNDS]
CONFOUNDS += [f"a_comp_cor_{i:02d}" for i in range(5)]


def blocks(events, conditions):
    """Merge consecutive trials of one condition into a block (onset, duration, trial_type)."""
    label = {raw: cond for cond, raws in conditions.items() for raw in raws}
    ev = events.assign(cond=events["trial_type"].map(label)).sort_values("onset")
    ev = ev.assign(end=ev["onset"] + ev["duration"], block=(ev["cond"] != ev["cond"].shift()).cumsum())
    ev = ev.dropna(subset=["cond"])
    out = ev.groupby("block").agg(onset=("onset", "first"), end=("end", "last"), trial_type=("cond", "first"))
    return out.assign(duration=out["end"] - out["onset"])[["onset", "duration", "trial_type"]].reset_index(drop=True)


def instruction_screens(events):
    """Give the instruction screen shown before each block its own "instruction" event.

    ProdLoc shows a block's instruction right after the last trial of the block before it, or after
    a fixation period, and logs no row for it. The converter sets each row's duration to the gap
    to the next row, so the screen is the tail of the row before the block: a last trial that is
    longer than the run's other trials, or the end of a fixation row."""
    ev = events.sort_values("onset").reset_index(drop=True)
    fix = ev["trial_type"].isin(["fix", "fixation"])
    following = ev["trial_type"].shift(-1)
    before_block = following.notna() & (following != ev["trial_type"]) & ~following.isin(["fix", "fixation"])
    trial = float(ev.loc[~fix, "duration"].round(1).mode().iloc[0])
    extra = ev["duration"] - trial
    after_trial = before_block & ~fix & (extra > 0.5)
    screens = [pd.DataFrame({"onset": ev.loc[after_trial, "onset"] + trial,
                             "duration": extra[after_trial], "trial_type": "instruction"})]
    ev.loc[after_trial, "duration"] = trial
    after_fix = before_block & fix
    if after_trial.any() and after_fix.any():
        screen = float(extra[after_trial].round(1).mode().iloc[0])  # the same screen follows a fixation period
        ev.loc[after_fix, "duration"] -= screen
        screens.append(pd.DataFrame({"onset": ev.loc[after_fix, "onset"] + ev.loc[after_fix, "duration"],
                                     "duration": screen, "trial_type": "instruction"}))
    return pd.concat([ev, *screens], ignore_index=True).sort_values("onset").reset_index(drop=True)


def press_events(events):
    return motor_events.design_events(events)


def task_events(bold, conditions, model_presses=False):
    ev = events_for(bold)
    if "instruction" in conditions:
        ev = instruction_screens(ev)
    out = blocks(ev, conditions)
    if model_presses:
        presses = press_events(ev)
        if len(presses):
            out = pd.concat([out, presses], ignore_index=True)
    return out


def acompcor_columns(tsv, conf, n=5):
    """First `n` aCompCor columns from fMRIPrep's combined WM+CSF mask, falling back to 00..04."""
    sidecar = Path(tsv).with_suffix(".json")
    if sidecar.exists():
        meta = json.loads(sidecar.read_text())
        combined = [k for k in meta if re.fullmatch(r"a_comp_cor_\d+", k) and k in conf
                    and meta[k].get("Mask") == "combined" and meta[k].get("Retained", True)]
        if combined:
            return sorted(combined, key=lambda k: int(k.rsplit("_", 1)[1]))[:n]
    return [f"a_comp_cor_{i:02d}" for i in range(n) if f"a_comp_cor_{i:02d}" in conf]


# Build nuisance regressors: motion, aCompCor, non-steady-state, and FD spike sticks
def confounds_for(tsv):
    tsv = Path(tsv)
    conf = pd.read_csv(tsv, sep="\t")
    motion = [c for c in CONFOUNDS if not c.startswith("a_comp_cor_") and c in conf]
    keep = conf[motion + acompcor_columns(tsv, conf)].fillna(0)
    outliers = [c for c in conf if c.startswith("non_steady_state_outlier")]
    fd = conf["framewise_displacement"].fillna(0).to_numpy()
    covered = conf[outliers].to_numpy().any(axis=1) if outliers else np.zeros(len(fd), bool)
    spikes = pd.DataFrame({f"fd_spike_{i:03d}": (np.arange(len(fd)) == i).astype(float)
                           for i in np.flatnonzero((fd > FD_SPIKE_MM) & ~covered)})
    return pd.concat([keep, conf[outliers], spikes], axis=1), int((fd > FD_SPIKE_MM).sum())


def runs_for(sub, task):
    # Any session/acq/run entities (BIDS lets a single run omit run-).
    return sorted(FMRIPREP.glob(f"sub-{sub}/**/func/sub-{sub}_*task-{task}_*space-T1w_desc-preproc_bold.nii.gz"))


def run_labels(bolds):
    """Output label per run: run-XX, plus ses/acq/dir/echo where they differ between the runs, so
    run-01 of two sessions doesn't overwrite the other."""
    ents = [dict(re.findall(r"_(ses|acq|dir|rec|echo|run)-([a-zA-Z0-9]+)", "_" + b.name.split("_space-")[0]))
            for b in bolds]
    for i, e in enumerate(ents, 1):
        e.setdefault("run", f"{i:02d}")
    keys = [k for k in ("ses", "acq", "dir", "rec", "echo") if len({e.get(k) for e in ents}) > 1] + ["run"]
    labels = ["_".join(f"{k}-{e[k]}" for k in keys if k in e) for e in ents]
    return labels if len(set(labels)) == len(labels) else [f"run-{i:02d}" for i in range(1, len(bolds) + 1)]


def pairs(spec):
    """Every pair of the task's labelled conditions and its baseline, as (a, b, contrast, expression)
    for the map a > b. A pair that is already one of the task's contrasts keeps that name and
    direction; the others are named a_gt_b. The map for b > a is the same map with the sign flipped."""
    base = spec["baseline"][0]
    named = {expr.replace(" ", ""): name for name, expr in spec["contrasts"].items()}
    out = []
    for a, b in combinations([*spec["labels"], base], 2):  # the baseline comes last, so it is always b
        if b == base:
            out.append((a, b, named.get(a, f"{a}_gt_{b}"), a))
        elif f"{b}-{a}" in named:
            out.append((b, a, named[f"{b}-{a}"], f"{b} - {a}"))
        else:
            out.append((a, b, named.get(f"{a}-{b}", f"{a}_gt_{b}"), f"{a} - {b}"))
    return out


def all_contrasts(spec):
    """The task's named contrasts plus one for every pair of conditions (see pairs)."""
    return {**spec["contrasts"], **{name: expr for _, _, name, expr in pairs(spec)}}


def contrast_conditions(spec):
    """Conditions named in any of the task's contrasts; every run needs all of them."""
    return {c for c in spec["conditions"] if any(re.search(rf"\b{c}\b", e) for e in all_contrasts(spec).values())}


# Load onset-shifted events and attach exact button-press times from raw sourcedata
def events_for(bold):
    name = bold.name.split("_space-")[0] + "_events.tsv"
    rel = bold.parent.relative_to(FMRIPREP)
    ev = pd.read_csv(EVENTS / rel / name, sep="\t")
    return motor_events.attach(ev, ROOT / "rawdata" / rel / name)


def timing(bold):
    """(TR, slice_time_ref); fMRIPrep's slice-timing correction aligns every slice to StartTime."""
    meta = json.loads(bold.with_suffix("").with_suffix(".json").read_text())
    tr = float(meta["RepetitionTime"])
    return tr, float(meta.get("StartTime", 0.0)) / tr


def anat_file(sub, suffix):
    hits = [p for p in FMRIPREP.glob(f"sub-{sub}/**/anat/sub-{sub}*{suffix}") if "space-" not in p.name]
    return hits[0] if hits else None


def high_pass(spec):
    return 1 / spec.get("high_pass_s", HIGH_PASS_S)


def se_inflation(dm, expr):
    """How much the drift terms inflate a contrast's standard error (white noise, so a design-only
    check): sqrt of c'(X'X)^-1 c with the drift columns over the same without them."""
    from nilearn.glm import expression_to_contrast_vector

    def se(cols):
        x = dm[cols].to_numpy()
        c = expression_to_contrast_vector(expr, cols)
        return float(np.sqrt(c @ np.linalg.pinv(x.T @ x) @ c))

    no_drift = [c for c in dm.columns if not c.startswith("drift_")]
    return round(se(list(dm.columns)) / se(no_drift), 2)


# Dry-run design matrix rank and high-pass variance inflation from rawdata alone
def check_design(subjects):
    from nilearn.glm.first_level import make_first_level_design_matrix

    raw = ROOT / "rawdata"
    for sub in subjects:
        for task, spec in TASKS.items():
            for bold in sorted(raw.glob(f"sub-{sub}/**/func/sub-{sub}_*task-{task}_*bold.nii.gz")):
                img = nib.load(bold)
                tr = float(img.header.get_zooms()[3])
                sidecar = bold.with_suffix("").with_suffix(".json")
                slice_ref = 0.0
                if sidecar.exists():
                    meta = json.loads(sidecar.read_text())
                    if "SliceTiming" in meta and meta["SliceTiming"]:
                        slice_ref = float(np.median(meta["SliceTiming"])) / tr
                frame_times = (np.arange(img.shape[3]) + slice_ref) * tr
                rel = bold.parent.relative_to(raw)
                raw_ev = pd.read_csv(EVENTS / rel / bold.name.replace("_bold.nii.gz", "_events.tsv"), sep="\t")
                raw_ev = motor_events.attach(raw_ev, raw / rel / bold.name.replace("_bold.nii.gz", "_events.tsv"))
                if "instruction" in spec["conditions"]:
                    raw_ev = instruction_screens(raw_ev)
                ev = blocks(raw_ev, spec["conditions"])
                if spec.get("model_presses"):
                    presses = press_events(raw_ev)
                    if len(presses):
                        ev = pd.concat([ev, presses], ignore_index=True)
                dm = make_first_level_design_matrix(frame_times, ev, hrf_model=HRF_MODEL, drift_model="cosine",
                                                    high_pass=high_pass(spec))
                summary = ev.groupby("trial_type").agg(n=("onset", "size"), mean_s=("duration", "mean"))
                desc = ", ".join(f"{c} {r.n}x{r.mean_s:.0f}s" for c, r in summary.iterrows())
                rank = np.linalg.matrix_rank(dm.to_numpy())
                worst = max(spec["contrasts"], key=lambda n: se_inflation(dm, spec["contrasts"][n]))
                print(f"{bold.name[:-12]:<55} {desc:<75} rank {rank}/{dm.shape[1]}  "
                      f"high-pass {1 / high_pass(spec):.0f} s: SE x{se_inflation(dm, spec['contrasts'][worst])} ({worst})")


def roi_masks(dseg, affine):
    """(left, right) boolean masks per ROI on the z-map grid, plus all language ROIs, the planning
    ROIs and ventral precentral."""
    rois = dict(LANGUAGE_ROIS, all=sum(LANGUAGE_ROIS.values(), []))
    rois.update(PLANNING_ROIS)
    masks = {name: (np.isin(dseg, [1000 + n for n in labels]), np.isin(dseg, [2000 + n for n in labels]))
             for name, labels in rois.items()}
    height = apply_affine(affine, np.indices(dseg.shape).reshape(3, -1).T)[:, 2].reshape(dseg.shape)
    ventral = []
    for hemi in (1000, 2000):
        gyrus = dseg == hemi + PRECENTRAL
        ventral.append(gyrus & (height < np.median(height[gyrus])))
    masks["ventral_precentral"] = tuple(ventral)
    return masks


def laterality(zmap, masks, brain):
    """LI = (L - R) / (L + R) over suprathreshold voxels in each ROI; peaks are within the brain mask."""
    out = {}
    for name, (left, right) in masks.items():
        left, right = left & brain, right & brain
        nl, nr = int((zmap[left] > Z_THRESHOLD).sum()), int((zmap[right] > Z_THRESHOLD).sum())
        out[f"LI_{name}"] = round((nl - nr) / (nl + nr), 2) if nl + nr >= 10 else np.nan
        for side, n, roi in (("L", nl, left), ("R", nr, right)):
            out[f"nvox_{side}_{name}"] = n
            out[f"peakz_{side}_{name}"] = round(float(zmap[roi].max()), 2) if roi.any() else np.nan
    return out


def dice(a, b):
    """Overlap of z > threshold between two z-map images; NaN if they are on different grids."""
    if a.shape != b.shape or not np.allclose(a.affine, b.affine, atol=1e-3):
        return np.nan
    a, b = a.get_fdata() > Z_THRESHOLD, b.get_fdata() > Z_THRESHOLD
    return round(2 * (a & b).sum() / (a.sum() + b.sum()), 2) if a.sum() + b.sum() else np.nan


def figure(zmap_img, t1w, path, title):
    from nilearn import plotting

    display = plotting.plot_stat_map(zmap_img, bg_img=t1w, threshold=Z_THRESHOLD, vmax=10,
                                     display_mode="z", cut_coords=8, title=title, black_bg=True)
    display.savefig(path, dpi=110)
    display.close()


def sagittal_slices(dseg_file):
    """Right-hemisphere sagittal positions (mm) across the precentral gyrus, lateral to medial,
    plus one near the midline for the supplementary motor area."""
    img = nib.load(dseg_file)
    data = np.asarray(img.dataobj)
    x_of = lambda label: apply_affine(img.affine, np.argwhere(data == label))[:, 0]
    left, right = x_of(1000 + PRECENTRAL), x_of(2000 + PRECENTRAL)
    outward = 1 if right.mean() > left.mean() else -1  # +1 when right is +x (RAS)
    lateral_end = np.percentile(right, 98 if outward > 0 else 2)
    medial_end = np.percentile(right, 40 if outward > 0 else 60)
    midline = (left.mean() + right.mean()) / 2
    sma = midline + 5 * outward
    return [round(float(x), 1) for x in np.linspace(lateral_end, medial_end, 6)] + [round(float(sma), 1)]


def sagittal_figure(zmap_img, t1w, precentral_img, cuts, path, title):
    import matplotlib.pyplot as plt
    from nilearn import plotting

    fig = plt.figure(figsize=(3.2 * len(cuts), 3.6), facecolor="black")
    display = plotting.plot_stat_map(zmap_img, bg_img=t1w, threshold=Z_THRESHOLD, vmax=10, figure=fig,
                                     display_mode="x", cut_coords=cuts, title=title, black_bg=True,
                                     annotate=True)
    display.add_contours(precentral_img, levels=[0.5], colors="cyan", linewidths=1.0)
    display.savefig(path, dpi=130)
    display.close()
    plt.close(fig)


# Fit smoothed and unsmoothed T1w-space GLMs for every task a subject completed
def fit_subject(sub):
    from nilearn.glm.first_level import FirstLevelModel
    from nilearn.image import resample_to_img
    from nilearn.masking import intersect_masks

    out = OUT / f"sub-{sub}"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    t1w = anat_file(sub, "desc-preproc_T1w.nii.gz")
    dseg_file = anat_file(sub, "desc-aparcaseg_dseg.nii.gz")
    rows, zmaps, grid_masks, qc = [], {}, {}, []
    estimates = out / "estimates"
    estimates.mkdir(exist_ok=True)
    if dseg_file is not None:
        from nilearn.image import math_img

        cuts = sagittal_slices(dseg_file)
        precentral_img = math_img(f"img == {2000 + PRECENTRAL}", img=str(dseg_file))

    for task, spec in TASKS.items():
        bolds = runs_for(sub, task)
        needed = contrast_conditions(spec)
        model_presses = spec.get("model_presses", False)
        kept = []
        for bold in bolds:
            missing = needed - set(task_events(bold, spec["conditions"], model_presses=model_presses)["trial_type"])
            if missing:
                print(f"sub-{sub} {task}: leaving out {bold.name} (no {', '.join(sorted(missing))} events)", flush=True)
            else:
                kept.append(bold)
        bolds = kept
        if not bolds:
            continue
        timings = [timing(b) for b in bolds]
        trs = {round(t, 3) for t, _ in timings}
        if len(trs) > 1:
            raise ValueError(f"sub-{sub} {task}: runs differ in TR {sorted(trs)}; fit them as separate tasks")
        # Intersect brain masks across runs on the first run's grid
        masks_raw = [nib.load(str(b).replace("desc-preproc_bold", "desc-brain_mask")) for b in bolds]
        ref_mask = masks_raw[0]
        masks_aligned = [m if m.shape == ref_mask.shape and np.allclose(m.affine, ref_mask.affine, atol=1e-3)
                         else resample_to_img(m, ref_mask, interpolation="nearest", force_resample=True, copy_header=True)
                         for m in masks_raw]
        mask = intersect_masks(masks_aligned, threshold=1)
        brain = np.asarray(mask.dataobj) > 0
        events, confounds, spikes = [], [], []
        for bold in bolds:
            events.append(task_events(bold, spec["conditions"], model_presses=model_presses))
            tsv = Path(str(bold).split("_space-")[0] + "_desc-confounds_timeseries.tsv")
            conf, n = confounds_for(tsv)
            confounds.append(conf)
            spikes.append(n)
            trials = events_for(bold)
            n_keys = len(press_events(trials)) if model_presses else 0
            src = trials.attrs.get("motor_source", "trial RT" if model_presses else "n/a")
            qc.append(dict(run=bold.name.split("_space-")[0], motor_source=src, presses=n_keys,
                           status="WARN" if model_presses and not n_keys else "OK",
                           spikes=n, start_time_s=round(np.prod(timing(bold)),4),
                           aCompCor=",".join(c for c in conf if c.startswith("a_comp_cor"))))

        # Build explicit per-run design matrices when runs have different slice-timing references
        t_r, slice_ref = timings[0]
        mixed_slice_ref = (max(sr for _, sr in timings) - min(sr for _, sr in timings)) > 0.01

        def model(smoothing=SMOOTHING_FWHM, sr=slice_ref):
            return FirstLevelModel(t_r=t_r, slice_time_ref=sr, hrf_model=HRF_MODEL,
                                   drift_model="cosine", high_pass=high_pass(spec), mask_img=mask,
                                   smoothing_fwhm=smoothing, noise_model=NOISE_MODEL, minimize_memory=True,
                                   n_jobs=1)

        def fit(smoothing=SMOOTHING_FWHM, per_run=True):
            if mixed_slice_ref:
                from nilearn.glm.first_level import make_first_level_design_matrix
                dms = [make_first_level_design_matrix(
                           tr * (np.arange(nib.load(b).shape[3]) + sr), e, hrf_model=HRF_MODEL,
                           drift_model="cosine", high_pass=high_pass(spec),
                           add_regs=c.to_numpy(), add_reg_names=list(c.columns))
                       for b, (tr, sr), e, c in zip(bolds, timings, events, confounds)]
                joint = model(smoothing).fit([str(b) for b in bolds], design_matrices=dms)
                runs = [model(smoothing, sr).fit(str(b), design_matrices=dm)
                        for b, (_, sr), dm in zip(bolds, timings, dms)] if per_run and len(bolds) > 1 else []
                return joint, runs
            joint = model(smoothing).fit([str(b) for b in bolds], events=events, confounds=confounds)
            runs = [model(smoothing).fit(str(b), events=e, confounds=c) for b, e, c in zip(bolds, events, confounds)
                    ] if per_run and len(bolds) > 1 else []
            return joint, runs

        glm, per_run = fit()
        unsmoothed, _ = fit(None, per_run=False)  # for the surface maps

        for name, expr in spec["contrasts"].items():
            z = glm.compute_contrast(expr, output_type="z_score")
            stem = f"sub-{sub}_task-{task}_contrast-{name}"
            per_run_name = re.compile(rf"{re.escape(stem)}(_(ses|acq|dir|rec|echo|run)-[a-zA-Z0-9]+)+_stat-z\.nii\.gz")
            for old in out.iterdir():  # from an earlier analysis with other runs
                if per_run_name.fullmatch(old.name):
                    old.unlink()
            z.to_filename(out / f"{stem}_stat-z.nii.gz")
            unsmoothed.compute_contrast(expr, output_type="z_score").to_filename(
                out / f"{stem}_desc-unsmoothed_stat-z.nii.gz")
            grid = (z.shape, z.affine.tobytes())
            if grid not in grid_masks and dseg_file is not None:
                dseg = np.asarray(resample_to_img(dseg_file, z, interpolation="nearest",
                                                  force_resample=True, copy_header=True).dataobj)
                grid_masks[grid] = roi_masks(dseg, z.affine)
            masks = grid_masks.get(grid)
            zdata = z.get_fdata()
            zmaps[(task, name)] = z
            row = {"subject": sub, "task": task, "contrast": name, "runs": len(bolds),
                   "fd_spikes": sum(spikes), "nvox_z>3.1": int((zdata > Z_THRESHOLD).sum()),
                   "peak_z": round(float(zdata.max()), 2),
                   "highpass_se_inflation": max(se_inflation(dm, expr) for dm in glm.design_matrices_)}
            if masks is not None:
                row.update(laterality(zdata, masks, brain))
            # Save per-run effect sizes and variances for downstream GLS and visit checks
            for label, m in zip(run_labels(bolds), per_run or [glm]):
                for kind in ("effect_size", "effect_variance"):
                    m.compute_contrast(expr, output_type=kind).to_filename(
                        estimates / f"{stem}_{label}_{kind}.nii.gz")
            if per_run:
                run_maps = [m.compute_contrast(expr, output_type="z_score") for m in per_run]
                for label, rz in zip(run_labels(bolds), run_maps):
                    rz.to_filename(out / f"{stem}_{label}_stat-z.nii.gz")
                pairs = [dice(a, b) for a, b in combinations(run_maps, 2)]
                row["run_dice"] = round(float(np.nanmean(pairs)), 2) if pairs else np.nan
            figure(z, str(t1w) if t1w else None, out / "figures" / f"{stem}.png",
                   f"sub-{sub} {task}: {name}")
            if dseg_file is not None:
                sagittal_figure(z, str(t1w) if t1w else None, precentral_img, cuts,
                                out / "figures" / f"{stem}_view-sagittal.png",
                                f"sub-{sub} {task}: {name} (right hemisphere; cyan = precentral gyrus)")
            rows.append(row)
        for name, expr in all_contrasts(spec).items():  # the other pairs of conditions: maps only
            if name not in spec["contrasts"]:
                stem = f"sub-{sub}_task-{task}_contrast-{name}"
                glm.compute_contrast(expr, output_type="z_score").to_filename(out / f"{stem}_stat-z.nii.gz")
                unsmoothed.compute_contrast(expr, output_type="z_score").to_filename(
                    out / f"{stem}_desc-unsmoothed_stat-z.nii.gz")
        print(f"sub-{sub} {task}: {len(bolds)} run(s) done", flush=True)

    pd.DataFrame(qc).to_csv(out / f"sub-{sub}_run_qc.tsv", sep="\t", index=False)
    summary = pd.DataFrame(rows)
    overlap = []
    available = [k for k in LANGUAGE_CONTRASTS if k in zmaps]
    for a, b in combinations(available, 2):
        overlap.append({"subject": sub, "map_a": f"{a[0]}:{a[1]}", "map_b": f"{b[0]}:{b[1]}",
                        "dice": dice(zmaps[a], zmaps[b])})
    summary.to_csv(out / f"sub-{sub}_summary.tsv", sep="\t", index=False)
    pd.DataFrame(overlap).to_csv(out / f"sub-{sub}_task-overlap.tsv", sep="\t", index=False)
    return summary, pd.DataFrame(overlap)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-design", action="store_true")
    parser.add_argument("subjects", nargs="*")
    args = parser.parse_args()
    subjects = [s.removeprefix("sub-") for s in args.subjects] or sorted(p.name[4:] for p in (ROOT / "rawdata").glob("sub-*") if p.is_dir())
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)

    if args.check_design:
        check_design(subjects)
        return

    from concurrent.futures import ProcessPoolExecutor

    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=len(subjects)) as pool:
        list(pool.map(fit_subject, subjects))
    # Group tables cover every subject analysed so far, not only this invocation's.
    for name, pattern in [("summary.tsv", "sub-*/sub-*_summary.tsv"), ("task_overlap.tsv", "sub-*/sub-*_task-overlap.tsv")]:
        tables = [pd.read_csv(f, sep="\t") for f in sorted(OUT.glob(pattern)) if f.stat().st_size > 3]
        if tables:
            pd.concat(tables).to_csv(OUT / name, sep="\t", index=False)
    print(f"done: {OUT / 'summary.tsv'}")


if __name__ == "__main__":
    sys.exit(main())
