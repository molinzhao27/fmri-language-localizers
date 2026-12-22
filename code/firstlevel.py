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

import lesion_seg
import motor_events
import nibabel as nib
import numpy as np
import pandas as pd
import shift_events
from nibabel.affines import apply_affine

ROOT = Path(os.environ.get("PROJECT") or Path(__file__).resolve().parent.parent)
FMRIPREP = ROOT / "derivatives" / "fmriprep"
EVENTS = ROOT / "derivatives" / "events"
OUT = ROOT / "derivatives" / "firstlevel"
_DEFAULT_FMRIPREP = FMRIPREP
_DEFAULT_OUT = OUT

SMOOTHING_FWHM = 5.0
HIGH_PASS_S = 128  # default cutoff period; a task can set its own ("high_pass_s") to suit its block timing
HRF_MODEL = "spm + derivative"  # temporal derivative absorbs small (~1-2 s) HRF latency shifts across regions/patients
NOISE_MODEL = "ar1"
FD_SPIKE_MM = 0.9
MAX_CENSORED_PCT = 30.0
Z_THRESHOLD = 3.1  # nominal one-sided Gaussian display threshold, empirically uncalibrated
MAX_VARIANCE_RATIO = 3.0  # adding a run with over 3x the variance makes an equal-weight mean of two runs worse
FULL_LENGTH = 0.9  # a condition scanned for at least this share of its usual time counts as complete


def derivatives_dir():
    """Active derivatives root (tracks patched OUT / FMRIPREP / ROOT in tests)."""
    if OUT != _DEFAULT_OUT:
        return OUT.parent
    if FMRIPREP != _DEFAULT_FMRIPREP:
        return FMRIPREP.parent
    return ROOT / "derivatives"

# Fixation and rest are not listed: they stay unmodelled and form the implicit baseline.
# The ALM tasks have no rest. Their control blocks fill half the run, so they are a condition of their
# own: left unmodelled, the drift and nuisance terms absorb them unevenly and part of any response
# common to both kinds of block ends up in language > control.
# "contrasts" are the named maps that get a row in the summary table, figures and per-run maps.
# "labels" names the conditions that can be compared and "baseline" what they are compared with (key,
# name). pairs() lists every pair of them, and each pair's z-map is written for the 3D viewer.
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
        "conditions": {"language": ["language_match", "language_mismatch"],
                       "control": ["control_match", "control_mismatch"]},
        "contrasts": {"language_gt_control": "language - control"},
        "labels": {"language": "language blocks"},
        "baseline": ("control", "control blocks"),
        "model_presses": True,
    },
    "almrhymevisual": {
        "title": "ALM rhyme",
        "conditions": {"language": ["language_match", "language_mismatch"],
                       "control": ["control_match", "control_mismatch"]},
        "contrasts": {"language_gt_control": "language - control"},
        "labels": {"language": "language blocks"},
        "baseline": ("control", "control blocks"),
        "model_presses": True,
    },
    "almsentencecompletion": {
        "title": "ALM sentence completion",
        "conditions": {"task": ["task"], "control": ["control"]},
        "contrasts": {"task_gt_control": "task - control"},
        "labels": {"task": "sentence completion blocks"},
        "baseline": ("control", "control blocks"),
    },
    "almwordgeneration": {
        "title": "ALM word generation",
        "conditions": {"task": ["task"], "control": ["control"]},
        "contrasts": {"task_gt_control": "task - control"},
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
    ev = events.assign(cond=events["trial_type"].map(label)).sort_values("onset").reset_index(drop=True)
    ev = ev.assign(end=ev["onset"] + ev["duration"])
    gap = (ev["onset"] - ev["end"].shift()) > 2.0
    ev = ev.assign(block=((ev["cond"] != ev["cond"].shift()) | gap).cumsum()).dropna(subset=["cond"])
    out = ev.groupby("block").agg(onset=("onset", "first"), end=("end", "last"), trial_type=("cond", "first"))
    return out.assign(duration=out["end"] - out["onset"])[["onset", "duration", "trial_type"]].reset_index(drop=True)


def instruction_screens(events):
    """Give the instruction screen shown before each block its own "instruction" event.

    ProdLoc shows a block's instruction right after the last trial of the block before it, or after
    a fixation period, and logs no row for it. The converter sets each row's duration to the gap
    to the next row, so the screen is the tail of the row before the block: a last trial that is
    longer than the run's other trials, or the end of a fixation row."""
    attrs = dict(events.attrs)
    ev = events.sort_values("onset", kind="mergesort").reset_index(drop=True)
    fix = ev["trial_type"].isin(["fix", "fixation"])
    if not (~fix).any():
        ev.attrs.update(attrs)
        return ev
    following = ev["trial_type"].shift(-1)
    before_block = following.notna() & (following != ev["trial_type"]) & ~following.isin(["fix", "fixation"])
    modes = (
        ev.loc[~fix]
        .groupby("trial_type")["duration"]
        .transform(lambda s: float(s.round(1).mode().iloc[0]) if not s.dropna().empty else np.nan)
    )
    trial = pd.Series(np.nan, index=ev.index, dtype=float)
    trial.loc[~fix] = modes
    extra = ev["duration"] - trial
    after_trial = before_block & ~fix & extra.notna() & (extra > 0.5)
    screens = []
    if after_trial.any():
        screens.append(pd.DataFrame({
            "onset": ev.loc[after_trial, "onset"] + trial[after_trial],
            "duration": extra[after_trial],
            "trial_type": "instruction",
        }))
        ev.loc[after_trial, "duration"] = trial[after_trial]
    after_fix = before_block & fix
    if after_fix.any():
        screen = float(extra[after_trial].round(1).mode().iloc[0]) if after_trial.any() else 2.0
        fix_dur = ev.loc[after_fix, "duration"]
        clamped = np.minimum(screen, np.maximum(fix_dur, 0.0))
        keep_fix = clamped > 0
        if keep_fix.any():
            idx = fix_dur.index[keep_fix]
            c_dur = clamped.loc[idx]
            ev.loc[idx, "duration"] = ev.loc[idx, "duration"] - c_dur
            screens.append(pd.DataFrame({
                "onset": ev.loc[idx, "onset"] + ev.loc[idx, "duration"],
                "duration": c_dur,
                "trial_type": "instruction",
            }))
    out = pd.concat([ev, *screens], ignore_index=True).sort_values("onset", kind="mergesort").reset_index(drop=True) if screens else ev
    out.attrs.update(attrs)
    return out


def press_events(events):
    return motor_events.design_events(events)


def _task_events_from_raw(ev, conditions, model_presses=False):
    if "instruction" in conditions:
        ev = instruction_screens(ev)
    out = blocks(ev, conditions)
    if model_presses:
        presses = press_events(ev)
        if len(presses):
            out = pd.concat([out, presses], ignore_index=True)
    return out


def task_events(bold, conditions, model_presses=False):
    return _task_events_from_raw(events_for(bold), conditions, model_presses=model_presses)


def acompcor_columns(tsv, conf, n=5):
    """First `n` retained aCompCor columns from fMRIPrep's combined WM+CSF mask.

    Falls back to a_comp_cor_00.. only when no JSON sidecar exists.
    """
    sidecar = Path(tsv).with_suffix(".json")
    if sidecar.exists():
        meta = json.loads(sidecar.read_text())
        combined = [
            k for k in meta
            if re.fullmatch(r"a_comp_cor_\d+", k)
            and k in conf
            and isinstance(meta[k], dict)
            and meta[k].get("Mask") == "combined"
            and meta[k].get("Retained", True)
        ]
        return sorted(combined, key=lambda k: int(k.rsplit("_", 1)[1]))[:n]
    return [f"a_comp_cor_{i:02d}" for i in range(n) if f"a_comp_cor_{i:02d}" in conf]


def steady_state_mask(conf, n_frames=None):
    """Boolean mask of steady-state frames (excluding non_steady_state_outlier* columns)."""
    n = len(conf) if n_frames is None else int(n_frames)
    if len(conf) != n:
        raise ValueError(f"Confounds length {len(conf)} does not match {n} BOLD frames")
    nss = [c for c in conf.columns if c.startswith("non_steady_state_outlier")]
    if not nss:
        return np.ones(n, dtype=bool)
    steady = ~(conf[nss].fillna(0).to_numpy(dtype=float) != 0).any(axis=1)
    if not steady.any():
        raise ValueError("All frames are marked as non-steady-state outliers")
    return steady


# Build nuisance regressors: motion, aCompCor, non-steady-state, and FD spike sticks
def confounds_for(tsv):
    tsv = Path(tsv)
    conf = pd.read_csv(tsv, sep="\t")
    motion = [c for c in CONFOUNDS if not c.startswith("a_comp_cor_") and c in conf]
    keep = conf[motion + acompcor_columns(tsv, conf)].fillna(0)
    outliers = [c for c in conf if c.startswith("non_steady_state_outlier")]
    fd = conf["framewise_displacement"].fillna(0).to_numpy()
    covered = (conf[outliers].fillna(0).to_numpy(dtype=float) != 0).any(axis=1) if outliers else np.zeros(len(fd), bool)
    spikes = pd.DataFrame({f"fd_spike_{i:03d}": (np.arange(len(fd)) == i).astype(float)
                           for i in np.flatnonzero((fd > FD_SPIKE_MM) & ~covered)})
    return pd.concat([keep, conf[outliers], spikes], axis=1), int((fd > FD_SPIKE_MM).sum())


def runs_for(sub, task):
    # Any session/acq/run entities (BIDS lets a single run omit run-).
    return sorted(FMRIPREP.glob(f"sub-{sub}/**/func/sub-{sub}_*task-{task}_*space-T1w_desc-preproc_bold.nii.gz"))


def scanned_seconds(blks, scan_end):
    """Seconds of each condition inside the scan (events keep their planned duration past its end)."""
    end = np.minimum(blks["onset"] + blks["duration"], scan_end)
    return (end - blks["onset"].clip(lower=0)).clip(lower=0).groupby(blks["trial_type"]).sum()


def run_coverage(blks, spec, frame_times, scan_end):
    """What a run can say about the task's contrasts: (design variance per named contrast, seconds
    scanned per contrast condition, reasons it can't be used).

    The variance c(X'X)^-1 c' comes from the task design and drift alone, so head motion and button
    presses never decide which runs count."""
    from nilearn.glm import expression_to_contrast_vector
    from nilearn.glm.first_level import make_first_level_design_matrix

    needed = sorted(contrast_conditions(spec))
    scanned = scanned_seconds(blks, scan_end).reindex(needed, fill_value=0.0)
    missing = [c for c in needed if not scanned[c] > 0]
    if missing:
        return {}, scanned, [f"no {c} blocks scanned" for c in missing]
    dm = make_first_level_design_matrix(frame_times, blks, hrf_model=HRF_MODEL, drift_model="cosine",
                                        high_pass=high_pass(spec))
    x, cols = dm.to_numpy(), list(dm.columns)
    pinv = np.linalg.pinv(x)
    row_space = pinv @ x  # a condition whose unit vector is not in it can't be estimated
    lost = [c for c in needed if not np.allclose(row_space[cols.index(c)], np.eye(len(cols))[cols.index(c)], atol=1e-6)]
    if lost:
        return {}, scanned, [f"{c} can't be estimated (only {scanned[c]:.1f} s scanned)" for c in lost]
    if np.linalg.matrix_rank(x) < len(cols):
        return {}, scanned, ["rank-deficient task design"]
    variances = {name: float(((expression_to_contrast_vector(expr, cols) @ pinv) ** 2).sum())
                 for name, expr in spec["contrasts"].items()}
    return variances, scanned, []


def select_runs(coverage):
    """Choose the runs of a task to pool from {run: run_coverage(...)}, as (kept, [(run, reasons)]).

    Runs are averaged with equal weights, so a run that stopped early can make the pooled estimate
    worse than leaving it out: with two runs that happens above 3 times the better run's variance.
    Block order alone can change ProdLoc's design variance by more than that, so the limit applies
    only to runs that scanned less of a condition than the others; full-length runs always stay."""
    dropped = {run: reasons for run, (_, _, reasons) in coverage.items() if reasons}
    kept = [run for run in coverage if run not in dropped]
    if kept:
        longest = pd.concat([coverage[run][1] for run in kept], axis=1).max(axis=1)
        short = [run for run in kept if (coverage[run][1] < FULL_LENGTH * longest).any()]
    while len(kept) > 1:  # drop the worst run first: the best run is then found among the rest
        best = {name: min(coverage[run][0][name] for run in kept) for name in coverage[kept[0]][0]}
        ratios = {run: max((coverage[run][0][name] / best[name], name) for name in best)
                  for run in kept if run in short}
        worst = max(ratios, key=ratios.get, default=None)
        if worst is None or ratios[worst][0] <= MAX_VARIANCE_RATIO:
            break
        ratio, name = ratios[worst]
        dropped[worst] = [f"cut short: design variance of {name} is {ratio:.1f}x the best run's "
                          f"(limit {MAX_VARIANCE_RATIO:g}x)"]
        kept.remove(worst)
    return kept, [(run, dropped[run]) for run in coverage if run in dropped]


def short_conditions(blks, scanned):
    """Contrast conditions with less than one full block scanned, as "name (seconds)"."""
    task_blocks = blks[blks["trial_type"].isin(scanned.index)].sort_values("onset")
    # Only the last block can be cut (its later trials are missing), so the others give the usual length.
    whole = task_blocks["duration"].iloc[:-1] if len(task_blocks) > 1 else task_blocks["duration"]
    usual = float(whole.median())
    return [f"{c} ({scanned[c]:.1f} of {usual:.0f} s)" for c in scanned.index if scanned[c] < FULL_LENGTH * usual]


def design_matrix(events, spec, conf, tr, slice_ref, n_vols):
    """The full AR(1) design of one run: task, drift and confounds."""
    from nilearn.glm.first_level import make_first_level_design_matrix

    return make_first_level_design_matrix(tr * (np.arange(n_vols) + slice_ref), events, hrf_model=HRF_MODEL,
                                          drift_model="cosine", high_pass=high_pass(spec),
                                          add_regs=conf.to_numpy(), add_reg_names=list(conf.columns))


def filter_usable_runs(sub, task, cache=None):
    """Split a subject's runs for `task` into (kept_bolds, [(bold, reasons)]): the one rule for which
    runs every analysis uses. A run is left out when a contrast condition was not scanned or can't be
    estimated, or when it was cut so short that pooling it would hurt (see select_runs). Head motion
    decides only where nothing can be fitted: a few frames of a condition, all of them censored.

    If `cache` (a dict) is provided, it maps each `bold` to `(raw_events, task_events_df)` to avoid
    re-reading events downstream.
    """
    spec = TASKS[task]
    coverage, blks = {}, {}
    for bold in runs_for(sub, task):
        raw_ev = events_for(bold)
        blks[bold] = _task_events_from_raw(raw_ev, spec["conditions"])
        events = _task_events_from_raw(raw_ev, spec["conditions"], spec.get("model_presses", False))
        if cache is not None:
            cache[bold] = (raw_ev, events)
        tr, slice_ref = timing(bold)
        n_vols = nib.load(bold).shape[3]
        variances, scanned, reasons = run_coverage(blks[bold], spec, tr * (np.arange(n_vols) + slice_ref), n_vols * tr)
        if not reasons and short_conditions(blks[bold], scanned):
            conf = confounds_for(str(bold).split("_space-")[0] + "_desc-confounds_timeseries.tsv")[0]
            x = design_matrix(events, spec, conf, tr, slice_ref, n_vols)
            rank = int(np.linalg.matrix_rank(x.to_numpy()))
            if rank < x.shape[1] or rank >= n_vols:
                reasons = [f"too short to tell the task from its confounds ({n_vols} volumes, {x.shape[1]} regressors, "
                           f"rank {rank})"]
        coverage[bold] = variances, scanned, reasons
    kept, dropped = select_runs(coverage)
    for bold in kept:
        short = short_conditions(blks[bold], coverage[bold][1])
        if short:
            warnings.warn(f"{bold.name}: less than one full block scanned of {', '.join(short)}; "
                          "its maps are close to uninformative", UserWarning, stacklevel=2)
    return kept, dropped


def usable_runs(sub, task):
    """The runs of `task` that every analysis uses (see filter_usable_runs)."""
    return filter_usable_runs(sub, task)[0]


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
    direction; the others are named a_gt_b. The map for b > a is the same map with the sign flipped.
    Against a baseline that is modelled (ALM control blocks) the expression is a - b, else just a."""
    base = spec["baseline"][0]
    named = {expr.replace(" ", ""): name for name, expr in spec["contrasts"].items()}
    out = []
    for a, b in combinations([*spec["labels"], base], 2):  # the baseline comes last, so it is always b
        if b == base and base not in spec["conditions"]:
            out.append((a, b, named.get(a, f"{a}_gt_{b}"), a))
        elif f"{b}-{a}" in named:
            out.append((b, a, named[f"{b}-{a}"], f"{b} - {a}"))
        else:
            out.append((a, b, named.get(f"{a}-{b}", f"{a}_gt_{b}"), f"{a} - {b}"))
    return out


def all_contrasts(spec):
    """The task's named contrasts plus one for every pair of conditions (see pairs)."""
    return {**spec["contrasts"], **{name: expr for _, _, name, expr in pairs(spec)}}


def block_conditions(spec):
    """The conditions whose blocks are compared with each other: those in "labels" and, where it is
    modelled, the baseline. Whatever else a task models (instructions, cues) is nuisance."""
    return {k: spec["conditions"][k] for k in [*spec["labels"], spec["baseline"][0]] if k in spec["conditions"]}


def nuisance_conditions(spec):
    return {k: v for k, v in spec["conditions"].items() if k not in block_conditions(spec)}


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
    meta = json.loads(Path(bold).with_suffix("").with_suffix(".json").read_text())
    tr = float(meta["RepetitionTime"])
    if not meta.get("SliceTimingCorrected"):
        warnings.warn(
            f"{Path(bold).name}: SliceTimingCorrected is missing or False; defaulting slice_time_ref to 0.5",
            UserWarning,
            stacklevel=2,
        )
        return tr, 0.5
    start = meta.get("StartTime")
    if start is None:
        warnings.warn(
            f"{Path(bold).name}: StartTime is missing or null; defaulting slice_time_ref to 0.5",
            UserWarning,
            stacklevel=2,
        )
        return tr, 0.5
    return tr, float(start) / tr


def anat_file(sub, suffix):
    hits = sorted(p for p in FMRIPREP.glob(f"sub-{sub}/**/anat/sub-{sub}*{suffix}") if "space-" not in p.name)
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
            designs, coverage = {}, {}
            for bold in sorted(raw.glob(f"sub-{sub}/**/func/sub-{sub}_*task-{task}_*bold.nii.gz")):
                img = nib.load(bold)
                meta = shift_events.bids_metadata(bold, raw)
                tr = float(meta["RepetitionTime"]) if meta.get("RepetitionTime") is not None else float(img.header.get_zooms()[3])
                slice_timing = meta.get("SliceTiming")
                if slice_timing:
                    slice_ref = 0.5 * (float(min(slice_timing)) + float(max(slice_timing))) / tr
                else:
                    slice_ref = 0.5
                frame_times = (np.arange(img.shape[3]) + slice_ref) * tr
                rel = bold.parent.relative_to(raw)
                raw_ev = pd.read_csv(EVENTS / rel / bold.name.replace("_bold.nii.gz", "_events.tsv"), sep="\t")
                raw_ev = motor_events.attach(raw_ev, raw / rel / bold.name.replace("_bold.nii.gz", "_events.tsv"))
                designs[bold] = (frame_times, _task_events_from_raw(raw_ev, spec["conditions"], spec.get("model_presses", False)))
                coverage[bold] = run_coverage(_task_events_from_raw(raw_ev, spec["conditions"]), spec, frame_times,
                                              img.shape[3] * tr)
            left_out = dict(select_runs(coverage)[1])
            for bold, (frame_times, ev) in designs.items():
                summary = ev.groupby("trial_type").agg(n=("onset", "size"), mean_s=("duration", "mean"))
                desc = ", ".join(f"{c} {r.n}x{r.mean_s:.0f}s" for c, r in summary.iterrows())
                head = f"{bold.name[:-12]:<55} {desc:<75} "
                note = f"  LEFT OUT: {'; '.join(left_out[bold])}" if bold in left_out else ""
                if coverage[bold][2]:  # no design to describe: a contrast condition is missing
                    print(head + note.strip())
                    continue
                dm = make_first_level_design_matrix(frame_times, ev, hrf_model=HRF_MODEL, drift_model="cosine",
                                                    high_pass=high_pass(spec))
                rank = np.linalg.matrix_rank(dm.to_numpy())
                worst = max(spec["contrasts"], key=lambda n: se_inflation(dm, spec["contrasts"][n]))
                print(f"{head}rank {rank}/{dm.shape[1]}  high-pass {1 / high_pass(spec):.0f} s: "
                      f"SE x{se_inflation(dm, spec['contrasts'][worst])} ({worst}){note}")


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
        ventral.append(gyrus & (height < np.median(height[gyrus])) if gyrus.any() else np.zeros_like(gyrus))
    masks["ventral_precentral"] = tuple(ventral)
    return masks


def laterality(zmap, masks, brain, lesion=None):
    """LI = (L - R) / (L + R) over suprathreshold voxels in each ROI; peaks are within the brain mask.

    When `lesion` is provided, excludes lesion voxels from activation metrics and adds
    `lesion_pct_L_*` / `lesion_pct_R_*` overlap columns per ROI.
    """
    out = {}
    for name, (left, right) in masks.items():
        left_b, right_b = left & brain, right & brain
        if lesion is not None:
            left_ok, right_ok = left_b & ~lesion, right_b & ~lesion
        else:
            left_ok, right_ok = left_b, right_b
        nl, nr = int((zmap[left_ok] > Z_THRESHOLD).sum()), int((zmap[right_ok] > Z_THRESHOLD).sum())
        out[f"LI_{name}"] = round((nl - nr) / (nl + nr), 2) if nl + nr >= 10 else np.nan
        for side, n, roi, roi_b in (("L", nl, left_ok, left_b), ("R", nr, right_ok, right_b)):
            out[f"nvox_{side}_{name}"] = n
            out[f"peakz_{side}_{name}"] = round(float(zmap[roi].max()), 2) if roi.any() else np.nan
            if lesion is not None:
                pct = lesion_seg.lesion_overlap_pct(roi_b, lesion)
                out[f"lesion_pct_{side}_{name}"] = round(pct, 1) if np.isfinite(pct) else np.nan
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

    def x_of(label):
        pts = np.argwhere(data == label)
        return apply_affine(img.affine, pts)[:, 0] if len(pts) else np.array([], dtype=float)

    left, right = x_of(1000 + PRECENTRAL), x_of(2000 + PRECENTRAL)
    if not len(right):
        return []
    if len(left):
        outward = 1 if right.mean() > left.mean() else -1  # +1 when right is +x (RAS)
        midline = (left.mean() + right.mean()) / 2
    else:
        outward = 1 if right.mean() >= 0 else -1
        midline = 0.0
    lateral_end = np.percentile(right, 98 if outward > 0 else 2)
    medial_end = np.percentile(right, 40 if outward > 0 else 60)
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


def _write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def write_dataset_description(out_root=None):
    out_root = Path(OUT if out_root is None else out_root)
    _write_json_atomic(out_root / "dataset_description.json", {
        "Name": "Native-space first-level task GLMs",
        "BIDSVersion": "1.9.0",
        "DatasetType": "derivative",
        "GeneratedBy": [{
            "Name": "code/firstlevel.py",
            "Description": (
                f"Single-subject native T1w-space task GLMs ({HRF_MODEL}, {NOISE_MODEL}, "
                f"{SMOOTHING_FWHM:g} mm FWHM smoothed and unsmoothed)"
            ),
        }],
        "SourceDatasets": [{"URL": "bids::derivatives/fmriprep"}, {"URL": "bids::derivatives/events"}],
    })


def load_bold_lesion_mask(sub, ref_mask):
    """Resample the subject's active volumetric lesion mask to `ref_mask`'s grid, or None if absent."""
    from nilearn.image import resample_to_img

    deriv = derivatives_dir()
    active = lesion_seg.active_lesion_mask(deriv, sub)
    if active is None:
        return None
    lesion_img = nib.load(active.path)
    lesion_seg.assert_binary_mask(lesion_img.dataobj, str(active.path))
    affine = np.asarray(lesion_img.affine, float)
    try:
        rev = lesion_seg.metrics_path(deriv, sub, "reviewed")
        auto = lesion_seg.metrics_path(deriv, sub, "nnunet")
        prov = json.loads(rev.read_text()) if (active.source == "reviewed" and rev.is_file()) else (
            json.loads(auto.read_text()) if auto.is_file() else {}
        )
        t1w = (
            lesion_seg.resolve(prov["input_t1w"])
            if prov.get("input_t1w")
            else lesion_seg.default_t1w(sub, ROOT / "rawdata")
        )
        xfm = lesion_seg.find_orig_to_t1w_xfm(deriv, sub, t1w)
        if xfm is not None:
            affine = np.linalg.inv(lesion_seg.itk_affine_ras(xfm)) @ affine
    except FileNotFoundError:
        pass
    lesion_t1w = nib.Nifti1Image((np.asarray(lesion_img.dataobj) > 0).astype(np.uint8), affine)
    if lesion_t1w.shape == ref_mask.shape and np.allclose(lesion_t1w.affine, ref_mask.affine, atol=1e-3):
        return np.asarray(lesion_t1w.dataobj) > 0
    resampled = resample_to_img(
        lesion_t1w, ref_mask, interpolation="nearest", force_resample=True, copy_header=True
    )
    return np.asarray(resampled.dataobj) > 0


def _smooth_excluding_lesion(bold_path, lesion_mask, fwhm, ref_mask):
    """Normalized 3D Gaussian smoothing excluding lesion voxels to prevent cavity bleed."""
    from nilearn.image import resample_to_img
    from scipy.ndimage import gaussian_filter

    img = nib.load(bold_path)
    if img.shape[:3] != ref_mask.shape or not np.allclose(img.affine, ref_mask.affine, atol=1e-3):
        img = resample_to_img(img, ref_mask, force_resample=True, copy_header=True)
    data = np.array(img.get_fdata(dtype=np.float32), copy=True)
    keep = ~lesion_mask
    zooms = np.sqrt((img.affine[:3, :3] ** 2).sum(0))
    sigma = np.asarray(fwhm, dtype=float) / (np.sqrt(8.0 * np.log(2.0)) * zooms)
    weight = gaussian_filter(keep.astype(np.float32), sigma=sigma, mode="constant", cval=0.0)
    inv_w = np.where(keep & (weight > 1e-6), 1.0 / np.maximum(weight, 1e-6), 0.0).astype(np.float32)
    for t in range(data.shape[3]):
        vol = data[..., t]
        vol[lesion_mask] = 0.0
        data[..., t] = gaussian_filter(vol, sigma=sigma, mode="constant", cval=0.0) * inv_w
    return nib.Nifti1Image(data, img.affine, img.header)


def has_signal(series):
    """Sites (columns) of a time x site array whose signal varies. A constant series leaves only
    rounding error as residual noise, so its t and z values are meaningless."""
    high, low = np.max(series, axis=0).astype(np.float64), np.min(series, axis=0).astype(np.float64)
    with np.errstate(invalid="ignore"):  # NaN and inf carry over to high and low
        return np.isfinite(high) & np.isfinite(low) & (high - low > 1e-6 * np.maximum(np.abs(high), np.abs(low)))


def select_sites(con, keep):
    """A nilearn Contrast restricted to the sites in the boolean mask `keep`."""
    return con.__class__(effect=con.effect[..., keep], variance=con.variance[..., keep], dim=con.dim,
                         dof=con.dof, stat_type=con.stat_type)


class _VolumeGLM:
    """Single-pass multi-run native-space GLM exposing fixed-effects and per-run contrasts, for the
    voxels with signal in every run (masker_). All other voxels are 0 in every map."""

    def __init__(self, masker, labels, results, design_matrices, keep):
        self.masker_ = masker
        self.labels_ = labels
        self.results_ = results
        self.design_matrices_ = design_matrices
        self.keep_ = keep  # per run: which of its fitted voxels have signal in all runs

    def run_contrast(self, run_idx, expr):
        from nilearn.glm.contrasts import compute_contrast, expression_to_contrast_vector

        cvec = expression_to_contrast_vector(expr, self.design_matrices_[run_idx].columns.tolist())
        return select_sites(compute_contrast(self.labels_[run_idx], self.results_[run_idx], cvec), self.keep_[run_idx])

    def compute_contrast(self, expr, output_type="z_score"):
        con = self.run_contrast(0, expr)
        for i in range(1, len(self.labels_)):
            con = con + self.run_contrast(i, expr)
        con = con * (1.0 / len(self.labels_))  # fixed effects: equal-weight mean of the runs
        img = self.masker_.inverse_transform(getattr(con, output_type)())
        img.header["descrip"] = f"{output_type} of contrast {expr}"
        return img


def fit_volume_glm(bolds, design_matrices, mask_img, smoothing_fwhm, lesion_mask=None, steady_masks=None):
    """Fit each run once with steady-state mean scaling and optional lesion-aware smoothing. Voxels
    whose signal is constant over the steady-state frames of any run are left out (0 in the maps)."""
    from nilearn.glm.first_level import run_glm
    from nilearn.glm.regression import SimpleRegressionResults
    from nilearn.maskers import NiftiMasker

    use_lesion_smooth = lesion_mask is not None and lesion_mask.any() and smoothing_fwhm is not None
    masker = NiftiMasker(mask_img=mask_img, smoothing_fwhm=None if use_lesion_smooth else smoothing_fwhm).fit()
    labels_list, results_list, signal = [], [], []
    if steady_masks is None:
        steady_masks = [None] * len(bolds)
    for bold, dm, steady in zip(bolds, design_matrices, steady_masks):
        src = _smooth_excluding_lesion(bold, lesion_mask, smoothing_fwhm, mask_img) if use_lesion_smooth else str(bold)
        Y = masker.transform(src)
        del src
        if Y.shape[0] != len(dm):
            raise ValueError(f"BOLD frames ({Y.shape[0]}) != design rows ({len(dm)}) for {bold.name}")
        ref_y = Y[steady] if steady is not None else Y
        signal.append(has_signal(ref_y))
        if not signal[-1].any():
            raise ValueError(f"No voxels with signal in {bold.name}")
        mean = np.maximum(ref_y.mean(axis=0), 1.0)
        Y = 100.0 * (Y / mean - 1.0)[:, signal[-1]]
        labels, results = run_glm(Y, dm.to_numpy(), noise_model=NOISE_MODEL, random_state=0)
        labels_list.append(labels)
        results_list.append({k: SimpleRegressionResults(v) for k, v in results.items()})
        del Y
    common = np.logical_and.reduce(signal)
    if not common.any():
        raise ValueError("No voxels with signal in every run")
    if not common.all():
        masker = NiftiMasker(mask_img=masker.inverse_transform(common.astype(np.uint8))).fit()
    return _VolumeGLM(masker, labels_list, results_list, design_matrices, [common[s] for s in signal])


# One row per preprocessed task run, used or not. "n/a" marks what only a fit can tell.
RUN_QC_COLUMNS = ["run", "used", "exclusion_reason", "motor_source", "presses", "status", "spikes",
                  "censored_pct", "residual_df", "start_time_s", "aCompCor"]


def motor_qc(trials, model_presses):
    return {"motor_source": trials.attrs.get("motor_source", "trial RT" if model_presses else "n/a"),
            "presses": len(press_events(trials)) if model_presses else 0}


def censored_percent(conf):
    """Share of frames with their own regressor (start-up or head-motion spike), in percent."""
    cols = [c for c in conf.columns if c.startswith(("non_steady_state_outlier", "fd_spike_"))]
    return round(100.0 * float((conf[cols].fillna(0).to_numpy(dtype=float) != 0).any(axis=1).mean()), 1) if cols else 0.0


def excluded_run_qc(bold, reasons, trials, model_presses):
    """The run_qc row of a run that was left out."""
    conf, n_spikes = confounds_for(str(bold).split("_space-")[0] + "_desc-confounds_timeseries.tsv")
    tr, slice_ref = timing(bold)
    return dict(run=bold.name.split("_space-")[0], used="no", exclusion_reason="; ".join(reasons),
                **motor_qc(trials, model_presses), status="EXCLUDED", spikes=n_spikes,
                censored_pct=censored_percent(conf), residual_df="n/a", start_time_s=round(tr * slice_ref, 4),
                aCompCor="n/a")


# Fit smoothed and unsmoothed T1w-space GLMs for every task a subject completed
def fit_subject(sub):
    from nilearn.image import resample_to_img
    from nilearn.masking import intersect_masks

    write_dataset_description(OUT)
    out = OUT / f"sub-{sub}"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    t1w = anat_file(sub, "desc-preproc_T1w.nii.gz")
    dseg_file = anat_file(sub, "desc-aparcaseg_dseg.nii.gz")
    rows, zmaps, grid_masks, qc, dof_records = [], {}, {}, [], {}
    estimates = out / "estimates"
    estimates.mkdir(exist_ok=True)
    cuts, precentral_img = [], None
    if dseg_file is not None:
        cuts = sagittal_slices(dseg_file)
        if cuts:
            from nilearn.image import math_img

            precentral_img = math_img(f"img == {2000 + PRECENTRAL}", img=str(dseg_file))

    for task, spec in TASKS.items():
        model_presses = spec.get("model_presses", False)
        run_cache = {}
        bolds, dropped = filter_usable_runs(sub, task, cache=run_cache)
        for bold, reasons in dropped:
            print(f"WARNING: sub-{sub} {task}: leaving out {bold.name} ({'; '.join(reasons)})", file=sys.stderr, flush=True)
            qc.append(excluded_run_qc(bold, reasons, run_cache[bold][0], model_presses))
        if not bolds:
            if dropped:
                print(f"WARNING: sub-{sub} {task}: NO USABLE RUN out of {len(dropped)}; the task has no maps",
                      file=sys.stderr, flush=True)
                stale = sorted(out.glob(f"sub-{sub}_task-{task}_contrast-*_stat-z.*"))
                if stale:
                    print(f"WARNING: {len(stale)} maps of {task} from an earlier analysis are still in {out}; "
                          "delete them or re-run process_subject.sh", file=sys.stderr, flush=True)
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
        lesion_bold = load_bold_lesion_mask(sub, ref_mask)
        if lesion_bold is not None:
            fit_brain = brain & ~lesion_bold
            if not fit_brain.any():
                raise ValueError(f"sub-{sub} {task}: no non-lesion brain voxels available")
            glm_mask = nib.Nifti1Image(fit_brain.astype(np.uint8), mask.affine, mask.header)
        else:
            fit_brain = brain
            glm_mask = mask

        dms, steady_masks, spikes = [], [], []
        for bold, (t_r, sr) in zip(bolds, timings):
            trials, ev = run_cache[bold]
            tsv = Path(str(bold).split("_space-")[0] + "_desc-confounds_timeseries.tsv")
            conf, n_spikes = confounds_for(tsv)
            spikes.append(n_spikes)
            n_vols = int(nib.load(bold).shape[3])
            steady = steady_state_mask(conf, n_vols)
            steady_masks.append(steady)
            dm = design_matrix(ev, spec, conf, t_r, sr, n_vols)
            rank = int(np.linalg.matrix_rank(dm.to_numpy()))
            if rank != dm.shape[1]:
                raise ValueError(f"sub-{sub} {bold.name}: rank-deficient design matrix ({rank}/{dm.shape[1]})")
            residual_df = int(dm.shape[0] - dm.shape[1])
            if residual_df <= 0:
                raise ValueError(f"sub-{sub} {bold.name}: non-positive residual degrees of freedom ({residual_df})")
            dms.append(dm)
            censored_pct = censored_percent(conf)
            high_motion = censored_pct > MAX_CENSORED_PCT
            if high_motion:
                warnings.warn(
                    f"sub-{sub} {bold.name}: {censored_pct:.1f}% frames censored (>{MAX_CENSORED_PCT:g}%; "
                    f"{n_spikes} FD spikes, residual_df={residual_df})",
                    UserWarning,
                    stacklevel=2,
                )
            motor = motor_qc(trials, model_presses)
            blks = ev[ev["trial_type"] != "press"]
            short = short_conditions(blks, scanned_seconds(blks, n_vols * t_r).reindex(sorted(contrast_conditions(spec))))
            qc.append(dict(
                run=bold.name.split("_space-")[0],
                used="yes",
                exclusion_reason="",
                **motor,
                status="WARN" if (model_presses and not motor["presses"]) or high_motion or short else "OK",
                spikes=n_spikes,
                censored_pct=censored_pct,
                residual_df=residual_df,
                start_time_s=round(t_r * sr, 4),
                aCompCor=",".join(c for c in conf if c.startswith("a_comp_cor")),
            ))

        # Single-pass fits: extract per-run contrasts directly from glm.labels_[i] / glm.results_[i]
        glm = fit_volume_glm(bolds, dms, glm_mask, SMOOTHING_FWHM, lesion_mask=lesion_bold, steady_masks=steady_masks)
        unsmoothed = fit_volume_glm(bolds, dms, glm_mask, None, lesion_mask=None, steady_masks=steady_masks)
        labels = run_labels(bolds)
        for fitted, which in ((glm, "smoothed"), (unsmoothed, "unsmoothed")):
            n_constant = int((np.asarray(glm_mask.dataobj) > 0).sum() - (np.asarray(fitted.masker_.mask_img_.dataobj) > 0).sum())
            if n_constant:
                print(f"sub-{sub} {task}: {n_constant} brain voxels with a constant signal in at least one run "
                      f"left out of the {which} maps (z = 0)", flush=True)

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
                   "fd_spikes": sum(spikes), "nvox_z>3.1": int((zdata[fit_brain] > Z_THRESHOLD).sum()),
                   "peak_z": round(float(zdata[fit_brain].max()), 2) if fit_brain.any() else np.nan,
                   "highpass_se_inflation": max(se_inflation(dm, expr) for dm in glm.design_matrices_)}
            if masks is not None:
                row.update(laterality(zdata, masks, brain, lesion=lesion_bold))
            # Extract per-run effect sizes, variances, dof, and z-maps directly without refitting
            run_maps = []
            for i, label in enumerate(labels):
                con = glm.run_contrast(i, expr)
                glm.masker_.inverse_transform(con.effect_size()).to_filename(
                    estimates / f"{stem}_{label}_effect_size.nii.gz")
                glm.masker_.inverse_transform(con.effect_variance()).to_filename(
                    estimates / f"{stem}_{label}_effect_variance.nii.gz")
                dof_records[f"{stem}_{label}"] = float(con.dof)
                if len(bolds) > 1:
                    rz = glm.masker_.inverse_transform(con.z_score())
                    rz.to_filename(out / f"{stem}_{label}_stat-z.nii.gz")
                    run_maps.append(rz)
            if len(run_maps) > 1:
                run_pairs = [dice(a, b) for a, b in combinations(run_maps, 2)]
                row["run_dice"] = round(float(np.nanmean(run_pairs)), 2) if run_pairs else np.nan
            figure(z, str(t1w) if t1w else None, out / "figures" / f"{stem}.png",
                   f"sub-{sub} {task}: {name}")
            if precentral_img is not None and cuts:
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

    _write_json_atomic(estimates / "dof.json", dof_records)
    pd.DataFrame(qc, columns=RUN_QC_COLUMNS).to_csv(out / f"sub-{sub}_run_qc.tsv", sep="\t", index=False)
    summary = pd.DataFrame(rows, columns=None if rows else ["subject", "task", "contrast", "runs"])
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

    if not subjects:
        print("no subjects found", flush=True)
        return

    from concurrent.futures import ProcessPoolExecutor
    import group_tables

    write_dataset_description(OUT)
    max_workers = min(len(subjects), max(1, (os.cpu_count() or 2) // 2))
    if max_workers == 1:
        for sub in subjects:
            fit_subject(sub)
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            list(pool.map(fit_subject, subjects))
    # Rebuild cohort tables atomically under flock via group_tables.refresh().
    deriv = derivatives_dir()
    group_tables.refresh(deriv.parent if deriv.name == "derivatives" else ROOT)
    print(f"done: {OUT / 'summary.tsv'}")


if __name__ == "__main__":
    sys.exit(main())
