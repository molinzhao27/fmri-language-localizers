#!/usr/bin/env python3
"""Checks that the maps are right, not just plausible-looking.

1. Positive controls - effects whose location is known in advance:
   - button presses (ALM tasks; press = trial onset + response time) > baseline: hand area of one
     hemisphere's sensorimotor cortex, plus the opposite cerebellar hemisphere
   - any sound (auditory localizer, intact + degraded) > fixation: Heschl's gyrus on both sides
   - any written stimulus (reading localizer, sentence + nonword) > fixation: occipital cortex
2. Null test - block labels shuffled within each run and modelled alongside the real design, so
   the shuffled regressors carry no task signal of their own (alternating designs would otherwise
   leak the real effect into the "null"). The fraction of brain voxels passing z > 3.1 should be
   near the nominal 0.1%; much more means the statistics are miscalibrated. Run with the
   pipeline's noise model and a higher-order AR model for comparison.
   A positive control that fails for a known reason recorded in KNOWN_ISSUES (a problem in the
   session, not the pipeline) is reported as "FAIL (known cause)" with the reason.
3. Timing test - each task refit with onsets shifted -4.5 to +4.5 s from the scanner trigger,
   scored on stimulation > baseline where the task has a baseline (the strongest signal) and on
   the main contrast otherwise. With the SPM HRF the fit peaks 0-2 s early when the trigger marks
   the first volume.

Usage: validate.py [SUBJECT ...]     writes derivatives/validation/
"""

import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import firstlevel as fl
import shift_events

OUT = fl.ROOT / "derivatives" / "validation"
N_PERMUTATIONS = 100
NULL_NOISE_MODELS = [fl.NOISE_MODEL, "ar3"]
NOMINAL = 0.000968            # P(z > 3.1), one-sided
NULL_PASS_RATIO = 2           # PASS if the shuffled mean FPR is at most this many times nominal
SHIFTS = [-4.52, -3.39, -2.26, -1.13, 0.0, 1.13, 2.26, 3.39, 4.52]
TIMING_TASKS = {"readinglocalizer": "sentence + nonword", "auditorylocalizer": "intact + degraded",
                "almsemanticvisual": "language", "almrhymevisual": "language",
                "almsentencecompletion": "task", "almwordgeneration": "task",
                "production": "sprod + wprod + artic + scomp + wcomp + evsem",
                "syllableseq": "repeat_sequence + repeat_unit"}
OCCIPITAL = [5, 11, 13, 21]      # cuneus, lateral occipital, lingual, pericalcarine
SENSORIMOTOR = [22, 24]          # postcentral, precentral (dorsal half = hand area)
HESCHL = [34]                    # transverse temporal
CEREBELLUM = {"L": 8, "R": 47}   # aseg cerebellar cortex
# Session problems that explain a failed check: {subject: {check: reason}}.
KNOWN_ISSUES = {
    "NNC003": {"positive: sound": "earbuds not inserted properly (operator's recollection): the sound "
                                  "response is weak on both sides and stronger on the left"},
}


class Run:
    def __init__(self, bold):
        from nilearn.image import smooth_img

        self.bold = bold
        self.spec = fl.TASKS[bold.name.split("_task-")[1].split("_")[0]]
        self.img = smooth_img(str(bold), fl.SMOOTHING_FWHM)
        self.n = self.img.shape[3]
        self.tr, self.slice_ref = fl.timing(bold)
        self.mask = str(bold).replace("desc-preproc_bold", "desc-brain_mask")
        self.confounds = fl.confounds_for(str(bold).split("_space-")[0] + "_desc-confounds_timeseries.tsv")[0]
        rel = bold.parent.relative_to(fl.FMRIPREP)
        name = bold.name.split("_space-")[0] + "_events.tsv"
        raw = fl.ROOT / "rawdata" / rel / name
        self.raw_events = pd.read_csv(raw, sep="\t")
        self.raw_events["onset"] -= shift_events.onset_shift_added(raw)             # trigger-relative
        self.events = pd.read_csv(fl.EVENTS / rel / name, sep="\t")                 # pipeline onsets (shift_events.py)
        if "instruction" in self.spec["conditions"]:
            self.events = fl.instruction_screens(self.events)

    def shifted(self, seconds):
        ev = self.raw_events.assign(onset=self.raw_events["onset"] + seconds)
        ev = ev[(ev["onset"] < self.n * self.tr) & (ev["onset"] + ev["duration"] > 0)]
        return fl.instruction_screens(ev) if "instruction" in self.spec["conditions"] else ev


def joint_mask(runs):
    import nibabel as nib
    from nilearn.image import resample_to_img
    from nilearn.masking import intersect_masks

    imgs = [nib.load(r.mask) for r in runs]
    ref = imgs[0]
    aligned = [m if m.shape == ref.shape and np.allclose(m.affine, ref.affine, atol=1e-3)
               else resample_to_img(m, ref, interpolation="nearest", force_resample=True, copy_header=True)
               for m in imgs]
    return intersect_masks(aligned, threshold=1)


def fit(runs, events, noise_model=fl.NOISE_MODEL, hrf_model=fl.HRF_MODEL):
    from nilearn.glm.first_level import FirstLevelModel
    from nilearn.glm.first_level import make_first_level_design_matrix

    if len({round(r.tr, 3) for r in runs}) > 1:
        raise ValueError(f"{runs[0].bold.name}: runs differ in TR")
    mask = joint_mask(runs)
    refs = [r.slice_ref for r in runs]
    model = FirstLevelModel(t_r=runs[0].tr, slice_time_ref=refs[0], hrf_model=hrf_model, drift_model="cosine",
                            high_pass=fl.high_pass(runs[0].spec), mask_img=mask, smoothing_fwhm=None,
                            noise_model=noise_model, minimize_memory=True)
    if max(refs) - min(refs) > 0.01:
        dms = [make_first_level_design_matrix(
                   r.tr * (np.arange(r.n) + r.slice_ref), ev, hrf_model=hrf_model, drift_model="cosine",
                   high_pass=fl.high_pass(runs[0].spec), add_regs=r.confounds.to_numpy(),
                   add_reg_names=list(r.confounds.columns))
               for r, ev in zip(runs, events)]
        return model.fit([r.img for r in runs], design_matrices=dms)
    return model.fit([r.img for r in runs], events=events, confounds=[r.confounds for r in runs])


def roi(dseg, labels):
    return np.isin(dseg, labels)


def dorsal(dseg, affine, labels):
    height = fl.apply_affine(affine, np.indices(dseg.shape).reshape(3, -1).T)[:, 2].reshape(dseg.shape)
    out = np.zeros(dseg.shape, bool)
    for label in labels:
        gyrus = dseg == label
        if gyrus.any():
            out |= gyrus & (height >= np.median(height[gyrus]))
    return out


def count(z, mask):
    return int((z[mask] > fl.Z_THRESHOLD).sum()), round(float(z[mask].max()), 2) if mask.any() else np.nan


def session_of(bold):
    """Return 'ses-XX' entity from a BOLD filename, or None if absent."""
    m = re.search(r"_(ses-[a-zA-Z0-9]+)_", bold.name)
    return m.group(1) if m else None


def expected_hand(sub, ses=None):
    """Recorded response_hand ('left' or 'right') from sub-<sub_sessions.tsv> (if ses given)
    or rawdata/participants.tsv, or None if absent/n/a."""
    if ses is not None:
        stsv = fl.ROOT / "rawdata" / f"sub-{sub}" / f"sub-{sub}_sessions.tsv"
        if stsv.exists():
            sdf = pd.read_csv(stsv, sep="\t")
            if "session_id" in sdf and "response_hand" in sdf:
                hit = sdf.loc[sdf["session_id"].astype(str) == ses, "response_hand"]
                if not hit.empty:
                    val = str(hit.iloc[0]).strip().lower()
                    return val if val in ("left", "right") else None
    tsv = fl.ROOT / "rawdata" / "participants.tsv"
    if not tsv.exists():
        return None
    df = pd.read_csv(tsv, sep="\t")
    if "response_hand" not in df or "participant_id" not in df:
        return None
    hit = df.loc[df["participant_id"].astype(str) == f"sub-{sub}", "response_hand"]
    if hit.empty:
        return None
    val = str(hit.iloc[0]).strip().lower()
    return val if val in ("left", "right") else None


def press_events(run):
    ev = fl.blocks(run.events, {"language": ["language_match", "language_mismatch"]})
    return pd.concat([ev, fl.press_events(run.events)], ignore_index=True)


def split_merged(blocks):
    """Back-to-back blocks of one condition were merged by fl.blocks; split them into blocks of the
    usual length again, so each shuffle reassigns whole blocks of equal duration."""
    usual = blocks["duration"].round(1).mode().iloc[0]
    rows = []
    for _, b in blocks.iterrows():
        k = max(1, int(round(b.duration / usual)))
        rows += [{"onset": b.onset + i * b.duration / k, "duration": b.duration / k, "trial_type": b.trial_type}
                 for i in range(k)]
    return pd.DataFrame(rows)


def shuffled(run, conditions, keep, contrast_pair, rng, nuisance=None, model_presses=False):
    """Full-rank shuffled-label null regressor ('null') modelled alongside the real design.

    Block labels are permuted across this run's task blocks. All real modelled conditions (plus
    nuisance conditions and button presses, if modelled) stay in the design as `real_<condition>`
    with modulation 1.0, and a single `null` column carries +1 on shuffled positive blocks and -1
    on shuffled negative blocks (or +1 vs 0 when contrasting against an unmodelled baseline).
    Using one null contrast column instead of all shuffled conditions avoids the exact rank
    deficiency caused by real and shuffled blocks summing to the same task indicator."""
    nuisance = nuisance or {}
    real = fl.blocks(run.events, {**conditions, **nuisance})
    pool = split_merged(real[real["trial_type"].isin(conditions)])
    labels = pool["trial_type"].to_numpy()
    pos, neg = contrast_pair
    for _ in range(200):
        perm = rng.permutation(labels)
        v = (perm == pos).astype(int) - ((perm == neg).astype(int) if neg is not None else 0)
        # Reject permutations where `v` is constant within every real condition (collinear with real design).
        if not all(len(set(v[labels == c])) == 1 for c in set(labels)):
            break
    else:
        raise ValueError("could not draw a non-collinear block permutation")
    null = pool.assign(trial_type="null", modulation=v.astype(float))
    null = null[null["modulation"] != 0]
    real = real[real["trial_type"].isin([*keep, *nuisance])].assign(
        trial_type=lambda df: "real_" + df["trial_type"], modulation=1.0)
    parts = [real, null]
    if model_presses:
        presses = fl.press_events(run.events)
        if len(presses):
            parts.append(presses.assign(trial_type="real_press", modulation=1.0))
    return pd.concat(parts, ignore_index=True)


def validate(sub):
    from nilearn import plotting
    from nilearn.image import resample_to_img
    from nilearn.plotting import find_xyz_cut_coords

    warnings.filterwarnings("ignore")
    out = OUT / f"sub-{sub}"
    out.mkdir(parents=True, exist_ok=True)
    runs = {task: [Run(b) for b in fl.runs_for(sub, task)] for task in fl.TASKS}
    runs = {t: r for t, r in runs.items() if r}
    columns = ["subject", "check", "result", "detail"]
    if not runs:
        print(f"sub-{sub}: no preprocessed runs; nothing to validate", flush=True)
        pd.DataFrame(columns=columns).to_csv(out / f"sub-{sub}_validation.tsv", sep="\t", index=False)
        return
    dseg_file = fl.anat_file(sub, "desc-aparcaseg_dseg.nii.gz")   # absent after fMRIPrep --fs-no-reconall
    grids = {}

    def grid(task_runs):
        """(brain mask the runs are fitted in, aparc+aseg labels on its grid, affine); tasks can differ
        in voxel size."""
        ref = joint_mask(task_runs)
        key = (ref.shape, ref.affine.tobytes())
        if key not in grids:
            grids[key] = None if dseg_file is None else np.asarray(resample_to_img(
                dseg_file, ref, interpolation="nearest", force_resample=True, copy_header=True).dataobj)
        return np.asarray(ref.dataobj) > 0, grids[key], ref.affine

    t1w = str(fl.anat_file(sub, "desc-preproc_T1w.nii.gz"))
    rows = []

    def figure(z, name, title):
        display = plotting.plot_stat_map(z, bg_img=t1w, threshold=fl.Z_THRESHOLD, vmax=12, title=title,
                                         display_mode="ortho", cut_coords=find_xyz_cut_coords(z),
                                         black_bg=True)
        display.savefig(out / f"sub-{sub}_check-{name}.png", dpi=110)
        display.close()

    # 1. Positive controls
    alm = runs.get("almsemanticvisual", []) + runs.get("almrhymevisual", [])
    if dseg_file is None:
        rows.append({"check": "positive controls", "result": "SKIP",
                     "detail": "no FreeSurfer segmentation (fMRIPrep --fast), so no anatomical ROIs"})
        alm = []
    if alm:
        by_ses = {}
        for r in alm:
            by_ses.setdefault(session_of(r.bold), []).append(r)
        multi_ses = len(by_ses) > 1
        if multi_ses:
            stale = out / f"sub-{sub}_check-buttonpress.png"
            if stale.exists():
                stale.unlink()
        for ses, ses_alm in sorted(by_ses.items(), key=lambda kv: kv[0] or ""):
            ses_events = [press_events(r) for r in ses_alm]
            check_name = f"positive: button press ({ses})" if multi_ses and ses else "positive: button press"
            fig_name = f"buttonpress_{ses}" if multi_ses and ses else "buttonpress"
            fig_title = f"sub-{sub} {ses} button press > baseline" if multi_ses and ses else f"sub-{sub} button press > baseline"
            if not any((e["trial_type"] == "press").any() for e in ses_events):
                rows.append({"check": check_name, "result": "FAIL",
                             "detail": "no button presses recorded in the ALM runs (check the response box)"})
                continue
            paired = [(r, e) for r, e in zip(ses_alm, ses_events) if (e["trial_type"] == "press").any()]
            s_alm, s_ev = [r for r, _ in paired], [e for _, e in paired]
            z = fit(s_alm, s_ev).compute_contrast("press", output_type="z_score")
            figure(z, fig_name, fig_title)
            zd = z.get_fdata()
            _, dseg, affine = grid(s_alm)
            hand = {h: count(zd, dorsal(dseg, affine, [off + n for n in SENSORIMOTOR]))
                    for h, off in (("L", 1000), ("R", 2000))}
            cereb = {h: count(zd, dseg == label) for h, label in CEREBELLUM.items()}
            side = "L" if hand["L"][0] > hand["R"][0] else "R"
            other = "R" if side == "L" else "L"
            inferred = "right" if side == "L" else "left"
            recorded = expected_hand(sub, ses)
            crossed = cereb[other][0] > cereb[side][0]
            hand_ok = hand[side][0] >= 20 and hand[side][0] > hand[other][0] and (recorded is None or inferred == recorded)
            src_name = "sessions.tsv" if (ses and (fl.ROOT / "rawdata" / f"sub-{sub}" / f"sub-{sub}_sessions.tsv").exists()) else "participants.tsv"
            note = "" if recorded is None else (f"; matches {src_name} ({recorded})" if inferred == recorded
                                                else f"; MISMATCH with {src_name} (expected {recorded})")
            rows.append({"check": check_name, "result": "PASS" if hand_ok else "FAIL",
                         "detail": f"hand area z>3.1 voxels L={hand['L'][0]} R={hand['R'][0]} (peak {hand[side][1]}); "
                                   f"inferred {inferred} hand{note}; "
                                   f"cerebellum (info) L={cereb['L'][0]} R={cereb['R'][0]} "
                                   f"({'crossed' if crossed else 'not crossed'})"})
    # Conditions keep their own regressors, so their difference stays out of the residuals.
    if "auditorylocalizer" in runs and dseg_file is not None:
        r = runs["auditorylocalizer"]
        _, dseg, _ = grid(r)
        z = fit(r, [fl.blocks(x.events, {"intact": ["intact"], "degraded": ["degraded"]}) for x in r]).compute_contrast(
            "(intact + degraded) / 2", output_type="z_score")
        figure(z, "sound", f"sub-{sub} any sound > fixation")
        zd = z.get_fdata()
        hl, hr = count(zd, roi(dseg, [1000 + n for n in HESCHL])), count(zd, roi(dseg, [2000 + n for n in HESCHL]))
        rows.append({"check": "positive: sound", "result": "PASS" if hl[1] > 4 and hr[1] > 4 else "FAIL",
                     "detail": f"Heschl's gyrus peak z L={hl[1]} R={hr[1]} (voxels {hl[0]}/{hr[0]})"})
    if "readinglocalizer" in runs and dseg_file is not None:
        r = runs["readinglocalizer"]
        _, dseg, _ = grid(r)
        z = fit(r, [fl.blocks(x.events, {"sentence": ["sentence"], "nonword": ["nonword"]}) for x in r]).compute_contrast(
            "(sentence + nonword) / 2", output_type="z_score")
        figure(z, "visual", f"sub-{sub} written stimuli > fixation")
        n, peak = count(z.get_fdata(), roi(dseg, [h + n for h in (1000, 2000) for n in OCCIPITAL]))
        rows.append({"check": "positive: visual", "result": "PASS" if peak > 5 else "FAIL",
                     "detail": f"occipital cortex peak z={peak} ({n} voxels)"})

    # 2. Null test
    production = {c: [c] for c in ["sprod", "wprod", "artic", "scomp", "wcomp", "evsem"]}
    # (conditions_to_shuffle, real_conditions_kept, (pos, neg_or_None), real_contrast_expr, nuisance)
    null_specs = {
        "readinglocalizer": ({"sentence": ["sentence"], "nonword": ["nonword"]},
                             ["sentence", "nonword"], ("sentence", "nonword"), "sentence - nonword", {}),
        "almsemanticvisual": ({"language": ["language_match", "language_mismatch"],
                               "control": ["control_match", "control_mismatch"]},
                              ["language"], ("language", None), "language", {}),
        "production": (production, list(production), ("sprod", "wprod"), "sprod - wprod",
                       {"instruction": ["instruction"]}),
    }
    for (task, (conditions, keep, pair, expr, nuisance)), noise_model in (
            (spec, nm) for spec in null_specs.items() for nm in NULL_NOISE_MODELS):
        if task not in runs:
            continue
        r = runs[task]
        brain = grid(r)[0]
        check = f"null: {task} ({noise_model})"
        if any(fl.blocks(x.events, conditions)["trial_type"].nunique() < 2 for x in r):
            rows.append({"check": check, "result": "SKIP",
                         "detail": "a run has only one block label, so there is nothing to shuffle"})
            continue
        rng = np.random.default_rng(0)  # the same shuffles for every noise model
        model_presses = fl.TASKS[task].get("model_presses", False)
        modelled = {k: v for k, v in {**conditions, **nuisance}.items() if k in keep or k in nuisance}
        real_ev = []
        for x in r:
            ev = fl.blocks(x.events, modelled)
            if model_presses:
                pr = fl.press_events(x.events)
                if len(pr):
                    ev = pd.concat([ev, pr], ignore_index=True)
            real_ev.append(ev)
        real = fit(r, real_ev, noise_model)
        real_frac = float((real.compute_contrast(expr, output_type="z_score").get_fdata()[brain] > fl.Z_THRESHOLD).mean())
        fracs = []
        for _ in range(N_PERMUTATIONS):
            try:
                z = fit(r, [shuffled(x, conditions, keep, pair, rng, nuisance, model_presses) for x in r],
                        noise_model).compute_contrast("null", output_type="z_score")
            except ValueError:
                continue
            fracs.append(float((z.get_fdata()[brain] > fl.Z_THRESHOLD).mean()))
        fracs = np.array(fracs)
        ratio = np.mean(fracs) / NOMINAL
        rows.append({"check": check,
                     "result": "PASS" if ratio <= NULL_PASS_RATIO else "WARN",
                     "detail": f"shuffled labels: mean {100 * np.mean(fracs):.2f}% (median {100 * np.median(fracs):.2f}%) "
                               f"of brain voxels z>3.1 = {ratio:.1f}x nominal 0.10% (95th pct {100 * np.percentile(fracs, 95):.2f}%, "
                               f"{len(fracs)} perms); real labels {100 * real_frac:.2f}%"})

    # 3. Timing test (uses canonical "spm" HRF without temporal derivative to measure raw latency)
    for task, expr in TIMING_TASKS.items():
        if task not in runs:
            continue
        r = runs[task]
        brain = grid(r)[0]
        conds = fl.TASKS[task]["conditions"]
        model_presses = fl.TASKS[task].get("model_presses", False)
        scores = []
        for s in SHIFTS:
            ev_list = []
            for x in r:
                sev = x.shifted(s)
                ev = fl.blocks(sev, conds)
                if model_presses:
                    pr = fl.press_events(sev)
                    if len(pr):
                        ev = pd.concat([ev, pr], ignore_index=True)
                ev_list.append(ev)
            z = fit(r, ev_list, hrf_model="spm").compute_contrast(expr, output_type="z_score")
            zd = np.sort(z.get_fdata()[brain])[-500:]
            scores.append(round(float(zd.mean()), 2))
        best = SHIFTS[int(np.argmax(scores))]
        rows.append({"check": f"timing: {task}", "result": f"best shift {best:.2f} s",
                     "detail": "mean z of top 500 voxels by onset shift " +
                               ", ".join(f"{s:.2f}s={v}" for s, v in zip(SHIFTS, scores))})

    for row in rows:
        reason = KNOWN_ISSUES.get(sub, {}).get(row["check"])
        if reason and row["result"] == "FAIL":
            row["result"] = "FAIL (known cause)"
            row["detail"] += f"; {reason}"
    df = pd.DataFrame(rows, columns=columns[1:]).assign(subject=sub)[columns]
    df.to_csv(out / f"sub-{sub}_validation.tsv", sep="\t", index=False)
    for _, row in df.iterrows():
        print(f"sub-{sub}  {row['check']:<34} {row['result']:<16} {row['detail']}", flush=True)
    return df


def main():
    subjects = [s.removeprefix("sub-") for s in sys.argv[1:]] or sorted(p.name[4:] for p in (fl.ROOT / "rawdata").glob("sub-*") if p.is_dir())
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=len(subjects)) as pool:
        list(pool.map(validate, subjects))
    tables = [pd.read_csv(f, sep="\t") for f in sorted(OUT.glob("sub-*/sub-*_validation.tsv"))]
    if tables:
        pd.concat(tables).to_csv(OUT / "validation.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
