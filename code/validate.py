#!/usr/bin/env python3
"""Checks that the maps are right, not just plausible-looking.

1. Positive controls - effects whose location is known in advance:
   - button presses (ALM tasks, matched diary or scored response time) > baseline: hand area of one
     hemisphere's sensorimotor cortex, with cerebellar counts for information
   - any sound (auditory localizer, intact + degraded) > fixation: Heschl's gyrus on both sides
   - any written stimulus (reading localizer, sentence + nonword) > fixation: occipital cortex
2. Stress test - shuffle blocks alongside the real design. This probes residual
   variability between blocks, including genuine changes in evoked responses.
   It does not estimate the false-positive rate of the actual task contrast.
   Compare AR models and retain both original tables for reproducibility.
   A run with too few blocks to shuffle is left out, and a task with no other run is a SKIP.
   A positive control that fails for a known reason recorded in KNOWN_ISSUES (a problem in the
   session, not the pipeline) is reported as "FAIL (known cause)" with the reason.
3. Timing test - each task refit with onsets shifted -4.5 to +4.5 s from the scanner trigger,
   scored on stimulation > baseline where the task has a baseline (the strongest signal) and on
   the main contrast otherwise. With the SPM HRF the fit peaks 0-2 s early when the trigger marks
   the first volume. Without a clear peak the result is INDETERMINATE: neither a pass nor a failure.

Usage: validate.py [SUBJECT ...]     writes derivatives/validation/
"""

import os
import re
from functools import cached_property, lru_cache
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import norm

import firstlevel as fl
import shift_events

OUT = fl.ROOT / "derivatives" / "validation"
N_PERMUTATIONS = 100
NULL_NOISE_MODELS = [fl.NOISE_MODEL, "ar3"]
NOMINAL = float(norm.sf(fl.Z_THRESHOLD))  # P(z > Z_THRESHOLD), one-sided
NULL_PASS_RATIO = 2           # PASS if the shuffled mean FPR is at most this many times nominal
MIN_SPARE_BLOCKS = 3          # see block_runs
TIMING_MIN_S = -2.5
TIMING_MAX_S = 0.5


# Fixed in seconds so that the grid extends at least 2 s past the accepted window at any TR.
SHIFTS = [float(s) for s in np.linspace(-4.5, 4.5, 9)]
# The best shift is noise unless the score has a peak. In 168 simulated whole-brain runs without any
# response (3 task schedules; AR noise with and without slow brain-wide fluctuations) the best score
# reached 5.2, and the best shift alone would have given 27 PASS, 54 WARN and 87 FAIL. A strong response
# can still say nothing about timing if its score hardly changes with the shift, hence the second floor. It
# counts from the lowest score: with 18-20 s blocks, scores near the best one fall off slowly.
TIMING_MIN_PEAK = 5.5         # mean z of the top 500 voxels
TIMING_MIN_DROP = 1.0         # best score minus the lowest over shifts


def timing_status(scores, shifts=SHIFTS):
    """Classify the onset shift with the highest score as PASS, WARN or FAIL, or as INDETERMINATE when
    the scores have no clear peak."""
    scores = np.asarray(scores, dtype=float)
    best, peak, drop = float(shifts[int(np.argmax(scores))]), float(scores.max()), float(np.ptp(scores))
    if not (peak >= TIMING_MIN_PEAK and drop >= TIMING_MIN_DROP):
        return "INDETERMINATE", (f"no clear peak: best score {peak:.2f} at {best:.2f} s, {drop:.2f} above the lowest "
                                 f"(a verdict needs {TIMING_MIN_PEAK:g} and {TIMING_MIN_DROP:g})")
    limit = max(abs(float(s)) for s in shifts)
    if abs(best) >= limit - 1e-6:
        return "FAIL", f"best shift {best:.2f} s hit search boundary (±{limit:.2f} s)"
    if best < TIMING_MIN_S or best > TIMING_MAX_S:
        return "WARN", f"best shift {best:.2f} s outside expected [{TIMING_MIN_S:+.1f}, {TIMING_MAX_S:+.1f}] s"
    return "PASS", f"best shift {best:.2f} s"


TIMING_TASKS = {"readinglocalizer": "sentence + nonword", "auditorylocalizer": "intact + degraded",
                "almsemanticvisual": "language - control", "almrhymevisual": "language - control",
                "almsentencecompletion": "task - control", "almwordgeneration": "task - control",
                "production": "sprod + wprod + artic + scomp + wcomp + evsem",
                "syllableseq": "repeat_sequence + repeat_unit"}
OCCIPITAL = [5, 11, 13, 21]      # cuneus, lateral occipital, lingual, pericalcarine
SENSORIMOTOR = [22, 24]          # postcentral, precentral (dorsal half = hand area)
HESCHL = [34]                    # transverse temporal
CEREBELLUM = {"L": 8, "R": 47}   # aseg cerebellar cortex
# Session problems that explain a failed check: {subject: {check: reason}}.
KNOWN_ISSUES = {}




@lru_cache(maxsize=4)
def smoothed_image(path):
    from nilearn.image import smooth_img
    return smooth_img(path, fl.SMOOTHING_FWHM)


# Bundles a preprocessed BOLD run with its timing, confounds, and raw/shifted events.
class Run:
    def __init__(self, bold):
        self.bold = bold
        self.spec = fl.TASKS[bold.name.split("_task-")[1].split("_")[0]]
        import nibabel as nib
        self.n = nib.load(bold).shape[3]
        self.tr, self.slice_ref = fl.timing(bold)
        self.mask = str(bold).replace("desc-preproc_bold", "desc-brain_mask")
        self.confounds = fl.confounds_for(str(bold).split("_space-")[0] + "_desc-confounds_timeseries.tsv")[0]
        rel = bold.parent.relative_to(fl.FMRIPREP)
        name = bold.name.split("_space-")[0] + "_events.tsv"
        raw = fl.ROOT / "rawdata" / rel / name
        self.raw_events = pd.read_csv(raw, sep="\t")
        self.raw_events["onset"] -= shift_events.onset_shift_added(raw)             # trigger-relative
        self.events = fl.events_for(bold)                 # pipeline onsets (shift_events.py)
        if "instruction" in self.spec["conditions"]:
            self.events = fl.instruction_screens(self.events)

    @property
    def img(self):
        return smoothed_image(str(self.bold))

    @cached_property
    def signal(self):
        """Image of the voxels whose smoothed signal varies (see fl.has_signal)."""
        import nibabel as nib
        img = self.img
        steady = fl.steady_state_mask(self.confounds, self.n)
        varies = fl.has_signal(np.asarray(img.dataobj)[..., steady].reshape(-1, int(steady.sum())).T)
        return nib.Nifti1Image(varies.reshape(img.shape[:3]).astype(np.uint8), img.affine)

    def shifted(self, seconds):
        ev = self.raw_events.assign(onset=self.raw_events["onset"] + seconds)
        ev = ev[(ev["onset"] < self.n * self.tr) & (ev["onset"] + ev["duration"] > 0)].copy()
        attrs = {}
        if "motor_onsets" in self.events.attrs:
            attrs["motor_onsets"] = [t + seconds for t in self.events.attrs["motor_onsets"]
                                     if 0 <= t + seconds < self.n * self.tr]
        if "motor_source" in self.events.attrs:
            attrs["motor_source"] = self.events.attrs["motor_source"]
        ev.attrs.update(attrs)
        if "instruction" in self.spec["conditions"]:
            ev = fl.instruction_screens(ev)
            ev.attrs.update(attrs)
        return ev


# Intersect masks (default: the runs' brain masks) on the first one's voxel grid.
def joint_mask(runs, imgs=None):
    import nibabel as nib
    from nilearn.image import resample_to_img
    from nilearn.masking import intersect_masks

    imgs = [nib.load(r.mask) for r in runs] if imgs is None else imgs
    ref = imgs[0]
    aligned = [m if m.shape == ref.shape and np.allclose(m.affine, ref.affine, atol=1e-3)
               else resample_to_img(m, ref, interpolation="nearest", force_resample=True, copy_header=True)
               for m in imgs]
    return intersect_masks(aligned, threshold=1)


# Fit a multi-run volume GLM; build custom design matrices if slice timing differs across runs.
def fit(runs, events, noise_model=fl.NOISE_MODEL, hrf_model=fl.HRF_MODEL):
    from nilearn.glm.first_level import FirstLevelModel
    from nilearn.glm.first_level import make_first_level_design_matrix

    if len({round(r.tr, 3) for r in runs}) > 1:
        raise ValueError(f"{runs[0].bold.name}: runs differ in TR")
    mask = joint_mask(runs, [joint_mask(runs), *(r.signal for r in runs)])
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


# Select the dorsal (superior) half of each labeled gyrus as a proxy for hand sensorimotor cortex.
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


def hand_record(sub, ses=None):
    """Return the recorded hand and its source. An explicit n/a or empty visit overrides the default."""
    raw = fl.ROOT / "rawdata"
    sources = []
    if ses is not None:
        sources.append((raw / f"sub-{sub}" / f"sub-{sub}_sessions.tsv", "session_id", ses, "sessions.tsv"))
    sources.append((raw / "participants.tsv", "participant_id", f"sub-{sub}", "participants.tsv"))
    for path, key, value, source in sources:
        if not path.exists():
            continue
        df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        if key in df and "response_hand" in df:
            hit = df.loc[df[key].astype(str).str.strip() == value, "response_hand"]
            if not hit.empty:
                raw_val = str(hit.iloc[0]).strip()
                hand = raw_val.lower()
                if hand in ("left", "right"):
                    return hand, source
                if hand in ("", "n/a"):
                    return None, None
                raise ValueError(
                    f"Unrecognized response_hand {raw_val!r} for {value} in {path} "
                    "(expected 'left', 'right', or 'n/a')"
                )
    return None, None


def expected_hand(sub, ses=None):
    return hand_record(sub, ses)[0]


# Infer response hand from contralateral sensorimotor voxels and compare against recorded hand.
def hand_check(left, right, recorded, source):
    stronger, weaker = max(left, right), min(left, right)
    if stronger < 20 or stronger - weaker < 20 or stronger < 1.5 * weaker:
        if recorded is None:
            return "WARN", "response hand indeterminate"
        return "FAIL", f"response hand indeterminate (expected {recorded} from {source})"
    inferred = "right" if left > right else "left"
    note = f"inferred {inferred} hand"
    if recorded is None:
        return "PASS", note
    if inferred != recorded:
        return "FAIL", f"{note}; MISMATCH with {source} (expected {recorded})"
    return "PASS", f"{note}; matches {source} ({recorded})"


# Combine the task's blocks with button-press events for the motor positive control.
def press_events(run):
    ev = fl.blocks(run.events, run.spec["conditions"])
    return pd.concat([ev, fl.press_events(run.events)], ignore_index=True)


def split_merged(blocks):
    """Back-to-back blocks of one condition were merged by fl.blocks; split them into blocks of the
    usual length again, so each shuffle reassigns whole blocks of equal duration."""
    cols = ["onset", "duration", "trial_type"]
    if blocks is None or len(blocks) == 0:
        return pd.DataFrame(columns=cols)
    usual_by_type = {}
    for trial_type, grp in blocks.groupby("trial_type", sort=False):
        durs = pd.to_numeric(grp["duration"], errors="coerce")
        pos = durs[np.isfinite(durs) & (durs > 0)]
        if pos.empty:
            usual_by_type[trial_type] = None
            continue
        mode_r = pos.round(1).mode()
        usual = float(mode_r.iloc[0]) if not mode_r.empty else 0.0
        if usual <= 0.0:
            mode_raw = pos.mode()
            usual = float(mode_raw.iloc[0]) if not mode_raw.empty else float(pos.median())
        usual_by_type[trial_type] = usual if (np.isfinite(usual) and usual > 0.0) else None
    rows = []
    for _, b in blocks.iterrows():
        dur = float(b.duration)
        usual = usual_by_type.get(b.trial_type)
        k = (
            max(1, int(round(dur / usual)))
            if (usual is not None and usual > 0.0 and np.isfinite(dur) and dur > 0.0)
            else 1
        )
        rows += [
            {"onset": float(b.onset) + i * dur / k, "duration": dur / k, "trial_type": b.trial_type}
            for i in range(k)
        ]
    return pd.DataFrame(rows, columns=cols)


def block_runs(sub, task):
    """The usable runs that also show how much one block differs from the next. The block GLS and the
    shuffled-block tests need that; the AR(1) maps don't, so a run cut short can count there and not here.

    A run needs 3 blocks more than the task has conditions: two directions of block-to-block variation
    are the fewest that give a variance, and a shuffled-block regressor uses up another one."""
    import nibabel as nib

    spec = fl.TASKS[task]
    conditions = fl.block_conditions(spec)
    kept = []
    for bold in fl.usable_runs(sub, task):
        tr, scan_end = fl.timing(bold)[0], nib.load(bold).shape[3] * fl.timing(bold)[0]
        blks = fl.task_events(bold, spec["conditions"])
        blks = split_merged(blks[blks["trial_type"].isin(conditions)])
        n = int((blks["onset"] + tr <= scan_end).sum())  # one that starts in the last volume shows nothing
        if n >= len(conditions) + MIN_SPARE_BLOCKS:
            kept.append(bold)
        else:
            print(f"WARNING: {bold.name.split('_space-')[0]}: {n} blocks of {len(conditions)} conditions are too few to "
                  "estimate block-to-block variation; left out of the block GLS and the shuffled-block tests",
                  file=sys.stderr, flush=True)
    return kept


def shuffled(run, conditions, contrast_pair, rng, nuisance=None, model_presses=False):
    """Full-rank shuffled-label null regressor ('null') modelled alongside the real design.

    Block labels are permuted across this run's task blocks. All real modelled conditions (plus
    nuisance conditions and button presses, if modelled) stay in the design as `real_<condition>`
    with modulation 1.0, and a single `null` column carries +1 on shuffled positive blocks and -1
    on shuffled negative blocks.
    Using one null contrast column instead of all shuffled conditions avoids the exact rank
    deficiency caused by real and shuffled blocks summing to the same task indicator."""
    nuisance = nuisance or {}
    real = fl.blocks(run.events, {**conditions, **nuisance})
    pool = split_merged(real[real["trial_type"].isin(conditions)])
    if pool.empty:
        raise ValueError("no task blocks available to shuffle")
    labels = pool["trial_type"].to_numpy()
    pos, neg = contrast_pair
    for _ in range(200):
        perm = rng.permutation(labels)
        v = (perm == pos).astype(int) - (perm == neg).astype(int)
        # Reject permutations where `v` is constant within every real condition (collinear with real design).
        if not all(len(set(v[labels == c])) == 1 for c in set(labels)):
            break
    else:
        raise ValueError("could not draw a non-collinear block permutation")
    null = pool.assign(trial_type="null", modulation=v.astype(float))
    null = null[null["modulation"] != 0]
    real = real.assign(trial_type="real_" + real["trial_type"], modulation=1.0)
    parts = [real, null]
    if model_presses:
        presses = fl.press_events(run.events)
        if len(presses):
            parts.append(presses.assign(trial_type="real_press", modulation=1.0))
    return pd.concat(parts, ignore_index=True)


def timing_events(run):
    """A run's model events at each of SHIFTS, or None if a contrast condition drops out at any of them."""
    out = []
    for s in SHIFTS:
        shifted = run.shifted(s)
        ev = fl.blocks(shifted, run.spec["conditions"])
        frames = run.tr * (np.arange(run.n) + run.slice_ref)
        if fl.run_coverage(ev, run.spec, frames, run.n * run.tr)[2]:
            return None
        presses = fl.press_events(shifted) if run.spec.get("model_presses") else []
        out.append(pd.concat([ev, presses], ignore_index=True) if len(presses) else ev)
    return out


# Run positive controls, shuffled-block null diagnostics, and onset timing checks for one subject.
def validate(sub):
    from nilearn import plotting
    from nilearn.image import resample_to_img
    from nilearn.plotting import find_xyz_cut_coords

    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", message="The following conditions contain events with null duration.*")
    warnings.filterwarnings("ignore", message="The following unexpected columns in events data will be ignored.*")
    out = OUT / f"sub-{sub}"
    out.mkdir(parents=True, exist_ok=True)
    runs = {task: [Run(b) for b in fl.usable_runs(sub, task)] for task in fl.TASKS}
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

    t1w_path = fl.anat_file(sub, "desc-preproc_T1w.nii.gz")
    t1w = str(t1w_path) if t1w_path is not None else None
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
            result, note = hand_check(hand["L"][0], hand["R"][0], *hand_record(sub, ses))
            crossed = cereb[other][0] > cereb[side][0]
            rows.append({"check": check_name, "result": result,
                         "detail": f"hand area z>{fl.Z_THRESHOLD:g} voxels L={hand['L'][0]} R={hand['R'][0]} (peak {hand[side][1]}); "
                                   f"{note}; "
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
        z = fit(r, [fl.task_events(x.bold, x.spec["conditions"], model_presses=True) for x in r]).compute_contrast(
            "(sentence + nonword) / 2", output_type="z_score")
        figure(z, "visual", f"sub-{sub} written stimuli > fixation")
        n, peak = count(z.get_fdata(), roi(dseg, [h + n for h in (1000, 2000) for n in OCCIPITAL]))
        rows.append({"check": "positive: visual", "result": "PASS" if peak > 5 else "FAIL",
                     "detail": f"occipital cortex peak z={peak} ({n} voxels)"})

    # 2. Null test
    import calibration
    for task, usable in runs.items():
        if task not in calibration.SPECS:
            continue
        enough = block_runs(sub, task)
        task_runs = [x for x in usable if x.bold in enough]
        if not task_runs:
            rows += [{"check": f"null: {task} ({nm})", "result": "SKIP",
                      "detail": "too few blocks to shuffle in every usable run"} for nm in NULL_NOISE_MODELS]
            continue
        brain = grid(task_runs)[0]
        # Scale once. Each synthetic design is still prewhitened and refitted independently.
        from nilearn.masking import apply_mask
        from nilearn.glm.first_level.first_level import mean_scaling
        mask = joint_mask(task_runs)
        # Same fixed random sample for real labels, both noise models and every draw.
        ids = np.sort(np.random.default_rng(42).choice(brain.sum(), min(brain.sum(),8192), replace=False))
        series = []
        for x in task_runs:
            img = x.img
            if img.shape[:3] != mask.shape or not np.allclose(img.affine, mask.affine):
                img = resample_to_img(img, mask, force_resample=True, copy_header=True)
            series.append(apply_mask(img, mask)[:, ids])
        smoothed_image.cache_clear()
        varies = np.logical_and.reduce([fl.has_signal(y) for y in series])
        ids, series = ids[varies], [mean_scaling(y[:, varies])[0] for y in series]
        np.save(out / f"sub-{sub}_task-{task}_volume_mask_indices.npy", ids)
        if any(x.shape[1] != len(ids) for x in series):
            raise ValueError("Inconsistent volume masks")
        for nm in NULL_NOISE_MODELS:
            result, draws = calibration.diagnostic(task, task_runs, series, nm)
            if len(task_runs) < len(usable):
                result["detail"] += f"; {len(usable) - len(task_runs)} of {len(usable)} usable runs left out (too few blocks)"
            rows.append(result)
            draws.to_csv(out / f"sub-{sub}_task-{task}_{nm}_volume_draws.tsv", sep="\t", index=False)
            print(task, nm, result, flush=True)
        del series

    # 3. Timing test (uses canonical "spm" HRF without temporal derivative to measure raw latency)
    for task, expr in TIMING_TASKS.items():
        if task not in runs:
            continue
        r = runs[task]
        brain = grid(r)[0]
        # A run that stopped just after a condition began can lose it when the onsets move later.
        events = {x: timing_events(x) for x in r}
        whole = [x for x in r if events[x] is not None]
        if not whole:
            rows.append({"check": f"timing: {task}", "result": "INDETERMINATE",
                         "detail": "no run covers every condition at all onset shifts"})
            continue
        scores = []
        for i in range(len(SHIFTS)):
            z = fit(whole, [events[x][i] for x in whole], hrf_model="spm").compute_contrast(expr, output_type="z_score")
            zd = np.sort(z.get_fdata()[brain])[-500:]
            scores.append(round(float(zd.mean()), 2))
        result, note = timing_status(scores)
        if len(whole) < len(r):
            note += f"; {len(r) - len(whole)} of {len(r)} runs too short to shift"
        rows.append({"check": f"timing: {task}", "result": result,
                     "detail": f"{note}; mean z of top 500 voxels by onset shift " +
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
    if not subjects:
        print("no subjects found; nothing to validate", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    max_workers = min(len(subjects), max(1, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(validate, subjects))
    tables = [pd.read_csv(f, sep="\t") for f in sorted(OUT.glob("sub-*/sub-*_validation.tsv"))]
    if tables:
        pd.concat(tables).to_csv(OUT / "validation.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
