"""Recover physical button events without modifying trial scoring or the raw delivery."""

import json
import re

import numpy as np
import pandas as pd


# Psychtoolbox names a number-row key by both of its symbols ("1!", "2@", "3#", "4$"), a keypad or
# response-box button by the digit alone; pandas reads a column with gaps as "1.0".
_BUTTON = re.compile(r"[1-9](?:\.0+)?[!@#$%^&*(]?")


def responded(series):
    """True where a logged key is one of the buttons 1-9, under any of its names. False for no
    response (0, n/a) and for the scanner trigger (t)."""
    return pd.Series(series).map(lambda key: bool(_BUTTON.fullmatch(str(key).strip()))).astype(bool)


# Fallback button-press times from scored events.tsv rows (onset + RT)
def scored(events):
    if not {"response", "rt"} <= set(events):
        return np.array([])
    hit = responded(events.response)
    rt = pd.to_numeric(events.rt, errors="coerce")
    onset = pd.to_numeric(events.onset, errors="coerce")
    ok = hit & rt.notna() & (rt >= 0) & onset.notna()
    return (onset[ok] + rt[ok]).to_numpy(float)


def attach(ev, raw):
    """Trial RT is probe-relative in EvLab. Use the recorded key clock, never trial onset + RT.

    The logs count seconds from the trigger. Onsets corrected at import (AlignmentCorrection_s, for a task
    triggered well before or after the scan started) count from the first volume, so logged times are moved
    by the same amount before they are compared or used."""
    reading = "_task-readinglocalizer_" in raw.name
    if not reading and "_task-alm" not in raw.name:
        return ev
    side = raw.with_suffix(".json")
    meta = json.loads(side.read_text()) if side.exists() else {}
    moved = float(meta.get("AlignmentCorrection_s") or 0.0)
    root = next(p for p in raw.parents if p.name.startswith("sub-"))
    session = raw.parent.parent.name if raw.parent.parent != root else ""
    source = root.parent / "sourcedata" / root.name / session / "behavior" / "func"
    times = scored(ev)
    origin = "trial RT"
    # Reading localizer: recover actual key times from the Psychtoolbox .mat logs
    if reading:
        from scipy.io import loadmat

        origin = "missing probe clock"
        times = np.array([])
        trials = ev[ev.trial_type.isin(["sentence", "nonword"])]
        match = re.search(r"_run-(\d+)", raw.name)
        if match:
            candidates = sorted(source.glob(f"kan_langloc_*_fmri_run{int(match[1])}_set*_data.mat"))
        else:
            candidates = sorted(source.glob("kan_langloc_*_fmri_run*_set*_data.mat"))
        n_trials = len(trials)
        trial_onsets = pd.to_numeric(trials.onset, errors="coerce").to_numpy(float) if n_trials else np.array([])
        for path in candidates:
            if not n_trials:
                continue
            d = loadmat(path, simplify_cells=True)["subj_data"]
            start = float(d["run_onset"])
            onsets = np.atleast_1d(d["trial_onsets"]).astype(float) - start + moved
            # shift_events.py drops trials outside the scan. Those at the end may be missing because the scan
            # was cut short, those at the start only if the onsets were moved to before the first volume.
            first = int(np.argmin(abs(onsets - trial_onsets[0]))) if moved < 0 else 0
            here = slice(first, first + n_trials)
            if len(onsets[here]) < n_trials or not np.all(onsets[:first] < 0):
                continue
            if not np.allclose(onsets[here], trial_onsets, atol=0.003, rtol=0):
                continue
            if not np.all(onsets[here.stop:] > float(trial_onsets[-1])):
                continue
            if "TriggerGetSecs" in meta and abs(float(meta["TriggerGetSecs"]) - start) > 0.003:
                continue
            press = np.atleast_1d(d["probe_response"]).astype(float)[here]
            probe_onset = np.atleast_1d(d["probe_onset"]).astype(float)[here]
            if len(press) != n_trials or len(probe_onset) != n_trials:
                continue
            hit = press > 0
            if not np.array_equal(hit, responded(trials.response).to_numpy()):
                raise ValueError(f"{raw.name}: response log mismatch")
            rt_hit = pd.to_numeric(trials.rt.iloc[np.flatnonzero(hit)], errors="coerce").to_numpy(float)
            if not (np.isfinite(rt_hit).all() and np.allclose((press - probe_onset)[hit], rt_hit, atol=0.003)):
                raise ValueError(f"{raw.name}: probe clock mismatch")
            if origin != "missing probe clock":
                raise ValueError(f"{raw.name}: multiple matched probe clocks")
            times = press[hit] - start + moved
            origin = "recorded probe key time"
    # ALM tasks: pull all keyDown presses (including un-scored extras) from the diary log
    elif meta.get("AlmRunId") is not None and meta.get("AlmRunId") != "":
        pat = re.compile(r"^runId " + re.escape(str(meta["AlmRunId"])) + r" time ([\d.]+) keyDown (\S+)\s*$", re.M)
        max_t = float((pd.to_numeric(ev.onset, errors="coerce") + pd.to_numeric(ev.duration, errors="coerce").fillna(0.0)).max()) if len(ev) else np.inf
        diaries = {}  # press times -> diary; a second copy of the same log is no conflict
        for diary in sorted(source.glob("*diary*.txt")):
            logged = pd.DataFrame(pat.findall(diary.read_text(errors="replace")), columns=["time", "key"])
            keys = tuple(logged.time[responded(logged.key)].astype(float))
            if keys:
                diaries.setdefault(keys, diary.name)
        if len(diaries) > 1:
            raise ValueError(f"{raw.name}: run {meta['AlmRunId']} has different button presses in "
                             f"{len(diaries)} diaries ({', '.join(diaries.values())})")
        if diaries:
            keys = np.array(next(iter(diaries))) + moved
            if not len(times) or np.all(np.min(abs(keys[:, None] - times[None, :]), axis=0) <= 0.003):
                times = keys[(keys >= 0) & (keys <= max_t)]
                origin = "ALM diary including extra presses"
    ev.attrs.update(motor_onsets=times.tolist(), motor_source=origin)
    return ev


# Format recovered press times as impulse events for the GLM design matrix
def design_events(events):
    times = events.attrs.get("motor_onsets")
    if times is None:
        times = scored(events)
    return pd.DataFrame({"onset": np.array(times, float), "duration": 0.0, "trial_type": "press"})
