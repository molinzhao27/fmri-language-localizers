"""Recover physical button events without modifying trial scoring or the raw delivery."""

import json
import re

import numpy as np
import pandas as pd


# Fallback button-press times from scored events.tsv rows (onset + RT)
def scored(events):
    if not {"response", "rt"} <= set(events):
        return np.array([])
    hit = pd.to_numeric(events.response.astype(str).str.rstrip("!"), errors="coerce") == 1
    rt = pd.to_numeric(events.rt, errors="coerce")
    ok = hit & rt.notna() & (rt >= 0)
    return (events.onset[ok] + rt[ok]).to_numpy(float)


def attach(ev, raw):
    """Trial RT is probe-relative in EvLab. Use the recorded key clock, never trial onset + RT."""
    reading = "_task-readinglocalizer_" in raw.name
    if not reading and "_task-alm" not in raw.name:
        return ev
    side = raw.with_suffix(".json")
    meta = json.loads(side.read_text()) if side.exists() else {}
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
        candidates = (
            sorted(source.glob(f"kan_langloc_*_fmri_run{int(match[1])}_set*_data.mat")) if match else []
        )
        for path in candidates:
            d = loadmat(path, simplify_cells=True)["subj_data"]
            start = float(d["run_onset"])
            onsets = np.atleast_1d(d["trial_onsets"]) - start
            if len(onsets) != len(trials) or not np.allclose(onsets, trials.onset, atol=0.003, rtol=0):
                continue
            if "TriggerGetSecs" in meta and abs(float(meta["TriggerGetSecs"]) - start) > 0.003:
                continue
            press = np.atleast_1d(d["probe_response"])
            hit = press > 0
            if not np.array_equal(hit, pd.to_numeric(trials.response, errors="coerce") == 1):
                raise ValueError(f"{raw.name}: response log mismatch")
            if not np.allclose((press - d["probe_onset"])[hit], trials.rt.to_numpy(float)[hit], atol=0.003):
                raise ValueError(f"{raw.name}: probe clock mismatch")
            if origin != "missing probe clock":
                raise ValueError(f"{raw.name}: multiple matched probe clocks")
            times = press[hit] - start
            origin = "recorded probe key time"
    # ALM tasks: pull all keyDown presses (including un-scored extras) from the diary log
    elif meta.get("AlmRunId") and len(times):
        pat = re.compile(
            r"^runId " + re.escape(str(meta["AlmRunId"])) + r" time ([\d.]+) keyDown 1!?\s*$", re.M
        )
        for diary in sorted(source.glob("*diary*.txt")):
            keys = np.array([float(t) for t in pat.findall(diary.read_text(errors="replace"))])
            if len(keys) and np.all(np.min(abs(keys[:, None] - times[None, :]), axis=0) <= 0.003):
                times = keys[(keys >= 0) & (keys <= (ev.onset + ev.duration).max())]
                origin = "ALM diary including extra presses"
                break
    ev.attrs.update(motor_onsets=times.tolist(), motor_source=origin)
    return ev


# Format recovered press times as impulse events for the GLM design matrix
def design_events(events):
    times = events.attrs.get("motor_onsets")
    if times is None:
        times = scored(events)
    return pd.DataFrame({"onset": np.array(times, float), "duration": 0.0, "trial_type": "press"})
