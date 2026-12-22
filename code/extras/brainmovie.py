#!/usr/bin/env python3
"""Frames for a "brain movie": cleaned BOLD signal painted on the cortical surface over time.

Both hemispheres are seen from the side (pial surface shaded by curvature, i.e. the brain as it looks from outside
the skull). The BOLD run is smoothed (5 mm), cleaned of motion/noise confounds and slow drift,
scaled to % signal change and sampled onto the cortex. A timeline underneath shows which block
and trial was on screen.

  run/    the whole run, volume by volume (light 3-volume temporal smoothing)
  cycle/  the average of every language -> control cycle in the run, so noise cancels out

Frames go to derivatives/animations/sub-*/movie-<task>/{run,cycle}/frame_*.png.

Usage: brainmovie.py SUBJECT [TASK] [RUN_INDEX]
"""

import sys
from pathlib import Path
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # code/
import firstlevel as fl
from animate import clear_frames

FRAMES_PER_VOLUME = 2
CYCLE_STEP_S = 0.5
THRESHOLD_PSC = 0.4
VMAX_RUN, VMAX_CYCLE = 2.0, 1.5
WORKERS = 12
BLOCK_COLORS = {"language": "#d9822b", "control": "#3b6ea8"}
EXTRA_COLORS = ["#d9822b", "#3b6ea8", "#6f9f43", "#9b59b6", "#c0392b", "#16a085"]

_meshes, _ctx = {}, {}


def _init(meshes, ctx):
    _meshes.update(meshes)
    _ctx.update(ctx)


def task_conditions(task):
    """Build condition-to-raw-trial-type mapping, colors, and optional (primary, control) cycle pair."""
    if task not in fl.TASKS:
        raise ValueError(f"Unknown task: {task}")
    spec = fl.TASKS[task]
    if task in ("almsemanticvisual", "almrhymevisual"):
        conditions = {
            "language": ["language_match", "language_mismatch"],
            "control": ["control_match", "control_mismatch"],
        }
        cycle_pair = ("language", "control")
    elif task in ("almsentencecompletion", "almwordgeneration"):
        conditions = {"task": ["task"], "control": ["control"]}
        cycle_pair = ("task", "control")
    else:
        conditions = {k: list(spec["conditions"][k]) for k in spec["labels"]}
        cycle_pair = None
    colors = {
        k: BLOCK_COLORS.get(k, EXTRA_COLORS[i % len(EXTRA_COLORS)])
        for i, k in enumerate(conditions)
    }
    return conditions, colors, cycle_pair


def smooth_timeseries(data, kernel=(0.25, 0.5, 0.25)):
    """1D temporal smoothing along axis=1 with edge replication (eliminating boundary zero-attenuation)."""
    k = np.asarray(kernel, dtype=float)
    k = k / k.sum()
    arr = np.asarray(data, dtype=float)
    if arr.shape[1] < 2:
        return arr.copy()
    pad = len(k) // 2
    padded = np.pad(arr, ((0, 0), (pad, pad)), mode="edge")
    out = np.zeros_like(arr)
    for offset, weight in enumerate(k):
        out += weight * padded[:, offset : offset + arr.shape[1]]
    return out


def find_anat(sub, hemi, kind):
    path = fl.anat_file(sub, f"hemi-{hemi}_{kind}")
    if path is None:
        raise FileNotFoundError(f"Missing native surface hemi-{hemi}_{kind} for sub-{sub}")
    return str(path)


# Render one movie frame showing both lateral pial hemispheres above the task timeline.
def render(args):
    from nilearn import plotting

    path, textures, kind, t_now = args
    vmax = VMAX_RUN if kind == "run" else VMAX_CYCLE
    fig = plt.figure(figsize=(12, 6.4), facecolor="black")
    for k, hemi in enumerate("LR"):
        ax = fig.add_axes([0.5 * k, 0.25, 0.5, 0.66], projection="3d")
        mesh, sulc = _meshes[hemi]
        plotting.plot_surf_stat_map(mesh, textures[hemi], bg_map=sulc, hemi="left" if hemi == "L" else "right",
                                    view="lateral", threshold=THRESHOLD_PSC, vmax=vmax, cmap="cold_hot",
                                    colorbar=False, darkness=None, axes=ax, figure=fig, bg_on_data=True)
        ax.set_facecolor("black")
        ax.set_box_aspect(None, zoom=1.45)
        ax.set_title(f"{'left' if hemi == 'L' else 'right'} hemisphere", color="white", fontsize=12, y=0.95)
    timeline = run_timeline if kind == "run" else cycle_timeline
    timeline(fig.add_axes([0.06, 0.08, 0.88, 0.13]), fig, t_now, vmax, **_ctx[kind])
    fig.savefig(path, dpi=100, facecolor="black")
    plt.close(fig)


def style(ax):
    ax.set_facecolor("black")
    ax.tick_params(colors="white", labelsize=9)
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#666666")


# Draw the full-run block timeline with button-press ticks and current-trial caption.
def run_timeline(ax, fig, t_now, vmax, events, raw, presses, t_end, title, block_colors, baseline_name):
    style(ax)
    for _, b in events.iterrows():
        ax.axvspan(b.onset, b.onset + b.duration, color=block_colors.get(b.trial_type, "#888888"), alpha=0.55, lw=0)
    if len(presses):
        ax.vlines(presses, 0.0, 0.35, color="white", lw=0.8)
    ax.axvline(t_now, color="white", lw=2)
    ax.set_xlim(0, t_end)
    ax.set_ylim(0, 1)
    xlabel = "time (s)     white ticks = button presses" if len(presses) else "time (s)"
    ax.set_xlabel(xlabel, color="white", fontsize=9)
    trial = raw[(raw.onset <= t_now) & (raw.onset + raw.duration > t_now)]
    if len(trial):
        tt = str(trial.iloc[0].trial_type)
        if "_" in tt and tt.split("_", 1)[0] in block_colors:
            kind, answer = tt.split("_", 1)
            label = f"on screen: {kind.upper()} trial ({answer})"
            color = block_colors.get(kind, "white")
        else:
            label = f"on screen: {tt}"
            color = block_colors.get(tt, "white")
    else:
        label = f"on screen: {baseline_name}"
        color = "white"
    fig.text(0.06, 0.235, label, color=color, fontsize=13, weight="bold")
    fig.text(0.94, 0.235, f"t = {t_now:5.1f} s", color="white", fontsize=12, ha="right")
    fig.text(0.5, 0.965, title, color="white", fontsize=13, ha="center", va="top")
    fig.text(0.5, 0.925, f"BOLD % signal change (orange/yellow up, blue down; colour at {THRESHOLD_PSC}-{vmax}%). "
             "The blood-flow response lags the stimulus by ~5 s.", color="#bbbbbb", fontsize=9, ha="center",
             va="top")


# Draw the averaged two-condition cycle timeline.
def cycle_timeline(ax, fig, t_now, vmax, length, n_blocks, title, cycle_pair, block_colors):
    style(ax)
    primary, secondary = cycle_pair
    half = length / 2
    ax.axvspan(0, half, color=block_colors.get(primary, "#d9822b"), alpha=0.55, lw=0)
    ax.axvspan(half, length, color=block_colors.get(secondary, "#3b6ea8"), alpha=0.55, lw=0)
    ax.text(half / 2, 0.5, f"{primary.upper()} block", color="white", ha="center", va="center", fontsize=11)
    ax.text(1.5 * half, 0.5, f"{secondary.upper()} block", color="white", ha="center", va="center", fontsize=11)
    ax.axvline(t_now, color="white", lw=2)
    ax.set_xlim(0, length)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"seconds since {primary} block onset", color="white", fontsize=9)
    fig.text(0.94, 0.235, f"t = {t_now:4.1f} s", color="white", fontsize=12, ha="right")
    fig.text(0.5, 0.965, title, color="white", fontsize=13, ha="center", va="top")
    fig.text(0.5, 0.925, f"average of {n_blocks} {primary} -> {secondary} cycles; BOLD % signal change "
             f"(colour at {THRESHOLD_PSC}-{vmax}%). The response lags the stimulus by ~5 s.",
             color="#bbbbbb", fontsize=9, ha="center", va="top")


# Clean BOLD time series, project to pial surface, and render full-run and cycle-averaged movie frames.
def main():
    from nilearn import surface
    from nilearn.maskers import NiftiMasker

    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    if len(sys.argv) < 2:
        raise SystemExit("Usage: brainmovie.py SUBJECT [TASK] [RUN_INDEX]")
    sub = sys.argv[1].removeprefix("sub-")
    task = sys.argv[2] if len(sys.argv) > 2 else "almsemanticvisual"
    run_index = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    if task not in fl.TASKS:
        raise SystemExit(f"Unknown task: {task}")
    bolds = fl.usable_runs(sub, task)
    if not bolds:
        raise SystemExit(f"No usable runs for sub-{sub} task-{task}")
    if run_index < 0 or run_index >= len(bolds):
        raise SystemExit(f"Run index {run_index} out of range for sub-{sub} task-{task} ({len(bolds)} usable run(s))")
    bold = bolds[run_index]
    tr, slice_ref = fl.timing(bold)
    conditions, block_colors, cycle_pair = task_conditions(task)
    baseline_name = fl.TASKS[task]["baseline"][1]

    confounds = fl.confounds_for(str(bold).split("_space-")[0] + "_desc-confounds_timeseries.tsv")[0]
    masker = NiftiMasker(mask_img=str(bold).replace("desc-preproc_bold", "desc-brain_mask"),
                         smoothing_fwhm=fl.SMOOTHING_FWHM, standardize="psc", high_pass=fl.high_pass(fl.TASKS[task]),
                         t_r=tr, detrend=False)
    cleaned = masker.inverse_transform(masker.fit_transform(str(bold), confounds=confounds.to_numpy()))

    meshes, data = {}, {}
    for hemi in "LR":
        pial, white = find_anat(sub, hemi, "pial.surf.gii"), find_anat(sub, hemi, "white.surf.gii")
        data[hemi] = surface.vol_to_surf(cleaned, pial, inner_mesh=white, kind="depth", n_samples=6)
        curv = surface.load_surf_data(find_anat(sub, hemi, "curv.shape.gii"))
        meshes[hemi] = (surface.load_surf_mesh(pial), 0.5 - 0.3 * np.tanh(4 * curv))
    n = data["L"].shape[1]
    sample_t = (np.arange(n) + slice_ref) * tr

    def at(times, series):
        """Linear interpolation of every vertex's time series at the given times."""
        pos = np.clip((np.asarray(times) - sample_t[0]) / tr, 0, n - 1)
        i0 = np.floor(pos).astype(int)
        i1 = np.minimum(i0 + 1, n - 1)
        w = pos - i0
        return series[:, i0] * (1 - w) + series[:, i1] * w

    raw = fl.events_for(bold)
    events = fl.blocks(raw, conditions)
    press_df = fl.press_events(raw)
    presses = press_df["onset"].to_numpy(dtype=float) if len(press_df) else np.array([], dtype=float)
    out = fl.ROOT / "derivatives" / "animations" / f"sub-{sub}" / f"movie-{task}"
    title = f"sub-{sub}  {task}"
    jobs = []

    # Light 3-volume edge-replicated temporal smoothing for the full-run animation.
    smooth = {h: smooth_timeseries(d, kernel=(0.25, 0.5, 0.25)) for h, d in data.items()}
    times = np.arange(0, n * tr, tr / FRAMES_PER_VOLUME)
    for kind in ("run", "cycle"):  # both, because not every run has a cycle to replace an old one
        clear_frames(out / kind)
    for i, t in enumerate(times):
        tex = {h: at([t], s)[:, 0] for h, s in smooth.items()}
        jobs.append((out / "run" / f"frame_{i:04d}.png", tex, "run", t))

    ctx = {
        "run": dict(
            events=events,
            raw=raw,
            presses=presses,
            t_end=n * tr,
            title=title,
            block_colors=block_colors,
            baseline_name=baseline_name,
        )
    }

    # Average across complete two-condition cycles for alternating ALM block designs.
    offsets, onsets = np.array([], dtype=float), []
    if cycle_pair is not None:
        primary_blocks = events[events.trial_type == cycle_pair[0]]
        diffs = np.diff(primary_blocks.onset.to_numpy(dtype=float))
        if len(diffs):
            length = float(np.median(diffs))
            onsets = [float(o) for o in primary_blocks.onset if o + length <= sample_t[-1]]
            if onsets and np.isfinite(length) and length > 0:
                offsets = np.arange(0, length, CYCLE_STEP_S)
                cycle = {h: np.mean([at(o + offsets, d) for o in onsets], axis=0) for h, d in data.items()}
                for i, t in enumerate(offsets):
                    jobs.append((out / "cycle" / f"frame_{i:04d}.png", {h: c[:, i] for h, c in cycle.items()}, "cycle", t))
                ctx["cycle"] = dict(
                    length=length,
                    n_blocks=len(onsets),
                    title=title,
                    cycle_pair=cycle_pair,
                    block_colors=block_colors,
                )
    else:
        print(f"Skipping cycle average for {task} (only defined for alternating two-condition ALM block cycles)", flush=True)

    with ProcessPoolExecutor(WORKERS, initializer=_init, initargs=(meshes, ctx)) as pool:
        list(pool.map(render, jobs, chunksize=4))
    print(f"{len(times)} run frames, {len(offsets)} cycle frames ({len(onsets)} cycles) in {out}")


if __name__ == "__main__":
    main()
