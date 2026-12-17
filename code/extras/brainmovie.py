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

FRAMES_PER_VOLUME = 2
CYCLE_STEP_S = 0.5
THRESHOLD_PSC = 0.4
VMAX_RUN, VMAX_CYCLE = 2.0, 1.5
WORKERS = 12
BLOCK_COLORS = {"language": "#d9822b", "control": "#3b6ea8"}

_meshes, _ctx = {}, {}


def _init(meshes, ctx):
    _meshes.update(meshes)
    _ctx.update(ctx)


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
def run_timeline(ax, fig, t_now, vmax, events, raw, presses, t_end, title):
    style(ax)
    for _, b in events.iterrows():
        ax.axvspan(b.onset, b.onset + b.duration, color=BLOCK_COLORS[b.trial_type], alpha=0.55, lw=0)
    ax.vlines(presses, 0.0, 0.35, color="white", lw=0.8)
    ax.axvline(t_now, color="white", lw=2)
    ax.set_xlim(0, t_end)
    ax.set_ylim(0, 1)
    ax.set_xlabel("time (s)     white ticks = 'yes' button presses", color="white", fontsize=9)
    trial = raw[(raw.onset <= t_now) & (raw.onset + raw.duration > t_now)]
    if len(trial):
        kind, answer = trial.iloc[0].trial_type.split("_")
        label = f"on screen: {kind.upper()} trial ({answer})"
    else:
        label = "on screen: fixation"
    fig.text(0.06, 0.235, label, color=BLOCK_COLORS.get(label.split()[2].lower(), "white"), fontsize=13,
             weight="bold")
    fig.text(0.94, 0.235, f"t = {t_now:5.1f} s", color="white", fontsize=12, ha="right")
    fig.text(0.5, 0.965, title, color="white", fontsize=13, ha="center", va="top")
    fig.text(0.5, 0.925, f"BOLD % signal change (orange/yellow up, blue down; colour at {THRESHOLD_PSC}-{vmax}%). "
             "The blood-flow response lags the stimulus by ~5 s.", color="#bbbbbb", fontsize=9, ha="center",
             va="top")


# Draw the averaged language-to-control cycle timeline.
def cycle_timeline(ax, fig, t_now, vmax, length, n_blocks, title):
    style(ax)
    half = length / 2
    ax.axvspan(0, half, color=BLOCK_COLORS["language"], alpha=0.55, lw=0)
    ax.axvspan(half, length, color=BLOCK_COLORS["control"], alpha=0.55, lw=0)
    ax.text(half / 2, 0.5, "LANGUAGE block", color="white", ha="center", va="center", fontsize=11)
    ax.text(1.5 * half, 0.5, "CONTROL block", color="white", ha="center", va="center", fontsize=11)
    ax.axvline(t_now, color="white", lw=2)
    ax.set_xlim(0, length)
    ax.set_ylim(0, 1)
    ax.set_xlabel("seconds since language block onset", color="white", fontsize=9)
    fig.text(0.94, 0.235, f"t = {t_now:4.1f} s", color="white", fontsize=12, ha="right")
    fig.text(0.5, 0.965, title, color="white", fontsize=13, ha="center", va="top")
    fig.text(0.5, 0.925, f"average of {n_blocks} language -> control cycles; BOLD % signal change "
             f"(colour at {THRESHOLD_PSC}-{vmax}%). The response lags the stimulus by ~5 s.",
             color="#bbbbbb", fontsize=9, ha="center", va="top")


# Clean BOLD time series, project to pial surface, and render full-run and cycle-averaged movie frames.
def main():
    from nilearn import surface
    from nilearn.maskers import NiftiMasker

    warnings.filterwarnings("ignore")
    sub = sys.argv[1]
    task = sys.argv[2] if len(sys.argv) > 2 else "almsemanticvisual"
    run_index = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    bold = fl.runs_for(sub, task)[run_index]
    tr, slice_ref = fl.timing(bold)
    conditions = {"language": ["language_match", "language_mismatch"],
                  "control": ["control_match", "control_mismatch"]}

    confounds = fl.confounds_for(str(bold).split("_space-")[0] + "_desc-confounds_timeseries.tsv")[0]
    masker = NiftiMasker(mask_img=str(bold).replace("desc-preproc_bold", "desc-brain_mask"),
                         smoothing_fwhm=fl.SMOOTHING_FWHM, standardize="psc", high_pass=fl.high_pass(fl.TASKS[task]),
                         t_r=tr, detrend=False)
    cleaned = masker.inverse_transform(masker.fit_transform(str(bold), confounds=confounds.to_numpy()))

    anat = next(fl.FMRIPREP.glob(f"sub-{sub}/**/anat"))
    find = lambda hemi, kind: str(next(anat.glob(f"sub-{sub}*_hemi-{hemi}_{kind}")))
    meshes, data = {}, {}
    for hemi in "LR":
        pial, white = find(hemi, "pial.surf.gii"), find(hemi, "white.surf.gii")
        data[hemi] = surface.vol_to_surf(cleaned, pial, inner_mesh=white, kind="depth", n_samples=6)
        curv = surface.load_surf_data(find(hemi, "curv.shape.gii"))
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
    resp = pd.to_numeric(raw["response"], errors="coerce")
    rt = pd.to_numeric(raw["rt"], errors="coerce")
    presses = (raw["onset"] + rt)[(resp == 1) & rt.notna()].to_numpy()
    out = fl.ROOT / "derivatives" / "animations" / f"sub-{sub}" / f"movie-{task}"
    title = f"sub-{sub}  {task}"
    jobs = []

    # Light 3-volume temporal smoothing for the full-run animation.
    kernel = np.array([0.25, 0.5, 0.25])
    smooth = {h: np.apply_along_axis(lambda x: np.convolve(x, kernel, mode="same"), 1, d) for h, d in data.items()}
    times = np.arange(0, n * tr, tr / FRAMES_PER_VOLUME)
    (out / "run").mkdir(parents=True, exist_ok=True)
    for i, t in enumerate(times):
        tex = {h: at([t], s)[:, 0] for h, s in smooth.items()}
        jobs.append((out / "run" / f"frame_{i:04d}.png", tex, "run", t))

    # Average across complete language->control cycles to suppress single-block noise.
    lang = events[events.trial_type == "language"]
    length = float(np.median(np.diff(lang.onset)))
    onsets = [o for o in lang.onset if o + length <= sample_t[-1]]
    offsets = np.arange(0, length, CYCLE_STEP_S)
    cycle = {h: np.mean([at(o + offsets, d) for o in onsets], axis=0) for h, d in data.items()}
    (out / "cycle").mkdir(parents=True, exist_ok=True)
    for i, t in enumerate(offsets):
        jobs.append((out / "cycle" / f"frame_{i:04d}.png", {h: c[:, i] for h, c in cycle.items()}, "cycle", t))

    ctx = {"run": dict(events=events, raw=raw, presses=presses, t_end=n * tr, title=title),
           "cycle": dict(length=length, n_blocks=len(onsets), title=title)}
    with ProcessPoolExecutor(WORKERS, initializer=_init, initargs=(meshes, ctx)) as pool:
        list(pool.map(render, jobs, chunksize=4))
    print(f"{len(times)} run frames, {len(offsets)} cycle frames ({len(onsets)} cycles) in {out}")


if __name__ == "__main__":
    main()
