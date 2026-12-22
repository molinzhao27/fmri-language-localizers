#!/usr/bin/env python3
"""PNG frame sequences for three animations of one subject's ALM semantic language map.

  spin/      both inflated hemispheres turning 360 degrees, z-map projected onto the cortex
  sweep/     sagittal slices from the left to the right hemisphere
  timecourse/ the measured BOLD signal in left IFG and its right-hemisphere homologue, drawn
             volume by volume against the task blocks and the model fit

Frames go to derivatives/animations/sub-*/<name>/frame_*.png; encode them with ffmpeg.

Usage: animate.py SUBJECT [TASK] [CONTRAST]
"""

import sys
from pathlib import Path
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # code/
import firstlevel as fl

SPIN_FRAMES = 72
SWEEP_STEP_MM = 1.5
VMAX = 10
CONDITION_COLORS = ["#555555", "#2f5d8a", "#6e4b8a", "#2e7d5b", "#8a5a2b", "#7a3b4e"]


def clear_frames(folder):
    """An empty frame folder. ffmpeg would append frames left by a longer earlier run."""
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("frame_*.png"):
        old.unlink()


def task_columns(columns, spec):
    """Indices of the task's design columns, its baseline condition included where that is modelled."""
    conditions = [*spec["labels"], spec["baseline"][0]]
    return [i for i, col in enumerate(columns) if col.removesuffix("_derivative") in conditions]


def zmap_path(sub, task, contrast):
    return fl.OUT / f"sub-{sub}" / f"sub-{sub}_task-{task}_contrast-{contrast}_stat-z.nii.gz"


# Locate native FreeSurfer inflated, pial, white, and sulcal files for one hemisphere.
def surfaces(sub, hemi):
    out = {}
    for key, suffix in (
        ("inflated", f"hemi-{hemi}_inflated.surf.gii"),
        ("pial", f"hemi-{hemi}_pial.surf.gii"),
        ("white", f"hemi-{hemi}_white.surf.gii"),
        ("sulc", f"hemi-{hemi}_sulc.shape.gii"),
    ):
        path = fl.anat_file(sub, suffix)
        if path is None:
            raise FileNotFoundError(f"Missing native surface {suffix} for sub-{sub}")
        out[key] = str(path)
    return out


def spin_frame(args):
    from nilearn import plotting

    i, data, out, title = args
    turn = 360 * i / SPIN_FRAMES
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), subplot_kw={"projection": "3d"})
    fig.patch.set_facecolor("black")
    for ax, (hemi, (mesh, tex, sulc)) in zip(axes, data.items()):
        azim = 180 + turn if hemi == "L" else -turn
        plotting.plot_surf_stat_map(mesh, tex, bg_map=sulc, hemi="left" if hemi == "L" else "right",
                                    view=(10, azim),
                                    threshold=fl.Z_THRESHOLD, vmax=VMAX, cmap="cold_hot", colorbar=False,
                                    darkness=0.6, axes=ax, figure=fig, bg_on_data=True)
        ax.set_facecolor("black")
        ax.set_title(f"{'left' if hemi == 'L' else 'right'} hemisphere", color="white", fontsize=11)
    fig.suptitle(title, color="white", fontsize=13)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.88, wspace=0)
    fig.savefig(out / f"frame_{i:04d}.png", dpi=110, facecolor="black")
    plt.close(fig)


# Render 360-degree rotating inflated-hemisphere frames in parallel.
def spin(sub, zmap, out, title):
    from nilearn import surface

    data = {}
    for hemi in "LR":
        s = surfaces(sub, hemi)
        tex = surface.vol_to_surf(zmap, s["pial"], inner_mesh=s["white"], kind="depth", n_samples=10)
        data[hemi] = (surface.load_surf_mesh(s["inflated"]), tex, surface.load_surf_data(s["sulc"]))
    clear_frames(out)
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(spin_frame, [(i, data, out, title) for i in range(SPIN_FRAMES)]))


def sweep_frame(args):
    from nilearn import plotting

    i, x, zmap, t1w, out, title = args
    fig = plt.figure(figsize=(6.4, 5.8), facecolor="black")
    display = plotting.plot_stat_map(zmap, bg_img=t1w, threshold=fl.Z_THRESHOLD, vmax=VMAX,
                                     display_mode="x", cut_coords=[x], black_bg=True, annotate=False,
                                     colorbar=True, figure=fig, axes=[0, 0, 1, 0.88])
    hemi = "left" if x < 0 else "right"
    fig.suptitle(f"{title}\nx = {x:+.0f} mm ({hemi} hemisphere)", color="white", fontsize=12)
    display.savefig(out / f"frame_{i:04d}.png", dpi=110)
    display.close()
    plt.close("all")


# Render sagittal slice frames sweeping left-to-right across the brain mask.
def sweep(sub, zmap, out, title):
    t1w_path = fl.anat_file(sub, "desc-preproc_T1w.nii.gz")
    t1w = str(t1w_path) if t1w_path is not None else None
    brain_path = fl.anat_file(sub, "desc-brain_mask.nii.gz")
    if brain_path is None:
        raise FileNotFoundError(f"Missing native brain mask for sub-{sub}")
    brain = nib.load(brain_path)
    xs = fl.apply_affine(brain.affine, np.argwhere(np.asarray(brain.dataobj) > 0))[:, 0]
    cuts = np.arange(xs.min() + 4, xs.max() - 4, SWEEP_STEP_MM)
    clear_frames(out)
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(sweep_frame, [(i, x, zmap, t1w, out, title) for i, x in enumerate(cuts)]))


def roi_peak(z, dseg, labels):
    """Voxel index of the highest finite z inside the given labels, or None if the ROI is empty."""
    in_roi = np.isin(dseg, labels) & np.isfinite(z)
    if not in_roi.any():
        return None
    masked = np.where(in_roi, z, -np.inf)
    return tuple(int(i) for i in np.unravel_index(int(np.argmax(masked)), z.shape))


# Plot confound-cleaned BOLD time courses and model fit at left/right IFG peak voxels.
def timecourse(sub, task, zmap, out, title):
    from nilearn.glm.first_level import make_first_level_design_matrix
    from nilearn.image import resample_to_img, smooth_img

    spec = fl.TASKS[task]
    bolds = fl.usable_runs(sub, task)
    if not bolds:
        raise FileNotFoundError(f"No usable runs for sub-{sub} task-{task}")
    bold = bolds[0]
    tr, slice_ref = fl.timing(bold)
    img = smooth_img(str(bold), fl.SMOOTHING_FWHM)
    zimg = nib.load(zmap)
    if img.shape[:3] != zimg.shape[:3] or not np.allclose(img.affine, zimg.affine, atol=1e-3):
        img = resample_to_img(img, zimg, force_resample=True, copy_header=True)
    dseg_path = fl.anat_file(sub, "desc-aparcaseg_dseg.nii.gz")
    if dseg_path is None:
        raise FileNotFoundError(f"Missing native aparc+aseg segmentation for sub-{sub}")
    dseg = np.asarray(resample_to_img(dseg_path, zimg, interpolation="nearest",
                                      force_resample=True, copy_header=True).dataobj)
    z = zimg.get_fdata()
    ifg = fl.LANGUAGE_ROIS["IFG"]
    peaks = {}
    for name, offset in (("left IFG", 1000), ("right IFG", 2000)):
        ijk = roi_peak(z, dseg, [offset + n for n in ifg])
        if ijk is None:
            warnings.warn(f"sub-{sub}: empty ROI for {name}; skipping", UserWarning, stacklevel=2)
        else:
            peaks[name] = ijk
    if not peaks:
        raise ValueError(f"sub-{sub}: no valid IFG ROI voxels found in {zmap}")

    events = fl.task_events(bold, spec["conditions"], model_presses=spec.get("model_presses", False))
    confounds = fl.confounds_for(str(bold).split("_space-")[0] + "_desc-confounds_timeseries.tsv")[0]
    n = img.shape[3]
    frame_times = (np.arange(n) + slice_ref) * tr
    dm = make_first_level_design_matrix(frame_times, events, hrf_model=fl.HRF_MODEL, drift_model="cosine",
                                        high_pass=fl.high_pass(spec), add_regs=confounds.to_numpy(),
                                        add_reg_names=list(confounds.columns))
    X = dm.to_numpy()
    task_idx = task_columns(dm.columns, spec)
    nuisance_idx = [i for i in range(X.shape[1]) if i not in task_idx and dm.columns[i] != "constant"]

    data = np.asarray(img.dataobj)
    traces = {}
    for name, ijk in peaks.items():
        y = data[ijk].astype(float)
        y_mean = float(y.mean())
        if not np.isfinite(y_mean) or abs(y_mean) <= 1e-12:
            warnings.warn(f"sub-{sub}: zero/non-finite BOLD mean at {name} voxel {ijk}; skipping",
                          UserWarning, stacklevel=2)
            continue
        y = 100 * (y / y_mean - 1)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        clean = y - X[:, nuisance_idx] @ beta[nuisance_idx]
        fit = X[:, task_idx] @ beta[task_idx] if task_idx else np.zeros(n, dtype=float)
        traces[name] = (clean - clean.mean(), fit, z[ijk])
    if not traces:
        raise ValueError(f"sub-{sub}: no valid BOLD traces extracted for {task}")
    fit_offset = {k: fit.mean() for k, (_, fit, _) in traces.items()}

    cond_labels = spec["labels"]
    cond_colors = {c: CONDITION_COLORS[idx % len(CONDITION_COLORS)] for idx, c in enumerate(cond_labels)}
    shaded_events = events[events["trial_type"].isin(cond_labels)]
    cond_patches = [mpatches.Patch(color=cond_colors[c], alpha=0.6, label=cond_labels[c]) for c in cond_labels]
    baseline_name = spec["baseline"][1]

    clear_frames(out)
    t = frame_times  # the times the design (and so the block shading) is built at
    colors = {"left IFG": "#ff7b39", "right IFG": "#4fb3ff"}
    ylim = max(np.abs(c).max() for c, _, _ in traces.values()) * 1.1
    if not np.isfinite(ylim) or ylim <= 0:
        ylim = 1.0
    for i in range(1, n + 1):
        fig, axes = plt.subplots(len(traces), 1, figsize=(10, 2.8 * len(traces)), sharex=True,
                                 facecolor="black", squeeze=False)
        axes = axes[:, 0]
        for ax, (name, (clean, fit, zpeak)) in zip(axes, traces.items()):
            ax.set_facecolor("black")
            for _, ev in shaded_events.iterrows():
                ax.axvspan(ev.onset, ev.onset + ev.duration, color=cond_colors[ev.trial_type], alpha=0.55, lw=0)
            ax.plot(t[:i], clean[:i], color=colors[name], lw=1.6, label="measured BOLD")
            ax.plot(t[:i], fit[:i] - fit_offset[name], color="white", lw=1.2, ls="--", label="model fit")
            ax.plot(t[i - 1], clean[i - 1], "o", color=colors[name], ms=6)
            ax.set_ylim(-ylim, ylim)
            ax.set_xlim(0, t[-1])
            ax.set_ylabel("% signal", color="white")
            ax.set_title(f"{name} peak voxel (z = {zpeak:.1f})", color="white", fontsize=11, loc="left")
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_color("#888888")
        line_handles, _ = axes[0].get_legend_handles_labels()
        axes[0].legend(handles=line_handles + cond_patches, loc="upper right", facecolor="black",
                       labelcolor="white", fontsize=8, framealpha=0.7, ncol=2 if len(cond_patches) > 2 else 1)
        cond_summary = ", ".join(cond_labels.values())
        axes[-1].set_xlabel(f"time (s)   shaded: {cond_summary} (unshaded = {baseline_name})", color="white")
        fig.suptitle(f"{title}   volume {i}/{n}", color="white", fontsize=13)
        fig.tight_layout()
        fig.savefig(out / f"frame_{i - 1:04d}.png", dpi=100, facecolor="black")
        plt.close(fig)


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", message="The following conditions contain events with null duration.*")
    if len(sys.argv) < 2:
        raise SystemExit("Usage: animate.py SUBJECT [TASK] [CONTRAST]")
    sub = sys.argv[1].removeprefix("sub-")
    task = sys.argv[2] if len(sys.argv) > 2 else "almsemanticvisual"
    if task not in fl.TASKS:
        raise SystemExit(f"Unknown task: {task}")
    default_contrast = next(iter(fl.TASKS[task]["contrasts"]))
    contrast = sys.argv[3] if len(sys.argv) > 3 else default_contrast
    zmap = str(zmap_path(sub, task, contrast))
    out = fl.ROOT / "derivatives" / "animations" / f"sub-{sub}"
    title = f"sub-{sub}  {task}  {contrast.replace('_gt_', ' > ')}"
    spin(sub, zmap, out / "spin", title)
    sweep(sub, zmap, out / "sweep", title)
    timecourse(sub, task, zmap, out / "timecourse", f"sub-{sub}  {task}")
    print(f"frames in {out}")


if __name__ == "__main__":
    main()
