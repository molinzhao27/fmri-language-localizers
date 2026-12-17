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
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # code/
import firstlevel as fl

SPIN_FRAMES = 72
SWEEP_STEP_MM = 1.5
VMAX = 10


def zmap_path(sub, task, contrast):
    return fl.OUT / f"sub-{sub}" / f"sub-{sub}_task-{task}_contrast-{contrast}_stat-z.nii.gz"


# Locate native FreeSurfer inflated, pial, white, and sulcal files for one hemisphere.
def surfaces(sub, hemi):
    anat = next(fl.FMRIPREP.glob(f"sub-{sub}/**/anat"))
    get = lambda kind: str(next(anat.glob(f"sub-{sub}*_hemi-{hemi}_{kind}")))
    return {k: get(f"{k}.surf.gii") for k in ("inflated", "pial", "white")} | {"sulc": get("sulc.shape.gii")}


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
    out.mkdir(parents=True, exist_ok=True)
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
    t1w = str(fl.anat_file(sub, "desc-preproc_T1w.nii.gz"))
    brain = nib.load(fl.anat_file(sub, "desc-brain_mask.nii.gz"))
    xs = fl.apply_affine(brain.affine, np.argwhere(np.asarray(brain.dataobj) > 0))[:, 0]
    cuts = np.arange(xs.min() + 4, xs.max() - 4, SWEEP_STEP_MM)
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(sweep_frame, [(i, x, zmap, t1w, out, title) for i, x in enumerate(cuts)]))


def roi_peak(z, dseg, labels):
    """Voxel index of the highest z inside the given labels."""
    masked = np.where(np.isin(dseg, labels), z, -np.inf)
    return np.unravel_index(np.argmax(masked), z.shape)


# Plot confound-cleaned BOLD time courses and model fit at left/right IFG peak voxels.
def timecourse(sub, task, zmap, out, title):
    from nilearn.glm.first_level import make_first_level_design_matrix
    from nilearn.image import resample_to_img, smooth_img

    bold = fl.runs_for(sub, task)[0]
    tr, slice_ref = fl.timing(bold)
    img = smooth_img(str(bold), fl.SMOOTHING_FWHM)
    zimg = nib.load(zmap)
    dseg = np.asarray(resample_to_img(fl.anat_file(sub, "desc-aparcaseg_dseg.nii.gz"), zimg,
                                      interpolation="nearest", force_resample=True, copy_header=True).dataobj)
    z = zimg.get_fdata()
    ifg = fl.LANGUAGE_ROIS["IFG"]
    peaks = {"left IFG": roi_peak(z, dseg, [1000 + n for n in ifg]),
             "right IFG": roi_peak(z, dseg, [2000 + n for n in ifg])}

    events = fl.task_events(bold, fl.TASKS[task]["conditions"])
    confounds = fl.confounds_for(str(bold).split("_space-")[0] + "_desc-confounds_timeseries.tsv")[0]
    n = img.shape[3]
    frame_times = (np.arange(n) + slice_ref) * tr
    dm = make_first_level_design_matrix(frame_times, events, hrf_model="spm", drift_model="cosine",
                                        high_pass=fl.high_pass(fl.TASKS[task]), add_regs=confounds.to_numpy(),
                                        add_reg_names=list(confounds.columns))
    task_cols = list(fl.TASKS[task]["conditions"])
    X = dm.to_numpy()
    task_idx = [dm.columns.get_loc(c) for c in task_cols]
    nuisance_idx = [i for i in range(X.shape[1]) if i not in task_idx and dm.columns[i] != "constant"]

    data = np.asarray(img.dataobj)
    traces = {}
    for name, ijk in peaks.items():
        y = data[ijk].astype(float)
        y = 100 * (y / y.mean() - 1)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        clean = y - X[:, nuisance_idx] @ beta[nuisance_idx]
        traces[name] = (clean - clean.mean(), X[:, task_idx] @ beta[task_idx], z[ijk])
    fit_offset = {k: fit.mean() for k, (_, fit, _) in traces.items()}

    out.mkdir(parents=True, exist_ok=True)
    t = frame_times  # the times the design (and so the block shading) is built at
    colors = {"left IFG": "#ff7b39", "right IFG": "#4fb3ff"}
    ylim = max(np.abs(c).max() for c, _, _ in traces.values()) * 1.1
    for i in range(1, n + 1):
        fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, facecolor="black")
        for ax, (name, (clean, fit, zpeak)) in zip(axes, traces.items()):
            ax.set_facecolor("black")
            for _, ev in events.iterrows():
                ax.axvspan(ev.onset, ev.onset + ev.duration, color="#444444", lw=0)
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
        axes[0].legend(loc="upper right", facecolor="black", labelcolor="white", fontsize=9, framealpha=0.6)
        axes[1].set_xlabel("time (s)   grey = language blocks", color="white")
        fig.suptitle(f"{title}   volume {i}/{n}", color="white", fontsize=13)
        fig.tight_layout()
        fig.savefig(out / f"frame_{i - 1:04d}.png", dpi=100, facecolor="black")
        plt.close(fig)


def main():
    warnings.filterwarnings("ignore")
    sub = sys.argv[1]
    task = sys.argv[2] if len(sys.argv) > 2 else "almsemanticvisual"
    contrast = sys.argv[3] if len(sys.argv) > 3 else "language_gt_control"
    zmap = str(zmap_path(sub, task, contrast))
    out = fl.ROOT / "derivatives" / "animations" / f"sub-{sub}"
    title = f"sub-{sub}  {task}  {contrast.replace('_gt_', ' > ')}"
    spin(sub, zmap, out / "spin", title)
    sweep(sub, zmap, out / "sweep", title)
    timecourse(sub, task, zmap, out / "timecourse", f"sub-{sub}  {task}")
    print(f"frames in {out}")


if __name__ == "__main__":
    main()
