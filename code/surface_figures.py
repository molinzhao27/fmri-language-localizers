#!/usr/bin/env python3
"""Each task's main localizer map on every subject's own cortical surface.

The fixed-effects z-maps from firstlevel.py are sampled between each subject's white and pial
surfaces (native T1w space, no normalization) and drawn on the inflated surface, left and right
hemispheres from the side, thresholded at z > 3.1 (uncorrected).

Outputs in derivatives/figures/: one figure per contrast (a row per subject), and overview.png
with every contrast.

Usage: surface_figures.py [SUBJECT ...]
"""

import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

import firstlevel as fl

OUT = fl.ROOT / "derivatives" / "figures"
VMAX = 10

# (task, contrast, figure title)
MAPS = [
    ("almsemanticvisual", "language_gt_control", "ALM semantic: language > control"),
    ("almrhymevisual", "language_gt_control", "ALM rhyme: language > control"),
    ("almsentencecompletion", "task_gt_control", "ALM sentence completion: task > control"),
    ("almwordgeneration", "task_gt_control", "ALM word generation: task > control"),
    ("readinglocalizer", "sentence_gt_nonword", "Reading localizer: sentences > nonwords"),
    ("auditorylocalizer", "intact_gt_degraded", "Auditory localizer: intact > degraded speech"),
    ("production", "sprod_gt_fix", "ProdLoc: sentence production > fixation"),
    ("production", "artic_gt_fix", "ProdLoc: nonword articulation > fixation"),
    ("production", "sprod_gt_wprod", "ProdLoc: sentence > word production"),
]


def anat(sub, suffix):
    """The subject's native-space anatomical file ending in `suffix` (template-space copies skipped)."""
    hits = sorted(fl.FMRIPREP.glob(f"sub-{sub}/**/anat/sub-{sub}*_{suffix}"))
    return next((h for h in hits if "_space-" not in h.name or "space-" in suffix), None)


# Sample a volume map at 6 cortical depths between the subject's white and pial surfaces.
def sample(sub, zmap, hemi):
    from nilearn import surface

    img = zmap if hasattr(zmap, "affine") else str(zmap)  # a path or an image
    return surface.vol_to_surf(img, str(anat(sub, f"hemi-{hemi}_pial.surf.gii")),
                               inner_mesh=str(anat(sub, f"hemi-{hemi}_white.surf.gii")),
                               kind="depth", n_samples=6)


# Coverage-normalized depth projection matching surface_report.py (avoids boundary zero-dilution).
def sample_masked(sub, zmap, hemi, mask=None, min_coverage=0.5):
    img = zmap if hasattr(zmap, "affine") else nib.load(zmap)
    data = np.asarray(img.dataobj, dtype=np.float32)
    if mask is None:
        inside = np.isfinite(data) & (data != 0)
    else:
        mask_img = mask if hasattr(mask, "affine") else nib.load(mask)
        inside = (np.asarray(mask_img.dataobj) > 0) & np.isfinite(data)
    masked_img = nib.Nifti1Image(np.where(inside, data, 0.0).astype(np.float32), img.affine)
    mask_nifti = nib.Nifti1Image(inside.astype(np.float32), img.affine)
    raw = np.asarray(sample(sub, masked_img, hemi), dtype=np.float64)
    cov = np.asarray(sample(sub, mask_nifti, hemi), dtype=np.float64)
    ok = cov >= min_coverage
    cortex_path = anat(sub, f"hemi-{hemi}_desc-cortex_mask.label.gii")
    if cortex_path is not None:
        ok &= np.asarray(nib.load(cortex_path).darrays[0].data) > 0
    return np.where(ok, raw / np.maximum(cov, min_coverage), 0.0)


def task_cmap(vmax=VMAX, threshold=None):
    """cold_hot colormap with sub-threshold |z| <= threshold grayed out."""
    from nilearn.plotting.cm import cold_hot

    thr = fl.Z_THRESHOLD if threshold is None else float(threshold)
    cols = cold_hot(np.linspace(0, 1, 256))[:, :3].copy()
    vals = np.linspace(-vmax, vmax, 256)
    cols[np.abs(vals) <= thr] = 0.78
    return matplotlib.colors.ListedColormap(cols)


def render(sub, data, hemi):
    """One lateral view as an RGB array."""
    from nilearn import plotting

    mesh = nib.load(anat(sub, f"hemi-{hemi}_inflated.surf.gii"))
    sulc = nib.load(anat(sub, f"hemi-{hemi}_sulc.shape.gii")).darrays[0].data
    fig = plt.figure(figsize=(4, 3), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    plotting.plot_surf_stat_map((mesh.darrays[0].data, mesh.darrays[1].data), data, bg_map=sulc,
                                hemi={"L": "left", "R": "right"}[hemi], view="lateral",
                                threshold=fl.Z_THRESHOLD, vmax=VMAX, cmap="cold_hot", colorbar=False,
                                bg_on_data=True, darkness=0.5, axes=ax, figure=fig)
    ax.set_box_aspect(None, zoom=1.4)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def missing(ax):
    ax.text(0.5, 0.5, "not acquired", transform=ax.transAxes, ha="center", va="center", color="#999999", fontsize=10)


# Draw a horizontal cold_hot colorbar with sub-threshold values grayed out and ticks at +/-Z_THRESHOLD and +/-VMAX.
def colorbar(fig, rect):
    ax = fig.add_axes(rect)
    sm = plt.cm.ScalarMappable(cmap=task_cmap(VMAX, fl.Z_THRESHOLD), norm=plt.Normalize(-VMAX, VMAX))
    cb = fig.colorbar(sm, cax=ax, orientation="horizontal")
    cb.set_ticks([-VMAX, -fl.Z_THRESHOLD, fl.Z_THRESHOLD, VMAX])
    cb.set_label(f"z (shown where |z| > {fl.Z_THRESHOLD:g}, uncorrected)", fontsize=9)


# Render inflated-surface lateral views for each contrast and save per-contrast and overview PNGs.
def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=UserWarning, module=r"nilearn\.plotting.*")
    subjects = [s.removeprefix("sub-") for s in sys.argv[1:]] or sorted(
        p.name[4:] for p in (fl.ROOT / "rawdata").glob("sub-*") if p.is_dir())
    no_surface = [s for s in subjects if anat(s, "hemi-L_inflated.surf.gii") is None]
    if no_surface:
        print("no FreeSurfer surfaces (fMRIPrep --fast?), left out: " + ", ".join(no_surface), flush=True)
        subjects = [s for s in subjects if s not in no_surface]
    OUT.mkdir(parents=True, exist_ok=True)
    renders = {}
    for task, contrast, _ in MAPS:
        for sub in subjects:
            z = fl.OUT / f"sub-{sub}" / f"sub-{sub}_task-{task}_contrast-{contrast}_stat-z.nii.gz"
            if z.exists():
                renders[task, contrast, sub] = [render(sub, sample_masked(sub, z, h), h) for h in "LR"]
        print(f"{task}:{contrast} rendered", flush=True)

    if not renders:
        raise SystemExit("no z-maps to draw; run firstlevel.py first")
    blank = np.full_like(next(iter(renders.values()))[0], 255)
    for task, contrast, title in MAPS:
        height = 2.3 * len(subjects) + 1.5
        fig, axes = plt.subplots(len(subjects), 2, figsize=(6.4, height), squeeze=False)
        for row, sub in enumerate(subjects):
            pair = renders.get((task, contrast, sub))
            for col, img in enumerate(pair or [blank, blank]):
                axes[row, col].imshow(img)
                axes[row, col].set_axis_off()
            if not pair:
                missing(axes[row, 0])
            axes[row, 0].set_title(f"sub-{sub}", loc="left", fontsize=10)
        for col, hemi in enumerate(["left hemisphere", "right hemisphere"]):
            axes[0, col].text(0.5, 1.12, hemi, transform=axes[0, col].transAxes, ha="center", fontsize=10)
        fig.suptitle(title, fontsize=12, y=1 - 0.12 / height)
        fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.75 / height, bottom=0.8 / height,
                            wspace=0.02, hspace=0.12)
        colorbar(fig, [0.3, 0.48 / height, 0.4, 0.12 / height])
        fig.savefig(OUT / f"task-{task}_contrast-{contrast}.png", dpi=150)
        plt.close(fig)

    # Overview: a row per contrast, a left/right pair per subject.
    height = 2.25 * len(MAPS) + 1.9
    fig, axes = plt.subplots(len(MAPS), 2 * len(subjects), figsize=(3.0 * 2 * len(subjects), height), squeeze=False)
    fig.subplots_adjust(left=0.005, right=0.995, top=1 - 0.9 / height, bottom=1.0 / height, wspace=0.02, hspace=0.3)
    for row, (task, contrast, title) in enumerate(MAPS):
        for i, sub in enumerate(subjects):
            pair = renders.get((task, contrast, sub))
            for j, img in enumerate(pair or [blank, blank]):
                axes[row, 2 * i + j].imshow(img)
                axes[row, 2 * i + j].set_axis_off()
            if not pair:
                missing(axes[row, 2 * i])
        axes[row, 0].text(0, 1.04, title, transform=axes[row, 0].transAxes, fontsize=11, va="bottom", weight="bold")
    for i, sub in enumerate(subjects):
        left, right = axes[0, 2 * i].get_position(), axes[0, 2 * i + 1].get_position()
        fig.text((left.x0 + right.x1) / 2, 1 - 0.3 / height, f"sub-{sub}", ha="center", fontsize=14, weight="bold")
        for ax, hemi in ((left, "left"), (right, "right")):
            fig.text((ax.x0 + ax.x1) / 2, 1 - 0.6 / height, hemi, ha="center", fontsize=10, color="#555555")
    colorbar(fig, [0.4, 0.5 / height, 0.2, 0.15 / height])
    fig.savefig(OUT / "overview.png", dpi=110)
    plt.close(fig)
    print(f"done: {OUT}")


if __name__ == "__main__":
    main()
