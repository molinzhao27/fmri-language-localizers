#!/usr/bin/env python3
"""Each subject's main localizer maps on their own pial surface: report panels and a 3D viewer.

The fixed-effects z-maps from firstlevel.py, 5 mm smoothed in the volume and unsmoothed, are sampled between the
subject's white and pial surfaces (6 depths) and drawn on the pial surface. The surfaces are the
subject's own FreeSurfer reconstruction from fMRIPrep, in native T1w space, at full resolution: not
inflated, smoothed, decimated or normalized to a template.

Outputs in derivatives/surface/sub-<label>/:
  <stem>_surface.png, <stem>_desc-surfsmooth_surface.png, <stem>_desc-unsmoothed_surface.png
      (the surfsmooth maps come from surface_glm.py: fit on the surface, smoothed along the cortex)
      six views (both lateral, both medial, top, bottom; anterior left in the last two),
      |z| > 3.1 (uncorrected); hatched where there is no data (outside the GLM mask) or the BOLD
      signal is weak (mean reference image below 40% of the subject's median cortical signal,
      usually from susceptibility dropout near the sinuses and skull base)
  sub-<label>_desc-myelin_surface.png, sub-<label>_hemi-{L,R}_desc-myelin.shape.gii
      T1w/T2w myelin map (HCP approach: the raw T1w over the raw T2w, so the receive-coil bias
      cancels; a linear trend left in white matter is divided out; sampled at 20-80% cortical depth;
      4 mm FWHM on the surface; 1 = the subject's median over cortex)
  sub-<label>_hemi-{L,R}_desc-boldSignal.shape.gii, sub-<label>_task-*_desc-coverage.npz
      Native viewer inputs for signal warnings, volume masks and surface run coverage.
  sub-<label>_desc-3d_viewer.html
      standalone viewer (works offline): spin, zoom, pick a task and the two conditions to
      compare (every pair of a task's conditions, from firstlevel.pairs), smoothed/unsmoothed,
      threshold, click a point for its z-values and T1w coordinates

With a stroke lesion projection (lesion_seg.py project), lesioned cortex is drawn with purple
cross-hatching on every panel (distinct from the gray no-data / weak-signal hatching) and the viewer
gains a "Lesion" checkbox and a "Lesion: yes/no" readout. Without one the outputs are unchanged.

Usage: surface_report.py [SUBJECT ...]
"""

import base64
import gzip
import html
import json
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

import firstlevel as fl
import lesion_seg
import resting_state
import surface_figures as sf
import surface_glm

OUT = fl.ROOT / "derivatives" / "surface"
VENDOR = Path(__file__).resolve().parent / "vendor"
VMAX = sf.VMAX
REST_THR = 0.25
REST_VMAX = 0.8
# (key, file suffix, label). "surface" is fit on the surface (surface_glm.py), smoothed along the cortex.
# The maps of the methods-note figure, plus tasks only some participants did.
MAPS = sf.MAPS + [("production", "sprod_gt_evsem", "ProdLoc: sentence production > event judgment"),
                  ("syllableseq", "sequence_gt_unit", "Syllables: whole sequence > one at a time")]
VERSIONS = [("smoothed", "", "5 mm smoothed in the volume"), ("surface", "_desc-surfsmooth", "5 mm smoothed on the surface"),
            ("unsmoothed", "_desc-unsmoothed", "unsmoothed"),
            ("block", "_desc-blockGLS", "Block GLS, surface, exploratory")]
WEAK_SIGNAL = 0.4  # fraction of the subject's median cortical BOLD signal
HATCH_MM = 4.0  # period of the stripes that mark no-data / weak-signal cortex
NO_DATA = -32768  # int16 code for no-data vertices in the viewer
PX_PER_MM = 3.4  # panel resolution; rendered at twice this and averaged down for smooth edges
BACKGROUND = 1.0
LESION_RGB = np.array([0.55, 0.15, 0.75])  # purple, unlike the gray weak-signal hatching
LESION_NOTE = ("purple cross-hatching = segmented stroke lesion ({}); gray hatching = no data or weak BOLD "
               "signal (< 40% of the median), usually dropout")

# (title, hemispheres shown, direction from the brain to the camera, screen up), in T1w RAS axes
VIEWS = [
    ("left lateral", "L", (-1, 0, 0), (0, 0, 1)),
    ("right lateral", "R", (1, 0, 0), (0, 0, 1)),
    ("left medial", "L", (1, 0, 0), (0, 0, 1)),
    ("right medial", "R", (-1, 0, 0), (0, 0, 1)),
    ("top (right hemisphere up)", "LR", (0, 0, 1), (1, 0, 0)),
    ("bottom (left hemisphere up)", "LR", (0, 0, -1), (-1, 0, 0)),
]


def load_hemi(sub, hemi):
    """Pial vertices (T1w mm), outward-wound faces, white-matter vertices and a sulcal gray level."""
    pial = nib.load(sf.anat(sub, f"hemi-{hemi}_pial.surf.gii"))
    verts = pial.darrays[0].data.astype(np.float64)
    faces = pial.darrays[1].data.astype(np.int64)
    a, b, c = (verts[faces[:, i]] for i in range(3))
    if (np.cross(b - a, c - a) * ((a + b + c) / 3 - verts.mean(0))).sum() < 0:
        faces = faces[:, [0, 2, 1]]  # make face normals point out of the brain
    sulc = nib.load(sf.anat(sub, f"hemi-{hemi}_sulc.shape.gii")).darrays[0].data.astype(np.float64)
    gray = 0.70 - 0.13 * np.tanh(sulc / (0.5 * sulc.std()))  # sulci (sulc > 0) darker than gyri
    return {"verts": verts, "faces": faces, "gray": gray, "normals": vertex_normals(verts, faces)}


# Area-weighted vertex normals summed from incident triangle cross products.
def vertex_normals(verts, faces):
    a, b, c = (verts[faces[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    out = np.zeros_like(verts)
    for i in range(3):
        np.add.at(out, faces[:, i], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def lut():
    from nilearn.plotting.cm import cold_hot

    return cold_hot(np.linspace(0, 1, 256))[:, :3]


def stripes(verts):
    """Alternating bands across the surface, used to hatch no-data / weak-signal cortex."""
    return (np.floor(verts.sum(1) / np.sqrt(3) / (HATCH_MM / 2)) % 2).astype(bool)


def lesion_stripes(verts):
    """Bands in the other diagonal direction, so lesion hatching cannot be mistaken for dropout."""
    return (np.floor((verts[:, 0] - verts[:, 1] + verts[:, 2]) / np.sqrt(3) / (HATCH_MM / 2)) % 2).astype(bool)


def lesion_overlay(rgb, hemi):
    """Tint lesioned cortex purple and stripe it; no-op without a lesion projection."""
    lesion = hemi.get("lesion")
    if lesion is None:
        return rgb
    rgb[lesion] = 0.5 * rgb[lesion] + 0.5 * LESION_RGB
    rgb[lesion & lesion_stripes(hemi["verts"])] = LESION_RGB
    return rgb


def cortex_mask(sub, hemi, n):
    """True for cortical vertices, False for the non-cortical medial wall."""
    path = sf.anat(sub, f"hemi-{hemi}_desc-cortex_mask.label.gii")
    return np.asarray(nib.load(path).darrays[0].data) > 0 if path else np.ones(n, bool)


def signal_ratios(sub, hemis):
    """Mean normalized BOLD reference intensity per vertex (task runs) relative to ONE shared
    cortical median across both hemispheres (excluding the medial wall)."""
    from nilearn.image import mean_img, resample_to_img

    refs = sorted(p for p in fl.FMRIPREP.glob(f"sub-{sub}/**/func/sub-{sub}_*space-T1w_boldref.nii.gz")
                  if "_task-hcprest_" not in p.name)
    if not refs:
        return None
    imgs = []
    ref0 = None
    for r in refs:
        img = nib.load(r)
        if ref0 is None:
            ref0 = img
        elif img.shape != ref0.shape or not np.allclose(img.affine, ref0.affine, atol=1e-3):
            img = resample_to_img(img, ref0, force_resample=True, copy_header=True)
        data = img.get_fdata()
        pos = data[data > 0]
        scale = float(np.median(pos)) if pos.size else 1.0
        imgs.append(nib.Nifti1Image((data / scale).astype(np.float32), ref0.affine))
    mean_ref = mean_img(imgs, copy_header=True)
    sampled = {h: np.asarray(sf.sample(sub, mean_ref, h), dtype=np.float64) for h in "LR"}
    med = float(np.nanmedian(np.concatenate([sampled[h][hemis[h]["cortex"]] for h in "LR"])))
    return {h: sampled[h] / med for h in "LR"}


def map_colors(hemi, z, no_data, table, rest=False):
    """Draw the warning stripes last, including on active weak-signal vertices."""
    threshold, vmax = (REST_THR,REST_VMAX) if rest else (fl.Z_THRESHOLD,VMAX)
    rgb = np.repeat(hemi["gray"][:,None],3,axis=1)
    on = np.abs(z)>threshold
    idx = np.clip(np.round((z[on]+vmax)/(2*vmax)*255),0,255).astype(int)
    rgb[on] = table[idx]
    weak = hemi["rest_weak" if rest else "weak"]
    mark = no_data if weak is None else no_data | weak
    rgb[mark & stripes(hemi["verts"])] = .38
    return lesion_overlay(rgb, hemi)


class View:
    """One camera: which triangle and barycentric weights cover each pixel (orthographic, z-buffered).

    Coverage depends only on the geometry, so it is computed once and every map is drawn by
    interpolating vertex colors."""

    def __init__(self, hemis, shown, direction, up, scale):
        d = np.asarray(direction, float)
        u = np.asarray(up, float)
        right = np.cross(-d, u)
        verts = np.vstack([hemis[h]["verts"] for h in shown])
        normals = np.vstack([hemis[h]["normals"] for h in shown])
        offsets = np.cumsum([0] + [len(hemis[h]["verts"]) for h in shown])
        faces = np.vstack([hemis[h]["faces"] + o for h, o in zip(shown, offsets)])
        self.shown, self.offsets = shown, offsets

        x, y, depth = verts @ right, verts @ u, verts @ d
        x0, y1 = x.min() - 3, y.max() + 3
        self.width = int(np.ceil((x.max() + 3 - x0) * scale))
        self.height = int(np.ceil((y1 - (y.min() - 3)) * scale))
        px, py = (x - x0) * scale, (y1 - y) * scale  # pixel coordinates, y down

        fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
        faces = faces[fn @ d > 0]  # back faces are hidden by front faces anyway
        self.faces = faces
        self.pixel, self.face, self.weights = rasterize(px, py, depth, faces, self.width, self.height)

        light = d + 0.45 * u - 0.3 * right
        light /= np.linalg.norm(light)
        self.shade = 0.38 + 0.62 * np.clip(normals @ light, 0, 1)

    def draw(self, rgb):
        """rgb: (n_vertices, 3) over the shown hemispheres, in order. Returns an image in [0, 1]."""
        shaded = rgb * self.shade[:, None]
        tri = self.faces[self.face]
        pix = (shaded[tri] * self.weights[:, :, None]).sum(1)
        img = np.full((self.height * self.width, 3), BACKGROUND)
        img[self.pixel] = pix
        img = img.reshape(self.height, self.width, 3)
        # 2x2 box-filter downsample from the 2x render buffer for smooth edges.
        h, w = self.height // 2 * 2, self.width // 2 * 2
        return img[:h, :w].reshape(h // 2, 2, w // 2, 2, 3).mean((1, 3))


def rasterize(px, py, depth, faces, width, height, max_fragments=6_000_000):
    """Nearest triangle and its barycentric weights at every covered pixel centre."""
    tx, ty, tz = px[faces], py[faces], depth[faces]
    xmin = np.floor(tx.min(1) - 0.5).astype(np.int64)
    ymin = np.floor(ty.min(1) - 0.5).astype(np.int64)
    span = np.maximum(np.ceil(tx.max(1) - 0.5) - xmin, np.ceil(ty.max(1) - 0.5) - ymin).astype(np.int64) + 1
    denom = (ty[:, 1] - ty[:, 2]) * (tx[:, 0] - tx[:, 2]) + (tx[:, 2] - tx[:, 1]) * (ty[:, 0] - ty[:, 2])
    keep = np.abs(denom) > 1e-12
    pix_all, depth_all, face_all, w_all = [], [], [], []
    size = 1
    while True:
        group = np.flatnonzero(keep & (span <= size) & (span > size // 2 if size > 1 else True))
        if size >= span[keep].max(initial=1) and not len(group):
            break
        ox, oy = np.meshgrid(np.arange(size), np.arange(size))
        ox, oy = ox.ravel(), oy.ravel()
        step = max(1, max_fragments // (size * size))
        for start in range(0, len(group), step):
            f = group[start:start + step]
            cx = xmin[f, None] + ox[None] + 0.5
            cy = ymin[f, None] + oy[None] + 0.5
            x0, x1, x2 = (tx[f, i, None] for i in range(3))
            y0, y1, y2 = (ty[f, i, None] for i in range(3))
            den = denom[f, None]
            w0 = ((y1 - y2) * (cx - x2) + (x2 - x1) * (cy - y2)) / den
            w1 = ((y2 - y0) * (cx - x2) + (x0 - x2) * (cy - y2)) / den
            w2 = 1 - w0 - w1
            inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
            inside &= (cx >= 0) & (cx < width) & (cy >= 0) & (cy < height)
            rows, cols = np.nonzero(inside)
            if not len(rows):
                continue
            fi = f[rows]
            w = np.stack([w0[rows, cols], w1[rows, cols], w2[rows, cols]], 1)
            pix_all.append(cy[rows, cols].astype(np.int64) * width + cx[rows, cols].astype(np.int64))
            depth_all.append((tz[fi] * w).sum(1))
            face_all.append(fi)
            w_all.append(w)
        size *= 2
    pix, dep = np.concatenate(pix_all), np.concatenate(depth_all)
    order = np.lexsort((-dep, pix))  # per pixel, the fragment nearest the camera first
    first = order[np.unique(pix[order], return_index=True)[1]]
    return pix[first], np.concatenate(face_all)[first], np.concatenate(w_all)[first].astype(np.float32)


def panel_figure(images, titles, title, path, colorbar=None, note=None):
    """colorbar: None for the z-map scale, or (colors (n, 3), vmin, vmax, ticks, label). note: legend line."""
    h = max(i.shape[0] for i in images)
    w = max(i.shape[1] for i in images)
    padded = []
    for img in images:  # same scale in every view: pad, don't stretch
        canvas = np.full((h, w, 3), BACKGROUND)
        y, x = (h - img.shape[0]) // 2, (w - img.shape[1]) // 2
        canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
        padded.append(canvas)
    dpi = 100
    total = 3 * h + 190  # pixels: three rows of views, the title and the colorbar
    fig = plt.figure(figsize=(2 * w / dpi, total / dpi), dpi=dpi, facecolor="white")
    top = 1 - 70 / total
    bottom = 120 / total
    for k, (img, label) in enumerate(zip(padded, titles)):
        r, c = divmod(k, 2)
        cell_h = (top - bottom) / 3
        ax = fig.add_axes([c / 2, top - (r + 1) * cell_h, 0.5, cell_h])
        ax.imshow(np.clip(img, 0, 1), interpolation="lanczos")
        ax.set_axis_off()
        ax.text(0.02, 0.97, label, transform=ax.transAxes, va="top", fontsize=11, color="#444444")
    fig.text(0.5, 1 - 30 / total, title, ha="center", va="center", fontsize=15, weight="bold")
    cax = fig.add_axes([0.3, 60 / total, 0.4, 18 / total])
    if note:
        fig.text(0.5, 10 / total, note, ha="center", va="bottom", fontsize=9, color="#5a1a7a")
    if colorbar is not None:
        cols, vmin, vmax, ticks, label = colorbar
        sm = plt.cm.ScalarMappable(cmap=matplotlib.colors.ListedColormap(cols), norm=plt.Normalize(vmin, vmax))
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_ticks(ticks)
        cb.set_label(label, fontsize=10)
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        return
    zcols = lut().copy()
    vals = np.linspace(-VMAX, VMAX, 256)
    zcols[np.abs(vals) <= fl.Z_THRESHOLD] = 0.78
    sm = plt.cm.ScalarMappable(cmap=matplotlib.colors.ListedColormap(zcols), norm=plt.Normalize(-VMAX, VMAX))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([-VMAX, -fl.Z_THRESHOLD, fl.Z_THRESHOLD, VMAX])
    cb.set_label(f"z (shown where |z| > {fl.Z_THRESHOLD}, uncorrected); hatched = partial coverage, no data or weak signal",
                 fontsize=10)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


MYELIN_DEPTHS = [0.2, 0.35, 0.5, 0.65, 0.8]  # fraction of the way from pial to white
MYELIN_FWHM = 4.0  # mm on the surface, as in HCP's MyelinMap


def myelin_lut():
    return matplotlib.colormaps["inferno"](np.linspace(0.08, 0.98, 256))[:, :3]


def smooth_on_surface(values, verts, faces, fwhm):
    """Repeated half-neighbour averaging along the mesh until the kernel reaches `fwhm`; NaNs ignored."""
    step, iters, width = surface_glm.mesh_smoother(verts, faces, fwhm)
    print(f"Myelin kernel measured {width:.3f} mm along mesh edges ({iters} steps)", flush=True)
    ok = np.isfinite(values)
    return np.where(ok, surface_glm.smooth(values[:,None], ok, step, iters)[:,0], np.nan)

def myelin(sub):
    """{hemi: T1w/T2w per vertex (1 = median over cortex), NaN off cortex}, or None without a T2w."""
    from nilearn import surface

    t1w = fl.ROOT / "rawdata"
    raw_t1 = sorted(t1w.glob(f"sub-{sub}/**/anat/sub-{sub}_*T1w.nii.gz"))
    t2 = sf.anat(sub, "desc-preproc_T2w.nii.gz")  # the T2w resampled to T1w space, not bias-corrected
    ref_path = sf.anat(sub, "desc-preproc_T1w.nii.gz")
    seg_file = sf.anat(sub, "desc-aparcaseg_dseg.nii.gz")
    if not raw_t1 or t2 is None or ref_path is None or seg_file is None:
        return None
    ref = nib.load(ref_path)
    # Match raw T1w to fMRIPrep's T1w space via its orig->T1w rigid transform when present
    # (critical for multi-session subjects where fMRIPrep averages T1ws into a mid-space template).
    stem = raw_t1[0].name.replace("_T1w.nii.gz", "")
    xfms = sorted(fl.FMRIPREP.glob(f"sub-{sub}/**/anat/{stem}_from-orig_to-T1w_mode-image_xfm.txt"))
    if not xfms:
        xfms = sorted(fl.FMRIPREP.glob(f"sub-{sub}/**/anat/sub-{sub}*_from-orig_to-T1w_mode-image_xfm.txt"))
    if xfms and shutil.which("antsApplyTransforms"):
        with tempfile.TemporaryDirectory() as tmp:
            warped = Path(tmp) / "t1_in_ref.nii.gz"
            subprocess.run(
                ["antsApplyTransforms", "-d", "3", "-i", str(raw_t1[0]), "-r", str(ref_path),
                 "-t", str(xfms[0]), "-n", "BSpline", "-o", str(warped)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            a = nib.load(warped).get_fdata()
    elif xfms:
        from scipy.ndimage import affine_transform

        t1 = nib.load(raw_t1[0])
        t1_data = t1.get_fdata(dtype=np.float64)
        if t1_data.ndim == 4:
            t1_data = t1_data[..., 0]
        t1w_to_orig = lesion_seg.itk_affine_ras(xfms[0])
        vox_map = np.linalg.inv(t1.affine) @ t1w_to_orig @ ref.affine
        a = affine_transform(
            t1_data,
            vox_map[:3, :3],
            offset=vox_map[:3, 3],
            output_shape=ref.shape[:3],
            order=3,
            mode="constant",
            cval=0.0,
        )
    else:
        t1 = nib.load(raw_t1[0])
        if t1.shape != ref.shape or not np.allclose(t1.affine, ref.affine, atol=1e-3):
            from nilearn.image import resample_to_img
            t1 = resample_to_img(t1, ref, force_resample=True, copy_header=True)
        a = t1.get_fdata()
    b = nib.load(t2).get_fdata()
    seg = np.asarray(nib.load(seg_file).dataobj)
    brain = seg > 0
    ok = brain & (b > np.percentile(b[brain], 1))
    ratio = np.where(ok, a / np.maximum(b, 1e-6), 0.0)
    wm = np.isin(seg, [2, 41]) & ok  # divide out a linear trend left in white matter
    if wm.sum() >= 4:
        wm_mean = float(ratio[wm].mean())
        if np.isfinite(wm_mean) and wm_mean > 0:
            xyz = lambda m: np.argwhere(m) @ ref.affine[:3, :3].T + ref.affine[:3, 3]
            coef = np.linalg.lstsq(np.c_[xyz(wm), np.ones(wm.sum())], ratio[wm], rcond=None)[0]
            trend = np.c_[xyz(ok), np.ones(ok.sum())] @ coef
            pos_trend = np.isfinite(trend) & (trend > 0)
            ok_coords = np.nonzero(ok)
            if pos_trend.any():
                good_coords = tuple(c[pos_trend] for c in ok_coords)
                ratio[good_coords] = ratio[good_coords] / (trend[pos_trend] / wm_mean)
            if not pos_trend.all():
                bad_coords = tuple(c[~pos_trend] for c in ok_coords)
                ratio[bad_coords] = 0.0
                ok[bad_coords] = False
    img = nib.Nifti1Image(ratio.astype(np.float32), ref.affine)
    mask_img = nib.Nifti1Image(ok.astype(np.float32), ref.affine)
    out = {}
    for h in "LR":
        pial, white = sf.anat(sub, f"hemi-{h}_pial.surf.gii"), sf.anat(sub, f"hemi-{h}_white.surf.gii")
        # Remove dilution from interpolated zeros outside the valid ratio mask.
        sampling = dict(inner_mesh=str(white), kind="depth", depth=MYELIN_DEPTHS)
        sampled = surface.vol_to_surf(img, str(pial), **sampling)
        coverage = surface.vol_to_surf(mask_img, str(pial), **sampling)
        v = np.divide(sampled, coverage, out=np.full(len(sampled), np.nan), where=coverage >= 0.5)
        cortex = sf.anat(sub, f"hemi-{h}_desc-cortex_mask.label.gii")
        keep = np.asarray(nib.load(cortex).darrays[0].data) > 0 if cortex else np.ones(len(v), bool)
        v[~keep | (v <= 0)] = np.nan
        mid = nib.load(sf.anat(sub, f"hemi-{h}_midthickness.surf.gii"))
        out[h] = smooth_on_surface(v, mid.darrays[0].data.astype(np.float64),
                                   mid.darrays[1].data.astype(np.int64), MYELIN_FWHM)
        out[h][~keep] = np.nan
    vals = np.concatenate(list(out.values()))
    finite = vals[np.isfinite(vals)]
    if not finite.size:
        return None
    med = float(np.median(finite))
    if not np.isfinite(med) or med <= 0:
        return None
    return {h: v / med for h, v in out.items()}


def zmap_paths(sub, task, contrast):
    """{version: z-map path} for the versions of one contrast that exist."""
    stem = fl.OUT / f"sub-{sub}" / f"sub-{sub}_task-{task}_contrast-{contrast}"
    paths = {v: Path(f"{stem}{suffix}_stat-z.nii.gz") for v, suffix, _ in VERSIONS if v not in ("surface","block")}
    root=stem.parent/"temporal"
    paths["block"]=root/"surface"/task/f"{contrast}_stat-z_hemi-L.shape.gii"
    paths["blockVolume"]=root/"volume"/task/f"{contrast}_stat-z.nii.gz"
    paths["runT"]=root/"surface"/task/f"{contrast}_run-t_stat-z_hemi-L.shape.gii"
    paths["surface"] = Path(f"{stem}_hemi-L_{surface_glm.SUFFIX}")
    return {v: p for v, p in paths.items() if p.exists()}


def maps_for(sub):
    """[(task, contrast, title, {version: z-map path})] for the main contrasts this subject has."""
    found = [(task, contrast, title, zmap_paths(sub, task, contrast)) for task, contrast, title in MAPS]
    return [m for m in found if m[3]]


def viewer_tasks(sub):
    """The viewer's menus: per task its title, the conditions that can be compared [(key, name)],
    the pair shown first (a, b) and every pair with a map [(a, b, contrast, {version: path})]."""
    tasks = []
    for task, spec in fl.TASKS.items():
        found = [(a, b, name, zmap_paths(sub, task, name)) for a, b, name, _ in fl.pairs(spec)]
        found = [f for f in found if f[3]]
        if not found:
            continue
        names = dict(spec["labels"], **{spec["baseline"][0]: spec["baseline"][1]})
        used = {k for a, b, *_ in found for k in (a, b)}
        main = next(iter(spec["contrasts"]))  # shown first if it is a pair, else the first pair
        first = next((f for f in found if f[2] == main), found[0])
        tasks.append((task, spec["title"], [(k, n) for k, n in names.items() if k in used], first[:2], found))
    return tasks


# Append a 4-byte-aligned typed array to the viewer binary payload and return its manifest entry.
def chunk(parts, name, array):
    data = np.ascontiguousarray(array).tobytes()
    offset = sum(len(p) for p in parts)
    parts.append(data + b"\0" * (-len(data) % 4))  # keep every typed array 4-byte aligned
    return {"name": name, "offset": offset, "length": len(array.ravel()), "dtype": array.dtype.name}


def rest_maps_for(sub, hemis):
    """[(key, title, {L, R} r arrays, {L, R} no-data masks)] for resting-state seed maps on disk."""
    rdir = fl.ROOT / "derivatives" / "rest" / f"sub-{sub}"
    if not rdir.is_dir():
        return []
    out = []
    for key, title, *_ in resting_state.seeds_for(sub):
        paths = {h: rdir / f"sub-{sub}_seed-{key}_hemi-{h}_{resting_state.SUFFIX}" for h in "LR"}
        found = [p.exists() for p in paths.values()]
        if not all(found):  # a seed without usable cortex has no maps (status in the rest summary)
            if any(found):
                print(f"WARNING: sub-{sub} seed {key}: map missing for one hemisphere; seed left out", file=sys.stderr)
            continue
        r_vals, nd = {}, {}
        for h in "LR":
            raw = nib.load(paths[h]).darrays[0].data.astype(np.float64)
            nd[h] = np.isnan(raw) & hemis[h]["cortex"]
            r_vals[h] = np.where(hemis[h]["cortex"], np.nan_to_num(raw), 0.0)
        out.append((key, title, r_vals, nd))
    return out


def safe_json(obj):
    """Serialize JSON safe for inline <script> tags by escaping <, > and &."""
    return (
        json.dumps(obj, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


# Pack meshes, z-maps, rest maps, and myelin into a standalone gzip+base64 HTML viewer.
def viewer(sub, hemis, tasks, sampled, no_data, path, my=None, my_range=None, rest=None):
    parts = []
    meta = {"subject": sub, "threshold": fl.Z_THRESHOLD, "vmax": VMAX, "noData": NO_DATA,
            "hatchMm": HATCH_MM, "weakSignal": WEAK_SIGNAL,
            "lut": np.round(lut() * 255).astype(int).tolist(), "hemis": {}, "tasks": []}
    for h, d in hemis.items():
        weak_bits = (d["weak"] if d["weak"] is not None else np.zeros(len(d["verts"]), bool)).astype(np.uint8)
        flags = weak_bits | ((~d["cortex"]).astype(np.uint8) << 1)  # bit 0 = weak BOLD, bit 1 = medial wall
        if d.get("rest_weak") is not None:
            flags |= d["rest_weak"].astype(np.uint8) << 2
        if d.get("lesion") is not None:
            flags |= d["lesion"].astype(np.uint8) << 3  # bit 3 = segmented lesion
        meta["hemis"][h] = {
            "verts": chunk(parts, f"{h}.verts", d["verts"].astype(np.float32)),
            "faces": chunk(parts, f"{h}.faces", d["faces"].astype(np.uint32)),
            "gray": chunk(parts, f"{h}.gray", np.round(d["gray"] * 255).astype(np.uint8)),
            "weak": chunk(parts, f"{h}.weak", flags),
        }
    for task, title, levels, first, found in tasks:  # each pair is stored once, as the map a > b
        entry = {"title": title, "levels": levels, "first": first, "pairs": []}
        counts = hemis["L"].get("counts", {})
        if task in counts:
            entry["runs"] = len(fl.usable_runs(sub, task))  # the counts cover only the runs in the maps
            entry["counts"] = {h: chunk(parts, f"{task}.runs.{h}", d["counts"][task].astype(np.uint16))
                               for h,d in hemis.items()}
        for a, b, contrast, paths in found:
            versions = {}
            for v in paths:
                versions[v] = {}
                for h in hemis:
                    z = np.round(np.clip(sampled[task, contrast, v][h], -327, 327) * 100).astype(np.int16)
                    z[no_data[task, contrast, v][h]] = NO_DATA
                    versions[v][h] = chunk(parts, f"{task}.{contrast}.{v}.{h}", z)
            entry["pairs"].append({"a": a, "b": b, "versions": versions})
        meta["tasks"].append(entry)
    if rest:  # int16 r * 1000, NO_DATA = no data
        meta["rest"] = {
            "threshold": REST_THR,
            "vmax": REST_VMAX,
            "seeds": [
                {
                    "key": key,
                    "name": title,
                    "hemis": {
                        h: chunk(parts, f"rest.{key}.{h}",
                                 np.where(nd[h], NO_DATA,
                                          np.round(np.clip(r[h], -1.0, 1.0) * 1000)).astype(np.int16))
                        for h in hemis
                    },
                }
                for key, title, r, nd in rest
            ],
        }
    if my is not None:  # uint16: 0 = off cortex, else 1 + value * 1000
        meta["myelin"] = {"range": my_range, "lut": np.round(myelin_lut() * 255).astype(int).tolist(),
                          "hemis": {h: chunk(parts, f"myelin.{h}", np.where(
                              np.isfinite(v), np.clip(1 + np.round(np.nan_to_num(v) * 1000), 1, 65535), 0
                          ).astype(np.uint16)) for h, v in my.items()}}
    lesion = {k: "" for k in LESION_JS}
    if any(d.get("lesion") is not None for d in hemis.values()):
        meta["lesion"] = {"source": hemis["L"]["lesion_source"]}
        label = "Reviewed" if hemis["L"]["lesion_source"] == "reviewed" else "Automated nnU-Net (unreviewed)"
        lesion = {k: v.replace("__SOURCE__", html.escape(label)) for k, v in LESION_JS.items()}
    payload = base64.b64encode(gzip.compress(b"".join(parts), compresslevel=6)).decode()
    page = TEMPLATE
    for key, text in lesion.items():
        page = page.replace(key, text)
    page = (page.replace("__SUBJECT__", html.escape(sub))
            .replace("__META__", safe_json(meta))
            .replace("__DATA__", payload)
            .replace("__THREE__", (VENDOR / "three.min.js").read_text())
            .replace("__ORBIT__", (VENDOR / "OrbitControls.js").read_text()))
    path.write_text(page)


# Sample maps onto native pial surfaces, render 6-view PNG panels, and write the 3D viewer.
def subject(sub):
    maps = maps_for(sub)
    rest_dir = fl.ROOT / "derivatives" / "rest" / f"sub-{sub}"
    if not maps and not any(rest_dir.glob(f"sub-{sub}_seed-*_hemi-L_{resting_state.SUFFIX}")):
        print(f"sub-{sub}: no task or resting-state maps to draw", flush=True)
        return
    out = OUT / f"sub-{sub}"
    out.mkdir(parents=True, exist_ok=True)
    hemis = {h: load_hemi(sub, h) for h in "LR"}
    for h, d in hemis.items():
        d["cortex"] = cortex_mask(sub, h, len(d["verts"]))
    table = lut()
    ratios = signal_ratios(sub, hemis)
    for h, d in hemis.items():
        d["weak"] = None if ratios is None else (ratios[h] < WEAK_SIGNAL) & d["cortex"]
        if ratios is not None:
            array = nib.gifti.GiftiDataArray(ratios[h].astype(np.float32), intent="NIFTI_INTENT_SHAPE")
            nib.save(nib.gifti.GiftiImage(darrays=[array]), out / f"sub-{sub}_hemi-{h}_desc-boldSignal.shape.gii")
        signal = fl.ROOT/"derivatives"/"rest"/f"sub-{sub}"/f"sub-{sub}_hemi-{h}_desc-restSignal.shape.gii"
        d["rest_weak"] = ((nib.load(signal).darrays[0].data < WEAK_SIGNAL) & d["cortex"]
                          if signal.exists() else None)
    lesion = lesion_seg.surface_lesion(fl.ROOT / "derivatives", sub, {h: len(d["verts"]) for h, d in hemis.items()})
    note = None
    if lesion is not None:
        source = lesion_seg.active_lesion_mask(fl.ROOT / "derivatives", sub).source
        note = LESION_NOTE.format("reviewed mask" if source == "reviewed" else "nnU-Net, unreviewed")
        for h, d in hemis.items():
            d["lesion"], d["lesion_source"] = lesion[h] & d["cortex"], source
    tasks = viewer_tasks(sub)
    for h,d in hemis.items():
        d["counts"] = {}
        for task,*_ in tasks:
            count_path = fl.OUT/f"sub-{sub}"/"estimates"/f"sub-{sub}_task-{task}_hemi-{h}_desc-runs.shape.gii"
            if count_path.exists():
                d["counts"][task] = nib.load(count_path).darrays[0].data
    # Full coverage means every run in the maps. Preprocessed runs left out of them do not count.
    usable = {task: len(fl.usable_runs(sub, task)) for task in {t for h in "LR" for t in hemis[h]["counts"]}}
    wanted = {(task, contrast): paths for task, contrast, _, paths in maps}
    wanted.update({(task, contrast): paths for task, _, _, _, found in tasks for _, _, contrast, paths in found})
    sampled, no_data, coverage = {}, {}, {}
    # Retain the exact analysis masks without transferring run estimates or BOLD series.
    viewer_inputs = {}
    for (task, contrast), paths in wanted.items():
        for v, p in paths.items():
            if v in ("surface","block","runT"):  # already on the surface: one GIFTI per hemisphere, NaN = no data / medial wall
                z = {h: nib.load(str(p).replace("_hemi-L", f"_hemi-{h}")).darrays[0].data.astype(np.float64)
                     for h in "LR"}
                no_data[task, contrast, v] = {h: np.isnan(z[h]) & hemis[h]["cortex"] for h in "LR"}
                sampled[task, contrast, v] = {h: np.where(hemis[h]["cortex"], np.nan_to_num(z[h]), 0.0) for h in "LR"}
                continue
            if (task, v) not in coverage:  # z is 0 outside the task's analysis mask, the same for all its contrasts
                img = nib.load(p)
                inside = nib.Nifti1Image((np.asarray(img.dataobj) != 0).astype(np.float32), img.affine)
                if v=="blockVolume":
                    with np.load(p.parent/"runs.npz") as archive:
                        inside=nib.Nifti1Image(archive["mask"].astype(np.float32),img.affine)
                inputs = viewer_inputs.setdefault(task, {})
                inputs[v] = np.asarray(inside.dataobj, dtype=bool)
                inputs[v + "_affine"] = inside.affine
                coverage[task, v] = {h: np.asarray(sf.sample(sub, inside, h), dtype=np.float64) for h in "LR"}
            cov = coverage[task, v]
            # Divide by the in-mask depth fraction where cov >= 0.5 so out-of-mask zeros don't dilute boundary z-scores.
            s_map, nd_map = {}, {}
            for h in "LR":
                raw_z = np.asarray(sf.sample(sub, p, h), dtype=np.float64)
                ok = hemis[h]["cortex"] & (cov[h] >= 0.5)
                s_map[h] = np.where(ok, raw_z / np.maximum(cov[h], 0.5), 0.0)
                nd_map[h] = hemis[h]["cortex"] & (cov[h] < 0.5)
            sampled[task, contrast, v] = s_map
            no_data[task, contrast, v] = nd_map
    for task, *_ in tasks:
        if all(task in hemis[h]["counts"] for h in "LR"):
            inputs = viewer_inputs.setdefault(task, {})
            inputs["runs"] = usable[task]
            for h in "LR":
                inputs[h] = hemis[h]["counts"][task].astype(np.uint16)
    for task, inputs in viewer_inputs.items():
        np.savez_compressed(out / f"sub-{sub}_task-{task}_desc-coverage.npz", **inputs)
    weak = ", ".join(f"{h} {np.mean(d['weak'][d['cortex']]):.1%}" for h, d in hemis.items() if d["weak"] is not None)
    print(f"sub-{sub}: {len(sampled)} task maps sampled"
          + (f"; weak signal at {weak} of cortical vertices" if weak else ""), flush=True)

    views = [View(hemis, shown, d, u, 2 * PX_PER_MM) for _, shown, d, u in VIEWS]
    for task, contrast, title, paths in maps:
        for v, suffix, label in VERSIONS:
            if v not in paths:
                continue
            images = []
            mark = no_data[task,contrast,v].copy()
            if v=="surface" and task in hemis["L"]["counts"]:
                for h in hemis:
                    mark[h] = mark[h] | (hemis[h]["cortex"] & (hemis[h]["counts"][task] < usable[task]))
            for view in views:
                rgb = np.vstack([map_colors(hemis[h],sampled[task,contrast,v][h],
                                            mark[h],table)
                                 for h in view.shown])
                images.append(view.draw(rgb))
            panel_figure(images, [t for t, *_ in VIEWS], f"sub-{sub}  {title}  ({label})",
                         out / f"sub-{sub}_task-{task}_contrast-{contrast}{suffix}_surface.png", note=note)
    rest = rest_maps_for(sub, hemis)
    if rest_dir.is_dir():
        drawn = {f"sub-{sub}_seed-{key}_surface.png" for key, *_ in rest}
        for old in out.glob(f"sub-{sub}_seed-*_surface.png"):
            if old.name not in drawn:  # a panel of a seed that no longer has maps
                old.unlink()
    if rest:
        rcols = lut().copy()
        vals = np.linspace(-REST_VMAX, REST_VMAX, 256)
        rcols[np.abs(vals) <= REST_THR] = 0.78
        for key, title, r_vals, nd in rest:
            images = []
            for view in views:
                rgb = np.vstack([map_colors(hemis[h],r_vals[h],nd[h],table,rest=True)
                                 for h in view.shown])
                images.append(view.draw(rgb))
            panel_figure(images, [t for t, *_ in VIEWS], f"sub-{sub}  Resting-state FC: {title}",
                         out / f"sub-{sub}_seed-{key}_surface.png",
                         colorbar=(rcols, -REST_VMAX, REST_VMAX, [-REST_VMAX, -REST_THR, REST_THR, REST_VMAX],
                                   f"resting-state FC r (shown where |r| > {REST_THR}); hatched = no data or weak BOLD signal"),
                         note=note)
        print(f"sub-{sub}: {len(rest)} resting-state FC panels drawn", flush=True)
    my = myelin(sub)
    my_range = None
    if my is not None:
        allv = np.concatenate(list(my.values()))
        finite = allv[np.isfinite(allv)]
        if finite.size:
            lo, hi = (float(np.round(x, 2)) for x in np.percentile(finite, [2, 98]))
            if hi <= lo:
                lo, hi = round(lo - 0.1, 2), round(hi + 0.1, 2)
            my_range = (lo, hi)
            mtable = myelin_lut()
            images = []
            for view in views:
                rgb = []
                for h in view.shown:
                    c = np.repeat(hemis[h]["gray"][:, None], 3, 1)
                    ok = np.isfinite(my[h])
                    c[ok] = mtable[np.clip(np.round((my[h][ok] - lo) / (hi - lo) * 255), 0, 255).astype(int)]
                    rgb.append(lesion_overlay(c, hemis[h]))
                images.append(view.draw(np.vstack(rgb)))
            ticks = sorted({lo, 1.0, hi}) if lo < 1.0 < hi else [lo, hi]
            panel_figure(images, [t for t, *_ in VIEWS], f"sub-{sub}  myelin (T1w/T2w)",
                         out / f"sub-{sub}_desc-myelin_surface.png",
                         colorbar=(mtable, lo, hi, ticks,
                                   "T1w/T2w relative to the median over cortex (higher = more myelin); gray = medial wall"),
                         note=note)
            for h, v in my.items():
                nib.save(nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(v.astype(np.float32))]),
                         out / f"sub-{sub}_hemi-{h}_desc-myelin.shape.gii")
            print(f"sub-{sub}: myelin map, 2-98% range {lo}-{hi}", flush=True)
        else:
            my = None
    viewer(sub, hemis, tasks, sampled, no_data, out / f"sub-{sub}_desc-3d_viewer.html", my, my_range, rest)
    print(f"sub-{sub}: done ({out})", flush=True)


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>sub-__SUBJECT__ 3D brain</title>
<style>
:root{--bg:#f4f4f2;--panel:#ffffff;--text:#222;--muted:#666;--line:#ddd;--accent:#b2182b}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);font:14px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
#app{display:flex;height:100%}
#panel{width:300px;flex:none;overflow-y:auto;background:var(--panel);border-right:1px solid var(--line);padding:16px}
#view{flex:1;position:relative;min-width:0}
#view canvas{display:block;width:100%;height:100%;cursor:grab}
#view.measuring canvas{cursor:crosshair}
#measureBar{position:absolute;z-index:2;top:10px;left:10px;display:flex;align-items:center;pointer-events:none;
  font:12px system-ui;color:#151515;background:#fff;border:1px solid #0002;border-radius:6px;overflow:hidden}
#measureBar button{cursor:pointer;pointer-events:auto;font:inherit;color:inherit;background:transparent;
  border:0;border-radius:0;padding:7px 10px;line-height:16px}
#measureBar button:hover{background:#eee}
#measureBar button[aria-pressed=true]{background:#171717;color:#fff}
#measureBar svg{vertical-align:middle;margin-right:5px}
#measureHint{padding:0 9px;border-left:1px solid #ddd;color:#555}
#ruler{position:absolute;inset:0;z-index:1;overflow:hidden;pointer-events:none}
#ruler i,#rulerLabel,#rulerLine{position:absolute;top:0;left:0}
#ruler i{width:7px;height:7px;box-sizing:border-box;border:1.25px solid #fff;background:#111;border-radius:50%;margin:-3.5px}
#ruler i.occluded{opacity:.45}
#rulerLine.occluded{opacity:.5}
#rulerLabel{color:#111;background:white;font:500 11px/16px system-ui;font-variant-numeric:tabular-nums;
  box-shadow:0 0 0 .5px #0003;border-radius:10px;padding:1px 6px;white-space:nowrap}
#rulerLabel:not(:empty)::after{content:" (straight-line)";font-weight:400;color:#555}
#rulerLabel.occluded{opacity:.72}
#gizmo{position:absolute;right:12px;bottom:12px;z-index:2;width:88px;height:88px;pointer-events:none;
  background:rgba(255,255,255,.84);border:1px solid #0002;border-radius:50%;box-shadow:0 1px 4px rgba(0,0,0,.08)}
#gizmo text{font:700 10px/1 system-ui;text-anchor:middle;dominant-baseline:central;user-select:none}
#contextLost{position:absolute;inset:0;z-index:4;display:flex;align-items:center;justify-content:center;
  background:rgba(244,244,242,.92);color:#881717;font:600 15px/1.5 system-ui;padding:24px;text-align:center}
#contextLost[hidden]{display:none}
h1{font-size:18px;margin:0 0 2px}
.sub{color:var(--muted);font-size:12px;margin-bottom:14px}
label.block{display:block;margin:12px 0 4px;font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
select,input[type=range]{width:100%}
select{font-size:14px;padding:4px}
.row{display:flex;gap:12px;flex-wrap:wrap}
.row label{font-size:13px}
.views{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.views button{font-size:12px;padding:5px 4px;border:1px solid var(--line);background:#fafafa;border-radius:4px;cursor:pointer}
.views button:hover{background:#eee}
#cbar{width:100%;height:12px;display:block;border:1px solid var(--line)}
.ticks{display:flex;justify-content:space-between;font-size:11px;color:var(--muted)}
#readout{margin-top:14px;padding:8px;border:1px solid var(--line);border-radius:4px;font-size:13px;min-height:3em;background:#fafafa}
#readout b{font-variant-numeric:tabular-nums}
.note{font-size:12px;color:var(--muted);margin-top:14px}
.vs{position:relative;display:flex;align-items:center;justify-content:center;margin:6px 0 2px;font-size:12px}
.vs .gt{font-size:20px;font-weight:700;line-height:1;color:var(--text)}
.vs button{position:absolute;right:0;font:inherit;padding:2px 8px;border:1px solid var(--line);background:#fafafa;border-radius:4px;cursor:pointer;color:var(--text)}
.vs button:hover{background:#eee}
.vs button:disabled{opacity:.5;cursor:default}
#loading{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:var(--muted);font-size:16px}
@media (max-width:700px){#app{flex-direction:column}#panel{width:auto;height:45%;border-right:none;border-bottom:1px solid var(--line)}}
</style></head>
<body><div id="app">
<div id="panel">
<h1>sub-__SUBJECT__</h1>
<div class="sub">Own pial surface, native T1w space</div>
<label class="block" for="task">Task</label>
<select id="task"></select>
<label class="block" for="condA">Condition 1</label>
<select id="condA"></select>
<div class="vs"><span class="gt" title="Condition 1 greater than condition 2">&gt;</span><button id="swap" type="button" title="Swap the two conditions">&#8645; swap</button></div>
<label class="block" for="condB" style="margin-top:0">Condition 2</label>
<select id="condB"></select>
<div class="row" style="margin-top:8px">
<label><input type="radio" name="version" value="block" checked> Block GLS · surface</label>
<label><input type="radio" name="version" value="blockVolume"> Block GLS · volume</label>
<label><input type="radio" name="version" value="runT"> Run t · surface</label>
</div><p class="note">Exploratory. Shared changes across a condition's blocks can still inflate GLS scores. Run t uses repeated runs with very few degrees of freedom. Neither controls whole-brain error.</p>
<div class="row"><label><input type="radio" name="version" value="smoothed"> AR(1) · volume</label>
<label><input type="radio" name="version" value="surface"> AR(1) · surface</label>
<label><input type="radio" name="version" value="unsmoothed"> AR(1) · unsmoothed</label>
</div>
<label class="block" for="thr">Threshold: |<span id="statSym">z</span>| &gt; <span id="thrv"></span></label>
<input id="thr" type="range" min="0" max="8" step="0.1">
<label class="block" for="vmax">Color scale to ±<span id="vmaxv"></span></label>
<input id="vmax" type="range" min="4" max="20" step="0.5">
<canvas id="cbar" width="256" height="1"></canvas>
<div class="ticks"><span id="t0"></span><span id="cbarMid">0</span><span id="t1"></span></div>
<label class="block">Hemispheres</label>
<div class="row"><label><input type="checkbox" id="showL" checked> left</label><label><input type="checkbox" id="showR" checked> right</label></div>
<div class="row" style="margin-top:8px"><label><input type="checkbox" id="hatch" checked> hatch no data / weak signal</label></div>
__LESION_CONTROL__<label class="block">Views</label>
<div class="views">
<button data-view="Llat">Left lateral</button><button data-view="Rlat">Right lateral</button>
<button data-view="Lmed">Left medial</button><button data-view="Rmed">Right medial</button>
<button data-view="top">Top</button><button data-view="bottom">Bottom</button>
<button data-view="front">Front</button><button data-view="back">Back</button>
</div>
<div id="readout">Drag to spin, scroll to zoom, right-drag to pan. Click the brain to read the z-value there.</div>
<p class="note">Pick a task, then the two conditions to compare: every pair of a task's conditions has its own map, fitted in the same model. Warm colors mark where condition 1 gives the larger response and cool colors where condition 2 does. Conditions of different tasks were scanned in different runs and cannot be compared here.</p>
<p class="note">Volume z-values are averaged over 6 depths between the white and pial surfaces and drawn on the pial surface, the subject's own FreeSurfer reconstruction at full resolution. Volume and surface fits use 5 mm smoothing in 3D and along the cortex respectively, except for the unsmoothed AR(1) fit. Block GLS and run t require coverage in every run. Hatching includes partial run coverage on surface fits. Research maps only. Thresholds are uncorrected and are unsuitable for deciding implant placement. Rest uses the weakest run relative to its own hemisphere. AR(1) exceeded the expected threshold rate in synthetic block tests. These tests assess different effects from the maps. Hatched cortex has no data (outside the analysis mask) or weak BOLD signal (below 40% of this subject's median), mostly from signal loss near the sinuses and skull base: no color there does not mean no activation.</p>
</div>
<div id="view"><div id="loading">Loading surfaces…</div>
<div id="contextLost" role="alert" hidden>WebGL graphics context was lost. Waiting for browser recovery — reload the page if the 3D view does not return.</div>
<div id="measureBar">
<button type="button" id="measure" aria-pressed="false" title="Measure straight-line distance between two points">
<svg aria-hidden="true" width="16" height="16" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6">
<path d="M2 13 13 2l5 5L7 18zM5 10l2 2m1-5 3 3m0-6 2 2"/></svg>Measure</button>
<button type="button" id="clearMeasure" hidden>Clear</button>
<span id="measureHint" role="status" hidden></span>
</div>
<div id="ruler" hidden>
<svg id="rulerLine" width="100%" height="100%" fill="none" aria-hidden="true">
<defs><path id="rulerTicks"/></defs>
<use href="#rulerTicks" stroke="white" stroke-width="2.25"/>
<use href="#rulerTicks" stroke="#111" stroke-width="1"/>
</svg>
<i id="pointA"></i><i id="pointB"></i><output id="rulerLabel"></output>
</div>
<svg id="gizmo" viewBox="0 0 88 88" aria-hidden="true"></svg>
</div>
</div>
<script id="payload" type="application/octet-stream">__DATA__</script>
<script>__THREE__</script>
<script>__ORBIT__</script>
<script>
const META = __META__;
const DIRS = {Llat:[[-1,0,0],"LR"], Rlat:[[1,0,0],"LR"], Lmed:[[1,0,0],"L"],
  Rmed:[[-1,0,0],"R"], top:[[0,-1e-3,1],"LR"], bottom:[[0,1e-3,-1],"LR"],
  front:[[0,1,0],"LR"], back:[[0,-1,0],"LR"]};
const TYPES = {float32:Float32Array, uint32:Uint32Array, uint8:Uint8Array, int16:Int16Array, uint16:Uint16Array};

async function unpack() {
  if (typeof DecompressionStream === "undefined") {
    throw new Error("This browser does not support DecompressionStream (gzip). Please open this viewer in a modern browser (Chrome 80+, Edge 80+, Firefox 113+, or Safari 16.4+).");
  }
  const payloadEl = document.getElementById("payload");
  const text = payloadEl.textContent.trim();
  payloadEl.remove();
  const bin = atob(text);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return await new Response(stream).arrayBuffer();
}

unpack().then(start).catch(err => {
  const el = document.getElementById("loading");
  if (el) el.textContent = "Could not load the surfaces: " + (err && err.message ? err.message : err);
});

function start(buffer) {
  const arr = c => new TYPES[c.dtype](buffer, c.offset, c.length);
  const view = document.getElementById("view");
  document.getElementById("loading").remove();
  const renderer = new THREE.WebGLRenderer({antialias:true});
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.setClearColor(0xf4f4f2);
  view.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, 1, 1, 5000);
  camera.up.set(0, 0, 1);
  scene.add(camera);
  scene.add(new THREE.AmbientLight(0xffffff, 0.32));
  const light = new THREE.DirectionalLight(0xffffff, 0.78);
  light.position.set(0.3, 0.5, 1);
  camera.add(light);

  const group = new THREE.Group();
  scene.add(group);
  const hemis = {};
  const box = new THREE.Box3();
  for (const [h, c] of Object.entries(META.hemis)) {
    const verts = arr(c.verts);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(verts, 3));
    geo.setIndex(new THREE.BufferAttribute(arr(c.faces), 1));
    geo.computeVertexNormals();
    const colors = new Float32Array(verts.length);
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    const mesh = new THREE.Mesh(geo, new THREE.MeshLambertMaterial({vertexColors:true}));
    group.add(mesh);
    geo.computeBoundingBox();
    box.union(geo.boundingBox);
    const stripe = new Uint8Array(verts.length / 3);
    for (let i = 0; i < stripe.length; i++)
      stripe[i] = Math.floor((verts[3*i] + verts[3*i+1] + verts[3*i+2]) / Math.sqrt(3) / (META.hatchMm / 2)) % 2 !== 0 ? 1 : 0;
    hemis[h] = {mesh, verts, colors, gray:arr(c.gray), weak:arr(c.weak), stripe, attr:geo.getAttribute("color")};
  }
  const center = box.getCenter(new THREE.Vector3());
  group.position.copy(center).negate();
  const radius = box.getSize(new THREE.Vector3()).length() / 2;
  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.addEventListener("change", draw);
  const marker = new THREE.Mesh(new THREE.SphereGeometry(1.2, 16, 12), new THREE.MeshBasicMaterial({color:0x00a650}));
  marker.visible = false;
  group.add(marker);

  const $ = id => document.getElementById(id);
  const SVG_NS = "http://www.w3.org/2000/svg";
  const gizmoSvg = $("gizmo");
  const gizmoAxes = [
    {label:"R", vec:new THREE.Vector3(1, 0, 0), color:"#c0392b", pos:true},
    {label:"L", vec:new THREE.Vector3(-1, 0, 0), color:"#c0392b", pos:false},
    {label:"A", vec:new THREE.Vector3(0, 1, 0), color:"#218838", pos:true},
    {label:"P", vec:new THREE.Vector3(0, -1, 0), color:"#218838", pos:false},
    {label:"S", vec:new THREE.Vector3(0, 0, 1), color:"#1f6fb2", pos:true},
    {label:"I", vec:new THREE.Vector3(0, 0, -1), color:"#1f6fb2", pos:false},
  ];
  const gizmoNodes = gizmoAxes.map(ax => {
    const g = document.createElementNS(SVG_NS, "g");
    const line = document.createElementNS(SVG_NS, "line");
    line.setAttribute("x1", "44"); line.setAttribute("y1", "44");
    line.setAttribute("stroke", ax.color);
    line.setAttribute("stroke-width", ax.pos ? "2" : "1.1");
    if (!ax.pos) line.setAttribute("stroke-dasharray", "2 2");
    const circle = document.createElementNS(SVG_NS, "circle");
    circle.setAttribute("r", ax.pos ? "8" : "6.8");
    circle.setAttribute("fill", ax.pos ? ax.color : "#fff");
    circle.setAttribute("stroke", ax.color);
    circle.setAttribute("stroke-width", ax.pos ? "1" : "1.3");
    const text = document.createElementNS(SVG_NS, "text");
    text.textContent = ax.label;
    text.setAttribute("fill", ax.pos ? "#fff" : ax.color);
    g.append(line, circle, text);
    gizmoSvg.appendChild(g);
    return {ax, g, line, circle, text, proj:new THREE.Vector3()};
  });
  const gizmoCenter = document.createElementNS(SVG_NS, "circle");
  gizmoCenter.setAttribute("cx", "44"); gizmoCenter.setAttribute("cy", "44");
  gizmoCenter.setAttribute("r", "2.2"); gizmoCenter.setAttribute("fill", "#444");
  gizmoSvg.appendChild(gizmoCenter);

  function drawGizmo() {
    const invQ = camera.quaternion.clone().invert();
    const cx = 44, cy = 44, r = 27;
    for (const node of gizmoNodes) {
      node.proj.copy(node.ax.vec).applyQuaternion(invQ);
      const sx = cx + node.proj.x * r;
      const sy = cy - node.proj.y * r;
      node.line.setAttribute("x2", sx.toFixed(1));
      node.line.setAttribute("y2", sy.toFixed(1));
      node.circle.setAttribute("cx", sx.toFixed(1));
      node.circle.setAttribute("cy", sy.toFixed(1));
      node.text.setAttribute("x", sx.toFixed(1));
      node.text.setAttribute("y", sy.toFixed(1));
      const depth = node.proj.z;
      const alpha = depth >= 0 ? 1 : Math.max(0.38, 0.85 + 0.47 * depth);
      node.g.setAttribute("opacity", alpha.toFixed(2));
    }
    const ordered = [...gizmoNodes].sort((a, b) => a.proj.z - b.proj.z);
    for (const node of ordered) {
      if (node.proj.z < 0) gizmoSvg.appendChild(node.g);
    }
    gizmoSvg.appendChild(gizmoCenter);
    for (const node of ordered) {
      if (node.proj.z >= 0) gizmoSvg.appendChild(node.g);
    }
  }

  let contextLost = false, disposed = false, drawRaf = 0, recolorRaf = 0;
  const onContextLost = e => {
    e.preventDefault();
    contextLost = true;
    queued = false;
    if (drawRaf) { cancelAnimationFrame(drawRaf); drawRaf = 0; }
    $("contextLost").hidden = false;
  };
  const onContextRestored = () => {
    contextLost = false;
    $("contextLost").hidden = true;
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.setClearColor(0xf4f4f2);
    for (const d of Object.values(hemis)) {
      d.attr.needsUpdate = true;
      d.mesh.geometry.attributes.position.needsUpdate = true;
      if (d.mesh.geometry.attributes.normal) d.mesh.geometry.attributes.normal.needsUpdate = true;
      if (d.mesh.geometry.index) d.mesh.geometry.index.needsUpdate = true;
    }
    resize();
    draw();
  };
  renderer.domElement.addEventListener("webglcontextlost", onContextLost, false);
  renderer.domElement.addEventListener("webglcontextrestored", onContextRestored, false);
  const taskSel = $("task"), selA = $("condA"), selB = $("condB");
  META.tasks.forEach((t, i) => taskSel.add(new Option(t.title, i)));
  if (META.rest) taskSel.add(new Option("Resting-state FC (hcprest)", "rest"));
  if (META.myelin) taskSel.add(new Option("Myelin (T1w/T2w), not a task map", "myelin"));
  const isMyelin = () => taskSel.value === "myelin";
  const isRest = () => taskSel.value === "rest";
  const task = () => META.tasks[taskSel.value];
  const restSeed = () => META.rest.seeds.find(s => s.key === selA.value) || META.rest.seeds[0];
  const scaleMode = () => isRest() ? "rest" : (isMyelin() ? "myelin" : "task");
  let lastScale;

  function setScaleMode(mode) {
    if (mode === lastScale) return;
    lastScale = mode;
    if (mode === "rest") {
      $("statSym").textContent = "r";
      $("thr").min = "0"; $("thr").max = "0.9"; $("thr").step = "0.05"; $("thr").value = META.rest.threshold;
      $("vmax").min = "0.3"; $("vmax").max = "1.0"; $("vmax").step = "0.05"; $("vmax").value = META.rest.vmax;
    } else {
      $("statSym").textContent = "z";
      $("thr").min = "0"; $("thr").max = "8"; $("thr").step = "0.1"; $("thr").value = META.threshold;
      $("vmax").min = "4"; $("vmax").max = "20"; $("vmax").step = "0.5"; $("vmax").value = META.vmax;
    }
  }
  // Each pair of conditions is stored once, as the map a > b; the other direction is the same map negated.
  const find = (a, b) => {
    for (const p of task().pairs) {
      if (p.a === a && p.b === b) return {versions:p.versions, sign:1};
      if (p.a === b && p.b === a) return {versions:p.versions, sign:-1};
    }
    return null;
  };
  const pair = () => find(selA.value, selB.value);
  const label = s => s.options[s.selectedIndex].text;
  let before = {};

  function fillTask() {
    const my = isMyelin(), rs = isRest();
    setScaleMode(scaleMode());
    if (rs) {
      selA.disabled = false; selB.disabled = true; $("swap").disabled = true;
      selA.length = 0;
      for (const s of META.rest.seeds) selA.add(new Option(s.name, s.key));
      selB.length = 0;
      selB.add(new Option("whole-cortex resting FC", "rest"));
    } else if (my) {
      for (const el of [selA, selB, $("swap")]) el.disabled = true;
    } else {
      for (const el of [selA, selB, $("swap")]) el.disabled = false;
      const t = task();
      for (const s of [selA, selB]) {
        s.length = 0;
        for (const [key, name] of t.levels) s.add(new Option(name, key));
      }
      [selA.value, selB.value] = t.first;
      before = {a:selA.value, b:selB.value};
    }
    recolor();
  }

  // One side changed: if there is no map against the other side (the same condition was picked on
  // both sides, or that pair was not fitted), move the other side to what this side showed before,
  // which swaps the two, or failing that to the first condition that has a map against it.
  function sideChanged(changed) {
    if (isRest()) { recolor(); return; }
    const other = changed === selA ? selB : selA;
    if (!find(changed.value, other.value)) {
      const was = changed === selA ? before.a : before.b;
      other.value = find(changed.value, was) ? was : task().levels.map(l => l[0]).find(k => find(changed.value, k));
    }
    before = {a:selA.value, b:selB.value};
    recolor();
  }

  function swap() {
    [selA.value, selB.value] = [selB.value, selA.value];
    before = {a:selA.value, b:selB.value};
    recolor();
  }
  const lut = META.lut;
  let picked = null;

  const fmtScale = (v, rs) => rs ? v.toFixed(2) : v.toFixed(1).replace(/\.0$/, "");

  function version() {
    if (isMyelin() || isRest()) {
      for (const r of document.querySelectorAll("input[name=version]")) r.disabled = true;
      return null;
    }
    const m = pair();
    const checked = document.querySelector("input[name=version]:checked");
    const want = checked ? checked.value : null;
    const shown = want && want in m.versions ? want : ("block" in m.versions ? "block" : Object.keys(m.versions)[0]);
    for (const r of document.querySelectorAll("input[name=version]")) {
      r.disabled = !(r.value in m.versions);
      r.checked = r.value === shown;  // the checked button always names the map on screen
    }
    return shown;
  }

  function zvalues(v, h) {  // int16 z * 100 for the stored direction; multiply by pair().sign
    if (isMyelin() || isRest()) return null;
    const c = pair().versions[v];
    return c ? arr(c[h]) : null;
  }

  function myelinColor() {
    const [lo, hi] = META.myelin.range, mlut = META.myelin.lut, span = hi > lo ? hi - lo : 1;
    for (const id of ["thr", "vmax", "hatch"]) $(id).disabled = true;
    $("t0").textContent = lo.toFixed(2);
    $("t1").textContent = hi.toFixed(2);
    for (const [h, d] of Object.entries(hemis)) {
      const m = arr(META.myelin.hemis[h]), c = d.colors, g = d.gray;
      for (let i = 0; i < g.length; i++) {
        if (m[i] === 0) { const gi = g[i] / 255; c[3*i] = c[3*i+1] = c[3*i+2] = gi; continue; }
        const k = Math.max(0, Math.min(255, Math.round(((m[i] - 1) / 1000 - lo) / span * 255)));
        c[3*i] = mlut[k][0] / 255; c[3*i+1] = mlut[k][1] / 255; c[3*i+2] = mlut[k][2] / 255;
      }
      d.attr.needsUpdate = true;
    }
    const ctx = $("cbar").getContext("2d"), img = ctx.createImageData(256, 1);
    for (let x = 0; x < 256; x++) img.data.set([...mlut[x], 255], 4 * x);
    ctx.putImageData(img, 0, 0);
    $("cbarMid").textContent = "1 = median";
    __LESION_PAINT__if (picked) showPick();
    draw();
  }

  function recolor() {
    if (recolorRaf) { cancelAnimationFrame(recolorRaf); recolorRaf = 0; }
    if (isMyelin()) { version(); return myelinColor(); }
    for (const id of ["thr", "vmax", "hatch"]) $(id).disabled = false;
    $("cbarMid").textContent = "0";
    const rs = isRest();
    const thr = +$("thr").value, vmax = +$("vmax").value, v = version();
    const vtxt = fmtScale(vmax, rs);
    $("thrv").textContent = rs ? thr.toFixed(2) : thr.toFixed(1);
    $("vmaxv").textContent = vtxt;
    $("t0").textContent = "-" + vtxt;
    $("t1").textContent = "+" + vtxt;
    const hatch = $("hatch").checked, scale = rs ? 1 / 1000 : pair().sign / 100;
    const seed = rs ? restSeed() : null;
    for (const [h, d] of Object.entries(hemis)) {
      const counts = !rs && v === "surface" && task().counts ? arr(task().counts[h]) : null;
      const z = rs ? arr(seed.hemis[h]) : zvalues(v, h), c = d.colors, g = d.gray;
      for (let i = 0; i < g.length; i++) {
        const medial = (d.weak[i] & 2) !== 0, isWeak = (d.weak[i] & (rs ? 4 : 1)) !== 0;
        if (medial) {
          const gi = g[i] / 255;
          c[3*i] = gi; c[3*i+1] = gi; c[3*i+2] = gi;
          continue;
        }
        const none = z && z[i] === META.noData;
        const zi = z && !none ? z[i] * scale : 0;
        if (hatch && (none || isWeak || (counts && counts[i] < task().runs)) && d.stripe[i]) {
          c[3*i] = c[3*i+1] = c[3*i+2] = 0.38;
        } else if (Math.abs(zi) > thr) {
          const k = Math.max(0, Math.min(255, Math.round((zi + vmax) / (2 * vmax) * 255)));
          c[3*i] = lut[k][0] / 255; c[3*i+1] = lut[k][1] / 255; c[3*i+2] = lut[k][2] / 255;
        } else {
          const gi = g[i] / 255;
          c[3*i] = gi; c[3*i+1] = gi; c[3*i+2] = gi;
        }
      }
      d.attr.needsUpdate = true;
    }
    __LESION_PAINT__drawColorbar(thr, vmax);
    if (picked) showPick();
    draw();
  }

  function scheduleRecolor() {
    if (!isMyelin()) {
      const rs = isRest(), thr = +$("thr").value, vmax = +$("vmax").value, vtxt = fmtScale(vmax, rs);
      $("thrv").textContent = rs ? thr.toFixed(2) : thr.toFixed(1);
      $("vmaxv").textContent = vtxt;
      $("t0").textContent = "-" + vtxt;
      $("t1").textContent = "+" + vtxt;
    }
    if (recolorRaf) return;
    recolorRaf = requestAnimationFrame(() => {
      recolorRaf = 0;
      if (!disposed) recolor();
    });
  }

  __LESION_FUNCTION__function drawColorbar(thr, vmax) {
    const ctx = $("cbar").getContext("2d");
    const img = ctx.createImageData(256, 1);
    const saturatedOnly = thr >= vmax;
    for (let x = 0; x < 256; x++) {
      let col;
      if (saturatedOnly) {
        col = x < 8 ? lut[0] : (x > 247 ? lut[255] : [200, 200, 200]);
      } else {
        const z = (x / 255) * 2 * vmax - vmax;
        const k = Math.round((z + vmax) / (2 * vmax) * 255);
        col = Math.abs(z) > thr ? lut[k] : [200, 200, 200];
      }
      img.data.set([col[0], col[1], col[2], 255], 4 * x);
    }
    ctx.putImageData(img, 0, 0);
  }

  function setView(name) {
    const [dir, shown] = DIRS[name];
    $("showL").checked = shown.includes("L");
    $("showR").checked = shown.includes("R");
    visibility();
    camera.up.set(0, 0, 1);
    camera.position.set(...dir).normalize().multiplyScalar(radius / Math.tan(Math.PI * 15 / 180) * 0.8);
    controls.target.set(0, 0, 0);
    controls.update();
    draw();
  }

  function visibility() {
    hemis.L.mesh.visible = $("showL").checked;
    hemis.R.mesh.visible = $("showR").checked;
    if (endpoints.length === 1 && !endpoints[0].mesh.visible) {
      endpoints.length = 0;
      updateMeasure();
      return;
    }
    draw();
  }

  const escHtml = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);

  function showPick() {
    const {h, i} = picked;
    const p = hemis[h].verts;
    const lines = [`<b>${h === "L" ? "Left" : "Right"} hemisphere</b>, vertex ${escHtml(i)}`,
      `T1w (mm): <b>${p[3*i].toFixed(1)}, ${p[3*i+1].toFixed(1)}, ${p[3*i+2].toFixed(1)}</b>`];
    const medial = (hemis[h].weak[i] & 2) !== 0, isWeak = !isMyelin() && (hemis[h].weak[i] & (isRest() ? 4 : 1)) !== 0;
    const names = {block:"Block GLS · surface", blockVolume:"Block GLS · volume", runT:"Run t · surface", smoothed:"AR(1) · volume", surface:"AR(1) · surface", unsmoothed:"AR(1) · unsmoothed"};
    if (medial) {
      lines.push("<b>medial wall</b> (not cortex)");
      __LESION_MEDIAL_PICK__
    } else {
      if (isRest()) {
        const rv = arr(restSeed().hemis[h])[i];
        lines.push(`Resting-state FC (${escHtml(label(selA))}): ` +
          (rv === META.noData ? "<b>no data</b>" : `r = <b>${(rv / 1000).toFixed(2)}</b>`));
      } else if (!isMyelin()) {
        lines.push(`${escHtml(label(selA))} &gt; ${escHtml(label(selB))}:`);
        if (task().counts) lines.push("Surface runs with data " + escHtml(arr(task().counts[h])[i]) + " / " + escHtml(task().runs));
        for (const v of Object.keys(names)) {
          const z = zvalues(v, h);
          const reason = ["block", "runT", "surface"].includes(v) ? "missing run coverage" : "outside the analysis mask";
          if (z) lines.push(`${escHtml(names[v])}: ` +
            (z[i] === META.noData ? `<b>no data</b> (${escHtml(reason)})` : `z = <b>${(z[i] * pair().sign / 100).toFixed(2)}</b>`));
        }
      }
      if (META.myelin) {
        const m = arr(META.myelin.hemis[h])[i];
        lines.push(m === 0 ? "myelin: medial wall" : `myelin (T1w/T2w): <b>${((m - 1) / 1000).toFixed(2)}</b> × median`);
      }
      if (isWeak) lines.push("<b>weak BOLD signal</b> here (below 40% of the median): a missing response may be signal loss");
      __LESION_PICK__
    }
    $("readout").innerHTML = lines.join("<br>");
  }

  // Both meshes use the same native T1w millimetres. Keep the exact triangle
  // hits, independent of the nearest-vertex readout and of all map changes.
  let measuring = false;
  const endpoints = [];
  function updateMeasure() {
    const n = endpoints.length;
    view.classList.toggle("measuring", measuring);
    $("measure").setAttribute("aria-pressed", String(measuring));
    $("clearMeasure").hidden = !n;
    $("measureHint").hidden = !measuring || n === 2;
    $("measureHint").textContent = ["Pick first point", "Pick second point", ""][n];
    if (n === 2) {
      const mm = endpoints[0].point.distanceTo(endpoints[1].point);
      const text = mm < 50 ? mm.toFixed(1) + " mm" : (mm / 10).toFixed(2) + " cm";
      const lbl = $("rulerLabel");
      lbl.textContent = text;
      lbl.title = `${mm.toFixed(1)} mm (straight-line)`;
      lbl.setAttribute("aria-label", `${mm.toFixed(1)} mm (straight-line)`);
    }
    occCacheKey = "";
    draw();
  }
  $("measure").addEventListener("click", () => {
    measuring = !measuring;
    if (!measuring && endpoints.length === 1) endpoints.length = 0;
    marker.visible = !measuring && !!picked;
    updateMeasure();
  });
  $("clearMeasure").addEventListener("click", () => {
    endpoints.length = 0;
    updateMeasure();
  });
  function onKeyDown(e) {
    if (e.key === "Escape" && measuring) {
      measuring = false;
      if (endpoints.length === 1) endpoints.length = 0;
      marker.visible = !!picked;
      updateMeasure();
    }
  }
  window.addEventListener("keydown", onKeyDown);

  const occRay = new THREE.Raycaster();
  const occCamPos = new THREE.Vector3();
  const occDir = new THREE.Vector3();
  let occCacheKey = "";
  let occCacheVal = [false, false];

  function isPointOccluded(worldPt) {
    camera.getWorldPosition(occCamPos);
    occDir.copy(worldPt).sub(occCamPos);
    const dist = occDir.length();
    if (dist <= 1.0) return false;
    occDir.divideScalar(dist);
    occRay.set(occCamPos, occDir);
    occRay.near = 0.01;
    occRay.far = dist - 0.8;
    for (const d of Object.values(hemis)) {
      if (!d.mesh.visible) continue;
      if (occRay.intersectObject(d.mesh, false).length > 0) return true;
    }
    return false;
  }

  // Project after rendering, when Three.js has updated the camera and mesh
  // matrices. CSS pixels keep the cap and label sizes fixed while zooming.
  function drawRuler() {
    const layer = $("ruler");
    layer.hidden = !endpoints.length || endpoints.some(e => !e.mesh.visible);
    if (layer.hidden) return;
    const w = view.clientWidth, h = view.clientHeight;
    const [start, end] = endpoints.map(({mesh, point}) => point.clone().applyMatrix4(mesh.matrixWorld));
    const a = start.clone().project(camera), b = end && end.clone().project(camera);
    if ([a,b].some(p => p && Math.abs(p.z) > 1)) { layer.hidden = true; return; }
    const camKey = camera.matrixWorldInverse.elements.map(v => v.toFixed(4)).join(",")
      + "|" + (hemis.L.mesh.visible ? 1 : 0) + (hemis.R.mesh.visible ? 1 : 0)
      + "|" + endpoints.map(e => `${e.point.x.toFixed(2)},${e.point.y.toFixed(2)},${e.point.z.toFixed(2)}`).join(";");
    if (camKey !== occCacheKey) {
      occCacheKey = camKey;
      occCacheVal = [isPointOccluded(start), end ? isPointOccluded(end) : false];
    }
    const [occA, occB] = occCacheVal;
    function place(p, id) {
      p.x = (1 + p.x) * w / 2;
      p.y = (1 - p.y) * h / 2;
      $(id).style.transform = `translate(${p.x}px,${p.y}px)`;
    }
    place(a, "pointA");
    $("pointA").classList.toggle("occluded", occA);
    const line = $("rulerLine"), label = $("rulerLabel");
    $("pointB").hidden = label.hidden = !b;
    line.style.display = b ? "" : "none";
    if (!b) return;
    place(b, "pointB");
    $("pointB").classList.toggle("occluded", occB);
    const segOccluded = occA || occB;
    line.classList.toggle("occluded", segOccluded);
    label.classList.toggle("occluded", segOccluded);
    if (segOccluded) line.setAttribute("stroke-dasharray", "5 4");
    else line.removeAttribute("stroke-dasharray");
    const dx = b.x - a.x, dy = b.y - a.y;
    const length = Math.hypot(dx, dy), angle = Math.atan2(dy, dx);
    // Place ticks along the 3D chord before projection. Skip fine divisions
    // when the view is too foreshortened to distinguish adjacent marks.
    const mm = start.distanceTo(end);
    const step = [1, 5, 10].find(s => s * length >= 2.5 * mm) ?? Infinity;
    const ticks = $("rulerTicks");
    let path = `M0 0H${length}`;
    const tick = new THREE.Vector3();
    for (let i = step; i < mm; i += step) {
      tick.lerpVectors(start, end, i / mm).project(camera);
      const x = Math.hypot((tick.x+1)*w/2 - a.x, (1-tick.y)*h/2 - a.y);
      if (x < 4 || length - x < 4) continue;
      const size = i % 10 === 0 ? 5 : i % 5 === 0 ? 3.5 : 2;
      path += `M${x} ${-size}V${size}`;
    }
    ticks.setAttribute("d", path);
    ticks.setAttribute("transform", `translate(${a.x} ${a.y}) rotate(${angle*180/Math.PI})`);
    // Keep the text upright. Lift the label clear of short or foreshortened spans.
    const tilt = dx < 0 ? angle + Math.PI : angle;
    const lift = length < 155 ? -17 : 0;
    label.style.transform = `translate(${(a.x+b.x)/2}px,${(a.y+b.y)/2}px) translate(-50%,-50%) rotate(${tilt}rad) translateY(${lift}px)`;
  }

  const raycaster = new THREE.Raycaster();
  let down = null;
  renderer.domElement.addEventListener("pointerdown", e => {
    down = e.isPrimary && e.button === 0 ? e : null;
  });
  renderer.domElement.addEventListener("pointercancel", () => { down = null; });
  renderer.domElement.addEventListener("pointermove", e => {
    if (down && Math.hypot(e.clientX - down.clientX, e.clientY - down.clientY) > 4) down = null;
  });
  renderer.domElement.addEventListener("pointerup", e => {
    const press = down;
    down = null;
    if (!press || press.pointerId !== e.pointerId || Math.hypot(e.clientX - press.clientX, e.clientY - press.clientY) > 4) return;
    const r = renderer.domElement.getBoundingClientRect();
    raycaster.setFromCamera({x:(e.clientX - r.left) / r.width * 2 - 1, y:-(e.clientY - r.top) / r.height * 2 + 1}, camera);
    const targets = Object.values(hemis).filter(d => d.mesh.visible).map(d => d.mesh);
    const hit = raycaster.intersectObjects(targets, false)[0];
    if (!hit) return;
    const h = Object.keys(hemis).find(k => hemis[k].mesh === hit.object);
    const p = hemis[h].verts;
    const local = hit.object.worldToLocal(hit.point.clone());
    let best = hit.face.a, bestD = Infinity;
    for (const i of [hit.face.a, hit.face.b, hit.face.c]) {
      const dd = (p[3*i] - local.x) ** 2 + (p[3*i+1] - local.y) ** 2 + (p[3*i+2] - local.z) ** 2;
      if (dd < bestD) { bestD = dd; best = i; }
    }
    if (measuring) {
      if (hemis[h].weak[best] & 2) {
        $("measureHint").hidden = false;
        $("measureHint").textContent = "Pick outside the medial wall";
        return;
      }
      if (endpoints.length === 2) endpoints.length = 0;
      endpoints.push({mesh:hit.object, point:local});
      updateMeasure();
      return;
    }
    picked = {h, i:best};
    marker.position.set(p[3*best], p[3*best+1], p[3*best+2]);
    marker.visible = true;
    showPick();
    draw();
  });

  function resize() {
    const w = view.clientWidth, h = view.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    draw();
  }

  let queued = false;
  function draw() {
    if (queued || disposed || contextLost) return;
    queued = true;
    drawRaf = requestAnimationFrame(() => {
      drawRaf = 0;
      queued = false;
      if (disposed || contextLost) return;
      renderer.render(scene, camera);
      drawGizmo();
      drawRuler();
    });
  }

  function cleanup() {
    if (disposed) return;
    disposed = true;
    queued = false;
    if (drawRaf) { cancelAnimationFrame(drawRaf); drawRaf = 0; }
    if (recolorRaf) { cancelAnimationFrame(recolorRaf); recolorRaf = 0; }
    window.removeEventListener("resize", resize);
    window.removeEventListener("keydown", onKeyDown);
    renderer.domElement.removeEventListener("webglcontextlost", onContextLost, false);
    renderer.domElement.removeEventListener("webglcontextrestored", onContextRestored, false);
    controls.dispose();
    for (const d of Object.values(hemis)) {
      d.mesh.geometry.dispose();
      d.mesh.material.dispose();
    }
    marker.geometry.dispose();
    marker.material.dispose();
    renderer.dispose();
    if (typeof renderer.forceContextLoss === "function") {
      try { renderer.forceContextLoss(); } catch (_) {}
    }
  }
  // Release the graphics memory only when the page is really gone. A page kept in the back/forward cache
  // (persisted) is shown again as it was, and a navigation announced by beforeunload can be cancelled.
  window.addEventListener("pagehide", e => { if (!e.persisted) cleanup(); });
  window.addEventListener("pageshow", e => { if (e.persisted) resize(); });

  // The all-participants page (derivatives/reports/viewer.html) shows this page in a frame. When
  // the participant is switched it asks the page on screen for its settings and hands them to the
  // next one, so the task, conditions, threshold and camera stay the same.
  function getState() {
    const checked = document.querySelector("input[name=version]:checked");
    return {task:isMyelin() ? "myelin" : (isRest() ? "rest" : (task() ? task().title : null)), a:selA.value, b:selB.value,
      version:checked ? checked.value : null,
      thr:$("thr").value, vmax:$("vmax").value, hatch:$("hatch").checked, L:$("showL").checked, R:$("showR").checked,
      lesion:$("lesion") ? $("lesion").checked : null,
      camera:{position:camera.position.toArray(), up:camera.up.toArray(), target:controls.target.toArray()}};
  }

  function setState(s) {
    const i = s.task === "myelin" ? (META.myelin ? "myelin" : -1)
      : (s.task === "rest" ? (META.rest ? "rest" : -1) : META.tasks.findIndex(t => t.title === s.task));
    if (i !== -1) {  // a task this participant did not do: keep the one on screen
      taskSel.value = String(i);
      fillTask();
      if (isRest() && META.rest.seeds.some(x => x.key === s.a)) {
        selA.value = s.a;
      } else if (!isMyelin() && !isRest() && find(s.a, s.b)) {
        [selA.value, selB.value] = [s.a, s.b];
        before = {a:s.a, b:s.b};
      }
    }
    const radios = [...document.querySelectorAll("input[name=version]")];
    for (const r of radios) r.checked = r.value === s.version;
    const checked = document.querySelector("input[name=version]:checked");
    if (!checked || checked.disabled) {
      const fallback = radios.find(r => !r.disabled) || radios[0];
      if (fallback) fallback.checked = true;
    }
    const sourceMode = ["rest", "myelin"].includes(s.task) ? s.task : "task";
    const destinationMode = scaleMode();
    setScaleMode(destinationMode);
    if (sourceMode === destinationMode && destinationMode !== "myelin") {
      $("thr").value = s.thr;
      $("vmax").value = s.vmax;
    }
    $("hatch").checked = s.hatch;
    if ($("lesion") && typeof s.lesion === "boolean") $("lesion").checked = s.lesion;
    $("showL").checked = s.L;
    $("showR").checked = s.R;
    visibility();
    camera.up.set(0, 0, 1);
    camera.position.fromArray(s.camera.position);
    controls.target.fromArray(s.camera.target);
    const off = camera.position.clone().sub(controls.target);
    const dist = off.length();
    if (dist > 0 && Math.hypot(off.x, off.y) < 1e-6 * dist) {
      camera.position.y += (off.z >= 0 ? -1e-3 : 1e-3) * dist;
    }
    controls.update();
    recolor();
  }

  window.addEventListener("message", e => {
    if (e.source !== window.parent || !e.data) return;
    if (e.data.type === "getState") window.parent.postMessage({type:"state", state:getState()}, "*");
    if (e.data.type === "setState") setState(e.data.state);
  });

  taskSel.addEventListener("change", fillTask);
  selA.addEventListener("change", () => sideChanged(selA));
  selB.addEventListener("change", () => sideChanged(selB));
  $("swap").addEventListener("click", swap);
  for (const r of document.querySelectorAll("input[name=version]")) r.addEventListener("change", recolor);
  $("thr").addEventListener("input", scheduleRecolor);
  $("vmax").addEventListener("input", scheduleRecolor);
  $("thr").addEventListener("change", recolor);
  $("vmax").addEventListener("change", recolor);
  $("showL").addEventListener("change", visibility);
  $("showR").addEventListener("change", visibility);
  $("hatch").addEventListener("change", recolor);
  __LESION_EVENTS__for (const b of document.querySelectorAll("[data-view]")) b.addEventListener("click", () => setView(b.dataset.view));
  window.addEventListener("resize", resize);
  resize();
  fillTask();
  setView("Rlat");
  if (window.parent !== window) window.parent.postMessage({type:"ready"}, "*");
}
</script>
</body></html>
"""


# Viewer additions for a lesion projection, substituted into TEMPLATE only when one exists.
LESION_JS = {
    "__LESION_CONTROL__": (
        '<div class="row" style="margin-top:8px"><label><input type="checkbox" id="lesion" checked> '
        'Lesion (purple, cross-hatched)</label></div>\n'
        '<p class="note">Lesion: __SOURCE__ stroke lesion mask projected across the white-pial ribbon. Its '
        'purple cross-hatching differs from the gray hatching of no data or weak BOLD signal.</p>\n'),
    "__LESION_PAINT__": "paintLesion();\n    ",
    "__LESION_PICK__": 'lines.push(`Lesion: <b>${(hemis[h].weak[i] & 8) ? "yes" : "no"}</b>`);\n      ',
    "__LESION_MEDIAL_PICK__": 'lines.push("Lesion: n/a (medial wall)");\n      ',
    "__LESION_EVENTS__": '$("lesion").addEventListener("change", recolor);\n  ',
    "__LESION_FUNCTION__": """function paintLesion() {  // bit 3 of the flags: purple tint with stripes in the other diagonal
    if (!$("lesion").checked) return;
    const purple = [0.55, 0.15, 0.75];
    for (const d of Object.values(hemis)) {
      const c = d.colors, v = d.verts;
      for (let i = 0; i < d.gray.length; i++) {
        if (!(d.weak[i] & 8)) continue;
        const s = Math.floor((v[3*i] - v[3*i+1] + v[3*i+2]) / Math.sqrt(3) / (META.hatchMm / 2)) % 2 !== 0;
        for (let k = 0; k < 3; k++) c[3*i+k] = s ? purple[k] : 0.5 * c[3*i+k] + 0.5 * purple[k];
      }
      d.attr.needsUpdate = true;
    }
  }

  """,
}


def main():
    warnings.filterwarnings("ignore", category=FutureWarning, module=r"^(nilearn|nibabel|matplotlib)\b")
    warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"^(nilearn|nibabel|matplotlib)\b")
    subjects = [s.removeprefix("sub-") for s in sys.argv[1:]] or sorted(
        p.name[4:] for p in (fl.ROOT / "rawdata").glob("sub-*") if p.is_dir())
    for sub in subjects:
        if sf.anat(sub, "hemi-L_pial.surf.gii") is None:
            print(f"sub-{sub}: no FreeSurfer surfaces (fMRIPrep --fast?), skipped", flush=True)
            continue
        subject(sub)


if __name__ == "__main__":
    main()
