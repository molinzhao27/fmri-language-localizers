#!/usr/bin/env python3
"""Candidate Utah array sites on the left precentral gyral crown, scored by task fMRI.

1. HCP-MMP1.0 areas are put on the subject's own cortical surface: the fsaverage annotation is
   copied to each subject vertex through FreeSurfer's spherical registration (folding-based, so
   less accurate than MSMAll; replace with the subject's MSMAll parcellation when available).
2. Task z-maps are sampled onto the surface between the white and pial surfaces. ProdLoc maps
   come from GLMs without volumetric smoothing (which would mix the banks of the central
   sulcus); averaging over the array's own footprint is the only spatial pooling.
3. Every pial vertex in a target area is tried as the centre of a 4 x 4 mm array. Its footprint
   (all vertices within the array's half-diagonal) must lie on the gyral crown and face the same
   way, so the array can sit flat on cortex exposed by a craniotomy; the centre must face laterally
   (excludes the medial wall).
4. Each footprint gets two scores, the mean footprint z over
   - task: articulation, word and sentence production vs fixation (includes seeing, reading,
     eye movements and attention as well as speech), and
   - speech: articulation vs reading word lists and sentence production vs event judgment,
     each against a visually matched condition.
   Sites must reach the map threshold on the task score and are ranked by the speech score; the
   best per area are kept, at least two footprint radii apart across all areas so no two
   footprints share cortex. Area 4 runs the whole motor strip, so only its ventral part next to
   6v / 55b is searched.
5. With several ProdLoc runs, sites are also chosen with each run held out in turn and scored on
   that run (crossval table); "reselected" counts the folds that pick a site at the same place.
   The full-data per-run values are not an independent check, since those runs chose the site.

Outputs in derivatives/targeting/sub-*/: a site table (T1w scanner coordinates of the footprint
centre on the pial surface), a T1w-space NIfTI with each site's cortical ribbon labelled by its
rank (for neuronavigation), the atlas on the subject surface, and figures.

Usage: target.py SUBJECT [SUBJECT ...]
"""

import os
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import firstlevel as fl

ATLAS = Path(os.environ.get("ATLAS_DIR") or fl.ROOT / "atlases") / "HCP-MMP1" / "lh.HCP-MMP1.annot"
FSAVERAGE_SPHERE = "/opt/freesurfer/subjects/fsaverage/surf/lh.sphere.reg"
OUT = fl.ROOT / "derivatives" / "targeting"

TARGET_AREAS = ["6v", "55b", "4"]
SHOWN_AREAS = ["6v", "55b", "4", "44", "6d", "3b", "FEF", "PEF"]
ARRAY_MM = 4.0
FOOTPRINT_RADIUS = ARRAY_MM / np.sqrt(2)   # half-diagonal: every corner of the array is inside
MIN_CROWN_FRACTION = 0.9                   # of footprint vertices with sulc < 0 and facing outward
MIN_AREA_FRACTION = 0.7                    # of footprint vertices inside the site's own area
MIN_LATERAL_NORMAL = 0.3                  # outward normal must point this much to the left (lateral convexity)
MIN_SPACING_MM = 2 * FOOTPRINT_RADIUS      # between centres of kept sites, in any area: footprints are disjoint
SITES_PER_AREA = 3
MIN_SCORE = fl.Z_THRESHOLD                 # footprint mean z a kept site must reach
SPEECH_AREAS = ["6v", "55b"]
MAX_AREA4_DISTANCE_MM = 5.0                # area 4 centres this close to 6v / 55b (face and larynx, not hand or leg)
SPEECH_DISPLAY_Z = 2.3                     # figure threshold for the speech-score map

# Atlas sanity check: each HCP area should land on the FreeSurfer gyrus it belongs to.
ATLAS_CHECK = {"6v": ([1024], 0.9), "6d": ([1024], 0.9), "3b": ([1022], 0.85), "44": ([1018], 0.9),
               "55b": ([1024, 1003], 0.9), "4": ([1024, 1017], 0.9)}

# (column name, task, contrast, map desc); scores are means of these columns' footprint z.
CONTRASTS = [
    ("articulation", "production", "artic_gt_fix", "unsmoothed"),
    ("word_production", "production", "wprod_gt_fix", "unsmoothed"),
    ("sentence_production", "production", "sprod_gt_fix", "unsmoothed"),
    ("artic_vs_reading", "production", "artic_gt_wcomp", "unsmoothed"),
    ("sentence_vs_event", "production", "sprod_gt_evsem", "unsmoothed"),
    ("rhyme_language", "almrhymevisual", "language_gt_control", None),
    ("semantic_language", "almsemanticvisual", "language_gt_control", None),
]
SCORES = {"score_task": ["articulation", "word_production", "sentence_production"],
          "score_speech": ["artic_vs_reading", "sentence_vs_event"]}


def surf(sub, kind):
    anat = next(fl.FMRIPREP.glob(f"sub-{sub}/**/anat"))
    return next(anat.glob(f"sub-{sub}*_hemi-L_{kind}"))


def vertex_normals(coords, faces):
    tri = coords[faces]
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = np.zeros_like(coords)
    for k in range(3):
        np.add.at(n, faces[:, k], face_n)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def subject_atlas(sub):
    """HCP-MMP1 label index and area names for every subject vertex."""
    labels, _, names = nib.freesurfer.read_annot(str(ATLAS))
    names = [n.decode().removeprefix("L_").removesuffix("_ROI") for n in names]
    fs_sphere, _ = nib.freesurfer.read_geometry(FSAVERAGE_SPHERE)
    sub_sphere = nib.load(surf(sub, "space-fsaverage_desc-reg_sphere.surf.gii")).darrays[0].data
    _, nearest = cKDTree(fs_sphere).query(sub_sphere)
    return labels[nearest], names


def zmap(sub, task, contrast, desc=None, run=None):
    tag = (f"_run-{run}" if run else "") + (f"_desc-{desc}" if desc else "")
    return fl.OUT / f"sub-{sub}" / f"sub-{sub}_task-{task}_contrast-{contrast}{tag}_stat-z.nii.gz"


def run_labels(sub, task, contrast, desc=None):
    tag = f"_desc-{desc}" if desc else ""
    found = sorted(fl.OUT.glob(f"sub-{sub}/sub-{sub}_task-{task}_contrast-{contrast}_run-*{tag}_stat-z.nii.gz"))
    return [p.name.split("_run-")[1].split("_")[0] for p in found if ("_desc-" in p.name) == bool(desc)]


def select(candidates, coords, values):
    """Greedy, best speech score first across all areas (so a strong site keeps its place when it
    crowds a weaker one just across an area border); `values` holds the two scores per footprint."""
    eligible = values[(values["score_task"] >= MIN_SCORE) & (values["score_speech"] > 0)]
    kept, per_area = [], dict.fromkeys(TARGET_AREAS, 0)
    for i in eligible.sort_values("score_speech", ascending=False).index:
        area, v = candidates.at[i, "area"], candidates.at[i, "vertex"]
        if per_area[area] < SITES_PER_AREA and all(np.linalg.norm(coords[v] - coords[candidates.at[j, "vertex"]])
                                                   >= MIN_SPACING_MM for j in kept):
            kept.append(i)
            per_area[area] += 1
    return kept


def crossval(candidates, coords, run_cols):
    """Leave one run out: choose sites on the other runs (Stouffer-combined per-run z) and score
    them on the held-out run."""
    labels = sorted({r for cols in run_cols.values() for r in cols})
    rows = []
    for held in labels:
        train = [r for r in labels if r != held]
        values, held_values = pd.DataFrame(index=candidates.index), pd.DataFrame(index=candidates.index)
        for score, cols in SCORES.items():
            values[score] = np.mean([sum(candidates[f"{c}_run-{r}"] for r in train) / np.sqrt(len(train))
                                     for c in cols], axis=0)
            held_values[score] = np.mean([candidates[f"{c}_run-{held}"] for c in cols], axis=0)
        held_rank = held_values["score_speech"].rank(pct=True)
        for rank, i in enumerate(select(candidates, coords, values), 1):
            rows.append({"heldout_run": held, "train_rank": rank, "area": candidates.at[i, "area"],
                         "vertex": int(candidates.at[i, "vertex"]),
                         "train_score_speech": values.at[i, "score_speech"],
                         "heldout_score_speech": held_values.at[i, "score_speech"],
                         "heldout_score_task": held_values.at[i, "score_task"],
                         "heldout_percentile": round(100 * held_rank[i])})
    return pd.DataFrame(rows), len(labels)


def find_sites(sub):
    from nilearn import surface

    pial = nib.load(surf(sub, "pial.surf.gii"))
    coords, faces = pial.darrays[0].data.astype(float), pial.darrays[1].data
    white = nib.load(surf(sub, "white.surf.gii")).darrays[0].data.astype(float)
    sulc = nib.load(surf(sub, "sulc.shape.gii")).darrays[0].data
    normals = vertex_normals(coords, faces)
    label, names = subject_atlas(sub)
    area_of = np.array(names)[label]

    maps, runs = {}, {}
    for col, task, contrast, desc in CONTRASTS:
        path = zmap(sub, task, contrast, desc)
        if not path.exists():
            continue
        sample = lambda p: surface.vol_to_surf(str(p), str(surf(sub, "pial.surf.gii")),
                                               inner_mesh=str(surf(sub, "white.surf.gii")),
                                               kind="depth", n_samples=6)
        maps[col] = sample(path)
        runs[col] = {r: sample(zmap(sub, task, contrast, desc, r)) for r in run_labels(sub, task, contrast, desc)}
    missing = [c for cols in SCORES.values() for c in cols if c not in maps]
    if missing:
        raise SystemExit(f"sub-{sub}: no {', '.join(missing)} map (ProdLoc, unsmoothed; rerun firstlevel.py)")

    tree = cKDTree(coords)
    border_tree = {a: cKDTree(coords[area_of != a]) for a in TARGET_AREAS}
    speech_distance = cKDTree(coords[np.isin(area_of, SPEECH_AREAS)]).query(coords)[0]
    allowed = {a: np.ones(len(coords), bool) for a in TARGET_AREAS}
    allowed["4"] = speech_distance <= MAX_AREA4_DISTANCE_MM
    rows = []
    for area in TARGET_AREAS:
        for v in np.flatnonzero((area_of == area) & allowed[area] & (sulc < 0)
                                & (-normals[:, 0] > MIN_LATERAL_NORMAL)):
            foot = np.asarray(tree.query_ball_point(coords[v], FOOTPRINT_RADIUS))
            facing = normals[foot] @ normals[v] > 0.5
            foot = foot[facing]
            crown = np.mean(sulc[foot] < 0) * facing.mean()
            purity = np.mean(area_of[foot] == area)
            if crown < MIN_CROWN_FRACTION or purity < MIN_AREA_FRACTION:
                continue
            row = {"area": area, "vertex": int(v), "crown_fraction": crown, "area_fraction": purity,
                   "border_mm": float(border_tree[area].query(coords[v])[0])}
            for col, data in maps.items():
                row[col] = float(data[foot].mean())
                for r, d in runs[col].items():
                    row[f"{col}_run-{r}"] = float(d[foot].mean())
            for score, cols in SCORES.items():
                row[score] = float(np.mean([row[c] for c in cols]))
                labels = sorted(runs[cols[0]])
                if labels:
                    row[f"{score}_per_run"] = "/".join(
                        f"{np.mean([row[f'{c}_run-{r}'] for c in cols]):.1f}" for r in labels)
            rows.append(row)
    if not rows:
        raise SystemExit(f"sub-{sub}: no footprint in {', '.join(TARGET_AREAS)} passes the crown, area and "
                         "orientation rules; check the surfaces and the atlas transfer")
    candidates = pd.DataFrame(rows)

    run_cols = {c: list(runs[c]) for cols in SCORES.values() for c in cols}
    folds, n_folds = crossval(candidates, coords, run_cols) if all(len(r) > 1 for r in run_cols.values()) \
        else (pd.DataFrame(), 0)
    sites = candidates.loc[select(candidates, coords, candidates[list(SCORES)])].reset_index(drop=True)
    if n_folds:
        near = lambda v, fold: any(np.linalg.norm(coords[v] - coords[w]) < MIN_SPACING_MM
                                   for w in folds.loc[folds.heldout_run == fold, "vertex"])
        sites["reselected"] = [f"{sum(near(v, f) for f in folds.heldout_run.unique())}/{n_folds}"
                               for v in sites.vertex]
    else:
        sites["reselected"] = "one run: not validated"
    sites.insert(0, "rank", np.arange(1, len(sites) + 1))
    xyz = coords[sites.vertex.to_numpy()]
    for k, axis in enumerate("xyz"):
        sites.insert(3 + k, f"T1w_{axis}", xyz[:, k].round(1))
    feet = [np.asarray(tree.query_ball_point(coords[v], FOOTPRINT_RADIUS)) for v in sites.vertex]
    feet = [f[normals[f] @ normals[v] > 0.5] for f, v in zip(feet, sites.vertex)]
    geometry = dict(coords=coords, faces=faces, white=white, normals=normals, sulc=sulc)
    if n_folds:
        xyz = coords[folds.vertex.to_numpy()]
        for k, axis in enumerate("xyz"):
            folds.insert(4 + k, f"T1w_{axis}", xyz[:, k].round(1))
    return sites, candidates, folds, feet, maps, label, names, geometry


def atlas_check(sub, label, names, geometry):
    """Fraction of each HCP area's vertices that fall in its expected FreeSurfer (Desikan) gyrus."""
    area_of = np.array(names)[label]
    mid = (geometry["coords"] + geometry["white"]) / 2
    dseg = nib.load(fl.anat_file(sub, "desc-aparcaseg_dseg.nii.gz"))
    ijk = np.rint(fl.apply_affine(np.linalg.inv(dseg.affine), mid)).astype(int)
    dk = np.asarray(dseg.dataobj)[tuple(ijk.T)]
    rows = []
    for area, (expected, needed) in ATLAS_CHECK.items():
        frac = float(np.isin(dk[area_of == area], expected).mean())
        rows.append({"area": area, "expected_gyrus_labels": "+".join(map(str, expected)),
                     "fraction_in_expected": round(frac, 3), "result": "PASS" if frac >= needed else "FAIL"})
    return pd.DataFrame(rows)


def ribbon_mask(sub, feet, geometry, path):
    t1w = nib.load(fl.anat_file(sub, "desc-preproc_T1w.nii.gz"))
    inv = np.linalg.inv(t1w.affine)
    mask = np.zeros(t1w.shape[:3], np.int16)
    for rank, foot in enumerate(feet, 1):
        for t in np.linspace(0, 1, 11):
            pts = geometry["white"][foot] + t * (geometry["coords"][foot] - geometry["white"][foot])
            ijk = np.rint(fl.apply_affine(inv, pts)).astype(int)
            ok = np.all((ijk >= 0) & (ijk < mask.shape), axis=1)
            mask[tuple(ijk[ok].T)] = rank
    nib.Nifti1Image(mask, t1w.affine, t1w.header).to_filename(path)


def atlas_gifti(label, names, path):
    table = nib.gifti.GiftiLabelTable()
    cmap = plt.get_cmap("tab20")
    for i, name in enumerate(names):
        entry = nib.gifti.GiftiLabel(key=i, red=cmap(i % 20)[0], green=cmap(i % 20)[1], blue=cmap(i % 20)[2],
                                     alpha=0.0 if i == 0 else 1.0)
        entry.label = name
        table.labels.append(entry)
    img = nib.gifti.GiftiImage(labeltable=table)
    img.add_gifti_data_array(nib.gifti.GiftiDataArray(label.astype(np.int32), intent="NIFTI_INTENT_LABEL",
                                                      datatype="NIFTI_TYPE_INT32"))
    img.to_filename(path)


def render_panel(mesh, data, bg, label, shown, colors, site_roi, sites, normals, title, threshold=fl.Z_THRESHOLD):
    """One lateral view at high resolution, cropped around the candidate sites."""
    from mpl_toolkits.mplot3d import proj3d
    from nilearn import plotting

    fig = plt.figure(figsize=(9, 7), facecolor="black")
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    plotting.plot_surf_stat_map(mesh, data, bg_map=bg, hemi="left", view="lateral", threshold=threshold,
                                vmax=10, cmap="cold_hot", colorbar=False, darkness=None, axes=ax, figure=fig,
                                bg_on_data=True)
    plotting.plot_surf_contours(mesh, label, levels=shown, colors=colors, axes=ax, figure=fig)
    plotting.plot_surf_contours(mesh, site_roi, levels=sorted(set(site_roi) - {0}),
                                colors=["#ffffff"] * (len(set(site_roi)) - 1), axes=ax, figure=fig)
    coords = mesh[0]
    tips = coords[sites.vertex] + 5 * normals[sites.vertex]
    for rank, p in zip(sites["rank"], tips):
        ax.text(*p, str(rank), color="white", fontsize=9, weight="bold", ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.15", fc="black", ec="white", lw=0.6, alpha=0.8))
    ax.set_box_aspect(None, zoom=1.35)
    ax.set_facecolor("black")
    ax.set_axis_off()
    dpi = 220
    fig.canvas.draw()
    x2, y2, _ = proj3d.proj_transform(*coords[sites.vertex].T, ax.get_proj())
    px = ax.transData.transform(np.column_stack([x2, y2])) * dpi / fig.dpi
    fig.set_dpi(dpi)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    plt.close(fig)
    h = img.shape[0]
    margin = 0.09 * img.shape[1]
    x0, x1 = px[:, 0].min() - margin, px[:, 0].max() + margin
    y0, y1 = h - px[:, 1].max() - margin, h - px[:, 1].min() + margin
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    box = [int(max(cx - side / 2, 0)), int(min(cx + side / 2, img.shape[1])),
           int(max(cy - side / 2, 0)), int(min(cy + side / 2, h))]
    return img, box, title


def figure(sub, sites, feet, maps, label, names, geometry, path):
    coords, faces = geometry["coords"], geometry["faces"]
    curv = nib.load(surf(sub, "curv.shape.gii")).darrays[0].data
    bg = 0.5 - 0.3 * np.tanh(4 * curv)
    areas = [a for a in SHOWN_AREAS if a in names]
    shown = [names.index(a) for a in areas]
    colors = ["#00e5ff", "#39ff14", "#ffd700", "#ff4dff", "#ff8c00", "#9a9a9a", "#4d79ff", "#b266ff"][:len(shown)]
    site_roi = np.zeros(len(coords), int)
    for rank, foot in enumerate(feet, 1):
        site_roi[foot] = rank
    # (map, title, display threshold): the speech score subtracts matched conditions, so its z is lower.
    panels = [(np.mean([maps[c] for c in SCORES["score_task"]], axis=0), "task score (vs fixation)", fl.Z_THRESHOLD),
              (np.mean([maps[c] for c in SCORES["score_speech"]], axis=0), "speech score (vs matched)", SPEECH_DISPLAY_Z)]
    if "rhyme_language" in maps:
        panels.append((maps["rhyme_language"], "ALM rhyme (no speech output)", fl.Z_THRESHOLD))
    renders = [render_panel((coords, faces), data, bg, label, shown, colors, site_roi, sites, geometry["normals"],
                            title, threshold) for data, title, threshold in panels]

    n = len(renders)
    fig, axes = plt.subplots(1, n + 1, figsize=(5.2 * (n + 1), 5.9), facecolor="black",
                             gridspec_kw={"width_ratios": [1.15] + [1] * n})
    overview, box, _ = renders[0]
    axes[0].imshow(overview)
    x0, x1, y0, y1 = box
    axes[0].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.2))
    axes[0].set_title("overview (task score)", color="white", fontsize=12)
    for ax, (img, (x0, x1, y0, y1), title) in zip(axes[1:], renders):
        ax.imshow(img[y0:y1, x0:x1])
        ax.set_title(title, color="white", fontsize=12)
    for ax in axes:
        ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.12, wspace=0.03)
    fig.text(0.5, 0.065, "outlines = HCP-MMP1 areas; white outlines = candidate 4x4 mm array footprints, numbered "
             f"by rank; red-yellow from z {fl.Z_THRESHOLD} (speech score from {SPEECH_DISPLAY_Z}) to 10; "
             "ProdLoc maps unsmoothed", color="#cccccc", ha="center", fontsize=10)
    for i, (a, c) in enumerate(zip(areas, colors)):
        fig.text(0.5 + 0.04 * (i - (len(areas) - 1) / 2), 0.025, a, color=c, fontsize=12, weight="bold",
                 ha="center")
    fig.suptitle(f"sub-{sub}  candidate Utah array sites, left precentral (dry run: folding-based atlas)",
                 color="white", fontsize=14)
    fig.savefig(path, dpi=150, facecolor="black")
    plt.close(fig)


def main():
    warnings.filterwarnings("ignore")
    for sub in (s.removeprefix("sub-") for s in sys.argv[1:]):
        out = OUT / f"sub-{sub}"
        out.mkdir(parents=True, exist_ok=True)
        sites, candidates, folds, feet, maps, label, names, geometry = find_sites(sub)
        sites.round(2).to_csv(out / f"sub-{sub}_hemi-L_desc-arraysites.tsv", sep="\t", index=False)
        cv = out / f"sub-{sub}_hemi-L_desc-crossval.tsv"
        cv.unlink(missing_ok=True)
        if not folds.empty:
            folds.round(2).to_csv(cv, sep="\t", index=False)
        candidates.round(2).to_csv(out / f"sub-{sub}_hemi-L_desc-allfootprints.tsv", sep="\t", index=False)
        check = atlas_check(sub, label, names, geometry)
        check.to_csv(out / f"sub-{sub}_hemi-L_desc-atlascheck.tsv", sep="\t", index=False)
        ribbon_mask(sub, feet, geometry, out / f"sub-{sub}_space-T1w_desc-arraysites_dseg.nii.gz")
        atlas_gifti(label, names, out / f"sub-{sub}_hemi-L_atlas-HCPMMP1_dseg.label.gii")
        png = out / f"sub-{sub}_hemi-L_desc-arraysites.png"
        png.unlink(missing_ok=True)
        if sites.empty:
            print(f"sub-{sub}: no footprint reaches task score {MIN_SCORE} with a positive speech score; no sites")
            continue
        figure(sub, sites, feet, maps, label, names, geometry, png)
        cols = ["rank", "area", "T1w_x", "T1w_y", "T1w_z", *SCORES, "reselected"]
        cols += [c for c in sites if c.endswith("_per_run")] + ["border_mm"]
        print(f"sub-{sub}: {len(candidates)} valid footprints; atlas check "
              + ", ".join(f"{r.area} {r.result}" for r in check.itertuples()))
        print(sites[cols].round(2).to_string(index=False))
        if not folds.empty:
            print(folds[["heldout_run", "train_rank", "area", "train_score_speech", "heldout_score_speech",
                         "heldout_percentile"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
