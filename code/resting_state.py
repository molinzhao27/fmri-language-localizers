#!/usr/bin/env python3
"""Resting-state functional connectivity (task-hcprest) on each subject's own cortical surface.

Computes task-free seed-based functional connectivity maps on fsnative surfaces from fMRIPrep's
preprocessed resting-state BOLD runs:
  - 5 mm FWHM cortical surface smoothing along the midthickness mesh (medial wall excluded)
  - Simultaneous nuisance regression (24 Friston motion params, 10 combined-mask aCompCor,
    cortical global signal + derivative, cosine bandpass at 0.01–0.10 Hz, non-steady-state and
    FD > 0.5 mm or standardized DVARS > 1.5 frame-censoring regressors)
  - Joint projection, normally censoring one adjacent frame on each side (fallbacks in rest_runs.tsv)
  - Fisher-z averaged across runs (weighted by residual dimensions), converted back to Pearson r

Outputs in derivatives/rest/sub-<label>/:
  sub-<label>_seed-<key>_hemi-{L,R}_space-fsnative_desc-fc_stat-r.shape.gii  (NaN = no data/medial wall)
  sub-<label>_rest_runs.tsv           run QC, censoring, reduced models and exclusions
  sub-<label>_rest_summary.tsv        per-seed AP/PA split-half reliability & contralateral coupling
  sub-<label>_rest_task_corrob.tsv    spatial correlation r between each rest-FC map and surface task maps
  sub-<label>_rest_lesion.json        only with a stroke lesion projection (lesion_seg.py): per-seed lesion
                                      overlap (flagged at >= 25%) and the lesioned vertices left out of the
                                      cortical global signal; the summary TSV gains the same two columns

Usage: resting_state.py [SUBJECT ...]
"""

import json
import sys
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.freesurfer import read_annot
from scipy.linalg import null_space
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import firstlevel as fl
import lesion_seg
from native_regions import freesurfer_dir, regions
import surface_figures as sf
import surface_glm

OUT = fl.ROOT / "derivatives" / "rest"
SUFFIX = "space-fsnative_desc-fc_stat-r.shape.gii"
HIGH_PASS_HZ = 0.01
LOW_PASS_HZ = 0.10
FD_CENSOR_MM = 0.5
DVARS_CENSOR = 1.5
SEED_BUFFER_MM = 5.0
MIN_RESIDUAL_DIM = 20
# In order: pad spikes, maximum combined-mask components, include motion squares.
REST_MODELS = ((True, 10, True), (False, 10, True), (False, 5, True), (False, 5, False))

# (key, display title, seed hemi, seed spec, contralateral homolog spec for QC)
SEEDS = [
    ("lang_ifg", "Language network (L IFG seed)", "L", ("aparc", ["parsopercularis", "parstriangularis"]),
     ("R", "aparc", ["parsopercularis", "parstriangularis"])),
    ("lang_ptemp", "Language network (L posterior temporal seed)", "L", ("ptemp", None),
     ("R", "ptemp", None)),
    ("motor_ventral_L", "Speech / face motor (L ventral precentral seed)", "L", ("precentral_ventral", None),
     ("R", "precentral_ventral", None)),
    ("motor_ventral_R", "Speech / face motor (R ventral precentral seed)", "R", ("precentral_ventral", None),
     ("L", "precentral_ventral", None)),
    ("motor_hand_R", "Hand motor (R dorsal precentral seed)", "R", ("precentral_dorsal", None),
     ("L", "precentral_dorsal", None)),
    ("auditory_L", "Auditory network (L Heschl's gyrus seed)", "L", ("aparc", ["transversetemporal"]),
     ("R", "aparc", ["transversetemporal"])),
    ("visual_L", "Visual network (L calcarine seed)", "L", ("aparc", ["pericalcarine"]),
     ("R", "aparc", ["pericalcarine"])),
]

def seeds_for(sub):
    """Keep the original seven keys, add homologues and the task anatomical masks."""
    seeds = list(SEEDS)
    for key, title, h, spec, (opposite, kind, arg) in SEEDS:
        if key in ("motor_ventral_L", "motor_ventral_R"):
            continue
        new_key = key.removesuffix("_" + h) + "_" + opposite
        seeds.append((new_key, title.replace(f"({h} ", f"({opposite} "), opposite,
                      (kind, arg), (h, *spec)))
    bilateral = [
        ("pMTG", "Posterior middle temporal"),
        ("pSTG", "Posterior superior temporal"),
        ("supramarginal", "Supramarginal gyrus"),
    ]
    atlas = fl.ROOT / "atlases" / "HCP-MMP1"
    available = [(atlas / f"{h}h.HCP-MMP1.annot").is_file() for h in "lr"]
    if any(available) and not all(available):
        raise ValueError("Both HCP-MMP1 hemisphere annotations are required")
    if all(available):
        bilateral.extend([("55b", "Projected HCP 55b"), ("6v", "Projected HCP 6v"),
                          ("55b_in_precentral", "Projected HCP 55b within precentral")])
    for name, title in bilateral:
        spec = ("aparc", [name]) if name == "supramarginal" else ("region", name)
        for h, opposite in ("LR", "RL"):
            seeds.append((f"{name}_{h}", f"{title} ({h})", h, spec, (opposite, *spec)))
    return seeds


CORROB_TASKS = [
    ("almsemanticvisual", "language_gt_control"),
    ("readinglocalizer", "sentence_gt_nonword"),
    ("auditorylocalizer", "intact_gt_degraded"),
    ("production", "sprod_gt_fix"),
    ("production", "artic_gt_fix"),
    ("production", "sprod_gt_evsem"),
    ("production", "sprod_gt_wprod"),
    ("syllableseq", "sequence_gt_rest"),
]


def rest_runs(sub):
    """Unique (hemi-L path, hemi-R path, stem_dir) for task-hcprest fsnative BOLD runs."""
    hits = sorted(fl.ROOT.glob(
        f"derivatives/fmriprep*/sub-{sub}/**/func/sub-{sub}_*task-hcprest*_hemi-L_space-fsnative_bold.func.gii"
    ))
    seen, out = {}, []
    for pL in hits:
        if pL.name in seen:
            if not pL.samefile(seen[pL.name]):
                raise ValueError(f"Multiple resting inputs for {pL.name}")
            continue
        pR = pL.with_name(pL.name.replace("_hemi-L_", "_hemi-R_"))
        if not pR.exists():
            raise FileNotFoundError(pR)
        seen[pL.name] = pL
        out.append((pL, pR))
    return out


# Build a binary cortical seed mask from FreeSurfer aparc labels and geometric splits
def roi_mask(annot_labels, annot_names, verts, kind, arg):
    idx = lambda name: annot_names.index(name)
    if kind == "aparc":
        return np.isin(annot_labels, [idx(r) for r in arg])
    if kind == "ptemp":
        banks = annot_labels == idx("bankssts")
        mt = annot_labels == idx("middletemporal")
        post_mt = mt & (verts[:, 1] < np.median(verts[mt, 1]))
        return banks | post_mt
    if kind == "precentral_ventral":
        pc = annot_labels == idx("precentral")
        return pc & (verts[:, 2] < np.median(verts[pc, 2]))
    if kind == "precentral_dorsal":
        pc = annot_labels == idx("precentral")
        return pc & (verts[:, 2] >= np.median(verts[pc, 2]))
    raise ValueError(kind)


# Read TR from the GIFTI sidecar, falling back to the matching rawdata BOLD JSON
def run_tr(gii_path):
    sidecar = Path(str(gii_path).replace(".func.gii", ".json"))
    if sidecar.exists():
        meta = json.loads(sidecar.read_text())
        if "RepetitionTime" in meta:
            return float(meta["RepetitionTime"])
    stem = gii_path.name.split("_hemi-")[0]
    for cand in fl.ROOT.glob(f"rawdata/sub-*/**/func/{stem}_bold.json"):
        meta = json.loads(cand.read_text())
        if "RepetitionTime" in meta:
            return float(meta["RepetitionTime"])
    raise FileNotFoundError(f"No RepetitionTime found for {gii_path}")


def confounds_matrix(gii_path, n_trs, tr, global_sig, use_dvars=True, *, model=None):
    """Select the first adequate joint projection, or reuse its model for sensitivity fits."""
    stem = gii_path.name.split("_hemi-")[0]
    tsv = gii_path.parent / f"{stem}_desc-confounds_timeseries.tsv"
    conf = pd.read_csv(tsv, sep="\t")
    assert len(conf) == n_trs, (tsv, len(conf), n_trs)

    # 24 Friston motion parameters
    base_mot = [f"{p}{a}" for p in ("trans_", "rot_") for a in "xyz"]
    mot_cols = []
    for c in base_mot:
        for suf in ("", "_derivative1", "_power2", "_derivative1_power2"):
            if c + suf in conf:
                mot_cols.append(c + suf)
    acc_cols = fl.acompcor_columns(tsv, conf, n=10)

    nss = [c for c in conf if c.startswith("non_steady_state_outlier")]
    startup = conf[nss].to_numpy().any(axis=1) if nss else np.zeros(n_trs,bool)
    fd = conf["framewise_displacement"].fillna(0).to_numpy(float)
    spikes = fd > FD_CENSOR_MM
    if use_dvars:
        spikes |= conf["std_dvars"].fillna(0).to_numpy(float) > DVARS_CENSOR
    spikes &= ~startup
    # Censor FD/DVARS spikes and optionally one neighboring TR on each side
    padded = startup | (np.convolve(spikes.astype(int), np.ones(3), mode="same") > 0)
    t = np.arange(n_trs)
    # Step down to simpler nuisance models if heavy censoring leaves < MIN_RESIDUAL_DIM DOF
    stages = range(len(REST_MODELS)) if model is None else [model]
    for stage in stages:
        pad, n_acc, squares = REST_MODELS[stage]
        bad = padded if pad else startup | spikes
        motion = mot_cols if squares else [c for c in mot_cols if not c.endswith("_power2")]
        acc = acc_cols[:n_acc]
        qc = dict(status="used", model=stage, censor_mode="spikes ±1" if pad else "spikes only",
                  motion_terms=len(motion), acompcor_terms=len(acc), residual_dim=None, note="")
        if bad.mean() > .30:
            qc.update(status="skipped", note="More than 30% censored")
            return None, bad, float(fd.mean()), FD_CENSOR_MM, qc

        regs = [conf[motion + acc].fillna(0).to_numpy(dtype=np.float64)]
        regs.append((t - t.mean())[:, None] / n_trs)
        if global_sig is not None:
            gs = global_sig - global_sig[~bad].mean()
            derivative = np.r_[0., np.diff(gs)]
            derivative[np.r_[False, bad[:-1]]] = 0
            regs.append(np.column_stack([gs, derivative]))
        Q = band_basis(n_trs, tr, np.column_stack(regs), bad, min_dim=0)
        dim = Q.shape[1]
        qc["residual_dim"] = dim
        if dim >= MIN_RESIDUAL_DIM:
            break

    notes = []
    if stage:
        notes.append(f"Fallback without padding, {len(acc)} aCompCor and {len(motion)} motion terms")
    if dim < 40:
        notes.append("Low residual DOF (<40)")
    if dim < MIN_RESIDUAL_DIM:
        qc["status"] = "skipped"
        notes.append(f"Below {MIN_RESIDUAL_DIM} residual dimensions")
        Q = None
    qc["note"] = ". ".join(notes)
    return Q, bad, float(fd.mean()), FD_CENSOR_MM, qc


def band_basis(n, tr, nuisance, bad, *, min_dim=MIN_RESIDUAL_DIM):
    """Orthonormal subspace inside the pass band and perpendicular to all nuisance terms.

    The complement of the retained DCT columns is equivalent to simultaneous stopband
    regression. Constraints on individual censored rows give them zero weight.
    """
    k = np.arange(1,n)
    freq = k/(2*n*tr)
    k = k[(freq>=HIGH_PASS_HZ)&(freq<=LOW_PASS_HZ)]
    band = np.sqrt(2/n)*np.cos(np.pi*(np.arange(n)[:,None]+.5)*k/n)
    x = np.array(nuisance,dtype=float,copy=True)
    x[bad] = 0
    x /= np.maximum(np.linalg.norm(x,axis=0),1e-12)
    retained = null_space(np.vstack([x.T@band,band[bad]]),rcond=1e-9)
    if retained.shape[1] < min_dim:
        raise ValueError("Insufficient residual dimensions after censoring and bandpass")
    return band@retained


def clean_timeseries(y_dict, valid_dict, Q, bad, tr):
    """Return unit-length vectors in an orthonormal residual basis. Dot products are Pearson r."""
    cleaned = {}
    for h in "LR":
        idx = np.flatnonzero(valid_dict[h])
        c = np.empty((len(idx),Q.shape[1]),dtype=np.float32)
        for i in range(0,len(idx),8192):
            y = y_dict[h][idx[i:i+8192]].astype(float)
            y[:,bad] = 0
            projected = y@Q
            c[i:i+len(y)] = projected/np.maximum(np.linalg.norm(projected,axis=1,keepdims=True),1e-12)
        cleaned[h] = c
    return cleaned


# Dilate each seed by SEED_BUFFER_MM along the mesh to exclude local autocorrelation in QC
def buffered_masks(sub, h, masks):
    mid,faces = [d.data for d in nib.load(sf.anat(sub,f"hemi-{h}_midthickness.surf.gii")).darrays]
    i,j = np.unique(np.sort(np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0).T
    graph = csr_matrix((np.linalg.norm(mid[i]-mid[j],axis=1),(i,j)),shape=(len(mid),len(mid)))
    return {k:dijkstra(graph,directed=False,indices=np.flatnonzero(m),min_only=True,
                       limit=SEED_BUFFER_MM)<=SEED_BUFFER_MM for k,m in masks.items()}


def corr_map(cleaned, valid_dict, n_verts, seed_hemi, seed_mask):
    """Pearson r across both hemispheres for a seed mask on `seed_hemi`."""
    valid_seed = seed_mask[valid_dict[seed_hemi]]
    if valid_seed.sum() < 5:
        return None
    ts = cleaned[seed_hemi][valid_seed].mean(axis=0).astype(np.float64)
    norm = np.linalg.norm(ts)
    if norm < 1e-12:
        return None
    ts = (ts / norm).astype(np.float32)
    out = {}
    for h in "LR":
        r = np.full(n_verts[h], np.nan, dtype=np.float32)
        r[valid_dict[h]] = cleaned[h] @ ts
        out[h] = r
    return out


def global_signal(y, valid, lesion=None):
    """Mean cortical signal over valid vertices of both hemispheres, without lesioned cortex if given."""
    mask = valid if lesion is None else {h: valid[h] & ~lesion[h] for h in "LR"}
    return sum(np.sum(y[h],axis=0,where=mask[h][:,None],dtype=float) for h in "LR") / sum(
        mask[h].sum() for h in "LR")


def fisher_average(entries, hemi):
    """Combine per-run Fisher z maps using the rank of each residual projection."""
    total = sum(dim for dim, _ in entries)
    mean = sum(dim * z[hemi] for dim, z in entries) / total
    return np.tanh(mean).astype(np.float32)


# Smooth, denoise, and compute seed-based resting-state FC and QC metrics for one subject
def fit_subject(sub):
    runs = rest_runs(sub)
    if not runs:
        print(f"sub-{sub}: no preprocessed task-hcprest fsnative runs found", flush=True)
        return
    fs_dir = freesurfer_dir(sub)
    if fs_dir is None:
        print(f"sub-{sub}: no FreeSurfer directory found; skipped", flush=True)
        return

    out = OUT / f"sub-{sub}"
    out.mkdir(parents=True, exist_ok=True)

    smoothers = {h: surface_glm.smoother(sub, h, fl.SMOOTHING_FWHM) for h in "LR"}
    cortex, verts, annot_lab, annot_nm, n_verts = {}, {}, {}, {}, {}
    for h, fh in (("L", "lh"), ("R", "rh")):
        pial = nib.load(sf.anat(sub, f"hemi-{h}_pial.surf.gii"))
        verts[h] = pial.darrays[0].data.astype(np.float64)
        n_verts[h] = len(verts[h])
        mask_path = sf.anat(sub, f"hemi-{h}_desc-cortex_mask.label.gii")
        if not mask_path:
            raise ValueError(f"Missing cortex mask {sub} {h}")
        cortex[h] = np.asarray(nib.load(mask_path).darrays[0].data) > 0
        lab, _, names = read_annot(fs_dir / "label" / f"{fh}.aparc.annot")
        assert len(lab) == n_verts[h], (sub, h, len(lab), n_verts[h])
        annot_lab[h], annot_nm[h] = lab, [n.decode() for n in names]

    # Lesioned cortex (CSF or necrotic tissue) is left out of the global signal and flagged in seeds.
    lesion = lesion_seg.surface_lesion(fl.ROOT / "derivatives", sub, n_verts)
    seeds = seeds_for(sub)
    anatomical = {h: regions(sub, h) for h in "LR"}

    def mask(h, kind, arg):
        if kind == "region":
            return anatomical[h][0][arg] & cortex[h]
        return roi_mask(annot_lab[h], annot_nm[h], verts[h], kind, arg) & cortex[h]

    seed_masks = {}
    contra_masks = {}
    for key, _, sh, (skind, sarg), (ch, ckind, carg) in seeds:
        seed_masks[key] = mask(sh, skind, sarg)
        contra_masks[key] = (ch, mask(ch, ckind, carg))

    # Retain the exact seed definitions, before run-specific dropout exclusions.
    np.savez_compressed(out / f"sub-{sub}_seed_masks.npz", **seed_masks,
                        **{f"area_{h}": anatomical[h][1] for h in "LR"})
    coverage = []
    exclude, ratios, sensitivity = {}, {h:[] for h in "LR"}, []
    for h in "LR":
        exclude.update(buffered_masks(sub,h,{key:seed_masks[key] for key,_,sh,_,_ in seeds if sh==h}))
    run_fc = {}  # key -> list of (residual_dim, {L, R} fisher_z)
    run_info = []
    valid_all = {h: cortex[h].copy() for h in "LR"}

    for pL, pR in runs:
        tr = run_tr(pL)
        y_raw, valid_run, run_ratios, gs_unsmoothed = {}, {}, {}, {}
        run_label = pL.name.split("_hemi-")[0]
        side = fl.ROOT/"rawdata"/Path(*pL.parent.relative_to(fl.ROOT/"derivatives").parts[1:])/f"{run_label}_bold.json"
        pe = json.loads(side.read_text())["PhaseEncodingDirection"]
        conf = pd.read_csv(pL.parent / f"{run_label}_desc-confounds_timeseries.tsv",sep="\t")
        startup = conf.filter(regex="^non_steady_state_outlier").to_numpy().any(1)
        for h, p in (("L", pL), ("R", pR)):
            y = np.column_stack([d.data for d in nib.load(p).darrays])
            if len(startup)!=y.shape[1]:
                raise ValueError(f"Confound length mismatch for {run_label}")
            mean = np.mean(y,axis=1,where=(~startup)[None,:])
            ref = cortex[h] & (mean > 0)
            valid = cortex[h] & (mean > 0.1 * np.median(mean[ref]))
            valid_run[h] = valid
            step, iters = smoothers[h]
            run_ratios[h] = mean/np.median(mean[ref])
            # Normalize each vertex to its steady-state mean and smooth in 128-TR chunks to save RAM
            y /= np.where(valid,mean,1)[:,None]
            if lesion is not None:
                gs_mask = valid & ~lesion[h]
                gs_unsmoothed[h] = (np.sum(y, axis=0, where=gs_mask[:, None], dtype=float), int(gs_mask.sum()))
            y_raw[h] = np.empty_like(y)
            for i in range(0,len(startup),128):
                part = slice(i,i+128)
                y_raw[h][:,part] = surface_glm.smooth(y[:,part],valid,step,iters)
            del y

        n_trs = y_raw["L"].shape[1]
        # Whole-cortex mean signal across valid vertices (for global signal regression).
        # With a lesion mask, compute GSR from unsmoothed normalized vertices outside the lesion so
        # smoothed lesion signals cannot diffuse across the lesion boundary into the global signal.
        if lesion is None:
            gs = global_signal(y_raw, valid_run)
        else:
            denom = gs_unsmoothed["L"][1] + gs_unsmoothed["R"][1]
            if denom == 0:
                raise ValueError(f"No valid non-lesioned cortical vertices remain for GSR in {run_label}")
            gs = (gs_unsmoothed["L"][0] + gs_unsmoothed["R"][0]) / denom
        Q, bad, fd_mean, fd_thr, qc = confounds_matrix(pL, n_trs, tr, gs)
        n_good = int((~bad).sum())
        run_info.append({
            "run": run_label, "pe":pe, **qc, "tr_s": round(tr, 3), "n_trs": n_trs,
            "duration_min": round(n_trs * tr / 60.0, 1),
            "good_trs": n_good, "censored_trs": int(bad.sum()),
            "startup":int(startup.sum()), "std_dvars_thr":DVARS_CENSOR,
            "fd_mean_mm": round(fd_mean, 3), "fd_thr_mm": fd_thr,
        })
        if Q is None:
            print(f"WARNING: skipping {run_label}: {qc['note']}", file=sys.stderr, flush=True)
            continue
        for h in "LR":
            valid_all[h] &= valid_run[h]
            ratios[h].append(run_ratios[h])

        cleaned = clean_timeseries(y_raw, valid_run, Q, bad, tr)
        # Refit without GSR and without DVARS censoring to quantify denoising sensitivity
        Q0, *_ = confounds_matrix(pL, n_trs, tr, None, model=qc["model"])
        no_gsr = clean_timeseries(y_raw,valid_run,Q0,bad,tr)
        Qfd, fd_bad, *_ = confounds_matrix(pL, n_trs, tr, gs, use_dvars=False, model=qc["model"])
        fd_only = clean_timeseries(y_raw, valid_run, Qfd, fd_bad, tr)
        del y_raw
        run_info[-1]["additional_frames_dvars"] = int((bad & ~fd_bad).sum())
        pd.DataFrame({"frame":np.arange(n_trs),"startup":startup,"censored":bad,
                      "censored_fd_only":fd_bad, "fd_mm":conf.framewise_displacement,
                      "std_dvars":conf.std_dvars}).to_csv(out/f"{run_label}_censor.tsv",sep="\t",index=False)

        print(f"sub-{sub} {run_label}: {n_trs} TRs ({n_trs*tr/60:.1f} min), {n_good} uncensored "
              f"(FD mean {fd_mean:.3f} mm, thr {fd_thr} mm)", flush=True)

        for key, _, sh, _, _ in seeds:
            m = seed_masks[key]
            coverage.append(dict(run=run_label, seed=key, hemi=sh, vertices=int(m.sum()),
                                 valid=int((m & valid_run[sh]).sum()),
                                 weak=int((m & (ratios[sh][-1] < 0.4)).sum())))
            rmap = corr_map(cleaned, valid_run, n_verts, sh, seed_masks[key])
            alt = corr_map(no_gsr,valid_run,n_verts,sh,seed_masks[key])
            fd_map = corr_map(fd_only,valid_run,n_verts,sh,seed_masks[key])
            if rmap is None or alt is None or fd_map is None:
                raise ValueError(f"Empty resting seed {key} in {run_label}")
            test = {h:valid_run[h] & ~exclude[key] if h==sh else valid_run[h] for h in "LR"}
            v1,v2 = [np.concatenate([x[h][test[h]] for h in "LR"]) for x in (rmap,alt)]
            vfd = np.concatenate([fd_map[h][test[h]] for h in "LR"])
            sensitivity.append(dict(run=run_label,seed=key,map_r_with_vs_without_gsr=np.corrcoef(v1,v2)[0,1],
                                    map_r_with_vs_without_dvars=np.corrcoef(v1,vfd)[0,1]))
            fz = {h: np.arctanh(np.clip(rmap[h], -0.999, 0.999)).astype(np.float32) for h in "LR"}
            run_fc.setdefault(key, []).append((Q.shape[1], fz))
        del cleaned, no_gsr, fd_only
    run_table = pd.DataFrame(run_info).convert_dtypes()
    run_table.to_csv(out / f"sub-{sub}_rest_runs.tsv", sep="\t", index=False)
    run_info = [row for row in run_info if row["status"] == "used"]
    if not run_info:
        raise ValueError(f"sub-{sub}: no usable resting runs after censoring and bandpass")
    pd.DataFrame(coverage).to_csv(out / f"sub-{sub}_seed_coverage.tsv", sep="\t", index=False)
    pd.DataFrame(sensitivity).to_csv(out/f"sub-{sub}_gsr_sensitivity.tsv",sep="\t",index=False)
    for h in "LR":
        signal = np.min(ratios[h],axis=0).astype(np.float32)
        nib.save(nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(signal)]),
                 out/f"sub-{sub}_hemi-{h}_desc-restSignal.shape.gii")

    # Average Fisher-z across runs, save Pearson r GIFTIs, compute reliability & task corroboration
    summary_rows = []
    corrob_rows = []
    total_good = sum(r["good_trs"] for r in run_info)
    total_min = round(sum(r["duration_min"] for r in run_info), 1)
    mean_fd = round(float(np.mean([r["fd_mean_mm"] for r in run_info])), 3)

    # Preload available surface task z-maps for corroboration
    task_maps = {}
    for task, contrast in CORROB_TASKS:
        pL = fl.OUT / f"sub-{sub}" / f"sub-{sub}_task-{task}_contrast-{contrast}_hemi-L_{surface_glm.SUFFIX}"
        pR = fl.OUT / f"sub-{sub}" / f"sub-{sub}_task-{task}_contrast-{contrast}_hemi-R_{surface_glm.SUFFIX}"
        if pL.exists() and pR.exists():
            task_maps[f"{task}:{contrast}"] = {
                "L": nib.load(pL).darrays[0].data.astype(np.float64),
                "R": nib.load(pR).darrays[0].data.astype(np.float64),
            }

    r_precentral = roi_mask(annot_lab["R"], annot_nm["R"], verts["R"], "aparc", ["precentral"]) & cortex["R"]
    temp_labels = ["bankssts", "entorhinal", "fusiform", "inferiortemporal", "middletemporal",
                   "parahippocampal", "superiortemporal", "temporalpole", "transversetemporal"]
    temp_mask = {h: roi_mask(annot_lab[h], annot_nm[h], verts[h], "aparc", temp_labels) & cortex[h] for h in "LR"}

    for key, title, sh, _, _ in seeds:
        entries = run_fc.get(key, [])
        if not entries:
            continue
        r_avg = {}
        for h in "LR":
            # Weight each run's Fisher-z map by its residual DOF before converting back to r
            r_h = fisher_average(entries, h)
            r_h[~valid_all[h]] = np.nan
            r_avg[h] = r_h
            stem = f"sub-{sub}_seed-{key}_hemi-{h}_{SUFFIX}"
            nib.save(nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(r_h)]), out / stem)

        # First two runs, with seed and its 5 mm mesh buffer excluded
        split_r = np.nan
        if len(entries) >= 2:
            v1, v2 = [], []
            for h in "LR":
                m = valid_all[h] & ~(exclude[key] if h == sh else np.zeros(n_verts[h], bool))
                v1.append(np.tanh(entries[0][1][h][m]))
                v2.append(np.tanh(entries[1][1][h][m]))
            split_r = round(float(np.corrcoef(np.concatenate(v1), np.concatenate(v2))[0, 1]), 3)

        ch, cmask = contra_masks[key]
        c_ok = cmask & valid_all[ch]
        contra_mean = round(float(np.nanmean(r_avg[ch][c_ok])), 3) if c_ok.any() else np.nan
        contra_peak = round(float(np.nanmax(r_avg[ch][c_ok])), 3) if c_ok.any() else np.nan

        best_task, best_r = "", np.nan
        for tname, tmap in task_maps.items():
            # Whole-cortex correlation (excluding seed)
            xv, yv = [], []
            for h in "LR":
                m = valid_all[h] & np.isfinite(tmap[h]) & ~(exclude[key] if h == sh else np.zeros(n_verts[h], bool))
                xv.append(r_avg[h][m])
                yv.append(tmap[h][m])
            x_all, y_all = np.concatenate(xv), np.concatenate(yv)
            r_whole = float(np.corrcoef(x_all, y_all)[0, 1]) if len(x_all) > 100 else np.nan

            # R precentral correlation
            m_rp = r_precentral & valid_all["R"] & np.isfinite(tmap["R"])
            if sh=="R":
                m_rp &= ~exclude[key]
            r_rp = float(np.corrcoef(r_avg["R"][m_rp], tmap["R"][m_rp])[0, 1]) if m_rp.sum() > 50 else np.nan

            # L and R temporal lobe correlations
            r_lt = np.nan
            m_lt = temp_mask["L"] & valid_all["L"] & np.isfinite(tmap["L"]) & ~(exclude[key] if sh == "L" else np.zeros(n_verts["L"], bool))
            if m_lt.sum() > 50:
                r_lt = float(np.corrcoef(r_avg["L"][m_lt], tmap["L"][m_lt])[0, 1])
            r_rt = np.nan
            m_rt = temp_mask["R"] & valid_all["R"] & np.isfinite(tmap["R"]) & ~(exclude[key] if sh == "R" else np.zeros(n_verts["R"], bool))
            if m_rt.sum() > 50:
                r_rt = float(np.corrcoef(r_avg["R"][m_rt], tmap["R"][m_rt])[0, 1])

            corrob_rows.append({
                "subject": sub, "seed": key, "task_contrast": tname,
                "r_whole_cortex": round(r_whole, 3),
                "r_R_precentral": round(r_rp, 3),
                "r_L_temporal": round(r_lt, 3),
                "r_R_temporal": round(r_rt, 3),
            })
            if np.isfinite(r_whole) and (not np.isfinite(best_r) or r_whole > best_r):
                best_r, best_task = round(r_whole, 3), tname

        pct_pos = round(100.0 * float(np.mean(np.concatenate([r_avg[h][valid_all[h]] > 0.25 for h in "LR"]))), 1)
        summary_rows.append({
            "subject": sub, "seed": key, "title": title,
            "runs": len(entries), "total_min": total_min, "good_trs": total_good,
            "mean_fd_mm": mean_fd, "split_half_r": split_r,
            "contra_homolog_mean_r": contra_mean, "contra_homolog_peak_r": contra_peak,
            "pct_cortex_r>0.25": pct_pos, "top_task_match": f"{best_task} (r={best_r})" if best_task else "",
        })
        if lesion is not None:
            summary_rows[-1].update(lesion_seg.lesion_columns(seed_masks[key], lesion[sh]))
        print(f"  {key:<16} split_half r={split_r:.3f}, contra mean/peak={contra_mean:.3f}/{contra_peak:.3f}, "
              f"top task={best_task} (r={best_r})", flush=True)

    pd.DataFrame(summary_rows).to_csv(out / f"sub-{sub}_rest_summary.tsv", sep="\t", index=False)
    if lesion is not None:
        active = lesion_seg.active_lesion_mask(fl.ROOT / "derivatives", sub)
        (out / f"sub-{sub}_rest_lesion.json").write_text(json.dumps({
            "lesion_source": active.source, "mask_sha256": lesion_seg.sha256(active.path),
            "flag_threshold_pct": lesion_seg.SEED_FLAG_PCT,
            "gsr_excluded_vertices": {h: int((cortex[h] & lesion[h]).sum()) for h in "LR"},
            "seeds": {r["seed"]: {"lesion_overlap_pct": r["lesion_overlap_pct"],
                                  "lesion_flagged": r["lesion_flagged"]} for r in summary_rows},
        }, indent=2))
    if corrob_rows:
        pd.DataFrame(corrob_rows).to_csv(out / f"sub-{sub}_rest_task_corrob.tsv", sep="\t", index=False)
    print(f"sub-{sub}: resting-state FC done ({out})", flush=True)


def main():
    warnings.filterwarnings("ignore")
    subjects = [s.removeprefix("sub-") for s in sys.argv[1:]] or sorted(
        p.name[4:] for p in (fl.ROOT / "rawdata").glob("sub-*") if p.is_dir())
    for sub in subjects:
        fit_subject(sub)


if __name__ == "__main__":
    main()
