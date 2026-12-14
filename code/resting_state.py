#!/usr/bin/env python3
"""Resting-state functional connectivity (task-hcprest) on each subject's own cortical surface.

Computes task-free seed-based functional connectivity maps on fsnative surfaces from fMRIPrep's
preprocessed resting-state BOLD runs:
  - 5 mm FWHM cortical surface smoothing along the midthickness mesh (medial wall excluded)
  - Simultaneous nuisance regression (24 Friston motion params, 10 combined-mask aCompCor,
    cortical global signal + derivative, cosine high-pass at 0.01 Hz, non-steady-state and
    FD > 0.5 mm frame-censoring regressors)
  - Zero-phase low-pass filter at 0.10 Hz, correlations computed on uncensored frames only
  - Fisher-z averaged across runs (weighted by uncensored frames), converted back to Pearson r

Outputs in derivatives/rest/sub-<label>/:
  sub-<label>_seed-<key>_hemi-{L,R}_space-fsnative_desc-fc_stat-r.shape.gii  (NaN = no data/medial wall)
  sub-<label>_rest_summary.tsv        run QC + per-seed AP/PA split-half reliability & contralateral coupling
  sub-<label>_rest_task_corrob.tsv    spatial correlation r between each rest-FC map and surface task maps

Usage: resting_state.py [SUBJECT ...]
"""

import json
import re
import sys
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.freesurfer import read_annot
from scipy.signal import butter, sosfiltfilt

import firstlevel as fl
import surface_figures as sf
import surface_glm

OUT = fl.ROOT / "derivatives" / "rest"
SUFFIX = "space-fsnative_desc-fc_stat-r.shape.gii"
HIGH_PASS_HZ = 0.01
LOW_PASS_HZ = 0.10
FD_CENSOR_MM = 0.5
FD_FALLBACK_MM = 0.9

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
    seen, out = set(), []
    for pL in hits:
        if pL.name in seen:
            continue
        pR = pL.with_name(pL.name.replace("_hemi-L_", "_hemi-R_"))
        if not pR.exists():
            continue
        seen.add(pL.name)
        out.append((pL, pR))
    return out


def freesurfer_dir(sub):
    fs_root = fl.FMRIPREP / "sourcedata" / "freesurfer"
    for cand in [fs_root / f"sub-{sub}_ses-01", fs_root / f"sub-{sub}"] + sorted(fs_root.glob(f"sub-{sub}*")):
        if (cand / "label" / "lh.aparc.annot").exists():
            return cand
    return None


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


def confounds_matrix(gii_path, n_trs, tr, global_sig):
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
    regs = [conf[mot_cols + acc_cols].fillna(0).to_numpy(dtype=np.float64)]

    # Cortical global signal + its temporal derivative
    gs = global_sig - global_sig.mean()
    gs_d = np.r_[0.0, np.diff(gs)]
    regs.append(np.column_stack([gs, gs_d]))

    # Intercept, linear trend, and cosine high-pass (< HIGH_PASS_HZ)
    t = np.arange(n_trs, dtype=np.float64)
    k_max = int(np.floor(2 * n_trs * tr * HIGH_PASS_HZ))
    drifts = [np.ones(n_trs), (t - t.mean()) / max(t.std(), 1.0)]
    for k in range(1, k_max + 1):
        drifts.append(np.cos(np.pi * k * (t + 0.5) / n_trs))
    regs.append(np.column_stack(drifts))

    # Non-steady-state outliers + FD scrubbing
    nss_cols = [c for c in conf if c.startswith("non_steady_state_outlier")]
    bad = conf[nss_cols].to_numpy().any(axis=1) if nss_cols else np.zeros(n_trs, bool)
    fd = conf["framewise_displacement"].fillna(0).to_numpy(dtype=np.float64)
    fd_thr = FD_CENSOR_MM
    fd_bad = fd > fd_thr
    if (bad | fd_bad).mean() > 0.30:
        fd_thr = FD_FALLBACK_MM
        fd_bad = fd > fd_thr
    bad = bad | fd_bad
    if bad.any():
        spikes = np.zeros((n_trs, int(bad.sum())), dtype=np.float64)
        spikes[np.flatnonzero(bad), np.arange(int(bad.sum()))] = 1.0
        regs.append(spikes)

    X = np.hstack(regs)
    # Orthonormal basis for numerical stability
    u, s, _ = np.linalg.svd(X, full_matrices=False)
    keep = s > 1e-10 * s[0]
    Q = u[:, keep]
    return Q, bad, float(fd.mean()), fd_thr


def clean_timeseries(y_dict, valid_dict, Q, bad, tr):
    """Regress confounds (with spike regressors), low-pass filter, return unit-norm uncensored matrices."""
    nyq = 0.5 / tr
    sos = butter(4, min(LOW_PASS_HZ / nyq, 0.95), btype="low", output="sos")
    good = ~bad
    cleaned = {}
    for h in "LR":
        y = y_dict[h][valid_dict[h]].astype(np.float64)  # (n_valid, T)
        y = y - (y @ Q) @ Q.T
        y = sosfiltfilt(sos, y, axis=1)
        y = y[:, good]
        y = y - y.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(y, axis=1, keepdims=True)
        y = np.where(norms > 1e-12, y / np.maximum(norms, 1e-12), 0.0)
        cleaned[h] = y.astype(np.float32)
    return cleaned


def corr_map(cleaned, valid_dict, n_verts, seed_hemi, seed_mask):
    """Pearson r across both hemispheres for a seed mask on `seed_hemi`."""
    valid_seed = seed_mask[valid_dict[seed_hemi]]
    if valid_seed.sum() < 5:
        return None
    ts = cleaned[seed_hemi][valid_seed].mean(axis=0).astype(np.float64)
    ts -= ts.mean()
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
        cortex[h] = np.asarray(nib.load(mask_path).darrays[0].data) > 0 if mask_path else np.ones(n_verts[h], bool)
        lab, _, names = read_annot(fs_dir / "label" / f"{fh}.aparc.annot")
        assert len(lab) == n_verts[h], (sub, h, len(lab), n_verts[h])
        annot_lab[h], annot_nm[h] = lab, [n.decode() for n in names]

    seed_masks = {}
    contra_masks = {}
    for key, _, sh, (skind, sarg), (ch, ckind, carg) in SEEDS:
        seed_masks[key] = roi_mask(annot_lab[sh], annot_nm[sh], verts[sh], skind, sarg) & cortex[sh]
        contra_masks[key] = (ch, roi_mask(annot_lab[ch], annot_nm[ch], verts[ch], ckind, carg) & cortex[ch])

    run_fc = {}  # key -> list of (n_good, {L, R} fisher_z)
    run_info = []
    valid_all = {h: cortex[h].copy() for h in "LR"}

    for pL, pR in runs:
        tr = run_tr(pL)
        y_raw, valid_run = {}, {}
        for h, p in (("L", pL), ("R", pR)):
            y = np.column_stack([d.data for d in nib.load(p).darrays]).astype(np.float64)
            mean = y.mean(1)
            ref = cortex[h] & (mean > 0)
            valid = cortex[h] & (mean > 0.1 * np.median(mean[ref]))
            valid_run[h] = valid
            valid_all[h] &= valid
            step, iters = smoothers[h]
            y_raw[h] = surface_glm.smooth(y, valid, step, iters).astype(np.float32)

        n_trs = y_raw["L"].shape[1]
        gs = np.concatenate([y_raw[h][valid_run[h]] for h in "LR"], axis=0).mean(axis=0).astype(np.float64)
        Q, bad, fd_mean, fd_thr = confounds_matrix(pL, n_trs, tr, gs)
        n_good = int((~bad).sum())
        cleaned = clean_timeseries(y_raw, valid_run, Q, bad, tr)
        del y_raw

        run_label = pL.name.split("_hemi-")[0]
        run_info.append({
            "run": run_label, "tr_s": round(tr, 3), "n_trs": n_trs,
            "duration_min": round(n_trs * tr / 60.0, 1),
            "good_trs": n_good, "censored_trs": int(bad.sum()),
            "fd_mean_mm": round(fd_mean, 3), "fd_thr_mm": fd_thr,
        })
        print(f"sub-{sub} {run_label}: {n_trs} TRs ({n_trs*tr/60:.1f} min), {n_good} uncensored "
              f"(FD mean {fd_mean:.3f} mm, thr {fd_thr} mm)", flush=True)

        for key, _, sh, _, _ in SEEDS:
            rmap = corr_map(cleaned, valid_run, n_verts, sh, seed_masks[key])
            if rmap is None:
                continue
            fz = {h: np.arctanh(np.clip(rmap[h], -0.999, 0.999)).astype(np.float32) for h in "LR"}
            run_fc.setdefault(key, []).append((n_good, fz))
        del cleaned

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

    for key, title, sh, _, _ in SEEDS:
        entries = run_fc.get(key, [])
        if not entries:
            continue
        w_sum = sum(w for w, _ in entries)
        r_avg = {}
        for h in "LR":
            fz_mean = sum(w * fz[h] for w, fz in entries) / w_sum
            r_h = np.tanh(fz_mean).astype(np.float32)
            r_h[~valid_all[h]] = np.nan
            r_avg[h] = r_h
            stem = f"sub-{sub}_seed-{key}_hemi-{h}_{SUFFIX}"
            nib.save(nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(r_h)]), out / stem)

        # Split-half AP vs PA spatial reliability (excluding seed vertices)
        split_r = np.nan
        if len(entries) >= 2:
            v1, v2 = [], []
            for h in "LR":
                m = valid_all[h] & ~(seed_masks[key] if h == sh else np.zeros(n_verts[h], bool))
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
                m = valid_all[h] & np.isfinite(tmap[h]) & ~(seed_masks[key] if h == sh else np.zeros(n_verts[h], bool))
                xv.append(r_avg[h][m])
                yv.append(tmap[h][m])
            x_all, y_all = np.concatenate(xv), np.concatenate(yv)
            r_whole = float(np.corrcoef(x_all, y_all)[0, 1]) if len(x_all) > 100 else np.nan

            # R precentral correlation
            m_rp = r_precentral & valid_all["R"] & np.isfinite(tmap["R"])
            r_rp = float(np.corrcoef(r_avg["R"][m_rp], tmap["R"][m_rp])[0, 1]) if m_rp.sum() > 50 else np.nan

            # L and R temporal lobe correlations
            r_lt = np.nan
            m_lt = temp_mask["L"] & valid_all["L"] & np.isfinite(tmap["L"]) & ~(seed_masks[key] if sh == "L" else np.zeros(n_verts["L"], bool))
            if m_lt.sum() > 50:
                r_lt = float(np.corrcoef(r_avg["L"][m_lt], tmap["L"][m_lt])[0, 1])
            r_rt = np.nan
            m_rt = temp_mask["R"] & valid_all["R"] & np.isfinite(tmap["R"]) & ~(seed_masks[key] if sh == "R" else np.zeros(n_verts["R"], bool))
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
        print(f"  {key:<16} split_half r={split_r:.3f}, contra mean/peak={contra_mean:.3f}/{contra_peak:.3f}, "
              f"top task={best_task} (r={best_r})", flush=True)

    pd.DataFrame(run_info).to_csv(out / f"sub-{sub}_rest_runs.tsv", sep="\t", index=False)
    pd.DataFrame(summary_rows).to_csv(out / f"sub-{sub}_rest_summary.tsv", sep="\t", index=False)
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
