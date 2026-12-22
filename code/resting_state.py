#!/usr/bin/env python3
"""Resting-state functional connectivity (task-hcprest) on each subject's own cortical surface.

Computes task-free seed-based functional connectivity maps on fsnative surfaces from fMRIPrep's
preprocessed resting-state BOLD runs:
  - 5 mm FWHM cortical surface smoothing along the midthickness mesh (medial wall, dropout and
    lesioned cortex excluded before smoothing; raw BOLD smoothed before steady-state mean scaling)
  - Simultaneous nuisance regression (24 Friston motion params with post-spike rebound derivatives
    zeroed, 10 combined-mask aCompCor, unsmoothed non-lesioned cortical global signal + derivative,
    cosine bandpass at 0.01–0.10 Hz or high-pass-only >= 0.01 Hz via --high-pass-only,
    non-steady-state and FD > 0.5 mm or standardized DVARS > 1.5 frame-censoring regressors)
  - Joint projection, normally censoring one adjacent frame on each side (fallbacks in rest_runs.tsv)
  - Fisher-z averaged across runs (weighted by the cortex-wide effective DOF, max(n_eff - 3, 1)),
    converted back to Pearson r, and to a fixed-effects Z whose variance uses the effective DOF of each
    seed-vertex pair (about standard normal for independent stationary series, unless both are narrow-band)

Outputs in derivatives/rest/sub-<label>/:
  sub-<label>_seed-<key>_hemi-{L,R}_space-fsnative_desc-fc_stat-r.shape.gii       (NaN = no data/medial wall)
  sub-<label>_seed-<key>_hemi-{L,R}_space-fsnative_desc-fcNoGsr_stat-r.shape.gii  pooled no-GSR Pearson r
  sub-<label>_seed-<key>_hemi-{L,R}_space-fsnative_desc-fc_stat-z.shape.gii       fixed-effects Z
  sub-<label>_rest_runs.tsv           run QC, filter band, censoring, run weights, reduced models and exclusions
  sub-<label>_seed_coverage.tsv       usable seed vertices per run, and whether the seed was estimated there
  sub-<label>_rest_summary.tsv        one row per seed: status ("ok"; "empty" or "lesioned_empty" = fewer than
                                      5 usable seed vertices in every run, so no maps), the runs that lost it,
                                      split-half reliability, contralateral coupling and the method version
  sub-<label>_rest_task_corrob.tsv    spatial correlation r between each rest-FC map and surface task maps
  sub-<label>_rest_lesion.json        only with a stroke lesion projection (lesion_seg.py): per-seed lesion
                                      overlap (flagged at >= 25%) and the lesioned vertices left out of the
                                      cortical global signal; the summary TSV gains lesion overlap columns

Usage: resting_state.py [--high-pass-only] [--low-pass-hz HZ] [SUBJECT ...]
"""

import argparse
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
NOGSR_SUFFIX = "space-fsnative_desc-fcNoGsr_stat-r.shape.gii"
Z_SUFFIX = "space-fsnative_desc-fc_stat-z.shape.gii"
HIGH_PASS_HZ = 0.01
LOW_PASS_HZ = 0.10
FD_CENSOR_MM = 0.5
DVARS_CENSOR = 1.5
SEED_BUFFER_MM = 5.0
MIN_RESIDUAL_DIM = 20
BAND_DIMS, BAND_RATIO = 5.0, 1.25  # least retained dimensions and frequency ratio of a spectral band
# Recorded in the summary table; raise it whenever the same scans would give different numbers.
# No column: earlier code, whose Z used one effective dof for the whole cortex.
# 2: effective dof behind Z estimated for each seed-vertex pair.
METHOD_VERSION = 2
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


def run_metadata(gii_path):
    """Merge rawdata BOLD JSON and GIFTI sidecar metadata for a resting run."""
    meta = {}
    stem = gii_path.name.split("_hemi-")[0]
    raw_side = None
    try:
        rel = gii_path.parent.relative_to(fl.ROOT / "derivatives")
        if len(rel.parts) >= 2:
            cand = fl.ROOT / "rawdata" / Path(*rel.parts[1:]) / f"{stem}_bold.json"
            if cand.is_file():
                raw_side = cand
    except ValueError:
        pass
    if raw_side is None:
        hits = sorted(fl.ROOT.glob(f"rawdata/sub-*/**/func/{stem}_bold.json"))
        if hits:
            raw_side = hits[0]
    if raw_side is not None:
        meta.update(json.loads(raw_side.read_text()))
    gii_side = Path(str(gii_path).replace(".func.gii", ".json"))
    if gii_side.is_file():
        for k, v in json.loads(gii_side.read_text()).items():
            if k not in meta or k == "RepetitionTime":
                meta[k] = v
    return meta


# Read TR from the GIFTI sidecar, falling back to the matching rawdata BOLD JSON
def run_tr(gii_path):
    meta = run_metadata(gii_path)
    if "RepetitionTime" in meta:
        return float(meta["RepetitionTime"])
    raise FileNotFoundError(f"No RepetitionTime found for {gii_path}")


def _safe_corrcoef(a, b, min_n=3):
    """Pearson r over paired finite entries without RuntimeWarnings on empty/constant inputs."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < min_n:
        return np.nan
    a, b = a[ok], b[ok]
    da = a - a.mean()
    db = b - b.mean()
    denom = float(np.linalg.norm(da) * np.linalg.norm(db))
    if denom < 1e-12:
        return np.nan
    return float(np.clip(np.dot(da, db) / denom, -1.0, 1.0))


def confounds_matrix(gii_path, n_trs, tr, global_sig, use_dvars=True, *,
                     model=None, low_pass_hz=LOW_PASS_HZ):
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
    startup = conf[nss].to_numpy().any(axis=1) if nss else np.zeros(n_trs, bool)
    fd = conf["framewise_displacement"].fillna(0).to_numpy(float)
    spikes = fd > FD_CENSOR_MM
    if use_dvars:
        spikes |= conf["std_dvars"].fillna(0).to_numpy(float) > DVARS_CENSOR
    spikes &= ~startup
    # Censor FD/DVARS spikes and optionally one neighboring TR on each side
    padded = startup | (np.convolve(spikes.astype(int), np.ones(3), mode="same") > 0)
    t = np.arange(n_trs)
    # Step down to simpler nuisance models if heavy censoring leaves >30% padded or < MIN_RESIDUAL_DIM DOF
    stages = range(len(REST_MODELS)) if model is None else [model]
    selected = None
    last_result = None
    for stage in stages:
        pad, n_acc, squares = REST_MODELS[stage]
        bad = padded if pad else startup | spikes
        motion = mot_cols if squares else [c for c in mot_cols if not c.endswith("_power2")]
        acc = acc_cols[:n_acc]
        qc = dict(
            status="used",
            model=stage,
            censor_mode="spikes ±1" if pad else "spikes only",
            motion_terms=len(motion),
            acompcor_terms=len(acc),
            low_pass_hz=low_pass_hz,
            residual_dim=None,
            note="",
        )
        if bad.mean() > 0.30:
            qc.update(status="skipped", note="More than 30% censored")
            last_result = (None, bad, qc)
            if not pad:
                break
            continue

        after_bad = np.r_[False, bad[:-1]]
        regs = []
        if motion:
            mot_vals = conf[motion].fillna(0).to_numpy(dtype=np.float64, copy=True)
            deriv_idx = [
                i for i, c in enumerate(motion)
                if c.endswith("_derivative1") or c.endswith("_derivative1_power2")
            ]
            if deriv_idx:
                # Zero post-spike rebound motion derivatives when adjacent frames are uncensored
                mot_vals[np.ix_(after_bad, deriv_idx)] = 0.0
            regs.append(mot_vals)
        if acc:
            regs.append(conf[acc].fillna(0).to_numpy(dtype=np.float64))
        regs.append((t - t.mean())[:, None] / n_trs)
        if global_sig is not None:
            gs = global_sig - global_sig[~bad].mean()
            derivative = np.r_[0.0, np.diff(gs)]
            derivative[after_bad] = 0.0
            regs.append(np.column_stack([gs, derivative]))
        Q = band_basis(n_trs, tr, np.column_stack(regs), bad, min_dim=0, low_pass_hz=low_pass_hz)
        dim = Q.shape[1]
        qc["residual_dim"] = dim
        last_result = (Q, bad, qc)
        if dim >= MIN_RESIDUAL_DIM:
            selected = (Q, bad, qc)
            break

    Q, bad, qc = selected if selected is not None else last_result
    if Q is None:
        return None, bad, float(fd.mean()), FD_CENSOR_MM, qc

    dim = qc["residual_dim"]
    notes = []
    if qc["model"]:
        notes.append(
            f"Fallback without padding, {qc['acompcor_terms']} aCompCor and {qc['motion_terms']} motion terms"
        )
    if dim < 40:
        notes.append("Low residual DOF (<40)")
    if dim < MIN_RESIDUAL_DIM:
        qc["status"] = "skipped"
        notes.append(f"Below {MIN_RESIDUAL_DIM} residual dimensions")
        Q = None
    qc["note"] = ". ".join(notes)
    return Q, bad, float(fd.mean()), FD_CENSOR_MM, qc


def band_basis(n, tr, nuisance, bad, *, min_dim=MIN_RESIDUAL_DIM,
               high_pass_hz=HIGH_PASS_HZ, low_pass_hz=LOW_PASS_HZ):
    """Orthonormal subspace inside the pass band and perpendicular to all nuisance terms.

    The complement of the retained DCT columns is equivalent to simultaneous stopband
    regression. Constraints on individual censored rows give them zero weight.
    Set low_pass_hz=None for high-pass-only (>= high_pass_hz) denoising.
    """
    k = np.arange(1, n)
    freq = k / (2 * n * tr)
    keep = freq >= high_pass_hz
    if low_pass_hz is not None:
        keep &= freq <= low_pass_hz
    k = k[keep]
    band = np.sqrt(2 / n) * np.cos(np.pi * (np.arange(n)[:, None] + 0.5) * k / n)
    x = np.array(nuisance, dtype=float, copy=True)
    x[bad] = 0
    x /= np.maximum(np.linalg.norm(x, axis=0), 1e-12)
    retained = null_space(np.vstack([x.T @ band, band[bad]]), rcond=1e-9)
    if retained.shape[1] < min_dim:
        raise ValueError("Insufficient residual dimensions after censoring and bandpass")
    return band @ retained


def clean_timeseries(y_dict, valid_dict, Q, bad, tr):
    """Return unit-length vectors in an orthonormal residual basis. Dot products are Pearson r.

    Zero-variance vertices (residual norm < 1e-10) are guarded as NaN instead of 0.0.
    """
    cleaned = {}
    for h in "LR":
        idx = np.flatnonzero(valid_dict[h])
        c = np.empty((len(idx), Q.shape[1]), dtype=np.float32)
        for i in range(0, len(idx), 8192):
            y = y_dict[h][idx[i:i + 8192]].astype(np.float64)
            y[:, bad] = 0.0
            projected = y @ Q
            norms = np.linalg.norm(projected, axis=1, keepdims=True)
            zero = norms[:, 0] < 1e-10
            unit = np.full(projected.shape, np.nan, dtype=np.float32)
            if (~zero).any():
                unit[~zero] = (projected[~zero] / norms[~zero]).astype(np.float32)
            c[i:i + len(y)] = unit
        cleaned[h] = c
    return cleaned


def dct_loadings(Q):
    """DCT frequency indices kept by the residual subspace Q and their loadings on its axes."""
    n = len(Q)
    k = np.arange(1, n)
    B = np.sqrt(2.0 / n) * np.cos(np.pi * (np.arange(n)[:, None] + 0.5) * k / n)
    R = B.T @ Q
    keep = np.sum(R ** 2, axis=1) > 1e-6
    return k[keep], R[keep]


def effective_dof(cleaned, Q):
    """Spectral effective degrees of freedom of the whole cortex, used to weight runs.

    Estimates the cortical power spectrum across retained DCT frequencies (with Daniell
    frequency smoothing) and evaluates tr(Sigma)^2 / tr(Sigma^2) for Sigma = R^T diag(S) R,
    bounded in [1, Q.shape[1]]. Equals Q.shape[1] for white noise in the passband.
    Z uses pair_dof instead: one pooled spectrum misstates most seed-vertex pairs.
    """
    d = Q.shape[1]
    if d <= 1:
        return float(d)
    parts = []
    for h in "LR":
        c = cleaned[h]
        if len(c):
            ok = np.all(np.isfinite(c), axis=1)
            if ok.any():
                parts.append(c[ok])
    if not parts:
        return float(d)
    C = np.vstack(parts)
    if len(C) > 4096:
        C = C[np.linspace(0, len(C) - 1, 4096, dtype=int)]
    C = C.astype(np.float64, copy=False)
    _, R = dct_loadings(Q)
    if not len(R):
        return float(d)
    h_lev = np.sum(R ** 2, axis=1)
    psd = np.mean((C @ R.T) ** 2, axis=0)
    S = psd / h_lev
    w = min(7, len(S))
    if w >= 3:
        if w % 2 == 0:
            w -= 1
        S_pad = np.pad(S, w // 2, mode="edge")
        S = np.convolve(S_pad, np.ones(w) / w, mode="valid")
    SR = R * np.sqrt(np.maximum(S, 0.0))[:, None]
    Sigma = SR.T @ SR
    tr1 = float(np.trace(Sigma))
    tr2 = float(np.sum(Sigma ** 2))
    return float(np.clip((tr1 * tr1) / max(tr2, 1e-30), 1.0, float(d)))


def spectral_bands(Q):
    """Projection onto DCT frequencies, their membership in bands, and the inverse band moments.

    A series with power s_j per retained dimension of band j has expected band powers u = M s.
    M includes the leakage between frequencies that censoring and nuisance removal cause.
    """
    k, R = dct_loadings(Q)
    lev = np.sum(R ** 2, axis=1)
    band, held, first = np.zeros(len(k), int), 0.0, k[0]
    for i in range(len(k)):
        if held >= BAND_DIMS and k[i] >= BAND_RATIO * first:
            band[i:] += 1
            held, first = 0.0, k[i]
        held += lev[i]
    if held < BAND_DIMS and band[-1]:
        band[band == band[-1]] -= 1  # too few dimensions left for a band of their own
    member = np.eye(band[-1] + 1)[band]
    return R, member, np.linalg.inv(member.T @ (R @ R.T) ** 2 @ member)


def band_powers(unit, bands):
    """Power of unit-length residual vectors (rows) in each spectral band. Rows sum to 1."""
    R, member, _ = bands
    out = np.empty((len(unit), member.shape[1]), dtype=np.float32)
    loadings = R.T.astype(np.float32)
    for i in range(0, len(unit), 8192):
        out[i:i + 8192] = (unit[i:i + 8192] @ loadings) ** 2 @ member
    return out


def pair_dof(seed_power, power, bands, dim):
    """Effective dof of the correlation of a seed with each series, were they independent.

    Independent series with residual covariances A and B give var(r) = tr(AB) / (tr A tr B) = 1 / dof.
    With the band powers u of unit vectors, tr(AB) = u_a' M^-1 u_b. This is dim if either is white,
    and smaller the more both series keep their power at the same few frequencies.
    """
    return 1.0 / np.clip(power @ (bands[2] @ seed_power), 1.0 / dim, 1.0)


# Dilate each seed by SEED_BUFFER_MM along the mesh to exclude local autocorrelation in QC
def buffered_masks(sub, h, masks):
    mid, faces = [d.data for d in nib.load(sf.anat(sub, f"hemi-{h}_midthickness.surf.gii")).darrays]
    i, j = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0).T
    graph = csr_matrix((np.linalg.norm(mid[i] - mid[j], axis=1), (i, j)), shape=(len(mid), len(mid)))
    return {k: dijkstra(graph, directed=False, indices=np.flatnonzero(m), min_only=True,
                        limit=SEED_BUFFER_MM) <= SEED_BUFFER_MM for k, m in masks.items()}


def corr_map(cleaned, valid_dict, n_verts, seed_hemi, seed_mask, weights=None):
    """Pearson r across both hemispheres for a seed mask on `seed_hemi`.

    Optionally weights intact seed vertices by vertex surface area (`weights`).
    """
    ts = seed_series(cleaned, valid_dict, seed_hemi, seed_mask, weights)
    if ts is None:
        return None
    out = {}
    for h in "LR":
        r = np.full(n_verts[h], np.nan, dtype=np.float32)
        r[valid_dict[h]] = cleaned[h] @ ts
        out[h] = r
    return out


def seed_series(cleaned, valid_dict, seed_hemi, seed_mask, weights=None):
    """Unit-length mean residual vector of a seed, or None with fewer than 5 usable vertices."""
    valid_seed = seed_mask[valid_dict[seed_hemi]]
    if int(valid_seed.sum()) < 5:
        return None
    seed_ts = cleaned[seed_hemi][valid_seed]
    finite_rows = np.all(np.isfinite(seed_ts), axis=1)
    if int(finite_rows.sum()) < 5:
        return None
    seed_ts = seed_ts[finite_rows].astype(np.float64)
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)[valid_dict[seed_hemi]][valid_seed][finite_rows]
        w_ok = np.isfinite(w) & (w > 0)
        if w_ok.any():
            w = np.where(w_ok, w, 0.0)
            ts = (seed_ts * w[:, None]).sum(axis=0) / w.sum()
        else:
            ts = seed_ts.mean(axis=0)
    else:
        ts = seed_ts.mean(axis=0)
    norm = float(np.linalg.norm(ts))
    if not np.isfinite(norm) or norm < 1e-10:
        return None
    return (ts / norm).astype(np.float32)


def global_signal(y, valid, lesion=None):
    """Mean cortical signal over valid vertices of both hemispheres, without lesioned cortex if given."""
    mask = valid if lesion is None else {h: valid[h] & ~lesion[h] for h in "LR"}
    return sum(np.sum(y[h], axis=0, where=mask[h][:, None], dtype=float) for h in "LR") / sum(
        mask[h].sum() for h in "LR")


def fisher_average(entries, hemi):
    """Combine per-run Fisher z maps using inverse-variance weights."""
    total = sum(w for w, _ in entries)
    mean = sum(w * z[hemi] for w, z in entries) / total
    return np.tanh(mean).astype(np.float32)


def pooled_dof(entries, dofs, hemi):
    """Inverse variance of the weighted Fisher z mean, from the per-run dof of each seed-vertex pair."""
    total = sum(w for w, _ in entries)
    variance = sum(w ** 2 / np.maximum(n[hemi] - 3.0, 1.0) for (w, _), n in zip(entries, dofs)) / total ** 2
    return 1.0 / variance


def fisher_z_stat(entries, dofs, hemi):
    """Fixed-effects Z of the pooled Fisher z map: about standard normal for independent stationary series,
    too large where both are confined to a narrow band (docs/hcp_rest.md)."""
    total = sum(w for w, _ in entries)
    mean = sum(w * z[hemi] for w, z in entries) / total
    return (mean * np.sqrt(pooled_dof(entries, dofs, hemi))).astype(np.float32)


def split_halves(pes):
    """What separates the two halves, and the runs in each: phase encoding if two exist, else run order."""
    unique = sorted(set(pes))
    if len(unique) == 2:
        halves = [[i for i, pe in enumerate(pes) if pe == u] for u in unique]
        label = "phase encoding {} ({} run(s)) vs {} ({} run(s))".format(
            unique[0], len(halves[0]), unique[1], len(halves[1]))
    else:
        halves = [list(range(0, len(pes), 2)), list(range(1, len(pes), 2))]
        label = "alternate runs ({} vs {})".format(*map(len, halves))
    return label if len(pes) > 1 else "", halves


def split_half_correlation(entries_with_pe, valid_all, exclude_mask, seed_hemi):
    """Whole-cortex correlation, without the seed, between maps pooled within each half of the runs."""
    if len(entries_with_pe) < 2:
        return np.nan
    _, halves = split_halves([pe for _, _, pe in entries_with_pe])
    half_a, half_b = [[entries_with_pe[i][:2] for i in half] for half in halves]
    v1, v2 = [], []
    for h in "LR":
        r1 = fisher_average(half_a, h)
        r2 = fisher_average(half_b, h)
        m = valid_all[h] & (~exclude_mask if h == seed_hemi else np.ones(len(valid_all[h]), bool))
        v1.append(r1[m])
        v2.append(r2[m])
    r = _safe_corrcoef(np.concatenate(v1), np.concatenate(v2))
    return round(r, 3) if np.isfinite(r) else np.nan


# Smooth, denoise, and compute seed-based resting-state FC and QC metrics for one subject
def fit_subject(sub, *, low_pass_hz=LOW_PASS_HZ):
    runs = rest_runs(sub)
    if not runs:
        print(f"sub-{sub}: no preprocessed task-hcprest fsnative runs found", flush=True)
        return
    fs_dir = freesurfer_dir(sub)
    if fs_dir is None:
        print(f"sub-{sub}: no FreeSurfer directory found; skipped", flush=True)
        return

    # Enforce acquisition stratum consistency across runs before smoothing or pooling
    run_metas = []
    for pL, _ in runs:
        meta = run_metadata(pL)
        if "RepetitionTime" not in meta:
            raise FileNotFoundError(f"No RepetitionTime found for {pL}")
        if "PhaseEncodingDirection" not in meta:
            raise KeyError(f"No PhaseEncodingDirection found for {pL}")
        run_metas.append(meta)

    trs = [float(m["RepetitionTime"]) for m in run_metas]
    if len(trs) >= 2 and (max(trs) - min(trs) > 0.01):
        vals = ", ".join(f"{v:.4g}" for v in sorted(set(round(t, 4) for t in trs)))
        raise ValueError(
            f"sub-{sub}: resting runs have inconsistent RepetitionTime ({vals} s; "
            "spread > 0.01 s). Analyze each acquisition stratum separately."
        )
    tes = [float(m["EchoTime"]) for m in run_metas if m.get("EchoTime") is not None]
    if len(tes) >= 2 and (max(tes) - min(tes) > 0.002):
        vals = ", ".join(f"{v:.5g}" for v in sorted(set(round(t, 5) for t in tes)))
        raise ValueError(
            f"sub-{sub}: resting runs have inconsistent EchoTime ({vals} s; "
            "spread > 0.002 s). Analyze each acquisition stratum separately."
        )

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

    # Lesioned cortex (CSF or necrotic tissue) is excluded before smoothing, from GSR, and from seeds/homologs.
    lesion = lesion_seg.surface_lesion(fl.ROOT / "derivatives", sub, n_verts)
    seeds = seeds_for(sub)
    anatomical = {h: regions(sub, h) for h in "LR"}
    areas = {}
    for h in "LR":
        a = anatomical[h][1] if (isinstance(anatomical[h], (tuple, list)) and len(anatomical[h]) > 1) else None
        if a is not None:
            a = np.asarray(a, dtype=np.float64)
            if a.shape != (n_verts[h],) or not np.any(np.isfinite(a) & (a > 0)):
                a = None
        areas[h] = a

    def mask(h, kind, arg):
        if kind == "region":
            return anatomical[h][0][arg] & cortex[h]
        return roi_mask(annot_lab[h], annot_nm[h], verts[h], kind, arg) & cortex[h]

    seed_masks = {}
    contra_masks = {}
    for key, _, sh, (skind, sarg), (ch, ckind, carg) in seeds:
        seed_masks[key] = mask(sh, skind, sarg)
        contra_masks[key] = (ch, mask(ch, ckind, carg))

    # Retain the exact anatomical seed definitions, before run-specific dropout or lesion exclusions.
    np.savez_compressed(out / f"sub-{sub}_seed_masks.npz", **seed_masks,
                        **{f"area_{h}": anatomical[h][1] for h in "LR"})
    coverage = []
    exclude, ratios, sensitivity = {}, {h: [] for h in "LR"}, []
    for h in "LR":
        exclude.update(buffered_masks(sub, h, {key: seed_masks[key] for key, _, sh, _, _ in seeds if sh == h}))
    run_fc = {}        # key -> list of (weight, {L, R} fisher_z, pe)
    run_fc_nogsr = {}  # key -> list of (weight, {L, R} fisher_z)
    run_dof = {}       # key -> list of (run_info row, {L, R} effective dof per vertex)
    lost_runs = {}     # key -> runs in which the seed had too few usable vertices
    run_info = []
    valid_all = {h: (cortex[h] & ~lesion[h]) if lesion is not None else cortex[h].copy() for h in "LR"}

    for (pL, pR), meta in zip(runs, run_metas):
        tr = float(meta["RepetitionTime"])
        pe = meta["PhaseEncodingDirection"]
        y_raw, valid_run, run_ratios, gs_unsmoothed = {}, {}, {}, {}
        run_label = pL.name.split("_hemi-")[0]
        conf = pd.read_csv(pL.parent / f"{run_label}_desc-confounds_timeseries.tsv", sep="\t")
        nss_cols = [c for c in conf if c.startswith("non_steady_state_outlier")]
        startup = conf[nss_cols].to_numpy().any(axis=1) if nss_cols else np.zeros(len(conf), bool)
        for h, p in (("L", pL), ("R", pR)):
            y = np.column_stack([d.data for d in nib.load(p).darrays])
            if len(startup) != y.shape[1]:
                raise ValueError(f"Confound length mismatch for {run_label}")
            n_trs_h = y.shape[1]
            intact = cortex[h] if lesion is None else (cortex[h] & ~lesion[h])
            mean = np.mean(y, axis=1, where=(~startup)[None, :], dtype=np.float64)
            ref = intact & (mean > 0)
            if not ref.any():
                raise ValueError(f"No valid intact cortical signal in {run_label} hemi-{h}")
            med = float(np.median(mean[ref]))
            valid = intact & (mean > 0.1 * med)
            run_ratios[h] = mean / med
            # Compute unsmoothed mean-normalized GSR strictly outside the lesion before smoothing
            gs_sum = np.zeros(n_trs_h, dtype=np.float64)
            gs_idx = np.flatnonzero(valid)
            for i in range(0, len(gs_idx), 8192):
                sl = gs_idx[i:i + 8192]
                gs_sum += np.sum(y[sl].astype(np.float64) / mean[sl, None], axis=0)
            gs_unsmoothed[h] = (gs_sum, len(gs_idx))
            # Smooth raw BOLD over valid intact vertices BEFORE scaling by temporal mean (matches surface_glm.py)
            step, iters = smoothers[h]
            y_sm = np.empty(y.shape, dtype=np.float32)
            for i in range(0, n_trs_h, 128):
                part = slice(i, i + 128)
                y_sm[:, part] = surface_glm.smooth(y[:, part], valid, step, iters)
            del y
            sm_mean = np.mean(y_sm, axis=1, where=(~startup)[None, :], dtype=np.float64)
            valid = valid & (sm_mean > 0)
            valid_run[h] = valid
            denom_v = np.where(valid, sm_mean, 1.0)[:, None]
            for i in range(0, n_trs_h, 128):
                part = slice(i, i + 128)
                chunk = y_sm[:, part].astype(np.float64) / denom_v - 1.0
                chunk[~valid] = 0.0
                y_sm[:, part] = chunk.astype(np.float32)
            y_raw[h] = y_sm

        n_trs = y_raw["L"].shape[1]
        denom = gs_unsmoothed["L"][1] + gs_unsmoothed["R"][1]
        if denom == 0:
            raise ValueError(f"No valid non-lesioned cortical vertices remain for GSR in {run_label}")
        gs = (gs_unsmoothed["L"][0] + gs_unsmoothed["R"][0]) / denom
        Q, bad, fd_mean, fd_thr, qc = confounds_matrix(pL, n_trs, tr, gs, low_pass_hz=low_pass_hz)
        n_good = int((~bad).sum())
        row = {
            "run": run_label, "pe": pe, **qc, "high_pass_hz": HIGH_PASS_HZ,
            "effective_dof": None, "run_weight": None,
            "tr_s": round(tr, 3), "n_trs": n_trs,
            "duration_min": round(n_trs * tr / 60.0, 1),
            "good_trs": n_good, "censored_trs": int(bad.sum()),
            "startup": int(startup.sum()), "std_dvars_thr": DVARS_CENSOR,
            "additional_frames_dvars": None,
            "fd_mean_mm": round(fd_mean, 3), "fd_thr_mm": fd_thr,
        }
        run_info.append(row)
        if Q is None:
            print(f"WARNING: skipping {run_label}: {qc['note']}", file=sys.stderr, flush=True)
            continue
        for h in "LR":
            valid_all[h] &= valid_run[h]
            ratios[h].append(run_ratios[h])

        cleaned = clean_timeseries(y_raw, valid_run, Q, bad, tr)
        n_eff = effective_dof(cleaned, Q)
        run_weight = max(n_eff - 3.0, 1.0)
        row["effective_dof"], row["run_weight"] = round(n_eff, 2), round(run_weight, 2)
        bands = spectral_bands(Q)
        powers = {h: band_powers(cleaned[h], bands) for h in "LR"}
        # Refit without GSR and without DVARS censoring to quantify denoising sensitivity
        Q0, *_ = confounds_matrix(pL, n_trs, tr, None, model=qc["model"], low_pass_hz=low_pass_hz)
        no_gsr = clean_timeseries(y_raw, valid_run, Q0, bad, tr)
        n_eff_nogsr = effective_dof(no_gsr, Q0)
        nogsr_weight = max(n_eff_nogsr - 3.0, 1.0)
        Qfd, fd_bad, *_ = confounds_matrix(
            pL, n_trs, tr, gs, use_dvars=False, model=qc["model"], low_pass_hz=low_pass_hz
        )
        fd_only = clean_timeseries(y_raw, valid_run, Qfd, fd_bad, tr)
        del y_raw
        row["additional_frames_dvars"] = int((bad & ~fd_bad).sum())
        pd.DataFrame({
            "frame": np.arange(n_trs), "startup": startup, "censored": bad,
            "censored_fd_only": fd_bad, "fd_mm": conf.framewise_displacement,
            "std_dvars": conf.std_dvars,
        }).to_csv(out / f"{run_label}_censor.tsv", sep="\t", index=False)

        print(f"sub-{sub} {run_label}: {n_trs} TRs ({n_trs*tr/60:.1f} min), {n_good} uncensored, "
              f"dim={Q.shape[1]}, n_eff={n_eff:.1f} (FD mean {fd_mean:.3f} mm, thr {fd_thr} mm)", flush=True)

        for key, _, sh, _, _ in seeds:
            m = seed_masks[key]
            eff_m = m if lesion is None else (m & ~lesion[sh])
            n_valid_seed = int((eff_m & valid_run[sh]).sum())
            coverage.append(dict(
                run=run_label, seed=key, hemi=sh, vertices=int(m.sum()),
                valid=n_valid_seed,
                weak=int((m & (ratios[sh][-1] < 0.4)).sum()), estimated="yes",
            ))
            rmap = corr_map(cleaned, valid_run, n_verts, sh, eff_m, weights=areas[sh])
            alt = corr_map(no_gsr, valid_run, n_verts, sh, eff_m, weights=areas[sh])
            fd_map = corr_map(fd_only, valid_run, n_verts, sh, eff_m, weights=areas[sh])
            if rmap is None or alt is None or fd_map is None:
                reason = "lesioned" if (lesion is not None and (m & lesion[sh]).any()) else "insufficient valid vertices"
                print(
                    f"WARNING: skipping seed {key} in {run_label}: <5 valid intact vertices "
                    f"({n_valid_seed}, {reason})",
                    file=sys.stderr,
                    flush=True,
                )
                coverage[-1]["estimated"] = "no"
                lost_runs.setdefault(key, []).append(run_label)
                sensitivity.append(dict(
                    run=run_label, seed=key,
                    map_r_with_vs_without_gsr=np.nan,
                    mean_delta_r=np.nan,
                    map_r_with_vs_without_dvars=np.nan,
                ))
                continue
            test = {h: valid_run[h] & ~exclude[key] if h == sh else valid_run[h] for h in "LR"}
            v1, v2 = [np.concatenate([x[h][test[h]] for h in "LR"]) for x in (rmap, alt)]
            vfd = np.concatenate([fd_map[h][test[h]] for h in "LR"])
            ok_gsr = np.isfinite(v1) & np.isfinite(v2)
            mean_delta = float(np.mean(v1[ok_gsr] - v2[ok_gsr])) if ok_gsr.any() else np.nan
            sensitivity.append(dict(
                run=run_label, seed=key,
                map_r_with_vs_without_gsr=_safe_corrcoef(v1, v2),
                mean_delta_r=mean_delta,
                map_r_with_vs_without_dvars=_safe_corrcoef(v1, vfd),
            ))
            fz = {h: np.arctanh(np.clip(rmap[h], -0.999, 0.999)).astype(np.float32) for h in "LR"}
            fz_nogsr = {h: np.arctanh(np.clip(alt[h], -0.999, 0.999)).astype(np.float32) for h in "LR"}
            run_fc.setdefault(key, []).append((run_weight, fz, pe))
            run_fc_nogsr.setdefault(key, []).append((nogsr_weight, fz_nogsr))
            seed_power = band_powers(seed_series(cleaned, valid_run, sh, eff_m, areas[sh])[None], bands)[0]
            dof = {h: np.full(n_verts[h], np.nan, dtype=np.float32) for h in "LR"}
            for h in "LR":
                dof[h][valid_run[h]] = pair_dof(seed_power, powers[h], bands, Q.shape[1])
            run_dof.setdefault(key, []).append((row, dof))
        del cleaned, no_gsr, fd_only
    run_table = pd.DataFrame(run_info).convert_dtypes()
    run_table.to_csv(out / f"sub-{sub}_rest_runs.tsv", sep="\t", index=False)
    used_runs = [row for row in run_info if row["status"] == "used"]
    if not used_runs:
        problem = f"sub-{sub}: no usable resting runs after censoring and bandpass"
        if not any(fl.usable_runs(sub, task) for task in fl.TASKS):
            raise ValueError(f"{problem}; any maps and summary still in {out} are from an earlier fit")
        # The task analyses do not need them. Only the table of runs stays, with the reasons.
        for path in out.glob(f"sub-{sub}_*"):
            if path.name != f"sub-{sub}_rest_runs.tsv":
                path.unlink()
        print(f"NOTE: {problem}, so there are no resting-state maps", flush=True)
        return
    pd.DataFrame(coverage).to_csv(out / f"sub-{sub}_seed_coverage.tsv", sep="\t", index=False)
    pd.DataFrame(sensitivity).to_csv(out / f"sub-{sub}_gsr_sensitivity.tsv", sep="\t", index=False)
    for h in "LR":
        signal = np.min(ratios[h], axis=0).astype(np.float32)
        nib.save(nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(signal)]),
                 out / f"sub-{sub}_hemi-{h}_desc-restSignal.shape.gii")

    # Average Fisher-z across runs, save Pearson r, no-GSR r & Z GIFTIs, compute QC
    summary_rows = []
    corrob_rows = []

    def summary_row(key, title, sh, status):
        rows = [row for row, _ in run_dof.get(key, [])]  # the runs this seed was estimated in
        return {
            "subject": sub, "seed": key, "hemi": sh, "title": title, "status": status,
            "runs": len(rows), "lost_runs": "; ".join(lost_runs.get(key, [])),
            "total_min": round(sum(r["duration_min"] for r in rows), 1),
            "good_trs": sum(r["good_trs"] for r in rows),
            "mean_fd_mm": round(float(np.mean([r["fd_mean_mm"] for r in rows])), 3) if rows else np.nan,
        }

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

    precentral_mask = {
        h: roi_mask(annot_lab[h], annot_nm[h], verts[h], "aparc", ["precentral"]) & cortex[h]
        for h in "LR"
    }
    temp_labels = ["bankssts", "entorhinal", "fusiform", "inferiortemporal", "middletemporal",
                   "parahippocampal", "superiortemporal", "temporalpole", "transversetemporal"]
    temp_mask = {h: roi_mask(annot_lab[h], annot_nm[h], verts[h], "aparc", temp_labels) & cortex[h] for h in "LR"}

    for key, title, sh, _, _ in seeds:
        entries_pe = run_fc.get(key, [])
        ch, cmask = contra_masks[key]
        if not entries_pe:
            seed_status = (
                "lesioned_empty"
                if (lesion is not None and (seed_masks[key] & lesion[sh]).any())
                else "empty"
            )
            print(
                f"WARNING: sub-{sub} seed {key}: no usable runs (<5 valid intact vertices); "
                f"marked status={seed_status} and skipping GIFTI output",
                file=sys.stderr,
                flush=True,
            )
            for h in "LR":  # maps left by an earlier fit would pass for this one's
                for suffix in (SUFFIX, NOGSR_SUFFIX, Z_SUFFIX):
                    (out / f"sub-{sub}_seed-{key}_hemi-{h}_{suffix}").unlink(missing_ok=True)
            srow = {
                **summary_row(key, title, sh, seed_status),
                "split_half_r": np.nan, "split_half": "",
                "contra_homolog_mean_r": np.nan, "contra_homolog_peak_r": np.nan,
                "pct_cortex_r>0.25": np.nan, "top_task_match": "",
                "z_dof_median": np.nan, "method_version": METHOD_VERSION,
            }
            if lesion is not None:
                srow.update(lesion_seg.lesion_columns(seed_masks[key], lesion[sh]))
                c_pct = lesion_seg.lesion_overlap_pct(cmask, lesion[ch])
                srow["contra_lesion_overlap_pct"] = None if np.isnan(c_pct) else round(float(c_pct), 1)
            summary_rows.append(srow)
            continue

        entries = [(w, fz) for w, fz, _ in entries_pe]
        entries_nogsr = run_fc_nogsr[key]
        dofs = [dof for _, dof in run_dof[key]]
        r_avg = {}
        for h in "LR":
            r_h = fisher_average(entries, h)
            r_h[~valid_all[h]] = np.nan
            r_avg[h] = r_h
            nib.save(nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(r_h)]),
                     out / f"sub-{sub}_seed-{key}_hemi-{h}_{SUFFIX}")

            r_ng = fisher_average(entries_nogsr, h)
            r_ng[~valid_all[h]] = np.nan
            nib.save(nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(r_ng)]),
                     out / f"sub-{sub}_seed-{key}_hemi-{h}_{NOGSR_SUFFIX}")

            z_h = fisher_z_stat(entries, dofs, h)
            z_h[~valid_all[h]] = np.nan
            nib.save(nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(z_h)]),
                     out / f"sub-{sub}_seed-{key}_hemi-{h}_{Z_SUFFIX}")

        split_r = split_half_correlation(entries_pe, valid_all, exclude[key], sh)

        c_ok = cmask & valid_all[ch]
        if lesion is not None:
            c_ok = c_ok & ~lesion[ch]
        c_vals = r_avg[ch][c_ok]
        c_vals = c_vals[np.isfinite(c_vals)]
        contra_mean = round(float(np.mean(c_vals)), 3) if len(c_vals) else np.nan
        contra_peak = round(float(np.max(c_vals)), 3) if len(c_vals) else np.nan

        best_task, best_r = "", np.nan
        for tname, tmap in task_maps.items():
            # Whole-cortex correlation (excluding seed)
            xv, yv = [], []
            for h in "LR":
                m = (
                    valid_all[h] & np.isfinite(r_avg[h]) & np.isfinite(tmap[h])
                    & ~(exclude[key] if h == sh else np.zeros(n_verts[h], bool))
                )
                xv.append(r_avg[h][m])
                yv.append(tmap[h][m])
            x_all, y_all = np.concatenate(xv), np.concatenate(yv)
            r_whole = _safe_corrcoef(x_all, y_all, min_n=101)

            # Symmetric L and R precentral correlations
            m_lp = precentral_mask["L"] & valid_all["L"] & np.isfinite(r_avg["L"]) & np.isfinite(tmap["L"])
            if sh == "L":
                m_lp &= ~exclude[key]
            r_lp = _safe_corrcoef(r_avg["L"][m_lp], tmap["L"][m_lp], min_n=51)

            m_rp = precentral_mask["R"] & valid_all["R"] & np.isfinite(r_avg["R"]) & np.isfinite(tmap["R"])
            if sh == "R":
                m_rp &= ~exclude[key]
            r_rp = _safe_corrcoef(r_avg["R"][m_rp], tmap["R"][m_rp], min_n=51)

            # L and R temporal lobe correlations
            m_lt = (
                temp_mask["L"] & valid_all["L"] & np.isfinite(r_avg["L"]) & np.isfinite(tmap["L"])
                & ~(exclude[key] if sh == "L" else np.zeros(n_verts["L"], bool))
            )
            r_lt = _safe_corrcoef(r_avg["L"][m_lt], tmap["L"][m_lt], min_n=51)
            m_rt = (
                temp_mask["R"] & valid_all["R"] & np.isfinite(r_avg["R"]) & np.isfinite(tmap["R"])
                & ~(exclude[key] if sh == "R" else np.zeros(n_verts["R"], bool))
            )
            r_rt = _safe_corrcoef(r_avg["R"][m_rt], tmap["R"][m_rt], min_n=51)

            corrob_rows.append({
                "subject": sub, "seed": key, "task_contrast": tname,
                "r_whole_cortex": round(r_whole, 3) if np.isfinite(r_whole) else np.nan,
                "r_L_precentral": round(r_lp, 3) if np.isfinite(r_lp) else np.nan,
                "r_R_precentral": round(r_rp, 3) if np.isfinite(r_rp) else np.nan,
                "r_L_temporal": round(r_lt, 3) if np.isfinite(r_lt) else np.nan,
                "r_R_temporal": round(r_rt, 3) if np.isfinite(r_rt) else np.nan,
            })
            if np.isfinite(r_whole) and (not np.isfinite(best_r) or r_whole > best_r):
                best_r, best_task = round(r_whole, 3), tname

        all_r = np.concatenate([r_avg[h][valid_all[h]] for h in "LR"])
        fin_r = all_r[np.isfinite(all_r)]
        pct_pos = round(100.0 * float(np.mean(fin_r > 0.25)), 1) if len(fin_r) else np.nan
        z_dof = np.concatenate([pooled_dof(entries, dofs, h)[valid_all[h]] for h in "LR"])
        srow = {
            **summary_row(key, title, sh, "ok"),
            "split_half_r": split_r, "split_half": split_halves([pe for *_, pe in entries_pe])[0],
            "contra_homolog_mean_r": contra_mean, "contra_homolog_peak_r": contra_peak,
            "pct_cortex_r>0.25": pct_pos, "top_task_match": f"{best_task} (r={best_r})" if best_task else "",
            "z_dof_median": round(float(np.nanmedian(z_dof)), 1), "method_version": METHOD_VERSION,
        }
        if lesion is not None:
            srow.update(lesion_seg.lesion_columns(seed_masks[key], lesion[sh]))
            c_pct = lesion_seg.lesion_overlap_pct(cmask, lesion[ch])
            srow["contra_lesion_overlap_pct"] = None if np.isnan(c_pct) else round(float(c_pct), 1)
        summary_rows.append(srow)
        print(f"  {key:<16} split_half r={split_r:.3f}, contra mean/peak={contra_mean:.3f}/{contra_peak:.3f}, "
              f"top task={best_task} (r={best_r})", flush=True)

    pd.DataFrame(summary_rows).to_csv(out / f"sub-{sub}_rest_summary.tsv", sep="\t", index=False)
    if lesion is not None:
        active = lesion_seg.active_lesion_mask(fl.ROOT / "derivatives", sub)
        (out / f"sub-{sub}_rest_lesion.json").write_text(json.dumps({
            "lesion_source": active.source, "mask_sha256": lesion_seg.sha256(active.path),
            "flag_threshold_pct": lesion_seg.SEED_FLAG_PCT,
            "gsr_excluded_vertices": {h: int((cortex[h] & lesion[h]).sum()) for h in "LR"},
            "seeds": {
                r["seed"]: {
                    "lesion_overlap_pct": r["lesion_overlap_pct"],
                    "lesion_flagged": r["lesion_flagged"],
                    "contra_lesion_overlap_pct": r["contra_lesion_overlap_pct"],
                    "status": r["status"],
                }
                for r in summary_rows
            },
        }, indent=2, allow_nan=False))
    else:
        (out / f"sub-{sub}_rest_lesion.json").unlink(missing_ok=True)
    corrob = out / f"sub-{sub}_rest_task_corrob.tsv"
    if corrob_rows:
        pd.DataFrame(corrob_rows).to_csv(corrob, sep="\t", index=False)
    else:
        corrob.unlink(missing_ok=True)
    print(f"sub-{sub}: resting-state FC done ({out})", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subjects", nargs="*", help="Subject labels (with or without sub- prefix)")
    parser.add_argument(
        "--high-pass-only",
        action="store_true",
        help="Disable the 0.10 Hz low-pass filter (retain >= 0.01 Hz only) to preserve DOF on fast-TR runs.",
    )
    parser.add_argument(
        "--low-pass-hz",
        type=float,
        default=LOW_PASS_HZ,
        help=f"Upper bandpass cutoff in Hz (default: {LOW_PASS_HZ:g}; ignored when --high-pass-only is set).",
    )
    args = parser.parse_args(argv)
    low_pass_hz = None if args.high_pass_only else args.low_pass_hz
    subjects = [s.removeprefix("sub-") for s in args.subjects] or sorted(
        p.name[4:] for p in (fl.ROOT / "rawdata").glob("sub-*") if p.is_dir())
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"(nibabel|nilearn)")
        for sub in subjects:
            fit_subject(sub, low_pass_hz=low_pass_hz)


if __name__ == "__main__":
    main()
