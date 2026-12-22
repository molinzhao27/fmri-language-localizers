"""Fail closed on missing runs, inconsistent models, stale maps and broken report links.

Exit codes of `verify`: 0 = fine, 3 = complete and consistent but a scientific control failed (someone has to
look at the results), anything else = the outputs themselves can't be trusted.
"""

import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path
import sys

from importlib.metadata import packages_distributions, version

import nibabel as nib
import nilearn
import numpy as np
import pandas as pd
import firstlevel as fl
import lesion_seg
import motor_events
import preprocess as prep
import resting_state as rs
import surface_glm as sg
import validate as val
import temporal_checks
import surface_figures as sf
from package_reports import links
from shift_events import n_volumes

D = prep.DERIV
CODE = Path(os.path.abspath(__file__)).parent  # the code that runs, which need not be $PROJECT/code


class ControlFailures(ValueError):
    """Scientific controls that failed. The outputs are what the code should have made."""

    def __init__(self, path, failed):
        super().__init__(f"Validation failures in {path}: " + "; ".join(failed))
        self.failed = failed


def require(p):
    if not p.is_file() or not p.stat().st_size:
        raise FileNotFoundError(p)
    return p


def read_table(path, columns=(), **kwargs):
    """A TSV that may have no rows: pandas can't read back the blank line that it writes for an empty table."""
    try:
        return pd.read_csv(require(path), sep="\t", **kwargs)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=columns)


def participant_row(sub):
    """Hash of the participant's own row in participants.tsv, a file that changes with every new participant."""
    path = prep.RAW / "participants.tsv"
    if not path.is_file():
        return None
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    rows = [{k.strip(): v.strip() for k, v in row.items() if v.strip() not in ("", "n/a")}
            for row in table[table.participant_id.str.strip() == f"sub-{sub}"].to_dict("records")]
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def behavior(sub):
    """Report logged responses separately from scoring and the physical nuisance events."""
    rows = []
    for task, spec in fl.TASKS.items():
        left_out = dict(fl.filter_usable_runs(sub, task)[1])
        for bold in fl.runs_for(sub, task):
            trials = fl.events_for(bold)
            run = bold.name.split("_space-")[0]
            events = fl.press_events(trials) if spec.get("model_presses") else []
            if task == "readinglocalizer":
                groups = {"sentence": ["sentence"], "nonword": ["nonword"]}
            elif task == "production":
                groups = {"evsem": ["evsem"]}
            elif task in ("almsemanticvisual", "almrhymevisual"):
                groups = {k: [k + "_match", k + "_mismatch"] for k in ("language", "control")}
            else:
                continue
            for condition, labels in groups.items():
                t = trials[trials.trial_type.isin(labels)]
                n = len(t)
                hit = motor_events.responded(t.response)
                accuracy = (
                    pd.to_numeric(t.correct, errors="coerce") if "correct" in t else pd.Series(dtype=float)
                )
                notes = []
                if task == "readinglocalizer" and n:
                    if hit.sum() * 2 < n:
                        notes.append("fewer than half of probes logged")
                    rt = pd.to_numeric(t.rt, errors="coerce")
                    if (rt > 1.5).any():
                        notes.append("late probe key retained for motor timing")
                if not len(events):
                    notes.append("no usable key times")
                if bold in left_out:
                    notes.append(f"run not in the maps ({'; '.join(left_out[bold])})")
                rows.append(
                    dict(
                        run=run,
                        condition=condition,
                        trials=n,
                        responded=int(hit.sum()),
                        scored=int(accuracy.count()),
                        accuracy=round(accuracy.mean(), 3),
                        note=", ".join(notes),
                    )
                )
    if rows:
        out = val.OUT / f"sub-{sub}"
        pd.DataFrame(rows).to_csv(out / f"sub-{sub}_behavior.tsv", sep="\t", index=False)


# Extract fMRIPrep version from dataset_description.json if present.
def processing_version(path):
    if not path.is_file():
        return "unknown"
    return next(
        (
            g.get("Version", "unknown")
            for g in json.loads(path.read_text()).get("GeneratedBy", [])
            if g["Name"].lower() == "fmriprep"
        ),
        "unknown",
    )


# Check raw/preprocessed consistency and write per-run preprocessing summary and provenance hashes.
def record(sub, fast):
    recipe = prep.plan(sub)
    made = prep.check_manifest(sub, recipe, fast)
    prep.verify(sub, recipe, fast)
    rows = []
    for batch in recipe["passes"]:
        for rel in batch["bold"]:
            src = prep.RAW / rel
            stem = src.name.split("_bold.")[0]
            if batch["rest"] and fast:
                continue
            if not batch["rest"] and prep.entity(src, "task") not in fl.TASKS:
                raise ValueError(f"Unsupported task {stem}")
            group = "fmriprep_hcprest" if batch["rest"] else "fmriprep"
            func = D / group / Path(rel).parent
            conf = func / f"{stem}_desc-confounds_timeseries.tsv"
            n = n_volumes(src)
            if len(pd.read_csv(conf, sep="\t", usecols=[0])) != n:
                raise ValueError(f"Confounds do not match raw volumes for {stem}")
            if not fast:
                for h in "LR":
                    surface = func / f"{stem}_hemi-{h}_space-fsnative_bold.func.gii"
                    with surface.open("rb") as f:
                        header = f.read(4096)
                    count = re.search(rb'NumberOfDataArrays="(\d+)"', header)
                    if not count or int(count[1]) != n:
                        raise ValueError(f"Surface time dimension mismatch for {surface}")
            if not batch["rest"]:
                bold = func / f"{stem}_space-T1w_desc-preproc_bold.nii.gz"
                if nib.load(bold).shape[3] != n:
                    raise ValueError(f"Volume time dimension mismatch for {stem}")
            info = prep.metadata(src)
            rows.append(
                dict(
                    run=stem,
                    volumes=n,
                    SDC=batch["correction"],
                    hand=val.expected_hand(sub, val.session_of(src)),
                    pe=info.get("PhaseEncodingDirection"),
                    te_ms=round(info["EchoTime"] * 1000, 2),
                    readout_ms=round(info["TotalReadoutTime"] * 1000, 2)
                    if "TotalReadoutTime" in info
                    else "",
                    phase_fov_pct=round(info.get("PercentPhaseFOV", np.nan), 1),
                    raw_sha256=prep.digest(src),
                    confounds_sha256=prep.digest(conf),
                )
            )
    out = val.OUT / f"sub-{sub}"
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(out / f"sub-{sub}_preprocessing.tsv", sep="\t", index=False)
    import scipy

    recipe.update(
        analysis_image_fmriprep=version("fmriprep") if "fmriprep" in packages_distributions() else None,
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        preprocessing_record={k: made[k] for k in ("status", "date", "fast", "fmriprep", "unproven", "accepted_problems")
                              if k in made},
        preprocessing_versions={
            g: processing_version(D / g / "dataset_description.json")
            for g in ("fmriprep", "fmriprep_hcprest")
            if (D / g).is_dir()
        },
    )
    code = [p for x in ("*.py", "*.sh") for p in sorted(CODE.glob(x)) if not p.name.startswith(".")]
    files = list((prep.RAW / f"sub-{sub}").glob("**/*_events.*"))
    files += list((prep.RAW / f"sub-{sub}").glob("*_sessions.tsv"))
    files += list((prep.RAW / f"sub-{sub}").glob("**/anat/*.nii.gz"))
    files += list((prep.RAW / f"sub-{sub}").glob("**/fmap/*.nii.gz"))
    files += list((prep.RAW / f"sub-{sub}").glob("**/*_bold.json"))
    files += list((prep.RAW / f"sub-{sub}").glob("**/fmap/*.json"))
    files += list((prep.RAW / "sourcedata" / f"sub-{sub}").glob("**/*diary*.txt"))
    files += list((prep.RAW / "sourcedata" / f"sub-{sub}").glob("**/kan_langloc*mat"))
    files += list((prep.ROOT / "atlases/HCP-MMP1").glob("*.annot"))
    recipe.update(
        nilearn=nilearn.__version__,
        nibabel=nib.__version__,
        python=sys.version,
        code_dir=str(CODE),
        participant_row_sha256=participant_row(sub),
        hashes={f"code/{p.name}": prep.digest(p) for p in code} | {
            str(p.relative_to(prep.ROOT)): prep.digest(p) for p in sorted(files) if not p.name.startswith(".")
        },
    )
    (out / f"sub-{sub}_provenance.json").write_text(json.dumps(recipe, indent=2))


def compare_packed(values, packed, cortical, factor, no_data=-32768):
    """Compare float map values against int16 quantized viewer payload.

    NO_DATA (-32768) is matched strictly on every cortical vertex; atol=1 applies
    only to valid (non-NO_DATA) vertices.
    """
    values = np.asarray(values, dtype=float)
    packed = np.asarray(packed, dtype=np.int64)
    cortical = np.asarray(cortical, dtype=bool)
    if values.shape != packed.shape or values.shape != cortical.shape:
        raise ValueError("Viewer array length mismatch")
    limit = 1000 if factor == 1000 else 32700
    finite = np.isfinite(values)
    expected = np.full(values.shape, no_data, dtype=np.int64)
    if finite.any():
        expected[finite] = np.rint(np.clip(values[finite] * factor, -limit, limit)).astype(np.int64)
    exp_c = expected[cortical]
    pak_c = packed[cortical]
    exp_nd = exp_c == no_data
    pak_nd = pak_c == no_data
    if not np.array_equal(exp_nd, pak_nd):
        raise ValueError("Viewer NO_DATA mask differs from saved data")
    valid = ~exp_nd
    if valid.any() and not np.allclose(exp_c[valid], pak_c[valid], atol=1, rtol=0):
        raise ValueError("Viewer values differ from saved data")


def compare_myelin(values, packed):
    """Compare float myelin GIFTI values against uint16 packed viewer payload (0 = off-cortex/NaN)."""
    values = np.asarray(values, dtype=float)
    packed = np.asarray(packed, dtype=np.int64)
    if values.shape != packed.shape:
        raise ValueError("Viewer myelin array length mismatch")
    finite = np.isfinite(values)
    expected = np.zeros(values.shape, dtype=np.int64)
    if finite.any():
        expected[finite] = np.clip(1 + np.rint(values[finite] * 1000), 1, 65535).astype(np.int64)
    if not np.array_equal(expected == 0, packed == 0):
        raise ValueError("Viewer myelin off-cortex mask differs from saved data")
    valid = expected > 0
    if valid.any() and not np.allclose(expected[valid], packed[valid], atol=1, rtol=0):
        raise ValueError("Viewer myelin values differ from saved data")


def check_validation_table(path, allow_known_fail=False):
    """Fail closed on unacknowledged FAIL rows in a validation TSV."""
    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if not reader.fieldnames or "result" not in reader.fieldnames:
            raise ValueError(f"Invalid validation table {path}: missing 'result' column")
        failed = []
        for row in reader:
            res = (row.get("result") or "").strip()
            if res.startswith("FAIL"):
                if res.startswith("FAIL (known cause)") or allow_known_fail:
                    continue
                failed.append(f"{row.get('check', '?')}: {res} ({row.get('detail', '')})")
        if failed:
            raise ControlFailures(path, failed)


def check_preprocessing_table(path, sub, recipe=None):
    """Verify raw_sha256 and confounds_sha256 against local files whenever they exist on disk."""
    lookup = {}
    if recipe is not None:
        for batch in recipe.get("passes", []):
            group = "fmriprep_hcprest" if batch.get("rest") else "fmriprep"
            for rel in batch.get("bold", []):
                src = prep.RAW / rel
                stem = src.name.split("_bold.")[0]
                conf = D / group / Path(rel).parent / f"{stem}_desc-confounds_timeseries.tsv"
                lookup[stem] = (src, conf)

    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        fields = reader.fieldnames or []
        for col in ("run", "raw_sha256", "confounds_sha256"):
            if col not in fields:
                raise ValueError(f"Invalid preprocessing table {path}: missing '{col}' column")
        for row in reader:
            run = (row.get("run") or "").strip()
            raw_sha = (row.get("raw_sha256") or "").strip()
            conf_sha = (row.get("confounds_sha256") or "").strip()
            if not run:
                raise ValueError(f"Empty run name in {path}")
            src, conf = lookup.get(run, (None, None))
            if src is None:
                raw_hits = sorted((prep.RAW / f"sub-{sub}").glob(f"**/func/{run}_bold.nii.gz"))
                if not raw_hits:
                    raw_hits = sorted((prep.RAW / f"sub-{sub}").glob(f"**/func/{run}_bold.nii"))
                src = raw_hits[0] if raw_hits else None
            if conf is None:
                groups = ("fmriprep_hcprest", "fmriprep") if "_task-hcprest" in run else ("fmriprep", "fmriprep_hcprest")
                for group in groups:
                    conf_hits = sorted((D / group / f"sub-{sub}").glob(f"**/func/{run}_desc-confounds_timeseries.tsv"))
                    if conf_hits:
                        conf = conf_hits[0]
                        break
            if src is not None and src.is_file():
                if not raw_sha or prep.digest(src) != raw_sha:
                    raise ValueError(f"Raw BOLD SHA-256 mismatch for {run}: {src}")
            if conf is not None and conf.is_file():
                if not conf_sha or prep.digest(conf) != conf_sha:
                    raise ValueError(f"Confounds SHA-256 mismatch for {run}: {conf}")


def check_runs(sub, rawtasks):
    """Usable runs per task. Every raw task run must be listed as used, or as left out for a stated reason."""
    path = D / "firstlevel" / f"sub-{sub}" / f"sub-{sub}_run_qc.tsv"
    table = read_table(path, dtype=str, keep_default_na=False)
    for column in ("run", "used", "exclusion_reason"):
        if column not in table:
            raise ValueError(f"Invalid {path}: no '{column}' column")
    if sorted(table.run) != sorted(b.name.split("_bold.")[0] for b in rawtasks):
        raise ValueError(f"{path} does not list every task run exactly once")
    left_out = table[table.used == "no"]
    if not table.used.isin(["yes", "no"]).all() or ((table.used == "no") != (table.exclusion_reason.str.strip() != "")).any():
        raise ValueError(f"Runs without a valid use or exclusion reason in {path}")
    usable = {task: fl.usable_runs(sub, task) for task in sorted({prep.entity(b, "task") for b in rawtasks})}
    expected = {b.name.split("_space-")[0] for bolds in usable.values() for b in bolds}
    if set(table.run[table.used == "yes"]) != expected:
        raise ValueError(f"The runs used for the maps are not the usable ones: {set(table.run[table.used == 'yes']) ^ expected}")
    for row in left_out.itertuples():
        print(f"NOTE: {row.run} is not in the maps: {row.exclusion_reason}")
    for task, bolds in usable.items():
        if not bolds:
            print(f"NOTE: {task} has no usable run, so it has no maps")
    return {task: bolds for task, bolds in usable.items() if bolds}


def estimated_seeds(sub):
    """Resting-state seeds that have maps. Too little intact cortex leaves a seed without any (see `status`)."""
    summary = pd.read_csv(require(rs.OUT / f"sub-{sub}" / f"sub-{sub}_rest_summary.tsv"), sep="\t")
    return list(summary.seed[summary.status == "ok"])


def check_rest(sub, raw, tasks, rendered):
    """Resting-state tables, seed masks and maps. `rendered`: whether surface_report.py made panels and a viewer."""
    prefix = f"sub-{sub}"
    rest = rs.OUT / prefix
    runs = pd.read_csv(require(rest / f"{prefix}_rest_runs.tsv"), sep="\t", keep_default_na=False)
    if set(runs.run) != {b.name.split("_bold.")[0] for b in raw}:
        raise ValueError("Resting runs incomplete")
    if "status" in runs:
        skipped = runs[runs.status == "skipped"]
        if not runs.status.isin(["used", "skipped"]).all() or (len(skipped) and (skipped.note.str.strip() == "").any()):
            raise ValueError("Resting runs without a valid status or a reason for being skipped")
        for row in skipped.itertuples():
            print(f"NOTE: {row.run} is not in the resting-state maps: {row.note}")
        runs = runs[runs.status == "used"]
    if not len(runs):
        if not tasks:
            raise ValueError(f"{prefix} has no usable resting run")
        left = [p for p in [*rest.glob(f"{prefix}_*"), *(D / "surface" / prefix).glob(f"{prefix}_seed-*")]
                if p.name != f"{prefix}_rest_runs.tsv"]
        if left:
            raise ValueError(f"No resting run is usable, but there is {left[0]}")
        print(f"NOTE: {prefix} has no usable resting run, so it has no resting-state maps")
        return
    keys = {seed[0] for seed in rs.seeds_for(sub)}
    pairs = {(run, key) for run in runs.run for key in keys}
    for suffix in ("gsr_sensitivity", "seed_coverage"):
        data = pd.read_csv(require(rest / f"{prefix}_{suffix}.tsv"), sep="\t")
        if len(data) != len(pairs) or set(zip(data.run, data.seed)) != pairs:
            raise ValueError(f"Missing or duplicate seed/run in {suffix}")
    summary = pd.read_csv(require(rest / f"{prefix}_rest_summary.tsv"), sep="\t")
    if len(summary) != len(keys) or set(summary.seed) != keys:
        raise ValueError("Resting summary seed inventory mismatch")
    with np.load(require(rest / f"{prefix}_seed_masks.npz")) as masks:
        if set(masks.files) != keys | {"area_L", "area_R"}:
            raise ValueError("Seed mask inventory mismatch")
        for row in data.itertuples():
            mask = masks[row.seed]
            if (mask.dtype != bool or mask.shape != masks[f"area_{row.hemi}"].shape
                    or mask.sum() != row.vertices or not 0 <= row.valid <= row.vertices
                    or not 0 <= row.weak <= row.vertices):
                raise ValueError(f"Invalid seed coverage for {row.seed} in {row.run}")
    for h in "LR":
        require(rest / f"{prefix}_hemi-{h}_desc-restSignal.shape.gii")
    # A seed is estimated in every run with at least 5 usable vertices, and has maps if there is such a run.
    enough = data[data.valid >= 5].seed.value_counts()
    estimated = estimated_seeds(sub)
    for row in summary.itertuples():
        n = int(enough.get(row.seed, 0))
        if (row.seed in estimated) != (n > 0) or row.runs != n:
            raise ValueError(f"Seed {row.seed} is '{row.status}' from {row.runs} runs, but {n} have enough usable vertices")
        panel = D / "surface" / prefix / f"{prefix}_seed-{row.seed}_surface.png"
        if row.seed in estimated:
            for h in "LR":
                require(rest / f"{prefix}_seed-{row.seed}_hemi-{h}_{rs.SUFFIX}")
            if rendered:
                require(panel)
            if n < len(runs):
                print(f"NOTE: resting-state seed {row.seed} comes from {n} of {len(runs)} runs")
        else:
            left = [*rest.glob(f"{prefix}_seed-{row.seed}_*"), *([panel] if panel.exists() else [])]
            if left:
                raise ValueError(f"Seed {row.seed} is '{row.status}' but has {left[0]}")
            print(f"NOTE: resting-state seed {row.seed} has no maps: {row.status}")
    check_rest_lesion(sub, rest, keys, summary)


def check_rest_lesion(sub, rest_dir, seed_keys, summary_df=None):
    """When an active lesion exists alongside resting outputs, verify sub-<sub>_rest_lesion.json."""
    active = lesion_seg.active_lesion_mask(D, sub)
    if active is None:
        return
    path = require(Path(rest_dir) / f"sub-{sub}_rest_lesion.json")
    record = json.loads(path.read_text())
    if record.get("lesion_source") != active.source:
        raise ValueError(f"Resting lesion metadata source mismatch in {path}")
    if record.get("mask_sha256") != lesion_seg.sha256(active.path):
        raise ValueError(f"Resting lesion metadata mask_sha256 stale in {path}")
    seeds = record.get("seeds")
    if not isinstance(seeds, dict) or set(seeds) != set(seed_keys):
        raise ValueError(f"Resting lesion metadata seed inventory mismatch in {path}")
    gsr_excl = record.get("gsr_excluded_vertices")
    if (
        not isinstance(gsr_excl, dict)
        or set(gsr_excl) != {"L", "R"}
        or not all(isinstance(gsr_excl[h], int) and not isinstance(gsr_excl[h], bool) and gsr_excl[h] >= 0 for h in "LR")
    ):
        raise ValueError(f"Invalid gsr_excluded_vertices in {path}")
    if summary_df is not None:
        for col in ("lesion_overlap_pct", "lesion_flagged"):
            if col not in summary_df.columns:
                raise ValueError(f"Missing {col} column in resting summary for lesioned subject sub-{sub}")


def verify_viewer(sub, tasks):
    """Decode the offline payload and compare cortical values to the saved GIFTIs."""
    import base64
    import gzip

    prefix = f"sub-{sub}"
    surf_dir = D / "surface" / prefix
    page = require(surf_dir / f"{prefix}_desc-3d_viewer.html").read_text()
    meta = json.loads(page.split("const META = ", 1)[1].split(";\n", 1)[0])
    raw = gzip.decompress(
        base64.b64decode(
            page.split('id="payload" type="application/octet-stream">', 1)[1].split("<", 1)[0], validate=True
        )
    )

    def data(c):
        return np.frombuffer(raw, dtype=c["dtype"], count=c["length"], offset=c["offset"])

    no_data = meta.get("noData")
    if no_data != -32768:
        raise ValueError(f"Unexpected viewer noData sentinel: {no_data}")

    # Compare float maps against int16 quantized values stored in the compressed viewer payload.
    def compare(values, packed, cortical, factor):
        compare_packed(values, packed, cortical, factor, no_data=no_data)

    if meta["subject"] != sub or {t["title"] for t in meta["tasks"]} != {fl.TASKS[t]["title"] for t in tasks}:
        raise ValueError("Wrong participant or task set in viewer")

    cortex_by_hemi = {
        h: nib.load(fl.anat_file(sub, f"hemi-{h}_desc-cortex_mask.label.gii")).darrays[0].data > 0
        for h in "LR"
    }
    weak_thr = meta.get("weakSignal", 0.4)
    fallback_ratios = None

    active_lesion = lesion_seg.active_lesion_mask(D, sub)
    lesion_masks = None
    if active_lesion is not None:
        if meta.get("lesion") != {"source": active_lesion.source}:
            raise ValueError("Viewer lesion metadata differs from active lesion mask")
        lesion_masks = lesion_seg.surface_lesion(D, sub, {h: len(cortex_by_hemi[h]) for h in "LR"})
    elif "lesion" in meta:
        raise ValueError("Viewer includes lesion metadata without an active lesion mask")

    for h in "LR":
        flags = data(meta["hemis"][h]["weak"])
        cortex = cortex_by_hemi[h]
        if not np.array_equal((flags & 2) == 0, cortex):
            raise ValueError("Viewer medial wall differs from surface")

        # Bit 0: task weak BOLD signal
        bold_sig_path = surf_dir / f"{prefix}_hemi-{h}_desc-boldSignal.shape.gii"
        if bold_sig_path.exists():
            bold_sig = nib.load(bold_sig_path).darrays[0].data
            if not np.array_equal((flags & 1) > 0, (bold_sig < weak_thr) & cortex):
                raise ValueError("Task weak BOLD signal flags differ from saved signal ratios")
        else:
            refs = sorted(
                p for p in fl.FMRIPREP.glob(f"sub-{sub}/**/func/sub-{sub}_*space-T1w_boldref.nii.gz")
                if "_task-hcprest_" not in p.name
            )
            if refs:
                if fallback_ratios is None:
                    import surface_report as sr

                    fallback_ratios = sr.signal_ratios(
                        sub, {side: {"cortex": cortex_by_hemi[side]} for side in "LR"}
                    )
                if not np.array_equal((flags & 1) > 0, (fallback_ratios[h] < weak_thr) & cortex):
                    raise ValueError("Task weak BOLD signal flags differ from BOLD reference ratios")
            elif ((flags & 1) > 0).any():
                raise ValueError("Viewer has task weak BOLD signal flags without BOLD signal data")

        # Bit 3: segmented stroke lesion mask
        expected_lesion = (lesion_masks[h] & cortex) if lesion_masks is not None else np.zeros(len(cortex), bool)
        if not np.array_equal((flags & 8) > 0, expected_lesion):
            raise ValueError("Viewer lesion flags differ from surface lesion mask")

        for task in tasks:
            spec = fl.TASKS[task]
            item = next(t for t in meta["tasks"] if t["title"] == spec["title"])
            stem = f"{prefix}_task-{task}"
            first = fl.OUT / prefix
            counts = nib.load(first / "estimates" / f"{stem}_hemi-{h}_desc-runs.shape.gii").darrays[0].data
            if not np.array_equal(data(item["counts"][h]), counts) or item["runs"] != int(counts.max()):
                raise ValueError("Viewer coverage mismatch")
            pairs = fl.pairs(spec)
            if len(item["pairs"]) != len(pairs):
                raise ValueError("Viewer missing pair")
            versions = {"smoothed", "unsmoothed", "surface"}
            vol_folder = first / "temporal" / "volume" / task
            if (vol_folder / "runs.npz").is_file():  # the block GLS needs more of a run than the other maps
                with np.load(vol_folder / "runs.npz") as archive:
                    aff = archive["affine"] if "affine" in archive else nib.load(vol_folder / f"{pairs[0][2]}_stat-z.nii.gz").affine
                    img = nib.Nifti1Image(archive["mask"].astype("f4"), aff)
                    fraction = np.asarray(sf.sample(sub, img, h), float)
                    versions |= {"block", "blockVolume"}
                    if (len(archive["runs"]) if "runs" in archive else item["runs"]) > 1:
                        versions.add("runT")
            cov_path = surf_dir / f"{stem}_desc-coverage.npz"
            vol_cov = {}
            for v, suffix in (("smoothed", ""), ("unsmoothed", "_desc-unsmoothed")):
                inside = None
                if cov_path.is_file():
                    with np.load(cov_path) as cov_arc:
                        if v in cov_arc and f"{v}_affine" in cov_arc:
                            inside = nib.Nifti1Image(cov_arc[v].astype(np.float32), cov_arc[f"{v}_affine"])
                if inside is None:
                    first_vol = nib.load(first / f"{stem}_contrast-{pairs[0][2]}{suffix}_stat-z.nii.gz")
                    inside = nib.Nifti1Image((np.asarray(first_vol.dataobj) != 0).astype(np.float32), first_vol.affine)
                vol_cov[v] = np.asarray(sf.sample(sub, inside, h), dtype=np.float64)
            for (a, b, name, _), pair in zip(pairs, item["pairs"]):
                if (pair["a"], pair["b"]) != (a, b) or set(pair["versions"]) != versions:
                    raise ValueError("Invalid viewer pair or version")
                path = first / f"{stem}_contrast-{name}_hemi-{h}_{sg.SUFFIX}"
                compare(nib.load(path).darrays[0].data, data(pair["versions"]["surface"][h]), cortex, 100)
                for key, suffix in [("block", ""), ("runT", "_run-t")]:
                    if key in versions:
                        path = first / "temporal" / "surface" / task / f"{name}{suffix}_stat-z_hemi-{h}.shape.gii"
                        compare(nib.load(path).darrays[0].data, data(pair["versions"][key][h]), cortex, 100)
                for v, suffix in (("smoothed", ""), ("unsmoothed", "_desc-unsmoothed")):
                    vol_path = first / f"{stem}_contrast-{name}{suffix}_stat-z.nii.gz"
                    zz = np.asarray(sf.sample(sub, vol_path, h), dtype=np.float64)
                    projected = np.where(vol_cov[v] >= 0.5, zz / np.maximum(vol_cov[v], 0.5), np.nan)
                    compare(projected, data(pair["versions"][v][h]), cortex, 100)
                if "blockVolume" in versions:
                    zz = np.asarray(sf.sample(sub, vol_folder / f"{name}_stat-z.nii.gz", h), dtype=np.float64)
                    projected = np.where(fraction >= 0.5, zz / np.maximum(fraction, 0.5), np.nan)
                    compare(projected, data(pair["versions"]["blockVolume"][h]), cortex, 100)

        myelin_path = surf_dir / f"{prefix}_hemi-{h}_desc-myelin.shape.gii"
        if "myelin" in meta or myelin_path.exists():
            if "myelin" not in meta:
                raise ValueError(f"Viewer missing myelin map for {myelin_path}")
            require(myelin_path)
            compare_myelin(nib.load(myelin_path).darrays[0].data, data(meta["myelin"]["hemis"][h]))

        seeds = meta.get("rest", {}).get("seeds", [])
        if not (rs.OUT / prefix / f"{prefix}_rest_summary.tsv").exists():  # check_rest() knows if it should
            if seeds or ((flags & 4) > 0).any():
                raise ValueError("Viewer shows resting-state results that do not exist")
        else:
            if sorted(seed["key"] for seed in seeds) != sorted(estimated_seeds(sub)):
                raise ValueError("Viewer seeds are not the estimated resting-state seeds")
            signal = (
                nib.load(rs.OUT / prefix / f"{prefix}_hemi-{h}_desc-restSignal.shape.gii").darrays[0].data
            )
            if not np.array_equal((flags & 4) > 0, (signal < weak_thr) & cortex):
                raise ValueError("Rest signal flags differ from resting data")
            for seed in seeds:
                path = rs.OUT / prefix / f"{prefix}_seed-{seed['key']}_hemi-{h}_{rs.SUFFIX}"
                compare(nib.load(path).darrays[0].data, data(seed["hemis"][h]), cortex, 1000)
    print(f"Verified offline viewer against {len(tasks)} task families and both hemispheres")


# End-to-end integrity check of inputs, maps, summaries, viewer payload, rest outputs, and report links.
def verify(sub, fast, skip_qc=False, allow_known_fail=False):
    """Raise on anything missing or inconsistent. Return the scientific controls that failed."""
    prefix = f"sub-{sub}"
    out = D / "firstlevel" / prefix
    checks = val.OUT / prefix
    est = out / "estimates"
    recipe = prep.plan(sub)
    prep.check_manifest(sub, recipe, fast)
    prep.verify(sub, recipe, fast)
    raw = [prep.RAW / r for b in recipe["passes"] for r in b["bold"]]
    rawtasks = [b for b in raw if prep.entity(b, "task") != "hcprest"]
    rawrest = [b for b in raw if b not in rawtasks]
    if not skip_qc:
        for b in raw:
            require(D / "mriqc" / b.relative_to(prep.RAW).with_suffix("").with_suffix(".json"))
            require(D / "mriqc" / b.name.replace(".nii.gz", ".html"))
    require(checks / f"{prefix}_provenance.json")
    metadata = json.loads((checks / f"{prefix}_provenance.json").read_text())
    for name, sha in metadata["hashes"].items():
        path = CODE / name.removeprefix("code/") if name.startswith("code/") else prep.ROOT / name
        if prep.digest(require(path)) != sha:
            raise ValueError(f"Inputs changed since inventory: {name}")
    if metadata.get("participant_row_sha256") != participant_row(sub):
        raise ValueError(f"Inputs changed since inventory: the row of {prefix} in participants.tsv")
    tasks, summary = {}, []
    if rawtasks:
        tasks = check_runs(sub, rawtasks)
        summary = read_table(out / f"{prefix}_summary.tsv", columns=["task"])
        if set(tasks) != set(summary.task):
            raise ValueError("Task inventory mismatch")
    if not tasks and (fast or not rawrest):
        raise ValueError(f"{prefix} has no usable run to analyse")
    expected = set()
    for task, bolds in tasks.items():
        spec = fl.TASKS[task]
        visits = {val.session_of(b) or "unspecified" for b in bolds}
        if not fast:
            coverage = {}
            for h in "LR":
                counts = require(est / f"{prefix}_task-{task}_hemi-{h}_desc-runs.shape.gii")
                coverage[h] = nib.load(counts).darrays[0].data
                if coverage[h].min() < 0 or coverage[h].max() != len(bolds):
                    raise ValueError(f"Invalid run counts for {counts}")
        for contrast in fl.all_contrasts(spec):
            stem = f"{prefix}_task-{task}_contrast-{contrast}"
            for suffix in ["", "_desc-unsmoothed"]:
                p = require(out / f"{stem}{suffix}_stat-z.nii.gz")
                expected.add(p.name)
            if not fast:
                for h in "LR":
                    path = require(out / f"{stem}_hemi-{h}_{sg.SUFFIX}")
                    z = nib.load(path).darrays[0].data
                    cortex = (
                        nib.load(fl.anat_file(sub, f"hemi-{h}_desc-cortex_mask.label.gii")).darrays[0].data
                        > 0
                    )
                    if not np.array_equal(np.isfinite(z), coverage[h] > 0):
                        raise ValueError(f"Inconsistent coverage for {path}")
                    if np.isfinite(z[~cortex]).any() or not np.isfinite(z[cortex]).any():
                        raise ValueError(f"Invalid cortex mask in {path}")
            if contrast not in spec["contrasts"]:
                continue
            z = nib.load(out / f"{stem}_stat-z.nii.gz").get_fdata()
            row = summary[(summary.task == task) & (summary.contrast == contrast)]
            if (
                len(row) != 1
                or int(row.runs.iloc[0]) != len(bolds)
                or not np.isfinite(z).all()
                or int(row["nvox_z>3.1"].iloc[0]) != (z > fl.Z_THRESHOLD).sum()
                or abs(row.peak_z.iloc[0] - z.max()) > 0.0051
            ):
                raise ValueError(f"Summary inconsistent with {stem}")
            for label in fl.run_labels(bolds):
                for stat in ("effect_size", "effect_variance"):
                    require(est / f"{stem}_{label}_{stat}.nii.gz")
            if not fast:
                for h in "LR":
                    for b in bolds:
                        require(est / f"{b.name.split('_space-')[0]}_hemi-{h}_{contrast}.npz")
                    for ses in visits:
                        require(
                            est / f"{prefix}_{ses}_task-{task}_contrast-{contrast}_hemi-{h}_stat-z.shape.gii"
                        )
        # Shuffling blocks takes more of them than a usable run must have (validate.block_runs).
        shuffled = val.block_runs(sub, task)
        domains = [f"{nm}_volume" for nm in val.NULL_NOISE_MODELS] + ([] if fast else ["surface"]) if shuffled else []
        for domain in domains:
            tab = pd.read_csv(require(checks / f"{prefix}_task-{task}_{domain}_draws.tsv"), sep="\t")
            if list(tab.draw) != list(range(-1, val.N_PERMUTATIONS)) or not tab.fraction.between(0, 1).all():
                raise ValueError(f"Missing diagnostic draws for {task} {domain}")
    if tasks:
        temporal_checks.verify(sub, set(tasks), fast)
    for p in out.glob("*_stat-z.nii.gz"):
        if p.name not in expected and not re.search(r"_run-[^_]+_stat-z", p.name):
            raise ValueError(f"Stale volume {p}")
    controls = []
    for name, needed in (("validation", rawtasks), ("surface_calibration", tasks and not fast)):
        path = checks / f"{prefix}_{name}.tsv"
        if needed or path.is_file():
            try:
                check_validation_table(require(path), allow_known_fail=allow_known_fail)
            except ControlFailures as failures:  # reported below, once the outputs are known to be sound
                controls += failures.failed
    check_preprocessing_table(require(checks / f"{prefix}_preprocessing.tsv"), sub, recipe=recipe)
    # surface_report.py draws nothing for a participant without any maps.
    rendered = not fast and bool(tasks or (rawrest and estimated_seeds(sub)))
    if not fast:
        if rendered:
            verify_viewer(sub, tasks)
        else:
            print(f"NOTE: {prefix} has no maps, so there are no surface panels and no 3D viewer")
        if "production" in tasks:
            require(checks / f"{prefix}_block_visits.tsv")
            require(checks / f"{prefix}_spatial.tsv")
            require(checks / f"{prefix}_blocks.tsv")
        if rawrest:
            check_rest(sub, rawrest, tasks, rendered)
    report = require(D / "reports" / f"{prefix}.html")
    if tasks and 'id="temporal"' not in report.read_text():
        raise ValueError("Missing temporal diagnostic section")
    # Stroke lesion derivatives, only for subjects that have them.
    lesion = lesion_seg.verify_lesion_outputs(D, sub, fast, report)
    for p in links(report):
        # The page of all viewers exists once any participant has one.
        if fast or rendered or p.name != "viewer.html":
            require(p)
    print(
        f"Verified {sum(map(len, tasks.values()))} of {len(rawtasks)} task runs in the maps, {len(rawrest)} rest "
        f"acquisitions and {len(summary)} summary rows" + (f", {lesion['source']} lesion mask" if lesion else "")
    )
    for line in controls:
        print(f"CONTROL FAILED: {line}")
    return controls


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["record", "behavior", "verify"])
    ap.add_argument("sub")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--skip-qc", action="store_true")
    ap.add_argument("--allow-known-fail", action="store_true")
    args = ap.parse_args(argv)
    if args.action == "record":
        record(args.sub, args.fast)
    elif args.action == "behavior":
        behavior(args.sub)
    else:
        failed = verify(args.sub, args.fast, args.skip_qc, allow_known_fail=args.allow_known_fail)
        if failed:
            print("The outputs are complete and consistent, but these controls have to be reviewed.")
            return 3


if __name__ == "__main__":
    sys.exit(main())
