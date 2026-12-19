"""Fail closed on missing runs, inconsistent models, stale maps and broken report links."""

import argparse
import json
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
import preprocess as prep
import resting_state as rs
import surface_glm as sg
import validate as val
import temporal_checks
import surface_figures as sf
from package_reports import links
from shift_events import n_volumes

D = prep.DERIV


def require(p):
    if not p.is_file() or not p.stat().st_size:
        raise FileNotFoundError(p)
    return p


def behavior(sub):
    """Report logged responses separately from scoring and the physical nuisance events."""
    rows = []
    for task, spec in fl.TASKS.items():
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
                hit = pd.to_numeric(t.response.astype(str).str.rstrip("!"), errors="coerce") == 1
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
        preprocessing_versions={
            g: processing_version(D / g / "dataset_description.json")
            for g in ("fmriprep", "fmriprep_hcprest")
            if (D / g).is_dir()
        },
    )
    files = list((prep.ROOT / "code").glob("*.py")) + list((prep.ROOT / "code").glob("*.sh"))
    files += list((prep.RAW / f"sub-{sub}").glob("**/*_events.*"))
    files += list((prep.RAW / f"sub-{sub}").glob("*_sessions.tsv"))
    files += list(prep.RAW.glob("participants.tsv"))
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
        hashes={
            str(p.relative_to(prep.ROOT)): prep.digest(p) for p in sorted(files) if not p.name.startswith(".")
        },
    )
    (out / f"sub-{sub}_provenance.json").write_text(json.dumps(recipe, indent=2))


def verify_viewer(sub, tasks):
    """Decode the offline payload and compare cortical values to the saved GIFTIs."""
    import base64
    import gzip

    prefix = f"sub-{sub}"
    folder = D / "surface" / prefix
    page = require(folder / f"{prefix}_desc-3d_viewer.html").read_text()
    meta = json.loads(page.split("const META = ", 1)[1].split(";\n", 1)[0])
    raw = gzip.decompress(
        base64.b64decode(
            page.split('id="payload" type="application/octet-stream">', 1)[1].split("<", 1)[0], validate=True
        )
    )

    def data(c):
        return np.frombuffer(raw, dtype=c["dtype"], count=c["length"], offset=c["offset"])

    # Compare float maps against int16 quantized values stored in the compressed viewer payload.
    def compare(values, packed, cortical, factor):
        expected = np.where(
            np.isfinite(values),
            np.rint(np.clip(values.astype(float) * factor, -32700, 32700)),
            meta["noData"],
        )
        if not np.allclose(expected[cortical], packed[cortical], atol=1, rtol=0):
            raise ValueError("Viewer values differ from saved data")

    if meta["subject"] != sub or {t["title"] for t in meta["tasks"]} != {fl.TASKS[t]["title"] for t in tasks}:
        raise ValueError("Wrong participant or task set in viewer")
    for h in "LR":
        flags = data(meta["hemis"][h]["weak"])
        cortex = nib.load(fl.anat_file(sub, f"hemi-{h}_desc-cortex_mask.label.gii")).darrays[0].data > 0
        if not np.array_equal((flags & 2) == 0, cortex):
            raise ValueError("Viewer medial wall differs from surface")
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
            versions={"smoothed","unsmoothed","surface","block","blockVolume"}
            if item["runs"]>1:
                versions.add("runT")
            folder=first/"temporal"/"volume"/task
            with np.load(folder/"runs.npz") as archive:
                img=nib.Nifti1Image(archive["mask"].astype("f4"),archive["affine"])
                fraction=np.asarray(sf.sample(sub,img,h),float)
            for (a, b, name, _), pair in zip(pairs, item["pairs"]):
                if (pair["a"], pair["b"]) != (a, b) or set(pair["versions"]) != versions:
                    raise ValueError("Invalid viewer pair or version")
                path = first / f"{stem}_contrast-{name}_hemi-{h}_{sg.SUFFIX}"
                compare(nib.load(path).darrays[0].data, data(pair["versions"]["surface"][h]), cortex, 100)
                for key,suffix in [("block",""),("runT","_run-t")]:
                    if key in versions:
                        path=first/"temporal"/"surface"/task/f"{name}{suffix}_stat-z_hemi-{h}.shape.gii"
                        compare(nib.load(path).darrays[0].data,data(pair["versions"][key][h]),cortex,100)
                zz=sf.sample(sub,folder/f"{name}_stat-z.nii.gz",h)
                projected=np.where(fraction>=.5,zz/np.maximum(fraction,.5),np.nan)
                compare(projected,data(pair["versions"]["blockVolume"][h]),cortex,100)
        if (rs.OUT / prefix / f"{prefix}_rest_runs.tsv").exists():
            signal = (
                nib.load(rs.OUT / prefix / f"{prefix}_hemi-{h}_desc-restSignal.shape.gii").darrays[0].data
            )
            if not np.array_equal((flags & 4) > 0, (signal < 0.4) & cortex):
                raise ValueError("Rest signal flags differ from resting data")
            if {seed["key"] for seed in meta["rest"]["seeds"]} != {row[0] for row in rs.seeds_for(sub)}:
                raise ValueError("Viewer seed list mismatch")
            for seed in meta["rest"]["seeds"]:
                path = rs.OUT / prefix / f"{prefix}_seed-{seed['key']}_hemi-{h}_{rs.SUFFIX}"
                compare(nib.load(path).darrays[0].data, data(seed["hemis"][h]), cortex, 1000)
    print(f"Verified offline viewer against {len(tasks)} task families and both hemispheres")


# End-to-end integrity check of inputs, maps, summaries, viewer payload, rest outputs, and report links.
def verify(sub, fast, skip_qc=False):
    prefix = f"sub-{sub}"
    out = D / "firstlevel" / prefix
    checks = val.OUT / prefix
    surf = D / "surface" / prefix
    est = out / "estimates"
    recipe = prep.plan(sub)
    prep.verify(sub, recipe, fast)
    raw = [prep.RAW / r for b in recipe["passes"] for r in b["bold"]]
    rawtasks = [b for b in raw if prep.entity(b, "task") != "hcprest"]
    if not skip_qc:
        for b in raw:
            require(D / "mriqc" / b.relative_to(prep.RAW).with_suffix("").with_suffix(".json"))
            require(D / "mriqc" / b.name.replace(".nii.gz", ".html"))
    require(checks / f"{prefix}_provenance.json")
    metadata = json.loads((checks / f"{prefix}_provenance.json").read_text())
    for name, sha in metadata["hashes"].items():
        if prep.digest(require(prep.ROOT / name)) != sha:
            raise ValueError(f"Inputs changed since inventory: {name}")
    summary = pd.read_csv(require(out / f"{prefix}_summary.tsv"), sep="\t")
    runqc = pd.read_csv(require(out / f"{prefix}_run_qc.tsv"), sep="\t")
    if set(runqc.run) != {b.name.split("_bold.")[0] for b in rawtasks} or len(runqc) != len(rawtasks):
        raise ValueError("Not all task runs were analyzed")
    tasks = {prep.entity(b, "task") for b in rawtasks}
    if tasks != set(summary.task):
        raise ValueError("Task inventory mismatch")
    expected = set()
    for task in tasks:
        spec = fl.TASKS[task]
        bolds = fl.runs_for(sub, task)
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
        domains = [f"{nm}_volume" for nm in val.NULL_NOISE_MODELS] + ([] if fast else ["surface"])
        for domain in domains:
            tab = pd.read_csv(require(checks / f"{prefix}_task-{task}_{domain}_draws.tsv"), sep="\t")
            if list(tab.draw) != list(range(-1, val.N_PERMUTATIONS)) or not tab.fraction.between(0, 1).all():
                raise ValueError(f"Missing diagnostic draws for {task} {domain}")
    temporal_checks.verify(sub,tasks,fast)
    for p in out.glob("*_stat-z.nii.gz"):
        if p.name not in expected and not re.search(r"_run-[^_]+_stat-z", p.name):
            raise ValueError(f"Stale volume {p}")
    require(checks / f"{prefix}_validation.tsv")
    require(checks / f"{prefix}_preprocessing.tsv")
    require(checks / f"{prefix}_provenance.json")
    if not fast:
        require(checks / f"{prefix}_surface_calibration.tsv")
        verify_viewer(sub, tasks)
        if "production" in tasks:
            require(checks / f"{prefix}_block_visits.tsv")
            require(checks / f"{prefix}_spatial.tsv")
            require(checks / f"{prefix}_blocks.tsv")
        if len(raw) > len(rawtasks):
            rest = rs.OUT / prefix
            runs = pd.read_csv(require(rest / f"{prefix}_rest_runs.tsv"), sep="\t")
            if set(runs.run) != {
                b.name.split("_bold.")[0] for b in raw if prep.entity(b, "task") == "hcprest"
            }:
                raise ValueError("Resting runs incomplete")
            if "status" in runs:
                if not runs.status.isin(["used", "skipped"]).all() or not (runs.status == "used").any():
                    raise ValueError("Invalid resting run status or no usable runs")
                runs = runs[runs.status == "used"]
            keys = {seed[0] for seed in rs.seeds_for(sub)}
            pairs = {(run, key) for run in runs.run for key in keys}
            for suffix in ("gsr_sensitivity", "seed_coverage"):
                data = pd.read_csv(require(rest / f"{prefix}_{suffix}.tsv"), sep="\t")
                if len(data) != len(pairs) or set(zip(data.run, data.seed)) != pairs:
                    raise ValueError(f"Missing or duplicate seed/run in {suffix}")
            summary_seeds = pd.read_csv(require(rest / f"{prefix}_rest_summary.tsv"), sep="\t")
            if len(summary_seeds) != len(keys) or set(summary_seeds.seed) != keys:
                raise ValueError("Resting summary seed inventory mismatch")
            with np.load(require(rest / f"{prefix}_seed_masks.npz")) as masks:
                if set(masks.files) != keys | {"area_L", "area_R"}:
                    raise ValueError("Seed mask inventory mismatch")
                for row in data.itertuples():
                    mask = masks[row.seed]
                    if (mask.dtype != bool or mask.shape != masks[f"area_{row.hemi}"].shape
                            or mask.sum() != row.vertices or not 5 <= row.valid <= row.vertices
                            or not 0 <= row.weak <= row.vertices):
                        raise ValueError(f"Invalid seed coverage for {row.seed} in {row.run}")
            for h in "LR":
                require(rest / f"{prefix}_hemi-{h}_desc-restSignal.shape.gii")
                for key, *_ in rs.seeds_for(sub):
                    require(rest / f"{prefix}_seed-{key}_hemi-{h}_{rs.SUFFIX}")
                    require(surf / f"{prefix}_seed-{key}_surface.png")
    report = require(D / "reports" / f"{prefix}.html")
    if 'id="temporal"' not in report.read_text():
        raise ValueError("Missing temporal diagnostic section")
    # Stroke lesion derivatives, only for subjects that have them.
    lesion = lesion_seg.verify_lesion_outputs(D, sub, fast, report)
    for p in links(report):
        require(p)
    print(
        f"Verified {len(rawtasks)} task runs, {len(raw) - len(rawtasks)} rest acquisitions and {len(summary)} summary rows"
        + (f", {lesion['source']} lesion mask" if lesion else "")
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["record", "behavior", "verify"])
    ap.add_argument("sub")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--skip-qc", action="store_true")
    args = ap.parse_args()
    if args.action == "record":
        record(args.sub, args.fast)
    elif args.action == "behavior":
        behavior(args.sub)
    else:
        verify(args.sub, args.fast, args.skip_qc)
