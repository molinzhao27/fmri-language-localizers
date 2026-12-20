"""Build a deterministic per-visit and per-protocol fMRIPrep plan and verify actual SDC.

Each pass sees a private BIDS input view containing one set of BOLDs, its linked
spin-echo EPIs and the first T1 session. Never rewrite the acquired dataset. An active stroke
lesion mask (derivatives/lesion, see lesion_seg.py) is added to the view as fMRIPrep's
*_label-lesion_roi.nii.gz, which masks the lesion out of the T1w-to-template registration cost.
"""

from collections import defaultdict
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import uuid

import lesion_seg

ROOT = Path(os.environ.get("PROJECT") or Path(__file__).resolve().parents[1])
RAW = ROOT / "rawdata"
DERIV = ROOT / "derivatives"


# SHA-256 hash of a file (decompressing gzipped NIfTIs on the fly)
def digest(path, compressed=False):
    sha = hashlib.sha256()
    with (gzip.open if compressed else open)(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def entity(path, key):
    m = re.search(rf"_{key}-([a-zA-Z0-9]+)_", path.name)
    return m[1] if m else None


def many(x):
    return x if isinstance(x, list) else [x] if x else []


def _bids_entities(stem):
    """Return (entities_dict, suffix) for a BIDS filename stem, or (None, stem) if malformed."""
    parts = stem.split("_")
    suffix = parts[-1]
    entities = {}
    for part in parts[:-1]:
        if "-" not in part:
            return None, suffix
        k, v = part.split("-", 1)
        entities[k] = v
    return entities, suffix


def metadata(image, bids_root=None):
    """Resolve BIDS JSON metadata for `image` via inheritance from `bids_root` (default RAW)."""
    image = Path(image)
    root = Path(RAW if bids_root is None else bids_root)
    stem = image.name
    for ext in (".nii.gz", ".nii"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    target_entities, target_suffix = _bids_entities(stem)
    if target_entities is None:
        target_entities = {}
    try:
        rel_parent = image.parent.resolve().relative_to(root.resolve())
        dirs = [root]
        cur = root
        for part in rel_parent.parts:
            cur = cur / part
            dirs.append(cur)
    except ValueError:
        dirs = [image.parent]
    merged = {}
    found = False
    for directory in dirs:
        if not directory.is_dir():
            continue
        matches = []
        for cand in sorted(directory.glob(f"*{target_suffix}.json")):
            c_entities, c_suffix = _bids_entities(cand.stem)
            if c_entities is None or c_suffix != target_suffix:
                continue
            if all(target_entities.get(k) == v for k, v in c_entities.items()):
                matches.append((len(c_entities), cand.name, cand))
        for _, _, cand in sorted(matches):
            merged.update(json.loads(cand.read_text()))
            found = True
    if not found:
        raise FileNotFoundError(image.with_name(stem + ".json"))
    return merged


# Group a subject's BOLD runs into separate fMRIPrep passes by protocol, session, and fieldmaps
def plan(sub):
    subject = RAW / f"sub-{sub}"
    anat = sorted(subject.glob("**/anat/*_T1w.nii.gz"))
    if not anat:
        raise ValueError("No structural reference")
    warnings = []
    # Reject stray uncompressed .nii files unless they match an existing .nii.gz byte for byte
    for p in subject.rglob("*.nii"):
        gz = p.with_suffix(".nii.gz")
        if not gz.exists() or digest(p) != digest(gz, True):
            raise ValueError(f"Uncompressed input is unique or conflicting: {p}")
        warnings.append(f"Verified duplicate, using compressed copy of {p.name}")
    # Flag fieldmaps with impossible SliceTiming (>= TR) so build_view can strip that tag
    maps = {m: metadata(m) for m in subject.glob("**/fmap/*_epi.nii.gz")}
    for m, info in maps.items():
        if max(info.get("SliceTiming") or [0]) >= info.get("RepetitionTime", float("inf")):
            warnings.append(f"{m.name}: implausible fieldmap SliceTiming, SliceTiming tag stripped in processing view")
    # Match each BOLD run to its same-session reversed-PE fieldmaps and group runs into passes
    groups = defaultdict(list)
    for b in sorted(subject.glob("**/func/*_bold.nii.gz")):
        session, task = entity(b, "ses"), entity(b, "task")
        info = metadata(b)
        targets = {str(b.relative_to(subject)), "bids::" + str(b.relative_to(RAW))}
        sources = set(many(info.get("B0FieldSource")))
        linked = tuple(
            sorted(
                m
                for m, d in maps.items()
                if entity(m, "ses") == session
                and (
                    targets.intersection(many(d.get("IntendedFor")))
                    or sources.intersection(many(d.get("B0FieldIdentifier")))
                )
            )
        )
        if sources and not sources.issubset(
            {i for m in linked for i in many(maps[m].get("B0FieldIdentifier"))}
        ):
            raise ValueError(f"Missing B0 source for {b}")
        if linked:
            axis = info["PhaseEncodingDirection"].rstrip("-")
            if {maps[m]["PhaseEncodingDirection"] for m in linked} != {axis, axis + "-"}:
                raise ValueError(f"Linked fieldmaps do not form a reversed pair for {b.name}")
        if task != "hcprest" and not b.with_name(b.name.replace("_bold.nii.gz", "_events.tsv")).exists():
            raise ValueError(f"Missing events for {b.name}")
        groups[(task == "hcprest", session or "", linked)].append(b)
    if not groups:
        raise ValueError("No BOLDs")
    passes = []
    for i, ((rest, ses, linked), images) in enumerate(sorted(groups.items())):
        name = ("hcprest" if rest else "tasks") + ("_ses-" + ses if ses else "")
        passes.append(
            dict(
                key=f"{i:02d}_{name}",
                session=ses,
                rest=rest,
                correction="PEPOLAR" if linked else "SyN",
                anatomy=str(anat[0].parent.relative_to(RAW)),
                fieldmaps=[str(m.relative_to(RAW)) for m in linked],
                bold=[str(b.relative_to(RAW)) for b in images],
            )
        )
    recipe = dict(subject=sub, warnings=warnings, passes=passes)
    lesion = lesion_seg.active_lesion_mask(DERIV, sub)
    if lesion is not None:
        recipe.update(lesion_mask=str(lesion.path.relative_to(ROOT)) if ROOT in lesion.path.parents
                      else str(lesion.path), lesion_source=lesion.source)
    return recipe


def lesion_roi(batch):
    """(active lesion mask, reference T1w, ROI filename in view) for the pass's T1w, or None.

    fMRIPrep reads <T1w entities>_label-lesion_roi.nii.gz and requires it on that exact T1w's grid.
    """
    sub = Path(batch["anatomy"]).parts[0].removeprefix("sub-")
    lesion = lesion_seg.active_lesion_mask(DERIV, sub)
    if lesion is None:
        return None
    t1w = sorted((RAW / batch["anatomy"]).glob("*_T1w.nii.gz"))[0]
    metrics_file = lesion_seg.metrics_path(DERIV, sub, lesion.source)
    if not metrics_file.is_file():
        raise ValueError(
            f"Missing validated metrics for active {lesion.source} lesion mask ({metrics_file.name}); "
            f"run `lesion_seg.py metrics {sub}` first."
        )
    meta = json.loads(metrics_file.read_text())
    actual_sha = lesion_seg.sha256(lesion.path)
    if meta.get("mask_sha256") != actual_sha:
        raise ValueError(
            f"Stale metrics for active {lesion.source} lesion mask ({metrics_file.name} records "
            f"{meta.get('mask_sha256')}, on disk {actual_sha}); run `lesion_seg.py metrics {sub}` first."
        )
    if meta.get("input_t1w"):
        recorded = Path(meta["input_t1w"]).name
        if recorded != t1w.name:
            raise ValueError(f"Lesion mask was segmented from {recorded}, not the reference {t1w.name}")
    if meta.get("input_t1w_sha256") and lesion_seg.sha256(t1w) != meta["input_t1w_sha256"]:
        raise ValueError(f"Reference T1w {t1w.name} changed since lesion segmentation (SHA-256 mismatch)")
    if not lesion_seg.grids_match_header(lesion.path, t1w):
        raise ValueError(f"Lesion mask {lesion.path.name} grid/affine differs from {t1w.name}")
    return lesion, t1w, t1w.name.removesuffix("_T1w.nii.gz") + "_label-lesion_roi.nii.gz"


def _stage_file_atomic(src, dest):
    """Install src at dest atomically without ever truncating a hard-linked source file."""
    src, dest = Path(src), Path(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists() and not dest.is_symlink() and src.samefile(dest):
        return
    tmp = dest.with_name(f".{dest.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    try:
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copyfile(src, tmp)
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


# Build a temporary BIDS view for one pass using hard links into rawdata
def build_view(batch, folder):
    bids = folder / "bids"
    if bids.exists():
        # This directory is generated exclusively by this script. Never clean a user's input tree.
        if not (folder / ".generated").exists() or bids.is_symlink():
            raise ValueError(f"Unmanaged BIDS folder: {bids}")
        shutil.rmtree(bids)
    bids.mkdir(parents=True)
    (folder / ".generated").touch()
    roi = lesion_roi(batch)
    files = [p for p in RAW.iterdir() if p.name.endswith(".json")]
    sub_dir = RAW / Path(batch["anatomy"]).parts[0]
    files.extend(p for p in sorted(sub_dir.glob("*.json")) if p.is_file() and not p.name.endswith("_roi.json"))
    if batch["session"]:
        ses_dir = sub_dir / f"ses-{batch['session']}"
        if ses_dir.is_dir():
            files.extend(p for p in sorted(ses_dir.glob("*.json")) if p.is_file() and not p.name.endswith("_roi.json"))
    anat_dir = RAW / batch["anatomy"]
    for p in sorted(anat_dir.glob("*")):
        if roi is not None:
            # Exclude pre-existing raw *_roi.* files so we never overwrite rawdata via hard links
            # or leave multiple competing ROI masks in the generated BIDS view.
            if p.name.endswith(("_roi.nii.gz", "_roi.nii", "_roi.json")):
                continue
            # Stage only the segmented T1w (and its JSON) so sMRIPrep does not merge multiple T1ws
            # onto a different grid than the lesion cost-function mask.
            _, ref_t1w, _ = roi
            ref_stem = ref_t1w.name.removesuffix(".nii.gz")
            if p.name.endswith(("_T1w.nii.gz", "_T1w.json")) and not p.name.startswith(ref_stem + "."):
                continue
        files.append(p)
    for rel in batch["bold"] + batch["fieldmaps"]:
        image = RAW / rel
        files += [image, image.with_suffix("").with_suffix(".json")]
        if "_bold." in image.name:
            stem = image.name.split("_bold.")[0]
            files.extend(image.parent.glob(stem + "_events.*"))
            files.extend(image.parent.glob(stem + "_sbref.*"))
    for src in files:
        if not src.is_file() or src.name.startswith(".") or src.suffix == ".nii":
            continue
        dest = bids / src.relative_to(RAW)
        dest.parent.mkdir(exist_ok=True, parents=True)
        # Strip impossible slice times in the temporary BIDS view without touching rawdata
        if src.parent.name == "fmap" and src.suffix == ".json":
            info = json.loads(src.read_text())
            epi = src.with_name(src.stem + ".nii.gz")
            resolved_tr = (
                metadata(epi).get("RepetitionTime", float("inf"))
                if epi.is_file()
                else info.get("RepetitionTime", float("inf"))
            )
            if max(info.get("SliceTiming") or [0]) >= resolved_tr:
                info.pop("SliceTiming")
            dest.write_text(json.dumps(info, indent=2))
        elif not dest.exists():
            _stage_file_atomic(src, dest)
    record = folder / "lesion.json"
    if roi is None:
        record.unlink(missing_ok=True)
    else:
        lesion, ref_t1w, name = roi
        dest = bids / batch["anatomy"] / name
        _stage_file_atomic(lesion.path, dest)
        record.write_text(json.dumps({"lesion_mask": str(lesion.path), "lesion_source": lesion.source,
                                      "mask_sha256": lesion_seg.sha256(lesion.path),
                                      "input_t1w": str(ref_t1w),
                                      "input_t1w_sha256": lesion_seg.sha256(ref_t1w),
                                      "roi": str(dest.relative_to(bids))}, indent=2))
    return bids


def lesion_registration_path(sub):
    return DERIV / "fmriprep" / f"sub-{sub}" / ".lesion_registration.json"


# Check that every expected preprocessed file exists and fMRIPrep applied the planned SDC method
def verify(sub, recipe, fast=False):
    main = DERIV / "fmriprep" / f"sub-{sub}"
    expected = set()
    for batch in recipe["passes"]:
        if fast and batch["rest"]:
            continue
        for rel in batch["bold"]:
            stem = Path(rel).name.split("_bold.")[0]
            group = "fmriprep_hcprest" if batch["rest"] else "fmriprep"
            func = DERIV / group / Path(rel).parent
            if not batch["rest"]:
                expected.add(stem)
            names = ["_desc-confounds_timeseries.tsv", "_desc-confounds_timeseries.json"]
            if not batch["rest"]:
                names += [
                    "_space-T1w_desc-preproc_bold.nii.gz",
                    "_space-T1w_desc-brain_mask.nii.gz",
                    "_space-T1w_desc-preproc_bold.json",
                    "_space-T1w_boldref.nii.gz",
                ]
            if not fast:
                names.extend(f"_hemi-{h}_space-fsnative_bold.func.gii" for h in "LR")
            for suffix in names:
                path = func / (stem + suffix)
                if not path.is_file() or not path.stat().st_size:
                    raise FileNotFoundError(path)
            summary = (main / "figures" / (stem + "_desc-summary_bold.html")).read_text()
            if not re.search("Susceptibility distortion correction: [^<]*" + batch["correction"], summary):
                raise ValueError(f"Unconfirmed {batch['correction']} correction for {stem}")
    actual = {
        p.name.split("_space-")[0]
        for p in main.glob("**/func/*_space-T1w_desc-preproc_bold.nii.gz")
        if "_task-hcprest_" not in p.name
    }
    if actual != expected:
        raise ValueError(f"Task run set differs from raw BIDS: {actual ^ expected}")
    active = lesion_seg.active_lesion_mask(DERIV, sub)
    prov_file = lesion_registration_path(sub)
    if active is not None:
        if not prov_file.is_file():
            raise ValueError(
                f"Active lesion mask exists for sub-{sub}, but fMRIPrep outputs lack lesion registration "
                "provenance (previously run without a lesion mask?); rerun without --reuse-preproc."
            )
        prov = json.loads(prov_file.read_text())
        if not prov.get("completed") or prov.get("mask_sha256") != lesion_seg.sha256(active.path):
            raise ValueError(
                f"fMRIPrep registration for sub-{sub} used a different lesion mask "
                f"({prov.get('mask_sha256')}) than the active {active.source} mask; rerun without --reuse-preproc."
            )
    elif prov_file.is_file():
        prov = json.loads(prov_file.read_text())
        if prov.get("mask_sha256") is not None:
            raise ValueError(
                f"fMRIPrep registration for sub-{sub} used a lesion mask ({prov.get('mask_sha256')}), "
                "but no active lesion mask exists now; rerun without --reuse-preproc."
            )


def anatomy_view(primary, subject, folder):
    """Expose only the anatomical reference to later passes, even during a rerun."""
    base = folder / "reference"
    if base.exists():
        if base.is_symlink() or not (base / ".generated").is_file():
            raise ValueError(f"Unmanaged reference folder {base}")
        shutil.rmtree(base)
    base.mkdir(parents=True)
    (base / ".generated").touch()
    _stage_file_atomic(primary / "dataset_description.json", base / "dataset_description.json")
    files = list((primary / f"sub-{subject}").glob("**/anat/*"))
    if not any(p.name.endswith("_desc-preproc_T1w.nii.gz") for p in files):
        raise FileNotFoundError(f"No anatomical reference for {subject}")
    for path in files:
        if path.is_file():
            _stage_file_atomic(path, base / path.relative_to(primary))
    return base


# Run each fMRIPrep pass in order, reusing pass 0's anatomy and FreeSurfer surfaces
def run(args, recipe):
    sub = args.subject
    root = ROOT / "work" / "passes" / f"sub-{sub}"
    primary = DERIV / "fmriprep"
    fs_subjects_dir = primary / "sourcedata" / "freesurfer"
    if not args.fast:
        fs_subjects_dir.mkdir(parents=True, exist_ok=True)
    ran_anatomy = False
    for i, batch in enumerate(recipe["passes"]):
        rest = batch["rest"]
        if args.fast and rest:
            continue
        first_pass = not ran_anatomy
        folder = root / batch["key"]
        bids = build_view(batch, folder)
        out = (
            DERIV / "fmriprep_hcprest"
            if rest
            else primary
            if first_pass
            else DERIV / "fmriprep_passes" / batch["key"]
        )
        spaces = (
            ["fsnative"]
            if rest
            else ["T1w", "MNI152NLin2009cAsym:res-2"] + ([] if args.fast else ["fsnative"])
        )
        cmd = args.command + [
            str(bids),
            str(out),
            "participant",
            "--participant-label",
            sub,
            "--fs-license-file",
            args.license,
            "--output-spaces",
            *spaces,
            "--nprocs",
            str(min(args.threads, 3) if rest else args.threads),
            "--omp-nthreads",
            str(min(args.omp, 2) if rest else args.omp),
            "--mem-mb",
            str(min(args.mem, 7500) if rest else args.mem),
            "-w",
            str(folder / "work"),
            "--notrack",
            "--stop-on-first-crash",
            "--skip-bids-validation",
        ]
        if args.fast:
            cmd += ["--fs-no-reconall"]
        else:
            # Always keep FreeSurfer outputs under primary even when pass 0 is rest-only.
            cmd += ["--fs-subjects-dir", str(fs_subjects_dir)]
        if batch["correction"] == "SyN":
            cmd += ["--use-syn-sdc", "warn", "--ignore", "fieldmaps"]
        # Later passes reuse T1w preprocessing and FreeSurfer surfaces from the first executed pass
        if ran_anatomy:
            reference = anatomy_view(primary, sub, folder)
            cmd += ["--derivatives", f"fmriprep={reference}"]
        if rest:
            cmd += ["--low-mem"]
        print(shlex.join(cmd), flush=True)
        (folder / "command.json").write_text(json.dumps(cmd))
        log = folder / "pass.log"
        with log.open("w") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
        if "fMRIPrep finished successfully" not in log.read_text(errors="replace"):
            raise RuntimeError(f"Missing finish marker in {log}")
        if first_pass:
            pass_lesion = folder / "lesion.json"
            prov = (json.loads(pass_lesion.read_text()) if pass_lesion.is_file()
                    else {"lesion_mask": None, "lesion_source": None, "mask_sha256": None})
            prov["completed"] = True
            prov_path = lesion_registration_path(sub)
            prov_path.parent.mkdir(parents=True, exist_ok=True)
            prov_path.write_text(json.dumps(prov, indent=2))
            ran_anatomy = True
        # Hard-link outputs and figures from secondary passes (and rest-only pass 0 anatomy) into derivatives/fmriprep
        if out != primary:
            if first_pass:
                ds_desc = out / "dataset_description.json"
                primary_desc = primary / "dataset_description.json"
                if ds_desc.is_file() and not primary_desc.exists():
                    _stage_file_atomic(ds_desc, primary_desc)
            src = out / f"sub-{sub}"
            for p in src.rglob("*"):
                if p.is_file() and (
                    p.parent.name == "figures"
                    or (not rest and p.parent.name == "func")
                    or (first_pass and p.parent.name == "anat")
                ):
                    _stage_file_atomic(p, primary / p.relative_to(out))
            tag = (
                "hcprest"
                if rest and sum(p["rest"] for p in recipe["passes"]) == 1
                else batch["key"].split("tasks_", 1)[-1]
            )
            if sum(p["session"] == batch["session"] and p["rest"] == rest for p in recipe["passes"]) > 1:
                tag = batch["key"]
            _stage_file_atomic(out / f"sub-{sub}.html", primary / f"sub-{sub}_{tag}.html")
    verify(sub, recipe, args.fast)
    print("fMRIPrep finished successfully and SDC was verified", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "run", "verify"])
    parser.add_argument("subject")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument(
        "--license",
        default=os.environ.get("FS_LICENSE") or str(Path.home() / ".freesurfer" / "license.txt"),
    )
    parser.add_argument("--threads", type=int, default=int(os.environ.get("TOTAL_THREADS", "16")))
    parser.add_argument("--mem", type=int, default=int(os.environ.get("TOTAL_MEM_MB", "28000")))
    parser.add_argument("--omp", type=int, default=None)
    args, cmd = parser.parse_known_args(argv)
    args.subject = args.subject.removeprefix("sub-")
    if args.threads < 1:
        parser.error("--threads must be >= 1")
    if args.mem < 1:
        parser.error("--mem must be >= 1")
    if args.omp is None:
        args.omp = min(args.threads, 4)
    elif args.omp < 1:
        parser.error("--omp must be >= 1")
    args.command = cmd[1:] if cmd[:1] == ["--"] else cmd
    if args.action == "run":
        if not args.command:
            args.command = ["fmriprep"]
        if not args.license:
            parser.error("--license is required for 'run'")
    recipe = plan(args.subject)
    if args.action == "run":
        logs_dir = ROOT / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        (logs_dir / f"sub-{args.subject}_passes.json").write_text(json.dumps(recipe, indent=2))
        run(args, recipe)
    elif args.action == "verify":
        verify(args.subject, recipe, args.fast)
    else:
        print(json.dumps(recipe, indent=2))


if __name__ == "__main__":
    main()
