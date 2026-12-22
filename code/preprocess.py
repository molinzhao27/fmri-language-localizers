"""Build a deterministic per-visit and per-protocol fMRIPrep plan and verify actual SDC.

Each pass sees a private BIDS input view containing one set of BOLDs, its linked
spin-echo EPIs and the first T1 session. Never rewrite the acquired dataset. An active stroke
lesion mask (derivatives/lesion, see lesion_seg.py) is added to the view as fMRIPrep's
*_label-lesion_roi.nii.gz, which masks the lesion out of the T1w-to-template registration cost.

A run replaces all of the subject's earlier fMRIPrep outputs or none of them, and ends by recording what
it was made from (MANIFEST). Only outputs that match this record may be reused.
"""

from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import argparse
import fcntl
import gzip
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid

import lesion_seg

ROOT = Path(os.environ.get("PROJECT") or Path(__file__).resolve().parents[1])
RAW = ROOT / "rawdata"
DERIV = ROOT / "derivatives"
FREESURFER = "fmriprep/sourcedata/freesurfer"  # in derivatives, shared by all passes
MANIFEST = ".preprocessing_manifest.json"  # in derivatives/fmriprep/sub-X


# SHA-256 hash of a file (decompressing gzipped NIfTIs on the fly)
def digest(path, compressed=False, kind="sha256"):
    sha = hashlib.new(kind)
    with (gzip.open if compressed else open)(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def read_record(path):
    """The JSON record in `path`, or None if there is none or a crash left it empty or cut off."""
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except ValueError:
        print(f"NOTE: {path} is empty or damaged and counts as missing", flush=True)
        return None


def write_record(path, record):
    """Replace `path` in one step, so that even a power cut leaves the old or the new record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as f:
        json.dump(record, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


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


def sidecars(image, bids_root=None):
    """JSON files that apply to `image` by BIDS inheritance from `bids_root` (default RAW), most general first."""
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
    found = []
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
        found.extend(cand for _, _, cand in sorted(matches))
    return found


def metadata(image, bids_root=None):
    """Resolve the BIDS JSON metadata of `image`, where the most specific file wins."""
    found = sidecars(image, bids_root)
    if not found:
        raise FileNotFoundError(Path(image).with_suffix("").with_suffix(".json"))
    merged = {}
    for path in found:
        merged.update(json.loads(path.read_text()))
    return merged


def bad_slice_timing(info):
    """A slice time at or beyond the TR cannot be right."""
    return max(info.get("SliceTiming") or [0]) >= info.get("RepetitionTime", float("inf"))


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
        if bad_slice_timing(info):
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


def selected(recipe, fast):
    """The passes that this kind of run needs: --fast leaves out resting-state scans."""
    passes = [b for b in recipe["passes"] if not (fast and b["rest"])]
    if not passes:
        raise ValueError(f"sub-{recipe['subject']} has only resting-state scans, which --fast skips. Run it without --fast.")
    return passes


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
    meta = read_record(metrics_file) or {}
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
        if p.name.endswith(".nii.gz"):
            files += sidecars(p)
    impossible = set()
    for rel in batch["bold"] + batch["fieldmaps"]:
        image = RAW / rel
        files += [image, *sidecars(image)]
        if rel in batch["fieldmaps"] and bad_slice_timing(metadata(image)):
            impossible.update(sidecars(image))
        if "_bold." in image.name:
            stem = image.name.split("_bold.")[0]
            files.extend(image.parent.glob(stem + "_events.*"))
            for sbref in image.parent.glob(stem + "_sbref.nii.gz"):
                files += [sbref, *sidecars(sbref)]
    for src in files:
        if not src.is_file() or src.name.startswith(".") or src.suffix == ".nii":
            continue
        dest = bids / src.relative_to(RAW)
        dest.parent.mkdir(exist_ok=True, parents=True)
        # Strip impossible slice times in the temporary BIDS view without touching rawdata
        if src in impossible:
            info = json.loads(src.read_text())
            info.pop("SliceTiming", None)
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
    for batch in selected(recipe, fast):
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
                    raise FileNotFoundError(f"Missing or empty fMRIPrep output {path}")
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
    # Older sessions' anatomy would otherwise be picked up beside, or instead of, the planned reference.
    folders = {p.parent for p in main.glob("**/anat/*") if p.is_file()}
    planned = DERIV / "fmriprep" / recipe["passes"][0]["anatomy"]
    references = {p.parent for p in main.glob("**/anat/*_desc-preproc_T1w.nii.gz") if "_space-" not in p.name}
    if folders - {main / "anat", planned} or len(references) > 1:
        raise ValueError(f"fMRIPrep anatomy is not (only) from the reference {recipe['passes'][0]['anatomy']}: "
                         + ", ".join(str(p.relative_to(main)) for p in sorted(folders)))
    active = lesion_seg.active_lesion_mask(DERIV, sub)
    prov_file = lesion_registration_path(sub)
    prov = read_record(prov_file)
    if active is not None:
        if prov is None:
            raise ValueError(
                f"Active lesion mask exists for sub-{sub}, but fMRIPrep outputs lack lesion registration "
                "provenance (previously run without a lesion mask?); rerun without --reuse-preproc."
            )
        if not prov.get("completed") or prov.get("mask_sha256") != lesion_seg.sha256(active.path):
            raise ValueError(
                f"fMRIPrep registration for sub-{sub} used a different lesion mask "
                f"({prov.get('mask_sha256')}) than the active {active.source} mask; rerun without --reuse-preproc."
            )
    elif prov is not None and prov.get("mask_sha256") is not None:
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


# ---- The record of a finished run, and what has changed since

def fingerprint(path, known=None):
    """Identity of a file. Its SHA-256 is only computed again when size, time or inode changed."""
    stat = path.stat()
    now = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "inode": stat.st_ino}
    same = known is not None and all(known.get(k) == v for k, v in now.items())
    return {**now, "sha256": known["sha256"] if same else digest(path)}


def run_settings(recipe, fast):
    """How each run is preprocessed: {run: {rest, correction, fieldmaps}}."""
    return {Path(rel).name.split("_bold.")[0]: {k: batch[k] for k in ("rest", "correction", "fieldmaps")}
            for batch in selected(recipe, fast) for rel in batch["bold"]}


def raw_inputs(recipe, fast, known=None):
    """Identity of every raw image that fMRIPrep reads, with a hash of its JSON metadata.

    Events are left out: fMRIPrep ignores them, and correcting them must not cost a new run. So is IntendedFor,
    because the plan already says which fieldmaps go with which run.
    """
    passes = selected(recipe, fast)
    images = set((RAW / passes[0]["anatomy"]).glob("*.nii.gz"))
    for batch in passes:
        images.update(RAW / rel for rel in batch["bold"] + batch["fieldmaps"])
        for bold in (RAW / rel for rel in batch["bold"]):
            images.update(bold.parent.glob(bold.name.replace("_bold.", "_sbref.")))
    found = {}
    for image in sorted(images):
        rel = str(image.relative_to(RAW))
        info = metadata(image) if sidecars(image) else {}
        info.pop("IntendedFor", None)
        found[rel] = {**fingerprint(image, (known or {}).get(rel)),
                      "metadata_sha256": hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()}
    return found


def changed_inputs(before, now):
    for rel in sorted(before.keys() & now.keys()):
        if before[rel]["sha256"] != now[rel]["sha256"]:
            yield f"{rel} has different content now"
        elif before[rel]["metadata_sha256"] != now[rel]["metadata_sha256"]:
            yield f"the JSON metadata of {rel} changed"


def made_outputs(sub, fast):
    """Size and time of the fMRIPrep and FreeSurfer files that the analysis reads."""
    main = DERIV / "fmriprep" / f"sub-{sub}"
    files = [*main.glob("**/anat/*"), *main.glob("**/func/*")]
    if not fast:
        files += (DERIV / "fmriprep_hcprest" / f"sub-{sub}").glob("**/func/*")
        files += [annot for subject in surface_folders(DERIV, sub) for annot in subject.glob("label/?h.aparc.annot")]
    return {str(p.relative_to(DERIV)): [p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(files) if p.is_file()}


def new_record(sub, recipe, fast, inputs, version, **notes):
    lesion = read_record(lesion_registration_path(sub)) or {}
    return dict(
        fast=fast, fmriprep=version, anatomy=recipe["passes"][0]["anatomy"], runs=run_settings(recipe, fast),
        lesion_mask_sha256=lesion.get("mask_sha256"), inputs=inputs, outputs=made_outputs(sub, fast), **notes)


def write_manifest(sub, status, record):
    write_record(DERIV / "fmriprep" / f"sub-{sub}" / MANIFEST,
                 {**record, "status": status, "date": f"{datetime.now():%Y-%m-%d %H:%M:%S}"})


def changes(record, recipe, fast=False, version=None):
    """Every way in which the present files and plan disagree with the record of a run, as readable lines."""
    found = []
    if record["fast"] and not fast:
        found.append("it was a --fast run, without surfaces and resting-state scans")
    if version and record["fmriprep"] != version and record["status"] != "adopted":
        found.append(f"it was made with fMRIPrep {record['fmriprep']}, not {version} (adopt --force accepts this)")
    anatomy = recipe["passes"][0]["anatomy"]
    if record["anatomy"] != anatomy:
        found.append(f"the reference anatomy was {record['anatomy']}, now {anatomy}")
    before, now = record["runs"], run_settings(recipe, fast)
    for run in sorted(before.keys() - run_settings(recipe, False).keys()):
        found.append(f"{run} is no longer in rawdata")
    for run in sorted(now):
        if run not in before:
            found.append(f"{run} was not preprocessed")
        elif before[run] != now[run]:
            old, new = (f"{s['correction']} {[Path(m).name for m in s['fieldmaps']]}" for s in (before[run], now[run]))
            found.append(f"the fieldmap correction of {run} was {old}, now {new}")
    # Added or removed runs and fieldmaps are named above. What remains is anatomy and single-band references.
    old, new = record["inputs"], raw_inputs(recipe, fast, record["inputs"])
    found.extend(changed_inputs(old, new))
    for rel in sorted(old.keys() ^ new.keys()):
        run = Path(rel).name.split("_sbref.")[0]
        if ("/anat/" in rel and record["anatomy"] == anatomy) or (run in before and run in now):
            found.append(f"{rel} was {'added' if rel in new else 'removed'}")
    for rel, (size, mtime) in record["outputs"].items():
        path = DERIV / rel
        if fast and rel.startswith("fmriprep_hcprest/"):
            continue
        if not path.is_file():
            found.append(f"output {rel} is missing")
        # Archiving and restoring can round the time to a second.
        elif path.stat().st_size != size or abs(path.stat().st_mtime_ns - mtime) > 2e9:
            found.append(f"output {rel} was replaced since")
    return found


def listed(lines, limit=12):
    extra = [f"... and {len(lines) - limit} more"] if len(lines) > limit else []
    return "".join(f"\n  - {line}" for line in lines[:limit] + extra)


def check_manifest(sub, recipe, fast=False, version=None):
    """Return the record of the existing preprocessing, or refuse it if it is not what a new run would make."""
    record = read_record(DERIV / "fmriprep" / f"sub-{sub}" / MANIFEST)
    advice = ("\nRun again without --reuse-preproc. If you know that these outputs are right, check and accept "
              f"them with: python3 {Path(__file__).resolve()} adopt {sub}{' --fast' if fast else ''}")
    if record is None:
        raise ValueError(f"The fMRIPrep outputs of sub-{sub} have no completion record: the run was interrupted, or "
                         f"older than these records, so they may mix several runs.{advice}")
    found = changes(record, recipe, fast, version)
    if found:
        raise ValueError(f"The fMRIPrep outputs of sub-{sub} do not match the current data:{listed(found)}{advice}")
    if record["status"] == "adopted":
        print(f"NOTE: the outputs of fMRIPrep {record['fmriprep']} for sub-{sub} were adopted on {record['date']}, not "
              "recorded by the run itself")
    for title, lines in (("Not proven", record["unproven"]), ("Accepted despite", record.get("accepted_problems"))):
        if lines:
            print(f"{title}:{listed(lines)}")
    return record


# ---- Replacing earlier outputs as a whole

def aside_folder(name, sub):
    """Where a run keeps the subject's earlier outputs: in work/, or in derivatives/ if work/ is on another disk.

    Outputs only ever change places by a rename. Copying them could stop halfway, and would fail on a full disk.
    """
    work = ROOT / "work"
    for folder in (work, DERIV):
        folder.mkdir(parents=True, exist_ok=True)
    base = work if work.stat().st_dev == DERIV.stat().st_dev else DERIV / ".set_aside"
    return base / name / f"sub-{sub}"


def remove(path):
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


@contextmanager
def uninterrupted():
    """Hold back TERM and INT while files change places, so that a stop cannot leave them half moved."""
    old = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT, signal.SIGHUP})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old)


@contextmanager
def stoppable():
    """Turn the first TERM, INT or HUP into an exception, so that a stopped run still cleans up."""
    def stop(number, _):
        for s in before:
            signal.signal(s, signal.SIG_IGN)
        raise SystemExit(128 + number)

    before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    if before[signal.SIGHUP] == signal.SIG_IGN:  # nohup
        del before[signal.SIGHUP]
    try:
        for s in before:
            signal.signal(s, stop)
        yield
    finally:
        for s, handler in before.items():
            signal.signal(s, handler)


class Previous:
    """The subject's earlier fMRIPrep outputs, kept in aside_folder("previous_fmriprep", sub) during a run.

    old/ holds them during a run. They come back if it fails (what it had made goes to failed/). Once it is
    complete, whatever it made again is deleted, and the rest (runs no longer in rawdata, another session's
    anatomy, surfaces before a --fast run) stays in a dated folder.
    """

    def __init__(self, sub):
        self.sub = sub
        self.home = aside_folder("previous_fmriprep", sub)
        self.old, self.failed = self.home / "old", self.home / "failed"
        # Once these exist, all earlier outputs (or surfaces) are in old/, and any in derivatives/ are new.
        self.moved, self.surfaces_moved = self.old / ".all_moved", self.old / ".surfaces_moved"
        self.home.mkdir(parents=True, exist_ok=True)
        self.lock = (self.home / ".lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"The fMRIPrep outputs of sub-{sub} are in use by another preprocess.py, or by the "
                             f"fMRIPrep of one that was killed: `lsof {self.lock.name}` lists it") from None
        if self.old.exists():
            self.restore()
            print("NOTE: the last fMRIPrep run was killed and has been undone now", flush=True)

    def release(self):
        """Free the lock also for a process that fMRIPrep may have left behind, which holds it as well."""
        fcntl.flock(self.lock, fcntl.LOCK_UN)

    def _outputs(self, root, surfaces=False):
        """The subject's own files and folders; the folders that hold them are shared by all subjects."""
        name = f"sub-{self.sub}"
        if surfaces:
            record = root / FREESURFER / f".{name}_anatomy.json"
            return surface_folders(root, self.sub) + [record] * record.exists()
        bases = [root / "fmriprep", root / "fmriprep_hcprest", *(root / "fmriprep_passes").glob("*")]
        return [p for b in bases for p in (b / name, b / f"{name}.html", *b.glob(name + "_*.html")) if p.exists()]

    def _move(self, source, target, surfaces=False):
        for path in self._outputs(source, surfaces):
            dest = target / path.relative_to(source)
            dest.parent.mkdir(parents=True, exist_ok=True)
            path.rename(dest)

    def set_aside(self):
        """If this stops halfway, restore() takes back what has moved."""
        for path in self._outputs(self.failed):  # not its surfaces: see set_aside_surfaces()
            remove(path)
        for folder in ("fmriprep", "fmriprep_hcprest", FREESURFER):  # now, because restore() may find the disk full
            (self.failed / folder).mkdir(parents=True, exist_ok=True)
        self.old.mkdir()
        self._move(DERIV, self.old)
        self.moved.touch()

    def set_aside_surfaces(self, anatomy, doubt):
        """Also continue with what a failed run already reconstructed from this same `anatomy`.

        `doubt`: why these surfaces may be right after all. discard() then keeps them.
        """
        self._move(DERIV, self.old, surfaces=True)
        self.surfaces_moved.write_text(doubt or "")
        if read_record(self.failed / surfaces_record(self.sub).relative_to(DERIV)) == anatomy:
            self._move(self.failed, DERIV, surfaces=True)

    def _put_away(self, surfaces):
        """Move what a failed run made to failed/, or else delete it: the earlier outputs have to come back."""
        for path in self._outputs(DERIV, surfaces):
            dest = self.failed / path.relative_to(DERIV)
            try:
                remove(dest)
                dest.parent.mkdir(parents=True, exist_ok=True)
                path.rename(dest)
            except OSError:
                remove(path)

    def restore(self):
        """Can itself be killed at any point and called again."""
        if not self.old.exists():
            return  # stopped before anything moved, or once the new outputs had replaced the old ones
        with uninterrupted():
            for surfaces, moved in ((False, self.moved), (True, self.surfaces_moved)):
                if moved.exists():  # otherwise only old files are around, some of them still in place
                    self._put_away(surfaces)
                    moved.unlink()
            back = self._outputs(self.old)
            self._move(self.old, DERIV)
            self._move(self.old, DERIV, surfaces=True)
            shutil.rmtree(self.old)
        if back:
            print("NOTE: the earlier fMRIPrep outputs are back in place", flush=True)
        if self._outputs(self.failed):
            print(f"NOTE: the unfinished fMRIPrep outputs are in {self.failed}", flush=True)

    def replaced(self):
        """The new outputs are complete: from now on restore() does nothing."""
        self.old.rename(self.home / f"{datetime.now():%Y%m%d-%H%M%S}")

    def discard(self):
        """After a complete run: delete what it replaced and point out what it did not."""
        shutil.rmtree(self.failed, ignore_errors=True)
        for folder in sorted(p for p in self.home.iterdir() if p.is_dir()):
            shutil.rmtree(folder / "fmriprep_passes", ignore_errors=True)  # hard links to files in fmriprep/
            note = folder / self.surfaces_moved.name
            doubt = note.read_text() if note.is_file() else ""
            left = 0
            for path in [p for p in folder.rglob("*") if not p.is_dir()]:
                rel = path.relative_to(folder)
                if doubt and rel.is_relative_to(FREESURFER):
                    continue
                if (DERIV / rel).exists():
                    path.unlink()
                elif path.parent.name in ("anat", "func", "surf"):
                    left += 1
            if left:
                print(f"NOTE: {left} earlier files that this run did not make again were moved to {folder}", flush=True)
            if doubt:
                print(f"NOTE: the replaced FreeSurfer surfaces are kept in {folder / FREESURFER}. Not proven: {doubt}",
                      flush=True)
            if not left and not doubt:
                shutil.rmtree(folder)


def surface_folders(root, sub):
    """The subject's FreeSurfer folders below `root`: sub-X_ses-Y, or sub-X for a T1w without a session."""
    folders = root / FREESURFER
    return [p for p in (folders / f"sub-{sub}", *sorted(folders.glob(f"sub-{sub}_*"))) if p.exists()]


def surfaces_record(sub):
    return DERIV / FREESURFER / f".sub-{sub}_anatomy.json"


def structural(inputs):
    return {rel: v["sha256"] for rel, v in inputs.items() if rel.endswith(("_T1w.nii.gz", "_T2w.nii.gz", "_FLAIR.nii.gz"))}


def record_surfaces(sub, inputs, note):
    """Note which images the FreeSurfer subject belongs to, and keep saying so if that was only assumed."""
    write_record(surfaces_record(sub), {**structural(inputs), **({"assumed": note} if note else {})})


def surfaces_match(sub, inputs, earlier):
    """(does the FreeSurfer subject belong to the current anatomy?, note if that is only assumed).

    recon-all continues with an existing subject whatever T1w it was made from, so this has to be checked here.
    `earlier` is the folder with the fMRIPrep outputs that go with the FreeSurfer subject.
    """
    now, found = structural(inputs), surface_folders(DERIV, sub)
    if not found:
        return True, None
    # fMRIPrep names the folder after the T1w's session. Another one would stay and could be read by mistake.
    session = next((entity(Path(rel), "ses") for rel in now if rel.endswith("_T1w.nii.gz")), None)
    subject = DERIV / FREESURFER / (f"sub-{sub}" + (f"_ses-{session}" if session else ""))
    record = read_record(surfaces_record(sub))
    note = record.pop("assumed", None) if record is not None else None
    if record is not None and record != now:
        return False, note
    if found != [subject]:
        return False, (f"that the FreeSurfer surfaces are of another T1w (fMRIPrep uses {subject.name}, not "
                       + ", ".join(p.name for p in found if p != subject) + ")")
    if record is not None:
        return True, note
    made = subject / "mri" / "orig" / "001.mgz"
    started = made.stat().st_mtime if made.is_file() else 0
    # {time: the images that fMRIPrep was given then}. The last ones before recon-all started show what it used.
    given = {}
    for built in (ROOT / "work" / "passes" / f"sub-{sub}").glob("*/.generated"):
        view, time_built = built.with_name("bids"), built.stat().st_mtime
        given[time_built] = {
            rel: digest(view / rel) for rel in now if (view / rel).is_file()
            # An edit in place has reached the hard link in the view, too.
            and not ((view / rel).samefile(RAW / rel) and (RAW / rel).stat().st_mtime > time_built)}
    before = [t for t in given if t <= started]
    if before and given[max(before)] == now:
        return True, None
    if given and all(any(now[rel] != sha for rel, sha in images.items()) for images in given.values()):
        return False, None
    newer = started and any((RAW / rel).stat().st_mtime > started for rel in now)
    sessions = {p.parent.parent.name for p in earlier.glob("ses-*/anat/*_desc-preproc_T1w.nii.gz")}
    if newer or (sessions and not any(f"/{ses}/" in rel for rel in now for ses in sessions)):
        return False, "that the FreeSurfer surfaces are of another T1w (only file times and session names say so)"
    return True, "which T1w the FreeSurfer surfaces were made from (they are not older than the current one)"


def fmriprep_version(out):
    generated = json.loads((out / "dataset_description.json").read_text()).get("GeneratedBy", [])
    return next((g.get("Version", "unknown") for g in generated if g["Name"].lower() == "fmriprep"), "unknown")


def execute(cmd, log, lock):
    """Run fMRIPrep in its own process group and leave nothing of that group running, however it ends.

    It inherits the lock on the subject's outputs: if this process is killed, nobody may move them under fMRIPrep.
    """
    with log.open("w") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                                pass_fds=[lock.fileno()])
        try:
            code = proc.wait()
        finally:
            for number in (signal.SIGTERM, signal.SIGKILL):
                deadline = time.monotonic() + 10  # run_fmriprep.sh waits longer than both together
                try:
                    os.killpg(proc.pid, number)
                    while time.monotonic() < deadline:
                        proc.poll()
                        os.killpg(proc.pid, 0)
                        time.sleep(0.1)
                except OSError:  # no process is left in the group
                    break
    if code:
        raise RuntimeError(f"fMRIPrep failed (exit {code}), see {log}")
    if "fMRIPrep finished successfully" not in log.read_text(errors="replace"):
        raise RuntimeError(f"Missing finish marker in {log}")


def run(args, recipe):
    """Replace the subject's fMRIPrep outputs by those of one complete run, or leave the earlier ones in place."""
    sub = args.subject
    previous = Previous(sub)
    known = read_record(DERIV / "fmriprep" / f"sub-{sub}" / MANIFEST) or {}
    inputs = raw_inputs(recipe, args.fast, known.get("inputs"))
    with stoppable():
        try:
            previous.set_aside()  # with the record, which is therefore missing until the new run is complete
            matches, note = surfaces_match(sub, inputs, previous.old / "fmriprep" / f"sub-{sub}")
            if not matches:
                print("NOTE: the anatomy changed, so its FreeSurfer surfaces are made again", flush=True)
                previous.set_aside_surfaces(structural(inputs), doubt=note)
                note = None
            elif note:
                print(f"NOTE: keeping the existing FreeSurfer surfaces. Not proven: {note}", flush=True)
            if not args.fast:
                record_surfaces(sub, inputs, note)
            version = run_passes(args, recipe, previous.lock)
            verify(sub, recipe, args.fast)
            after = plan(sub)
            changed = list(changed_inputs(inputs, raw_inputs(after, args.fast, inputs)))
            if changed or after["passes"] != recipe["passes"]:
                raise RuntimeError(f"rawdata changed while fMRIPrep was running, run it again:{listed(changed)}")
            complete = new_record(sub, recipe, args.fast, inputs, version, unproven=[note] if note else [])
            with uninterrupted():
                write_manifest(sub, "complete", complete)
                previous.replaced()
        except BaseException:
            previous.restore()
            previous.release()
            raise
        previous.discard()
        previous.release()
    print("fMRIPrep finished successfully and SDC was verified", flush=True)


# Run each fMRIPrep pass in order, reusing pass 0's anatomy and FreeSurfer surfaces
def run_passes(args, recipe, lock):
    sub = args.subject
    root = ROOT / "work" / "passes" / f"sub-{sub}"
    primary = DERIV / "fmriprep"
    fs_subjects_dir = DERIV / FREESURFER
    ran_anatomy = False
    for batch in selected(recipe, args.fast):
        rest = batch["rest"]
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
        # Rest passes share this folder. fMRIPrep writes its page in place, so through the hard link made
        # below it would overwrite the page of the pass before.
        page = out / f"sub-{sub}.html"
        page.unlink(missing_ok=True)
        execute(cmd, folder / "pass.log", lock)
        if first_pass:
            pass_lesion = folder / "lesion.json"
            prov = (json.loads(pass_lesion.read_text()) if pass_lesion.is_file()
                    else {"lesion_mask": None, "lesion_source": None, "mask_sha256": None})
            prov["completed"] = True
            write_record(lesion_registration_path(sub), prov)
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
            _stage_file_atomic(page, primary / f"sub-{sub}_{tag}.html")
    return fmriprep_version(out)


# ---- Accepting outputs that have no matching record

def evidence(sub, recipe, fast):
    """Signs that existing outputs mix several runs or were not made from the current rawdata: (problems, unproven)."""
    problems, unproven, unseen, uncorrected = [], [], set(), 0
    primary = DERIV / "fmriprep"

    def when(path):
        return path.stat().st_mtime

    def day(stamp):
        return f"{datetime.fromtimestamp(stamp):%Y-%m-%d %H:%M}"

    def content(path):
        if path.suffix != ".json":
            return digest(path)
        dropped = {"IntendedFor"} | ({"SliceTiming"} if path.parent.name == "fmap" else set())  # see build_view
        return {k: v for k, v in json.loads(path.read_text()).items() if k not in dropped}

    def compare(files, view, made):
        """Raw files against what fMRIPrep read (`view`), or else against the time when their outputs were made."""
        for path in files:
            rel = path.relative_to(RAW)
            if view is not None and not (view / rel).exists():
                problems.append(f"fMRIPrep was not given {rel}")
            elif view is not None and not path.samefile(view / rel):
                if content(path) != content(view / rel):
                    problems.append(f"{rel} is not the file that fMRIPrep read")
            elif when(path) > made:
                problems.append(f"{rel} was changed on {day(when(path))}, after its outputs were made")
            elif view is None:
                unseen.add(rel)

    views = sorted((ROOT / "work" / "passes" / f"sub-{sub}").glob("*/bids"), key=when, reverse=True)
    passes = selected(recipe, fast)
    reference = [p for folder in (f"sub-{sub}/anat", passes[0]["anatomy"])
                 for p in (primary / folder).glob("*_desc-preproc_T1w.nii.gz") if "_space-" not in p.name]
    if reference:
        made = when(reference[0])
        anatomy = RAW / passes[0]["anatomy"]
        for image in (p for x in ("T1w", "T2w") for p in sorted(anatomy.glob(f"*_{x}.nii.gz"))):
            compare([image], next((v for v in views if (v / image.relative_to(RAW)).exists()), None), made)
    for batch in passes:
        for rel in batch["bold"]:
            run = Path(rel).name.split("_bold.")[0]
            folder = DERIV / ("fmriprep_hcprest" if batch["rest"] else "fmriprep") / Path(rel).parent
            outputs = sorted((p for p in folder.glob(f"{run}_*") if p.is_file()), key=when)
            if not outputs or not reference:
                continue  # verify() says what is missing
            # Within one run the anatomy comes before whatever is aligned to it, but not before the motion references.
            # Ten minutes allow for files written side by side.
            aligned = next((p for p in outputs if "_space-" in p.name or "_to-T1w_" in p.name), None)
            if aligned and when(aligned) < when(reference[0]) - 600:
                problems.append(f"{aligned.name} ({day(when(aligned))}) is older than the anatomy it should "
                                f"be aligned to ({day(when(reference[0]))})")
            view = next((v for v in views if (v / rel).exists()), None)
            used = {p.name for p in view.glob("**/fmap/*_epi.nii.gz")} if view else None
            planned = {Path(m).name for m in batch["fieldmaps"]}
            if used is not None and used != planned:
                problems.append(f"{run} was corrected with fieldmaps {sorted(used)}, the plan says {sorted(planned)}")
            log = view.parent / "pass.log" if view else None
            if log and not (log.is_file() and "fMRIPrep finished successfully" in log.read_text(errors="replace")):
                problems.append(f"the last fMRIPrep run of {run} did not finish")
            uncorrected += view is None
            for image in (RAW / m for m in (rel, *(batch["fieldmaps"] if used in (None, planned) else ()))):
                compare([image, *sidecars(image)], view, when(outputs[0]))
    if uncorrected:
        unproven.append(f"which fieldmaps {uncorrected} runs were corrected with")
    if unseen:
        unproven.append(f"that {len(unseen)} raw files are the ones fMRIPrep read (they are older than its outputs, "
                        "but its input folders in work/passes are gone)")
    unproven.append("that all outputs come from a single run (only their times and logs were compared)")
    if not fast:
        matches, note = surfaces_match(sub, raw_inputs(recipe, fast), primary / f"sub-{sub}")
        if not matches:
            problems.append(f"the FreeSurfer surfaces {'seem to ' if note else ''}belong to another T1w")
        if note:
            unproven.append(note)
    # fMRIPrep leaves its settings, with its version, in <output>/sub-X/[ses-Y/]log/<run>/fmriprep.toml
    versions = set()
    for out in (primary, DERIV / "fmriprep_hcprest", *(DERIV / "fmriprep_passes").glob("*")):
        logs = sorted((out / f"sub-{sub}").glob("**/log/*/fmriprep.toml"), key=when)
        if logs:
            versions.update(re.findall(r'^version = "(.+)"', logs[-1].read_text(), re.M))
    if len(versions) > 1:
        problems.append(f"it mixes fMRIPrep versions {sorted(versions)}")
    if not versions:
        versions = {fmriprep_version(primary)}
        unproven.append(f"the fMRIPrep version ({min(versions)} was the last one to write to {primary}, for any subject)")
    return list(dict.fromkeys(problems)), unproven, ", ".join(sorted(versions))


def adopt(sub, recipe, fast, force):
    """Write a record for outputs that have none, or no matching one, after checking them as far as possible."""
    previous = Previous(sub)
    main = DERIV / "fmriprep" / f"sub-{sub}"
    differences = []
    record = read_record(main / MANIFEST)
    if record is not None:
        differences = changes(record, recipe, fast)
        if not differences:
            made = f"made with fMRIPrep {record['fmriprep']}"
            print(f"The fMRIPrep outputs of sub-{sub} already have a matching record, {made}")
            if force and record["status"] != "adopted":
                write_manifest(sub, "adopted", {**record, "accepted_problems": [f"{made}, whichever version is in use now"]})
                print("Adopted them for use with other versions")
            return
    problems, unproven, version = evidence(sub, recipe, fast)
    problems = [d for d in differences if not d.endswith("is no longer in rawdata")] + problems
    for line in problems:
        print("PROBLEM:", line)
    for line in unproven:
        print("NOT PROVEN:", line)
    if problems and not force:
        raise ValueError(f"The fMRIPrep outputs of sub-{sub} were not adopted. Run fMRIPrep again, or add --force "
                         "if you can explain every PROBLEM above.")
    # Outputs of runs and anatomy that are no longer planned would be taken for current ones.
    runs = tuple(run + "_" for run in run_settings(recipe, False))
    anatomy = {Path(f"sub-{sub}/anat"), Path(recipe["passes"][0]["anatomy"])}
    aside = previous.home / f"{datetime.now():%Y%m%d-%H%M%S}"
    moved = []
    for base in (DERIV / "fmriprep", DERIV / "fmriprep_hcprest"):
        for path in sorted(p for p in (base / f"sub-{sub}").rglob("*") if p.is_file()):
            folder = path.parent.relative_to(base)
            if (folder.name == "anat" and folder not in anatomy) or (
                    folder.name in ("func", "figures") and "_task-" in path.name and not path.name.startswith(runs)):
                moved.append((path, aside / path.relative_to(DERIV)))
    try:
        for path, dest in moved:
            dest.parent.mkdir(parents=True, exist_ok=True)
            path.rename(dest)
        verify(sub, recipe, fast)
    except BaseException:
        for path, dest in moved:
            if dest.exists():
                dest.rename(path)
        raise
    if moved:
        print(f"NOTE: {len(moved)} files of runs or anatomy that are no longer in the plan were moved to {aside}")
    inputs = raw_inputs(recipe, fast)
    if not fast:
        matches, note = surfaces_match(sub, inputs, main)
        record_surfaces(sub, inputs, note if matches else "that the FreeSurfer surfaces belong to this T1w (forced)")
    write_manifest(sub, "adopted", new_record(sub, recipe, fast, inputs, version, unproven=unproven,
                                              accepted_problems=problems))
    print(f"Adopted the fMRIPrep {version} outputs of sub-{sub}")


def check_qc(sub, recipe):
    """MRIQC notes the MD5 of the scan it read. Refuse results of scans that were replaced or added since."""
    problems = []
    scans = [RAW / rel for batch in recipe["passes"] for rel in batch["bold"]]
    scans += sorted(p for x in ("T1w", "T2w") for p in (RAW / f"sub-{sub}").glob(f"**/anat/*_{x}.nii.gz"))
    for scan in scans:
        result = DERIV / "mriqc" / scan.relative_to(RAW).with_suffix("").with_suffix(".json")
        if not result.is_file() or not (DERIV / "mriqc" / scan.name.replace(".nii.gz", ".html")).is_file():
            if scan.parent.name == "anat":
                print(f"NOTE: no MRIQC result for {scan.name}")
            else:
                problems.append(f"no result for {scan.name}")
        elif (read_record(result) or {}).get("provenance", {}).get("md5sum") != digest(scan, kind="md5"):
            problems.append(f"{scan.name} is not the file that MRIQC read")
    if problems:
        raise ValueError(f"The MRIQC results of sub-{sub} do not match the current data:{listed(problems)}"
                         "\nRun again without --reuse-qc.")
    print(f"MRIQC results match the {len(scans)} scans of sub-{sub}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "run", "verify", "adopt", "check-qc", "restore", "aside-folder"],
                        help="restore: undo what a killed run left; aside-folder: where process_subject.sh keeps its "
                        "archives")
    parser.add_argument("subject")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--expect-version", help="verify: refuse outputs of another fMRIPrep version")
    parser.add_argument("--force", action="store_true", help="adopt: accept outputs despite the problems found")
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
    if args.action == "restore":
        Previous(args.subject)
        return
    if args.action == "aside-folder":
        print(aside_folder("previous", args.subject))
        return
    recipe = plan(args.subject)
    selected(recipe, args.fast)
    if args.action == "run":
        logs_dir = ROOT / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        (logs_dir / f"sub-{args.subject}_passes.json").write_text(json.dumps(recipe, indent=2))
        run(args, recipe)
    elif args.action == "verify":
        check_manifest(args.subject, recipe, args.fast, args.expect_version)
        verify(args.subject, recipe, args.fast)
    elif args.action == "adopt":
        adopt(args.subject, recipe, args.fast, args.force)
    elif args.action == "check-qc":
        check_qc(args.subject, recipe)
    else:
        print(json.dumps(recipe, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as error:
        sys.exit(f"ERROR: {error}")
