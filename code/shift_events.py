#!/usr/bin/env python3
"""Write analysis-ready events files with onsets relative to the first BOLD volume.

Each task sets time zero at the scanner trigger keystroke and logs onsets from there. A raw
events.tsv either holds those trigger-relative onsets as logged, or (deliveries from
`nplfmri bidsify`, 2026-11 on) has a constant already added to them, recorded as
OnsetShiftAdded_s in the events.json next to it. This script takes that constant off again, adds
TRIGGER_DELAY_TR * TR, drops events that fall wholly outside the scan, and writes the result to
derivatives/events/, mirroring the raw layout. Raw data is left untouched.

TRIGGER_DELAY_TR is 0: the trigger marks the start of the first saved volume. The deliveries add
one TR because the setup guide says the trigger comes after the first volume, but:
  - ALM logs every trigger keystroke. In SUB01 (scans shorter than the tasks) it received exactly
    one per saved volume (175 for 175 volumes, 105 for 105) and started on the first of them, so
    the task did not miss a trigger and none came from unsaved volumes.
  - The first saved volume is no brighter than later ones, so the scanner runs unsaved
    preparation scans first: scanner noise starts seconds before the trigger, which can look like
    the task starting late.
  - In validate.py's timing test every fit with signal is worse at +1 TR than at no shift, and is
    best 1-2 s early. With a one-TR delay the response would have to peak 3-4 s before the SPM HRF.
What the logs cannot rule out is a pulse sent at the end of each volume instead of its start.
Re-run validate.py if the stimulus code or the scanner's trigger setup changes.

Usage: shift_events.py [--subject LABEL ...] [BIDS_DIR] [OUT_DIR]
  --subject  only these subjects (default: all), so parallel subjects don't rewrite each other's files
"""

import argparse
import csv
import gzip
import json
import math
import os
import struct
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT") or Path(__file__).resolve().parent.parent)
TRIGGER_DELAY_TR = 0
BASELINE = {"fixation", "fix"}  # losing these to the end of the scan costs no condition


# Read volume count (4th dim) from a validated NIfTI-1 (LE/BE) or NIfTI-2 (LE/BE) header
def n_volumes(nifti):
    path = Path(nifti)
    with path.open("rb") as raw_f:
        magic2 = raw_f.read(2)
    opener = gzip.open if magic2 == b"\x1f\x8b" else open
    with opener(path, "rb") as f:
        header = f.read(540)
    if len(header) < 348:
        raise ValueError(f"Truncated NIfTI header ({len(header)} bytes): {path}")
    for order in "<>":
        sizeof_hdr = struct.unpack(order + "i", header[:4])[0]
        if sizeof_hdr == 348:
            dim = struct.unpack(order + "8h", header[40:56])
            return int(dim[4]) if dim[0] >= 4 else 1
        if sizeof_hdr == 540:
            if len(header) < 540:
                raise ValueError(f"Truncated NIfTI-2 header ({len(header)} bytes): {path}")
            dim = struct.unpack(order + "8q", header[16:80])
            return int(dim[4]) if dim[0] >= 4 else 1
    raise ValueError(f"Invalid NIfTI sizeof_hdr in {path}")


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


def bids_metadata(bold, bids):
    """Resolve BIDS JSON metadata for `bold` via inheritance from `bids` down to `bold.parent`."""
    bold = Path(bold)
    bids = Path(bids)
    stem = bold.name
    for ext in (".nii.gz", ".nii"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    target_entities, target_suffix = _bids_entities(stem)
    if target_entities is None:
        target_entities = {}

    try:
        rel_parent = bold.parent.resolve().relative_to(bids.resolve())
        dirs = [bids]
        cur = bids
        for part in rel_parent.parts:
            cur = cur / part
            dirs.append(cur)
    except ValueError:
        dirs = [bold.parent]

    merged = {}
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
    return merged


def repetition_time(bold, bids):
    """Resolve RepetitionTime via BIDS inheritance up to `bids`."""
    meta = bids_metadata(bold, bids)
    if meta.get("RepetitionTime") is None:
        raise KeyError(f"RepetitionTime not found in BIDS metadata for {bold}")
    return float(meta["RepetitionTime"])


def onset_shift_added(events):
    """Seconds already added to the logged (trigger-relative) onsets of this events.tsv."""
    sidecar = Path(events).with_suffix(".json")
    if not sidecar.exists():
        return 0.0
    return float(json.loads(sidecar.read_text()).get("OnsetShiftAdded_s") or 0.0)


def _parse_float(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "n/a":
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", nargs="+", default=["*"])
    parser.add_argument("bids", nargs="?", type=Path, default=ROOT / "rawdata")
    parser.add_argument("out", nargs="?", type=Path, default=ROOT / "derivatives" / "events")
    args = parser.parse_args()
    bids, out = args.bids, args.out
    subjects = [s.removeprefix("sub-") for s in args.subject]
    out.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(out / "dataset_description.json", {
        "Name": "Events with onsets relative to the first BOLD volume",
        "BIDSVersion": "1.9.0",
        "DatasetType": "derivative",
        "GeneratedBy": [{"Name": "code/shift_events.py",
                         "Description": "onset = logged onset (the raw onset minus the events.json's "
                                        f"OnsetShiftAdded_s) + {TRIGGER_DELAY_TR} * RepetitionTime; events "
                                        "wholly outside the scan are dropped"}],
        "SourceDatasets": [{"URL": "bids::rawdata"}],
    })

    print(f"{'run':<58} {'TR':>5} {'vols':>4} {'scan_s':>7} {'undone_s':>8} {'task_end':>8} {'dropped':>7}  cut_short")
    for events in sorted(e for s in subjects for e in bids.glob(f"sub-{s}/**/func/*_events.tsv")):
        bold = events.with_name(events.name.replace("_events.tsv", "_bold.nii.gz"))
        if not bold.exists():
            alt = events.with_name(events.name.replace("_events.tsv", "_bold.nii"))
            if alt.exists():
                bold = alt
        tr = repetition_time(bold, bids)
        vols = n_volumes(bold)
        scan_end = vols * tr

        with events.open(newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            fields, rows = reader.fieldnames or ["onset", "duration", "trial_type"], list(reader)

        # Undo any shift already baked into rawdata, then apply TRIGGER_DELAY_TR
        undone = onset_shift_added(events)
        shift = TRIGGER_DELAY_TR * tr - undone
        kept, dropped, cut, valid_ends = [], [], [], []
        for row in rows:
            trial_type = row.get("trial_type") or "n/a"
            raw_onset = _parse_float(row.get("onset"))
            if raw_onset is None:
                dropped.append(trial_type)
                continue
            raw_dur = _parse_float(row.get("duration"))
            dur = 0.0 if raw_dur is None else raw_dur
            onset = raw_onset + shift
            end = onset + dur
            valid_ends.append(end)
            if onset >= scan_end or (end <= 0 if dur > 0 else onset < 0):
                dropped.append(trial_type)
                continue
            if end > scan_end:
                cut.append(f"{trial_type} {end - scan_end:.1f}s")
            if onset < 0:  # the task was started before the scan (onsets realigned at conversion)
                cut.append(f"{trial_type} starts {-onset:.1f}s before the scan")
            kept.append({**row, "onset": f"{onset:.4f}"})
        task_end = max(valid_ends) if valid_ends else 0.0

        dest = out / events.relative_to(bids)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_tsv = dest.with_suffix(f".{os.getpid()}.tmp")
        try:
            with tmp_tsv.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writer.writerows(kept)
            tmp_tsv.replace(dest)
        except Exception:
            tmp_tsv.unlink(missing_ok=True)
            raise

        # Emit onset-correction provenance sidecar for every task; note probe-relative RT on readinglocalizer
        sidecar = {
            "OnsetShiftAdded_s": 0,
            "SourceOnsetCorrection_s": shift,
            "SourceOnsetShiftUndone_s": undone,
            "TriggerDelayTR": TRIGGER_DELAY_TR,
            "RepetitionTime_s": tr,
        }
        if "_task-readinglocalizer_" in dest.name:
            sidecar["rt"] = {
                "Description": "Seconds from the response probe, not from trial onset. Motor regressors use recorded probe_response times relative to run_onset.",
                "Units": "s",
            }
        _write_json_atomic(dest.with_suffix(".json"), sidecar)

        task_lost = [t for t in dropped if t not in BASELINE]
        flag = "  ** TASK EVENTS LOST" if task_lost else ""
        print(f"{events.name.replace('_events.tsv', ''):<58} {tr:>5} {vols:>4} "
              f"{scan_end:>7.1f} {undone:>8.2f} {task_end:>8.1f} {len(dropped):>7}  "
              f"{', '.join(cut) or '-'}{flag}")


if __name__ == "__main__":
    main()
