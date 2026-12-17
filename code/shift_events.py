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
import os
import struct
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT") or Path(__file__).resolve().parent.parent)
TRIGGER_DELAY_TR = 0
BASELINE = {"fixation", "fix", "control", "control_match", "control_mismatch"}


# Read volume count (4th dim) straight from the 348-byte NIfTI header
def n_volumes(nifti):
    with gzip.open(nifti) as f:
        header = f.read(348)
    dim = struct.unpack("<8h", header[40:56])
    return dim[4] if dim[0] >= 4 else 1


def repetition_time(bold, bids):
    """From the run's sidecar, or the dataset-level task-<label>_bold.json it inherits from."""
    sidecar = bold.with_suffix("").with_suffix(".json")
    if not sidecar.exists():
        task = bold.name.split("_task-")[1].split("_")[0]
        sidecar = bids / f"task-{task}_bold.json"
    return json.loads(sidecar.read_text())["RepetitionTime"]


def onset_shift_added(events):
    """Seconds already added to the logged (trigger-relative) onsets of this events.tsv."""
    sidecar = events.with_suffix(".json")
    if not sidecar.exists():
        return 0.0
    return float(json.loads(sidecar.read_text()).get("OnsetShiftAdded_s") or 0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", nargs="+", default=["*"])
    parser.add_argument("bids", nargs="?", type=Path, default=ROOT / "rawdata")
    parser.add_argument("out", nargs="?", type=Path, default=ROOT / "derivatives" / "events")
    args = parser.parse_args()
    bids, out = args.bids, args.out
    subjects = [s.removeprefix("sub-") for s in args.subject]
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_description.json").write_text(json.dumps({
        "Name": "Events with onsets relative to the first BOLD volume",
        "BIDSVersion": "1.9.0",
        "DatasetType": "derivative",
        "GeneratedBy": [{"Name": "code/shift_events.py",
                         "Description": "onset = logged onset (the raw onset minus the events.json's "
                                        f"OnsetShiftAdded_s) + {TRIGGER_DELAY_TR} * RepetitionTime; events "
                                        "wholly outside the scan are dropped"}],
        "SourceDatasets": [{"URL": "bids::rawdata"}],
    }, indent=2) + "\n")

    print(f"{'run':<58} {'TR':>5} {'vols':>4} {'scan_s':>7} {'undone_s':>8} {'task_end':>8} {'dropped':>7}  cut_short")
    for events in sorted(e for s in subjects for e in bids.glob(f"sub-{s}/**/func/*_events.tsv")):
        bold = events.with_name(events.name.replace("_events.tsv", "_bold.nii.gz"))
        tr = repetition_time(bold, bids)
        scan_end = n_volumes(bold) * tr

        with events.open(newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            fields, rows = reader.fieldnames, list(reader)

        # Undo any shift already baked into rawdata, then apply TRIGGER_DELAY_TR
        shift = TRIGGER_DELAY_TR * tr - onset_shift_added(events)
        kept, dropped, cut = [], [], []
        for row in rows:
            onset = float(row["onset"]) + shift
            end = onset + float(row["duration"])
            if onset >= scan_end or end <= 0:
                dropped.append(row["trial_type"])
                continue
            if end > scan_end:
                cut.append(f"{row['trial_type']} {end - scan_end:.1f}s")
            if onset < 0:  # the task was started before the scan (onsets realigned at conversion)
                cut.append(f"{row['trial_type']} starts {-onset:.1f}s before the scan")
            kept.append({**row, "onset": f"{onset:.4f}"})
        task_end = max(float(r["onset"]) + float(r["duration"]) for r in rows) + shift

        dest = out / events.relative_to(bids)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(kept)

        # Note that EvLab reading-localizer RTs are measured from the response probe
        if "_task-readinglocalizer_" in dest.name:
            dest.with_suffix(".json").write_text(json.dumps({
                "rt":{"Description":"Seconds from the response probe, not from trial onset. Motor regressors use recorded probe_response times relative to run_onset.","Units":"s"},
                "OnsetShiftAdded_s":0,
                "SourceOnsetCorrection_s":shift,
            },indent=2)+"\n")
        task_lost = [t for t in dropped if t not in BASELINE]
        flag = "  ** TASK EVENTS LOST" if task_lost else ""
        print(f"{events.name.replace('_events.tsv', ''):<58} {tr:>5} {n_volumes(bold):>4} "
              f"{scan_end:>7.1f} {onset_shift_added(events):>8.2f} {task_end:>8.1f} {len(dropped):>7}  "
              f"{', '.join(cut) or '-'}{flag}")


if __name__ == "__main__":
    main()
