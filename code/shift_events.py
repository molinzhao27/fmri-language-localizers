#!/usr/bin/env python3
"""Write analysis-ready events files with onsets relative to the first BOLD volume.

Raw events.tsv onsets are relative to the scanner trigger. This adds TRIGGER_DELAY_TR * TR to
every onset, drops events that start after the last volume, and writes the result to
derivatives/events/, mirroring the raw layout. Raw data is left untouched.

The pilot events.json files say the trigger comes one TR after the first volume, but
rawdata/README.md says it is the first volume. In validate.py's timing test the fit is worse
at +1 TR than at no shift in every fit with signal, and is most often best half a TR early, so
the delay is provisionally 0. Re-run validate.py if the stimulus code or scanner trigger setup
changes.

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
                         "Description": f"onset += {TRIGGER_DELAY_TR} * RepetitionTime; events "
                                        "starting after the last volume are dropped"}],
        "SourceDatasets": [{"URL": "bids::rawdata"}],
    }, indent=2) + "\n")

    print(f"{'run':<58} {'TR':>5} {'vols':>4} {'scan_s':>7} {'task_end':>8} {'dropped':>7}  cut_short")
    for events in sorted(e for s in subjects for e in bids.glob(f"sub-{s}/**/func/*_events.tsv")):
        bold = events.with_name(events.name.replace("_events.tsv", "_bold.nii.gz"))
        tr = repetition_time(bold, bids)
        scan_end = n_volumes(bold) * tr

        with events.open(newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            fields, rows = reader.fieldnames, list(reader)

        kept, dropped, cut = [], [], []
        for row in rows:
            onset = float(row["onset"]) + TRIGGER_DELAY_TR * tr
            end = onset + float(row["duration"])
            if onset >= scan_end:
                dropped.append(row["trial_type"])
                continue
            if end > scan_end:
                cut.append(f"{row['trial_type']} {end - scan_end:.1f}s")
            kept.append({**row, "onset": f"{onset:.4f}"})
        task_end = max(float(r["onset"]) + float(r["duration"]) for r in rows) + TRIGGER_DELAY_TR * tr

        dest = out / events.relative_to(bids)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(kept)

        task_lost = [t for t in dropped if t not in BASELINE]
        flag = "  ** TASK EVENTS LOST" if task_lost else ""
        print(f"{events.name.replace('_events.tsv', ''):<58} {tr:>5} {n_volumes(bold):>4} "
              f"{scan_end:>7.1f} {task_end:>8.1f} {len(dropped):>7}  {', '.join(cut) or '-'}{flag}")


if __name__ == "__main__":
    main()
