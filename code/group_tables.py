"""Rebuild cohort summary tables from individual products, including after a rollback."""

import csv
import os
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT") or Path(__file__).resolve().parents[1])


# Merge per-subject summary, task-overlap, and validation TSVs into cohort-level tables atomically.
def refresh(root=ROOT):
    for folder, filename, suffix in [
        ("firstlevel", "summary.tsv", "summary"),
        ("firstlevel", "task_overlap.tsv", "task-overlap"),
        ("validation", "validation.tsv", "validation"),
    ]:
        dest = root / "derivatives" / folder / filename
        rows, fields = [], {}
        for path in sorted(dest.parent.glob(f"sub-*/sub-*_{suffix}.tsv")):
            if path.name != f"{path.parent.name}_{suffix}.tsv":
                continue
            with path.open(newline="") as f:
                reader = csv.DictReader(f, delimiter="\t")
                fields.update(dict.fromkeys(reader.fieldnames or []))
                rows.extend(reader)
        if fields:
            # Write via a temp file and atomic replace so partial tables are never left on disk.
            temp = dest.with_suffix(f".{os.getpid()}.tmp")
            with temp.open("w", newline="") as f:
                writer = csv.DictWriter(f, list(fields), delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            temp.replace(dest)


if __name__ == "__main__":
    refresh()
