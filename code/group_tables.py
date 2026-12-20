"""Rebuild cohort summary tables from individual products, including after a rollback."""

import csv
import fcntl
import os
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT") or Path(__file__).resolve().parents[1])


# Merge per-subject summary, task-overlap, and validation TSVs into cohort-level tables atomically.
def refresh(root=ROOT):
    root = Path(root)
    deriv = root / "derivatives"
    deriv.mkdir(parents=True, exist_ok=True)
    lock_path = deriv / ".group_tables.lock"
    with lock_path.open("a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            for folder, filename, suffix in [
                ("firstlevel", "summary.tsv", "summary"),
                ("firstlevel", "task_overlap.tsv", "task-overlap"),
                ("validation", "validation.tsv", "validation"),
            ]:
                dest = deriv / folder / filename
                rows, fields = [], {}
                for path in sorted(dest.parent.glob(f"sub-*/sub-*_{suffix}.tsv")):
                    if path.name != f"{path.parent.name}_{suffix}.tsv":
                        continue
                    with path.open(newline="") as f:
                        reader = csv.DictReader(f, delimiter="\t")
                        fields.update(dict.fromkeys(reader.fieldnames or []))
                        rows.extend(reader)
                if fields:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    # Write via a temp file and atomic replace so partial tables are never left on disk.
                    temp = dest.with_suffix(f".{os.getpid()}.tmp")
                    try:
                        with temp.open("w", newline="") as f:
                            writer = csv.DictWriter(f, list(fields), delimiter="\t", lineterminator="\n")
                            writer.writeheader()
                            writer.writerows(rows)
                        temp.replace(dest)
                    except Exception:
                        temp.unlink(missing_ok=True)
                        raise
                else:
                    dest.unlink(missing_ok=True)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    refresh()
