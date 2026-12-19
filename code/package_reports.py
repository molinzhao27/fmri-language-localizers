#!/usr/bin/env python3
"""Zip the per-subject report pages with every file they link to, for sharing.

Starts from derivatives/reports/sub-*.html, follows each local src/href (and the links inside any
HTML page it reaches, such as the fMRIPrep and MRIQC reports and the 3D viewers), and writes a zip
with an index.html at the top. Image volumes (NIfTI, GIFTI) are left out. Lesion QC figures
(derivatives/lesion/sub-*/anat/sub-*_desc-lesion_qc.png) are included for reported subjects, but never
the lesion masks, probability maps or metrics. Every link inside the zip is checked to resolve; missing
targets are listed and the zip is not written.

Usage: package_reports.py OUT.zip
"""

import html
import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT") or Path(__file__).resolve().parent.parent)
DERIV = ROOT / "derivatives"
LINK = re.compile(r"""(?:src|href)\s*=\s*["']([^"'#?]+)""", re.I)
SKIP = (".nii", ".nii.gz", ".gii", ".mgz", ".h5")
LESION_BLOCKED_SUFFIXES = (".json", ".nii", ".nii.gz", ".gii")


# Yield resolved local file paths from src/href attributes, ignoring external URI schemes.
def links(page):
    text = page.read_text(errors="ignore")
    for target in LINK.findall(text):
        if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I):  # http:, data:, mailto:, javascript:
            continue
        yield (page.parent / html.unescape(target)).resolve()


# Crawl all report HTML pages and local assets, fail if any link is broken, then write the zip.
def main():
    out = Path(sys.argv[1])
    root = ROOT.resolve()
    lesion_root = (DERIV / "lesion").resolve()
    reports = sorted((DERIV / "reports").glob("sub-*.html"))
    files, missing, todo = set(r.resolve() for r in reports), set(), list(reports)
    while todo:
        page = todo.pop()
        for target in links(page):
            if target.name.endswith(SKIP) or target in files:
                continue
            if lesion_root in target.parents and target.name.endswith(LESION_BLOCKED_SUFFIXES):
                continue
            if not target.is_file():
                missing.add((page.resolve().relative_to(root), target))
                continue
            if root not in target.parents:
                continue
            files.add(target)
            if target.suffix == ".html":
                todo.append(target)
    if missing:
        for page, target in sorted(missing):
            print(f"missing: {target} (linked from {page})")
        sys.exit(1)
    index = ("<!doctype html><meta charset='utf-8'><title>fMRI reports</title>"
             "<body style='font-family:sans-serif;margin:2em'><h1>fMRI reports</h1><ul>"
             + "".join(f"<li><a href='derivatives/reports/{r.name}'>{r.stem}</a></li>" for r in reports)
             + "</ul><p><a href='derivatives/reports/viewer.html'>3D viewer</a>: every participant's maps on a "
               "model that turns and zooms (drag to turn, scroll to zoom), with a menu to switch participant.</p>"
               "<p><a href='derivatives/reports/guide.html'>How to read the reports</a>: every table, "
               "figure and viewer control explained.</p><p>Each report page has the "
               "surface maps and the myelin map. Unzip first, then open in Chrome, Firefox or Safari.</p></body>")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("index.html", index)
        for f in sorted(files):
            z.write(f, f.relative_to(root))
    print(f"{out}: {len(files)} files + index.html, {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
