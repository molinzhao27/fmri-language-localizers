#!/usr/bin/env python3
"""Zip the per-subject report pages with every file they link to, for sharing.

Starts from derivatives/reports/sub-*.html, follows each local src/href (and the links inside any
HTML page it reaches, such as the fMRIPrep and MRIQC reports and the 3D viewers), and writes a zip
with an index.html and SHA256SUMS manifest at the top. Image volumes (NIfTI, GIFTI) are left out.
Under derivatives/lesion, only linked *_desc-lesion_qc.png figures are included (unless
--no-lesion-qc is passed); masks, probability maps, metrics, tables, arrays and notes are blocked.
Every link inside the zip is checked to resolve within the project root; missing or out-of-root
targets are listed and the zip is not written.

Usage: package_reports.py [--no-lesion-qc] OUT.zip
"""

import argparse
import hashlib
import html
import os
import re
import sys
import urllib.parse
import zipfile
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT") or Path(__file__).resolve().parent.parent)
DERIV = ROOT / "derivatives"
LINK = re.compile(r"""(?:src|href)\s*=\s*["']([^"'#?]+)""", re.I)
SKIP = (".nii", ".nii.gz", ".gii", ".mgz", ".h5")
LESION_BLOCKED_SUFFIXES = (".json", ".nii", ".nii.gz", ".gii", ".tsv", ".npz", ".txt")


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


# Yield resolved local file paths from src/href attributes, ignoring external URI schemes.
def links(page):
    text = page.read_text(errors="ignore")
    for target in LINK.findall(text):
        if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I):  # http:, data:, mailto:, javascript:
            continue
        yield (page.parent / urllib.parse.unquote(html.unescape(target))).resolve()


# Crawl all report HTML pages and local assets, fail if any link is broken, then write the zip.
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path, help="Output ZIP archive path")
    ap.add_argument("--no-lesion-qc", action="store_true",
                    help="Exclude raw-T1w lesion QC PNG figures from the archive")
    args = ap.parse_args(argv)
    out = args.out
    root = ROOT.resolve()
    deriv_root = DERIV.resolve()
    lesion_root = (DERIV / "lesion").resolve()
    reports = sorted((DERIV / "reports").glob("sub-*.html"))
    if not reports:
        raise ValueError(f"No report HTML files found in {DERIV / 'reports'}")
    files, missing, todo = set(), set(), []
    for r in reports:
        rp = r.resolve()
        if root not in rp.parents:
            raise ValueError(f"Report file outside project root: {r}")
        files.add(rp)
        todo.append(rp)
    while todo:
        page = todo.pop()
        for target in links(page):
            if target in files:
                continue
            if root not in target.parents and target != root:
                missing.add((page.relative_to(root), target))
                continue
            if target.name.endswith(SKIP):
                continue
            if lesion_root in target.parents:
                if target.name.endswith(LESION_BLOCKED_SUFFIXES):
                    continue
                if args.no_lesion_qc or not target.name.endswith("_desc-lesion_qc.png"):
                    continue
            if not target.is_file():
                missing.add((page.relative_to(root), target))
                continue
            files.add(target)
            if target.suffix == ".html":
                todo.append(target)
    if missing:
        for page, target in sorted(missing):
            print(f"missing: {target} (linked from {page})")
        sys.exit(1)

    has_lesion_qc = any(lesion_root in f.parents and f.name.endswith("_desc-lesion_qc.png") for f in files)
    has_qc_html = any(
        f.suffix == ".html"
        and deriv_root in f.parents
        and f.relative_to(deriv_root).parts[0].startswith(("fmriprep", "mriqc"))
        for f in files
    )
    if has_lesion_qc or has_qc_html:
        included = []
        if has_lesion_qc:
            included.append("raw-T1w desc-lesion_qc.png")
        if has_qc_html:
            included.append("fMRIPrep/MRIQC HTML reports")
        print(
            f"PRIVACY WARNING: archive includes {' and '.join(included)}. "
            "Raw T1w slices / DICOM metadata may be identifying and require defacing or private distribution only.",
            file=sys.stderr,
        )

    viewer_file = (DERIV / "reports" / "viewer.html").resolve()
    guide_file = (DERIV / "reports" / "guide.html").resolve()
    report_items = "".join(
        f"<li><a href='derivatives/reports/{html.escape(urllib.parse.quote(r.name, safe=''), quote=True)}'>"
        f"{html.escape(r.stem)}</a></li>"
        for r in reports
    )
    extras = ""
    if viewer_file in files:
        extras += (
            "<p><a href='derivatives/reports/viewer.html'>3D viewer</a>: every participant's maps on a "
            "model that turns and zooms (drag to turn, scroll to zoom), with a menu to switch participant.</p>"
        )
    if guide_file in files:
        extras += (
            "<p><a href='derivatives/reports/guide.html'>How to read the reports</a>: every table, "
            "figure and viewer control explained.</p>"
        )
    index = (
        "<!doctype html><meta charset='utf-8'><title>fMRI reports</title>"
        "<body style='font-family:sans-serif;margin:2em'><h1>fMRI reports</h1><ul>"
        + report_items
        + "</ul>"
        + extras
        + "<p>Each report page has the surface maps and the myelin map. "
          "Unzip first, then open in Chrome, Firefox or Safari.</p></body>"
    )
    index_bytes = index.encode("utf-8")
    checksums = {"index.html": hashlib.sha256(index_bytes).hexdigest()}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("index.html", index_bytes)
        for f in sorted(files):
            arcname = f.relative_to(root).as_posix()
            compress_type = zipfile.ZIP_STORED if f.name.endswith("_desc-3d_viewer.html") else zipfile.ZIP_DEFLATED
            z.write(f, arcname, compress_type=compress_type)
            checksums[arcname] = _sha256_file(f)
        manifest = "".join(f"{checksums[name]}  {name}\n" for name in sorted(checksums))
        z.writestr("SHA256SUMS", manifest.encode("utf-8"))
    print(f"{out}: {len(files)} files + index.html + SHA256SUMS, {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
