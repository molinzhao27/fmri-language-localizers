#!/usr/bin/env python3
"""One HTML page per subject linking every quality report and showing the activation maps.

Writes derivatives/reports/sub-<label>.html. Links are relative, so the whole derivatives/ folder
can be copied elsewhere and opened in a browser.

Usage: make_report.py SUBJECT
"""

import csv
import html
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT") or Path(__file__).resolve().parent.parent)
DERIV = ROOT / "derivatives"
COLUMNS = ["task", "contrast", "runs", "fd_spikes", "nvox_z>3.1", "peak_z", "LI_all", "LI_IFG",
           "LI_temporal", "nvox_R_precentral", "peakz_R_precentral", "nvox_L_temporal_lobe",
           "peakz_L_temporal_lobe", "nvox_R_temporal_lobe", "peakz_R_temporal_lobe", "run_dice"]
IQMS = [("fd_mean", "mean FD (mm)", "{:.2f}"), ("fd_perc", "% vols FD>0.2", "{:.0f}"),
        ("tsnr", "tSNR", "{:.0f}"), ("aor", "outlier fraction", "{:.3f}"),
        ("cnr", "CNR (anat)", "{:.2f}"), ("cjv", "CJV (anat)", "{:.2f}"), ("snr_total", "SNR (anat)", "{:.1f}")]


def rel(path):
    return html.escape(os.path.relpath(path, DERIV / "reports"))


def table(rows, columns):
    head = "".join(f"<th>{html.escape(c)}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(r.get(c, '')))}</td>" for c in columns) + "</tr>"
                   for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def main(sub):
    out = DERIV / "reports" / f"sub-{sub}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = [f"<h1>sub-{sub}</h1>"]

    fmriprep = DERIV / "fmriprep" / f"sub-{sub}.html"
    parts.append("<h2>Preprocessing</h2><ul>")
    if fmriprep.exists():
        parts.append(f"<li><a href='{rel(fmriprep)}'>fMRIPrep report</a> (registration, distortion correction, "
                     "motion, signal dropout)</li>")
    parts.append("</ul>")

    qc_rows = []
    for j in sorted((DERIV / "mriqc").glob(f"sub-{sub}/ses-*/*/sub-{sub}_*.json")):
        if j.name.endswith("_timeseries.json"):
            continue
        report = DERIV / "mriqc" / (j.name[:-5] + ".html")
        iqm = json.loads(j.read_text())
        row = {"scan": f"<a href='{rel(report)}'>{html.escape(j.name[:-5])}</a>"}
        for key, label, fmt in IQMS:
            if key in iqm:
                row[label] = fmt.format(iqm[key])
        qc_rows.append(row)
    if qc_rows:
        cols = ["scan"] + [label for _, label, _ in IQMS if any(label in r for r in qc_rows)]
        head = "".join(f"<th>{c}</th>" for c in cols)
        body = "".join("<tr>" + "".join(f"<td>{r.get(c, '')}</td>" for c in cols) + "</tr>" for r in qc_rows)
        parts.append(f"<h2>Scan quality (MRIQC)</h2><table><tr>{head}</tr>{body}</table>")

    checks = DERIV / "validation" / f"sub-{sub}"
    validation = checks / f"sub-{sub}_validation.tsv"
    if validation.exists():
        with validation.open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        parts.append("<h2>Sanity checks</h2><p>Positive controls must PASS before any language map is "
                     "trusted: a FAIL means that part of the pipeline or that task did not work in this "
                     "session. Null tests: shuffled block labels should give few voxels above threshold. "
                     "Timing: the onset shift that fits best should be near 0 s (-2 to 0 s is typical).</p>"
                     + table(rows, ["check", "result", "detail"]))
        for png in sorted(checks.glob(f"sub-{sub}_check-*.png")):
            parts.append(f"<a href='{rel(png)}'><img src='{rel(png)}' style='width:49%'></a>")

    first = DERIV / "firstlevel" / f"sub-{sub}"
    summary = first / f"sub-{sub}_summary.tsv"
    if summary.exists():
        with summary.open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        parts.append("<h2>Activation summary</h2><p>Voxels at z &gt; 3.1. LI = laterality index "
                     "(+1 left only, -1 right only) over suprathreshold voxels; nvox/peakz_R_precentral = right "
                     "precentral gyrus; temporal_lobe = all FreeSurfer temporal labels, per hemisphere; "
                     "run_dice = overlap between runs of the same task.</p>" + table(rows, COLUMNS))
        overlap = first / f"sub-{sub}_task-overlap.tsv"
        if overlap.exists() and overlap.stat().st_size > 3:
            with overlap.open() as f:
                parts.append("<p>Cross-task overlap (Dice at z &gt; 3.1):</p>"
                             + table(list(csv.DictReader(f, delimiter="\t")), ["map_a", "map_b", "dice"]))
        surface = DERIV / "surface" / f"sub-{sub}"
        panels = [(r, surface / f"sub-{sub}_task-{r['task']}_contrast-{r['contrast']}{suffix}_surface.png")
                  for r in rows for suffix in ("", "_desc-surfsmooth", "_desc-unsmoothed")]
        if any(png.exists() for _, png in panels):
            parts.append("<h2>Maps on the cortical surface</h2><p>Each task's main contrast on this subject's own "
                         "pial surface (FreeSurfer, native T1w space, full resolution; not inflated or "
                         "normalized). z-values are averaged over 6 depths between the white and pial surfaces "
                         "and shown where |z| &gt; 3.1, uncorrected. Left: smoothed 5 mm in the volume; middle: fit on the "
                         "surface and smoothed 5 mm along the cortex, which doesn't blur across the two sides of a "
                         "sulcus; right: unsmoothed. "
                         "<b>Hatched</b> cortex has no data or weak BOLD signal (signal loss near the sinuses and "
                         "skull base, mostly ventral temporal and orbitofrontal): no color there does not mean "
                         "no activation. "
                         "The 3D model at the end shows the same maps and can be turned and zoomed.</p>")
            for r in rows:
                pngs = [png for q, png in panels if q is r]  # fixed columns: volume, surface, unsmoothed
                if not any(png.exists() for png in pngs):
                    continue
                parts.append(f"<h3>{html.escape(r['task'])}: {html.escape(r['contrast'])}</h3><div class='pair'>"
                             + "".join(f"<a href='{rel(png)}'><img src='{rel(png)}'></a>" if png.exists() else "<div></div>"
                                       for png in pngs)
                             + "</div>")
        else:  # no FreeSurfer surfaces (fMRIPrep --fast): fall back to slices
            parts.append("<h2>Maps</h2>")
            for r in rows:
                stem = f"sub-{sub}_task-{r['task']}_contrast-{r['contrast']}"
                parts.append(f"<h3>{html.escape(r['task'])}: {html.escape(r['contrast'])}</h3>")
                for suffix in ("", "_view-sagittal"):
                    png = first / "figures" / f"{stem}{suffix}.png"
                    if png.exists():
                        parts.append(f"<a href='{rel(png)}'><img src='{rel(png)}'></a>")

    myelin_png = DERIV / "surface" / f"sub-{sub}" / f"sub-{sub}_desc-myelin_surface.png"
    if myelin_png.exists():
        parts.append("<h2>Myelin map (T1w/T2w)</h2><p>Ratio of the T1w to the T2w image on this subject's own "
                     "surface, a standard proxy for cortical myelin (HCP approach: raw images, so the coil bias "
                     "cancels; a linear trend left in white matter is divided out; sampled at 20-80% cortical depth; "
                     "4 mm FWHM on the surface). 1 = the subject's median over cortex. Heavily myelinated cortex "
                     "(primary motor, somatosensory, auditory and visual) should stand out and can help mark the "
                     "precentral gyrus's borders. Also in the 3D model (last item in the map menu).</p>"
                     f"<a href='{rel(myelin_png)}'><img src='{rel(myelin_png)}' style='max-width:800px'></a>")

    viewer = DERIV / "surface" / f"sub-{sub}" / f"sub-{sub}_desc-3d_viewer.html"
    if viewer.exists():
        parts.append(f"<h2>3D model</h2><p>Drag to turn, scroll to zoom, click a point for its z-values and T1w "
                     f"coordinates. <a href='{rel(viewer)}'>Open full window</a>.</p>"
                     f"<iframe src='{rel(viewer)}' loading='lazy' title='3D model'></iframe>")

    style = ("body{font-family:sans-serif;margin:2em;max-width:1600px} img{width:100%;margin:4px 0} "
             "table{border-collapse:collapse;font-size:13px} td,th{border:1px solid #ccc;padding:3px 6px} "
             ".pair{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px} "
             "iframe{width:100%;height:85vh;border:1px solid #ccc}")
    out.write_text(f"<!doctype html><meta charset='utf-8'><title>sub-{sub}</title><style>{style}</style>"
                   + "\n".join(parts))
    print(out)


if __name__ == "__main__":
    main(sys.argv[1].removeprefix("sub-"))
