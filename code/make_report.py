#!/usr/bin/env python3
"""One HTML page per subject linking every quality report and showing the activation maps.

Writes derivatives/reports/sub-<label>.html, copies docs/report_guide.html (a reading guide
whose images point at these reports) to derivatives/reports/guide.html, and writes
derivatives/reports/viewer.html: every participant's 3D viewer on one page, with a menu to switch
between them. Links are relative, so
the whole derivatives/ folder can be copied elsewhere and opened in a browser.

Usage: make_report.py SUBJECT
"""

import csv
import html
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT") or Path(__file__).resolve().parent.parent)
DERIV = ROOT / "derivatives"
COLUMNS = ["task", "contrast", "runs", "fd_spikes", "nvox_z>3.1", "peak_z", "LI_all", "LI_IFG",
           "LI_temporal", "nvox_R_precentral", "peakz_R_precentral", "nvox_L_temporal_lobe",
           "peakz_L_temporal_lobe", "nvox_R_temporal_lobe", "peakz_R_temporal_lobe", "run_dice"]
IQMS = [("fd_mean", "mean FD (mm)", "{:.2f}"), ("fd_perc", "% vols FD>0.2", "{:.1f}"),
        ("tsnr", "tSNR", "{:.0f}"), ("aor", "outlier fraction", "{:.3f}"),
        ("cnr", "CNR (anat)", "{:.2f}"), ("cjv", "CJV (anat)", "{:.2f}"), ("snr_total", "SNR (anat)", "{:.1f}")]


def rel(path):
    return html.escape(os.path.relpath(path, DERIV / "reports"))


def table(rows, columns):
    head = "".join(f"<th>{html.escape(c)}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(r.get(c, '')))}</td>" for c in columns) + "</tr>"
                   for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


VIEWER_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>3D viewer</title>
<style>
html,body{margin:0;height:100%}
body{display:flex;flex-direction:column;font:14px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;color:#222}
#bar{flex:none;display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;padding:6px 14px;background:#fff;border-bottom:1px solid #ddd}
#bar select{font-size:15px;padding:3px 6px}
#bar button{font-size:15px;padding:2px 10px;border:1px solid #ccc;background:#fafafa;border-radius:4px;cursor:pointer}
#bar .hint{color:#666;font-size:12px}
#frames{flex:1;position:relative;background:#f4f4f2}
#wait{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#666;font-size:16px}
iframe{position:absolute;inset:0;width:100%;height:100%;border:0}
</style></head><body>
<div id="bar">
<label for="who"><b>Participant</b></label>
<button id="prev" type="button" title="Previous participant">&#8249;</button>
<select id="who"></select>
<button id="next" type="button" title="Next participant">&#8250;</button>
<a id="report" href="#">Report</a>
<span class="hint">The task, conditions, threshold and camera angle are kept when you switch participant.</span>
</div>
<div id="frames"><div id="wait"></div></div>
<div id="list" hidden>__LIST__</div>
<script>
const items = [...document.querySelectorAll("#list a")].map(a => ({sub:a.textContent, url:a.getAttribute("href")}));
const who = document.getElementById("who"), holder = document.getElementById("frames");
for (const it of items) who.add(new Option("sub-" + it.sub, it.sub));
const KEEP = 3;  // viewers kept loaded, so going back to a recent participant is instant
const frames = {};  // participant -> {el, ready, pending settings, last shown}
let current = null, clock = 0;

function send(sub, state) {  // hand settings to a viewer, now or once it has loaded
  const f = frames[sub];
  if (f.ready) f.el.contentWindow.postMessage({type:"setState", state}, "*");
  else f.pending = state;
}

function choose(sub) {
  if (sub === current || !items.some(it => it.sub === sub)) return;
  const before = frames[current];
  current = sub;
  who.value = sub;
  history.replaceState(null, "", "#" + sub);
  document.getElementById("report").setAttribute("href", "sub-" + sub + ".html");
  document.getElementById("wait").textContent = "Loading sub-" + sub + "…";
  if (!frames[sub]) {
    const el = document.createElement("iframe");
    el.title = "3D viewer, sub-" + sub;
    el.src = items.find(it => it.sub === sub).url;
    holder.appendChild(el);
    frames[sub] = {el, ready:false, pending:null};
  }
  frames[sub].shown = ++clock;
  for (const [k, f] of Object.entries(frames)) f.el.style.visibility = k === sub ? "visible" : "hidden";
  const loaded = Object.keys(frames).sort((a, b) => frames[b].shown - frames[a].shown);
  for (const k of loaded.slice(KEEP)) { frames[k].el.remove(); delete frames[k]; }
  if (before && before.ready) before.el.contentWindow.postMessage({type:"getState"}, "*");  // answered below
}

window.addEventListener("message", e => {
  const sub = Object.keys(frames).find(k => frames[k].el.contentWindow === e.source);
  if (!sub || !e.data) return;
  if (e.data.type === "ready") {
    frames[sub].ready = true;
    if (frames[sub].pending) send(sub, frames[sub].pending);
    frames[sub].pending = null;
  }
  if (e.data.type === "state" && sub !== current) send(current, e.data.state);
});

const step = d => choose(items[(items.findIndex(it => it.sub === current) + d + items.length) % items.length].sub);
who.addEventListener("change", () => choose(who.value));
document.getElementById("prev").addEventListener("click", () => step(-1));
document.getElementById("next").addEventListener("click", () => step(1));
window.addEventListener("hashchange", () => choose(location.hash.slice(1)));
choose(items.some(it => it.sub === location.hash.slice(1)) ? location.hash.slice(1) : items[0].sub);
</script>
</body></html>
"""


def viewer_page():
    """derivatives/reports/viewer.html: every participant's 3D viewer, one at a time, with a menu."""
    viewers = sorted((DERIV / "surface").glob("sub-*/sub-*_desc-3d_viewer.html"))
    if not viewers:
        return None
    out = DERIV / "reports" / "viewer.html"
    links = "".join(f"<a href='{rel(v)}'>{html.escape(v.parent.name[4:])}</a>" for v in viewers)
    out.write_text(VIEWER_PAGE.replace("__LIST__", links))
    return out


def main(sub):
    out = DERIV / "reports" / f"sub-{sub}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = [f"<h1>sub-{sub}</h1>"]
    viewer = DERIV / "surface" / f"sub-{sub}" / f"sub-{sub}_desc-3d_viewer.html"
    if viewer_page() and viewer.exists():
        parts.append(f"<p><a href='viewer.html#{sub}'>3D viewer</a>: this participant's maps on a model that "
                     "turns and zooms, with a menu to switch to the other participants.</p>")
    guide = ROOT / "docs" / "report_guide.html"
    if guide.exists():  # how to read every table and figure, with images from this folder's reports
        shutil.copyfile(guide, out.parent / "guide.html")
        parts.append("<p><a href='guide.html'>How to read this report</a>: every table, figure and "
                     "viewer control explained.</p>")

    fmriprep = DERIV / "fmriprep" / f"sub-{sub}.html"
    parts.append("<h2>Preprocessing</h2><ul>")
    if fmriprep.exists():
        extra_fp = sorted((DERIV / "fmriprep").glob(f"sub-{sub}_*.html"))
        lbl = "fMRIPrep report (ses-01)" if extra_fp else "fMRIPrep report"
        parts.append(f"<li><a href='{rel(fmriprep)}'>{lbl}</a> (registration, distortion correction, "
                     "motion, signal dropout)</li>")
        for fp in extra_fp:
            tag = fp.stem.split(f"sub-{sub}_", 1)[1]
            parts.append(f"<li><a href='{rel(fp)}'>fMRIPrep report ({html.escape(tag)})</a></li>")
    parts.append("</ul>")

    qc_rows = []
    for j in sorted((DERIV / "mriqc").glob(f"sub-{sub}/**/sub-{sub}_*.json")):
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
                         f"The <a href='viewer.html#{sub}'>3D viewer</a> can be turned and zoomed, and shows any "
                         "two conditions of a task against each other, not only the contrasts pictured here.</p>")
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

    rest_dir = DERIV / "rest" / f"sub-{sub}"
    rest_summary = rest_dir / f"sub-{sub}_rest_summary.tsv"
    if rest_summary.exists():
        with rest_summary.open() as f:
            rrows = list(csv.DictReader(f, delimiter="\t"))
        parts.append("<h2>Resting-state functional connectivity (hcprest)</h2><p>Task-free seed-based functional "
                     "connectivity computed on this participant's own cortical surface (5 mm surface smoothing, "
                     "24 motion params, 10 combined-mask aCompCor, cortical global signal, 0.01–0.10 Hz bandpass, "
                     "FD &gt; 0.5 mm frame censoring; Fisher-z averaged across AP and PA runs). "
                     "<code>split_half_r</code> is the whole-cortex spatial correlation between run 1 (AP) and run 2 (PA) "
                     "excluding the seed. Also in the <a href='viewer.html#{sub}'>3D viewer</a> (under "
                     "<i>Resting-state FC (hcprest)</i>).</p>".format(sub=sub))
        rest_runs_tsv = rest_dir / f"sub-{sub}_rest_runs.tsv"
        if rest_runs_tsv.exists():
            with rest_runs_tsv.open() as f:
                parts.append(table(list(csv.DictReader(f, delimiter="\t")),
                                   ["run", "tr_s", "n_trs", "duration_min", "good_trs", "censored_trs", "fd_mean_mm", "fd_thr_mm"]))
        parts.append("<p></p>" + table(rrows, ["seed", "title", "runs", "total_min", "split_half_r",
                                               "contra_homolog_mean_r", "contra_homolog_peak_r",
                                               "pct_cortex_r>0.25", "top_task_match"]))
        rest_corrob = rest_dir / f"sub-{sub}_rest_task_corrob.tsv"
        if rest_corrob.exists() and rest_corrob.stat().st_size > 3:
            with rest_corrob.open() as f:
                crows = list(csv.DictReader(f, delimiter="\t"))
            parts.append("<details><summary>Resting-state vs task surface-map spatial correlations (click to expand)</summary>"
                         + table(crows, ["seed", "task_contrast", "r_whole_cortex", "r_R_precentral",
                                         "r_L_temporal", "r_R_temporal"]) + "</details>")
        surface = DERIV / "surface" / f"sub-{sub}"
        rpngs = [(r["title"], surface / f"sub-{sub}_seed-{r['seed']}_surface.png") for r in rrows]
        rpngs = [(t, p) for t, p in rpngs if p.exists()]
        if rpngs:
            parts.append("<div class='restgrid'>"
                         + "".join(f"<div><h3>{html.escape(t)}</h3><a href='{rel(p)}'><img src='{rel(p)}'></a></div>"
                                   for t, p in rpngs)
                         + "</div>")

    myelin_png = DERIV / "surface" / f"sub-{sub}" / f"sub-{sub}_desc-myelin_surface.png"
    if myelin_png.exists():
        parts.append("<h2>Myelin map (T1w/T2w)</h2><p>Ratio of the T1w to the T2w image on this subject's own "
                     "surface, a standard proxy for cortical myelin (HCP approach: raw images, so the coil bias "
                     "cancels; a linear trend left in white matter is divided out; sampled at 20-80% cortical depth; "
                     "4 mm FWHM on the surface). 1 = the subject's median over cortex. Heavily myelinated cortex "
                     "(primary motor, somatosensory, auditory and visual) should stand out and can help mark the "
                     "precentral gyrus's borders. Also in the 3D viewer (last item in the task menu).</p>"
                     f"<a href='{rel(myelin_png)}'><img src='{rel(myelin_png)}' style='max-width:800px'></a>")

    style = ("body{font-family:sans-serif;margin:2em;max-width:1600px} img{width:100%;margin:4px 0} "
             "table{border-collapse:collapse;font-size:13px} td,th{border:1px solid #ccc;padding:3px 6px} "
             ".pair{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px} "
             ".restgrid{display:grid;grid-template-columns:1fr 1fr;gap:12px}")
    out.write_text(f"<!doctype html><meta charset='utf-8'><title>sub-{sub}</title><style>{style}</style>"
                   + "\n".join(parts))
    print(out)


if __name__ == "__main__":
    main(sys.argv[1].removeprefix("sub-"))
