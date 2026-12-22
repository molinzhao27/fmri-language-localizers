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
import temporal_summary
import html
import json
import os
import shutil
import sys
import urllib.parse
from pathlib import Path

import lesion_seg

ROOT = Path(os.environ.get("PROJECT") or Path(__file__).resolve().parent.parent)
DERIV = ROOT / "derivatives"
COLUMNS = ["task", "contrast", "runs", "fd_spikes", "nvox_z>3.1", "peak_z", "LI_all", "LI_IFG",
           "LI_temporal", "nvox_R_precentral", "peakz_R_precentral", "nvox_L_temporal_lobe",
           "peakz_L_temporal_lobe", "nvox_R_temporal_lobe", "peakz_R_temporal_lobe", "run_dice"]
IQMS = [("fd_mean", "mean FD (mm)", "{:.2f}"), ("fd_perc", "% vols FD>0.2", "{:.1f}"),
        ("tsnr", "tSNR", "{:.0f}"), ("aor", "outlier fraction", "{:.3f}"),
        ("cnr", "CNR (anat)", "{:.2f}"), ("cjv", "CJV (anat)", "{:.2f}"), ("snr_total", "SNR (anat)", "{:.1f}")]


# Return a URL-quoted, HTML-escaped path relative to derivatives/reports/.
def rel(path):
    rel_path = Path(os.path.relpath(path, DERIV / "reports")).as_posix()
    return html.escape(urllib.parse.quote(rel_path, safe="/"), quote=True)


# Return a URL-quoted, HTML-escaped URL fragment value.
def frag(value):
    return html.escape(urllib.parse.quote(str(value), safe=""), quote=True)


# Render a list of row dicts as an escaped HTML table.
def table(rows, columns):
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in columns)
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
<span class="hint">Check the selected model after switching participants. Older reports only have AR(1).</span>
</div>
<div id="frames"><div id="wait"></div></div>
<div id="list" hidden>__LIST__</div>
<script>
const items = [...document.querySelectorAll("#list a")].map(a => ({sub:a.textContent, url:a.getAttribute("href"), block:a.dataset.block==="1"}));
const who = document.getElementById("who"), holder = document.getElementById("frames");
for (const it of items) who.add(new Option("sub-" + it.sub, it.sub));
const KEEP = 2;  // viewers kept loaded, so going back to the previous participant is instant
const frames = {};  // participant -> {el, ready, pending settings, last shown}
let current = null, clock = 0;

function send(sub, state) {  // hand settings to a viewer, now or once it has loaded
  const f = frames[sub];
  if (state && !items.find(it => it.sub === sub).block && ["block","blockVolume","runT"].includes(state.version))
    state = {...state, version: state.version === "blockVolume" ? "smoothed" : "surface"};
  if (f.ready) f.el.contentWindow.postMessage({type:"setState", state}, "*");
  else f.pending = state;
}

function choose(sub) {
  if (sub === current || !items.some(it => it.sub === sub)) return;
  const before = frames[current];
  current = sub;
  who.value = sub;
  history.replaceState(null, "", "#" + encodeURIComponent(sub));
  document.getElementById("report").setAttribute("href", "sub-" + encodeURIComponent(sub) + ".html");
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
  for (const k of loaded.slice(KEEP)) { frames[k].el.src = "about:blank"; frames[k].el.remove(); delete frames[k]; }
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
const hashSub = () => { try { return decodeURIComponent(location.hash.slice(1)); } catch { return location.hash.slice(1); } };
window.addEventListener("hashchange", () => choose(hashSub()));
choose(items.some(it => it.sub === hashSub()) ? hashSub() : items[0].sub);
</script>
</body></html>
"""


def _viewer_has_block(viewer_path):
    """Detect embedded block/temporal models from the viewer HTML's META JSON.

    Falls back to derivatives/firstlevel/<sub_dir>/temporal/surface only if META
    cannot be located or parsed (e.g. placeholder files in unit tests).
    """
    marker = b"const META = "
    try:
        size = viewer_path.stat().st_size
        with viewer_path.open("rb") as f:
            tail_bytes = min(size, 8 * 1024 * 1024)
            f.seek(size - tail_bytes)
            buf = f.read()
            idx = buf.rfind(marker)
            if idx == -1 and tail_bytes < size:
                f.seek(0)
                buf = f.read()
                idx = buf.rfind(marker)
        if idx != -1:
            meta, _ = json.JSONDecoder().raw_decode(buf[idx + len(marker):].decode("utf-8"))
            if isinstance(meta, dict) and isinstance(meta.get("tasks"), list):
                return int(any(
                    ver in pair.get("versions", {})
                    for task in meta["tasks"]
                    for pair in task.get("pairs", [])
                    for ver in ("block", "blockVolume", "runT")
                ))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, AttributeError):
        pass
    return int((DERIV / "firstlevel" / viewer_path.parent.name / "temporal" / "surface").is_dir())


def has_viewer(sub):
    """Whether surface_report.py made this participant's 3D viewer (not with --fast, nor without any maps)."""
    return (DERIV / "surface" / f"sub-{sub}" / f"sub-{sub}_desc-3d_viewer.html").exists()


def viewer_page():
    """derivatives/reports/viewer.html: every participant's 3D viewer, one at a time, with a menu."""
    viewers = sorted((DERIV / "surface").glob("sub-*/sub-*_desc-3d_viewer.html"))
    if not viewers:
        return None
    out = DERIV / "reports" / "viewer.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    links = "".join(
        f"<a data-block='{_viewer_has_block(v)}' href='{rel(v)}'>{html.escape(v.parent.name[4:])}</a>"
        for v in viewers
    )
    out.write_text(VIEWER_PAGE.replace("__LIST__", links))
    return out


LESION_IQMS = [("snr_total", "SNR", "{:.2f}"), ("cnr", "CNR", "{:.2f}"), ("efc", "EFC", "{:.3f}"),
               ("fber", "FBER", "{:.0f}"), ("fwhm_avg", "FWHM (vox)", "{:.2f}"), ("inu_med", "INU median", "{:.3f}"),
               ("qi_1", "QI 1", "{:.4f}"), ("cjv", "CJV", "{:.3f}")]


def fmt(value, spec="{:.2f}"):
    return "n/a" if value is None else spec.format(value)


def lesion_section(sub, deriv=None):
    """Lesion segmentation and QC for the active mask, or [] without one."""
    deriv = DERIV if deriv is None else deriv
    m = lesion_seg.active_lesion_metrics(deriv, sub)
    if m is None:
        return []
    reviewed = m["source"] == "reviewed"
    source = "Reviewed (human-edited mask)" if reviewed else "nnU-Net ATLASv2 (automated, unreviewed)"
    # The segmentation's own record says whether it was brain-masked. A reviewed mask never is.
    auto_path = lesion_seg.metrics_path(deriv, sub, "nnunet")
    auto = json.loads(auto_path.read_text()) if auto_path.is_file() else {}
    masking = {True: " and restricted to a SynthStrip brain mask", False: ", without a brain mask"}.get(
        auto.get("brain_masked"), "")
    parts = ["<h2 id=\"lesion\">Lesion Segmentation &amp; QC</h2>",
             f"<p>Source: <b>{html.escape(source)}</b>. Chronic T1w model of Truzman, Lambon Ralph &amp; Halai (2026): "
             "nnU-Net v2.3.1 ensemble of 3d_fullres and 3d_fullres_resenc (ATLAS v2, folds 0–4), "
             f"postprocessed{masking}. A reviewed mask "
             "(<code>desc-reviewed_mask.nii.gz</code>) always takes precedence. The mask is passed to fMRIPrep "
             "as a cost-function mask for template registration and is drawn with purple cross-hatching on the "
             "surface panels and in the 3D viewer.</p>"]
    if m.get("stale"):
        parts.append("<div class='warning fail'><strong>Lesion metrics are out of date</strong> for the mask on "
                     f"disk. Run <code>code/lesion_seg.py metrics {html.escape(sub)}</code> in the analysis image."
                     "</div>")
        return parts
    if m.get("small_lesion_lt20cm3"):
        size = "10" if m.get("very_small_lesion_lt10cm3") else "20"
        parts.append("<div class='warning fail'><strong>Small-lesion caution: segmented volume "
                     f"{m['volume_cm3']:.2f} cm³ &lt; {size} cm³.</strong> Truzman et al. (2026) report lower "
                     "agreement with manual tracing for lesions below 20 cm³, and lowest below 10 cm³. Check every "
                     "slice for missed or false-positive voxels before using this mask"
                     + (" (no lesion voxels were detected)" if m.get("voxel_count") == 0 else "") + ".</div>")
    parts.append("<p class='warning'><b>Review reminder.</b> Check periventricular voxels and enlarged ventricles: "
                 "the model can label ventricular CSF or ex vacuo dilatation as lesion and miss periventricular "
                 "white-matter damage. Masks from healthy controls are expected false positives. FreeSurfer "
                 "surfaces may cross or skip lesion cavities. Research use only.</p>")
    hemi, x_mid = m.get("hemisphere_cm3") or {}, float(m.get("hemisphere_x_mid_mm") or 0)
    rows = [{"volume (cm³)": fmt(m.get("volume_cm3")), "% brain": fmt(m.get("pct_brain_volume")),
             f"left, x < {x_mid:.1f} mm (cm³)": fmt(hemi.get("left")),
             f"right, x ≥ {x_mid:.1f} mm (cm³)": fmt(hemi.get("right")),
             "components": m.get("component_count", ""), "brain volume (cm³)": fmt(m.get("brain_volume_cm3"), "{:.0f}"),
             "voxels removed by brain mask": "n/a" if m.get("brain_mask_voxels_removed") is None
             else m["brain_mask_voxels_removed"],
             "caution flags": ", ".join(m.get("caution_flags", [])) or "none"}]
    parts.append(table(rows, list(rows[0])))
    parts.append("<p>Left and right are split at the "
                 + ("centre of the brain mask" if m.get("hemisphere_basis") == "brain_centroid_ras_x" else "scanner x = 0")
                 + " (x increases to the right).</p>")
    components = [{"id": c["id"], "volume (cm³)": fmt(c["volume_cm3"], "{:.3f}"), "voxels": c["voxel_count"],
                   "centroid RAS (mm)": ", ".join(f"{v:.1f}" for v in c["centroid_ras"])}
                  for c in m.get("components", [])[:10]]
    if components:
        parts.append("<details><summary>Largest components (26-connected, up to 10)</summary>"
                     + table(components, list(components[0])) + "</details>")
    iqm = m.get("mriqc_t1w") or {}
    if iqm:
        row = {label: spec.format(iqm[k]) for k, label, spec in LESION_IQMS if k in iqm}
        parts.append("<p>MRIQC quality of the segmented T1w (low SNR/CNR or high INU, EFC or CJV can degrade "
                     "segmentation):</p>" + table([row], list(row)))
    png = lesion_seg.qc_png_path(deriv, sub)
    if png.exists():
        parts.append("<p>Axial, coronal and sagittal slices through the largest component (red fill, yellow "
                     "outline; neurological convention: left hemisphere on the left — L/R on axial and coronal, "
                     f"P/A on sagittal):</p><a href='{rel(png)}'><img src='{rel(png)}' "
                     "style='max-width:960px'></a>")
    return parts


def rest_method(runs, seeds):
    """Sentences on how the resting maps were made, read from the tables written with them.

    Tables of older code versions lack some columns. What is missing tells which rule that code used.
    """
    used = [r for r in runs if r.get("status", "used") == "used"]
    fields = set(runs[0]) if runs else set()
    seed_fields = set(seeds[0]) if seeds else set()
    values = lambda key: sorted({r[key] for r in used if r.get(key)}, key=lambda v: (len(v), v))
    span = lambda key: "–".join(dict.fromkeys(values(key)[::max(1, len(values(key)) - 1)]))
    out = []
    if used:
        high = span("high_pass_hz") or "0.01"  # fixed before it was recorded
        low = span("low_pass_hz") if "low_pass_hz" in fields else "0.1"
        band = f"{high}–{low} Hz band-pass" if low else f"high-pass only at {high} Hz (no low-pass)"
        out.append(f"Filter: {band}, projected out together with the nuisance terms.")
        if values("motion_terms"):
            out.append(f"Nuisance terms: {span('motion_terms')} motion, {span('acompcor_terms')} combined-mask aCompCor, "
                       "cortical global signal with its derivative, and a linear trend.")
        if values("std_dvars_thr"):
            out.append(f"Censoring: frames with FD above {span('fd_thr_mm')} mm or standardized DVARS above "
                       f"{span('std_dvars_thr')}, plus one frame on either side unless the run fell back to a "
                       "smaller model.")
        fallback = [f"{r['run']} ({r['note']})" for r in used if r.get("note", "").startswith("Fallback")]
        if fallback:
            out.append("Fallback models: " + "; ".join(fallback) + ".")
        skipped = [f"{r['run']} ({r.get('note', '')})" for r in runs if r not in used]
        if skipped:
            out.append("Runs without data in the maps: " + "; ".join(skipped) + ".")
        if len(used) == 1:
            out.append("One usable run: nothing is averaged, and there is no split-half comparison.")
        else:
            weights = "; ".join(f"{r['run']} {r['run_weight']}" for r in used if r.get("run_weight"))
            rule = ("effective degrees of freedom of the whole cortex minus 3, at least 1"
                    if "effective_dof" in fields else "residual dimensions")
            out.append(f"Averaging: Fisher z over {len(used)} runs, weighted by {rule}"
                       + (f" ({weights})" if weights else "") + ".")
            if "split_half" in seed_fields:
                halves = sorted({r["split_half"] for r in seeds if r["split_half"]})
            elif "effective_dof" in fields:
                pes = sorted({r.get("pe", "") for r in used})
                halves = [f"phase encoding {pes[0]} vs {pes[1]}" if len(pes) == 2 else "alternate runs"]
            else:
                halves = ["the first two usable runs"]
            if halves:
                out.append("split_half_r is the whole-cortex spatial correlation, without the seed, between maps "
                           f"averaged within each half: {' or '.join(halves)}.")
    versions = sorted({r["method_version"] for r in seeds if r.get("method_version")})
    if versions:
        out.append("Z maps divide the averaged Fisher z by its standard error, from the effective degrees of freedom "
                   "of each seed–vertex pair (z_dof_median is the median over cortex). They are "
                   "about standard normal for independent stationary series, too large where both are confined to a "
                   "narrow band, and uncorrected for the number of vertices.")
        out.append(f"Method version {', '.join(versions)}.")
    else:
        out.append("Method version not recorded: these maps come from an older version of resting_state.py."
                   + (" Its Z maps used one effective degrees of freedom for the whole cortex, which overstates Z "
                      "where the signal is mostly low-frequency." if "effective_dof" in fields else ""))
    return out


def rest_section(sub, rest_dir=None):
    """Build the resting tables and panels independently of task model selection."""
    parts = []
    if rest_dir is None:
        rest_dir = DERIV / "rest" / f"sub-{sub}"

    def rows(name):
        path = rest_dir / f"sub-{sub}_{name}.tsv"
        if not path.exists() or path.stat().st_size <= 3:
            return []
        with path.open() as f:
            return list(csv.DictReader(f, delimiter="\t"))

    if not (rest_dir / f"sub-{sub}_rest_summary.tsv").exists():
        if rows("rest_runs"):  # resting_state.py found no usable run
            left_out = "".join(f"<li><b>{html.escape(r['run'])}</b>: "
                               f"{html.escape(r.get('note') or 'no reason recorded')}</li>" for r in rows("rest_runs"))
            parts.append("<h2>Resting-state functional connectivity (hcprest)</h2><div class='warning'><strong>No "
                         f"resting-state run is usable, so there are no maps</strong><ul>{left_out}</ul></div>")
    else:
        seeds, runs = rows("rest_summary"), rows("rest_runs")
        sensitivity, coverage, corrob = rows("gsr_sensitivity"), rows("seed_coverage"), rows("rest_task_corrob")
        parts.append("<h2>Resting-state functional connectivity (hcprest)</h2><p>Task-free seed-based functional "
                     "connectivity computed on this participant's own cortical surface (5 mm surface smoothing). "
                     + (f"Also in the <a href='viewer.html#{frag(sub)}'>3D viewer</a> (under "
                        "<i>Resting-state FC (hcprest)</i>)." if has_viewer(sub) else "") + "</p>")
        parts.append("<ul>" + "".join(f"<li>{html.escape(line)}</li>" for line in rest_method(runs, seeds)) + "</ul>")
        missing = [f"<li>{html.escape(r['title'])}: {html.escape(r['status'])}, no maps</li>"
                   for r in seeds if r.get("status", "ok") != "ok"]
        missing += [f"<li>{html.escape(r['title'])}: estimated without {html.escape(r['lost_runs'])}</li>"
                    for r in seeds if r.get("status", "ok") == "ok" and r.get("lost_runs")]
        if missing:
            parts.append("<div class='warning'><strong>Seeds with too little usable cortex</strong> (fewer than 5 "
                         f"vertices with signal in a run)<ul>{''.join(missing)}</ul></div>")
        if sensitivity:
            parts.append("<p>Seed vertices and a 5 mm mesh margin are excluded from spatial "
                         "comparisons. Hatching uses resting signal in each hemisphere and flags weak signal in "
                         "any run. Same-visit agreement does not test between-day stability.</p>")
            parts.append("<details><summary>Global signal regression and DVARS sensitivity</summary>" +
                         table(sensitivity, ["run","seed","map_r_with_vs_without_gsr","map_r_with_vs_without_dvars"]) +
                         "</details>")
        if coverage:
            parts.append("<p>Seeds use anatomical labels. Posterior MTG and STG use the same anatomical "
                         "boundary as the production analysis. HCP labels are group atlas projections. "
                         "The dorsal precentral half is a hand proxy. Overlapping seeds are dependent. "
                         "This is a native-surface analysis, separate from HCP preprocessing.</p>"
                         "<details><summary>Seed coverage by run</summary>"
                         "<p>Counts are cortical vertices. Valid signal exceeds 10% of the hemisphere median. "
                         "Weak signal is below 40%, including missing coverage.</p>" +
                         table(coverage, [c for c in ("run", "seed", "hemi", "vertices", "valid", "weak", "estimated")
                                          if c in coverage[0]]) + "</details>")
        if runs:
            columns = ["run", "status", "residual_dim", "effective_dof", "run_weight", "note", "censor_mode",
                       "motion_terms", "acompcor_terms", "high_pass_hz", "low_pass_hz", "pe", "startup",
                       "std_dvars_thr", "additional_frames_dvars", "tr_s", "n_trs", "duration_min", "good_trs",
                       "censored_trs", "fd_mean_mm", "fd_thr_mm"]
            if "censor_mode" in runs[0]:
                parts.append("<p>Fewer than 40 residual dimensions indicate low degrees of freedom. Startup frames "
                             "remain censored in all modes. Skipped runs contribute no data.</p>")
            parts.append(table(runs, [c for c in columns if c in runs[0]]))
        columns = ["seed", "title", "runs", "total_min", "split_half_r", "contra_homolog_mean_r",
                   "contra_homolog_peak_r", "pct_cortex_r>0.25", "top_task_match"]
        if seeds:
            columns += [c for c in ("status", "lost_runs", "z_dof_median") if c in seeds[0]]
        if seeds and "lesion_overlap_pct" in seeds[0]:
            columns += ["lesion_overlap_pct", "lesion_flagged"]
            parts.append("<p>Seeds with at least 25% of their vertices in the lesion are flagged "
                         "(<code>lesion_flagged</code>). Lesioned cortex is left out of the global signal.</p>")
        parts.append("<p>Task matches and spatial correlations below use the original AR(1) surface maps.</p>"
                     + table(seeds, columns))
        if corrob:
            parts.append("<details><summary>Resting-state vs task surface-map spatial correlations (click to expand)</summary>"
                         + table(corrob, [c for c in ("seed", "task_contrast", "r_whole_cortex", "r_L_precentral",
                                                      "r_R_precentral", "r_L_temporal", "r_R_temporal")
                                          if c in corrob[0]]) + "</details>")
        surface = DERIV / "surface" / f"sub-{sub}"
        rpngs = [(r["title"], surface / f"sub-{sub}_seed-{r['seed']}_surface.png")
                 for r in seeds if r.get("status", "ok") == "ok"]
        rpngs = [(t, p) for t, p in rpngs if p.exists()]
        if rpngs:
            parts.append("<div class='restgrid'>"
                         + "".join(f"<div><h3>{html.escape(t)}</h3><a href='{rel(p)}'><img src='{rel(p)}'></a></div>"
                                   for t, p in rpngs)
                         + "</div>")

    return parts


def excluded_runs(rows):
    """Preprocessed task runs left out of the maps, with the recorded reasons, or "" if none are."""
    left_out = [r for r in rows if r.get("used") == "no"]
    if not left_out:
        return ""
    task = lambda r: r["run"].split("_task-")[-1].split("_")[0]
    lost = sorted({task(r) for r in left_out} - {task(r) for r in rows if r.get("used") != "no"})
    items = "".join(f"<li><b>{html.escape(r['run'])}</b>: "
                    f"{html.escape(r.get('exclusion_reason') or 'no reason recorded')}</li>" for r in left_out)
    return ("<div class='warning'><strong>Runs left out of the task maps</strong>"
            f"<ul>{items}</ul>Run counts and coverage hatching refer to the remaining runs."
            + (f" <b>No usable run, so no maps: {html.escape(', '.join(lost))}.</b>" if lost else "") + "</div>")


# Assemble the participant HTML report linking QC, validation, task maps, rest FC, and myelin.
def main(sub):
    out = DERIV / "reports" / f"sub-{sub}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    sub_html = html.escape(sub)
    sub_frag = frag(sub)
    parts = [f"<h1>sub-{sub_html}</h1>"]
    if viewer_page() and has_viewer(sub):
        parts.append(f"<p><a href='viewer.html#{sub_frag}'>3D viewer</a>: this participant's maps on a model that "
                     "turns and zooms, with a menu to switch to the other participants.</p>")
    guide = ROOT / "docs" / "report_guide.html"
    if guide.exists():  # how to read every table and figure, with images from this folder's reports
        shutil.copyfile(guide, out.parent / "guide.html")
        parts.append("<p><a href='guide.html'>How to read this report</a>: every table, figure and "
                     "viewer control explained.</p>")

    parts.append(temporal_summary.section(sub,DERIV,rel,table))
    fmriprep = DERIV / "fmriprep" / f"sub-{sub}.html"
    extra_fp = sorted((DERIV / "fmriprep").glob(f"sub-{sub}_*.html")) if fmriprep.parent.is_dir() else []
    fmriprep_rest = DERIV / "fmriprep_hcprest" / f"sub-{sub}.html"
    extra_fp_rest = (
        sorted((DERIV / "fmriprep_hcprest").glob(f"sub-{sub}_*.html"))
        if fmriprep_rest.parent.is_dir() else []
    )
    fp_links = []
    if fmriprep.exists():
        lbl = "fMRIPrep report (initial pass)" if extra_fp else "fMRIPrep report"
        fp_links.append(
            f"<li><a href='{rel(fmriprep)}'>{html.escape(lbl)}</a> (registration, distortion correction, "
            "motion, signal dropout)</li>"
        )
        for fp in extra_fp:
            tag = fp.stem.split(f"sub-{sub}_", 1)[1]
            fp_links.append(f"<li><a href='{rel(fp)}'>fMRIPrep report ({html.escape(tag)})</a></li>")
    if fmriprep_rest.exists():
        lbl_rest = "fMRIPrep report (hcprest, initial pass)" if extra_fp_rest else "fMRIPrep report (hcprest)"
        fp_links.append(
            f"<li><a href='{rel(fmriprep_rest)}'>{html.escape(lbl_rest)}</a> (resting-state preprocessing: "
            "registration, distortion correction, motion, signal dropout)</li>"
        )
        for fp in extra_fp_rest:
            tag = fp.stem.split(f"sub-{sub}_", 1)[1]
            fp_links.append(f"<li><a href='{rel(fp)}'>fMRIPrep report (hcprest, {html.escape(tag)})</a></li>")
    parts.append("<h2>Preprocessing</h2><ul>" + "".join(fp_links) + "</ul>")

    if len(fp_links) > 1:
        parts.append("<p>Each preprocessing page covers a separate pass. Use run summaries and the verified "
                     "inventory below. Boilerplate Methods text can describe other scans.</p>")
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
        head = "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)
        body = "".join(
            "<tr>"
            + "".join(
                f"<td>{r.get(c, '') if c == 'scan' else html.escape(str(r.get(c, '')))}</td>"
                for c in cols
            )
            + "</tr>"
            for r in qc_rows
        )
        parts.append(f"<h2>Scan quality (MRIQC)</h2><table><tr>{head}</tr>{body}</table>")
    parts.extend(lesion_section(sub))

    checks = DERIV / "validation" / f"sub-{sub}"
    validation = checks / f"sub-{sub}_validation.tsv"
    surface_checks = checks / f"sub-{sub}_surface_calibration.tsv"
    rows = []
    if validation.exists():
        with validation.open() as f:
            rows.extend(csv.DictReader(f, delimiter="\t"))
    if surface_checks.exists():
        with surface_checks.open() as f:
            rows.extend(csv.DictReader(f, delimiter="\t"))
    if rows:
        if any(r["result"].startswith(("WARN", "FAIL")) for r in rows):
            parts.insert(1, "<p class='warning'><b>Research maps only.</b> Quality checks flagged this analysis. "
                         "The z &gt; 3.1 display threshold is uncorrected. Colored areas cannot establish "
                         "word decoding, functional borders or a safe implant location.</p>")
        failures = [r for r in rows if r["result"].startswith("FAIL") and r["result"] != "FAIL (known cause)"]
        if failures:
            items = "".join(f"<li><b>{html.escape(r['check'])}</b> {html.escape(r['detail'])}</li>"
                            for r in failures)
            parts.insert(1, "<div class='warning fail'><strong>FAIL — Review before interpreting maps</strong>"
                            f"<ul>{items}</ul></div>")
        parts.append("<h2>AR model diagnostics and controls</h2><p>Check positive controls and recorded response hand by visit. "
                     "Each synthetic design adds a shuffled block contrast to the real model. A null-test WARN means "
                     "that the mean fraction above threshold exceeds twice the expected fraction. These are "
                     "calibration diagnostics. They do not provide corrected significance for individual locations. "
                     "Timing scores are exploratory and depend on the hemodynamic response. INDETERMINATE means that no "
                     "onset shift stood out, so the timing was neither confirmed nor questioned. SKIP means that a check "
                     "could not be run; the detail says why.</p>"
                     + table(rows, ["check", "result", "detail"]))
    for suffix, title, note in [
        ("behavior", "Recorded behavior",
         "Counts describe scored trial responses. The motor regressors below can include extra key events. "
         "Reading RT is relative to the probe. Missing production responses leave engagement and motor "
         "confounding unresolved. No response was required for the auditory and covert completion tasks."),
        ("stimuli", "Production task balance",
         "Photo matches count shared stimulus IDs within each visit. Pooled matching can hide differences "
         "between visits. Neighbor pairs count distinct unordered transitions between task blocks out of "
         "15 possible pairs. Four-item displays are counted using multiple-space separators in the logs."),
        ("visits", "Cross-visit replication", "AR(1) spatial correlations and Dice use vertices observed in all runs."),
        ("block_visits", "Production effects by visit",
         "Unsmoothed native surface region means. Separate block coefficients were averaged within run, "
         "then within visit. Values are percent signal differences. The p column is an exploratory two-sided "
         "maximum-statistic sign check across the whole table, assuming independent symmetric visit errors. "
         "Two visits can only resolve p ≥ 0.5. Projected HCP labels are group estimates. "
         "Covert tasks cannot establish attempted-speech decoding. Picture sets may differ between visits."),
        ("preprocessing", "Run provenance", "Distortion correction checked against the actual fMRIPrep summaries.")]:
        path = checks / f"sub-{sub}_{suffix}.tsv"
        if path.exists():
            with path.open() as f:
                data = list(csv.DictReader(f, delimiter="\t"))
            if data:
                cols = [k for k in data[0] if not k.endswith("_sha256")]
                if suffix == "preprocessing":
                    note += " Session hand takes precedence over participant defaults. Check long readouts and extended phase FOV for residual distortion and dropout. The per-run summaries are the source for correction methods."
                parts.append(f"<h2>{html.escape(title)}</h2><p>{html.escape(note)}</p>" + table(data, cols))
    spatial = checks / f"sub-{sub}_spatial.tsv"
    if spatial.exists():
        with spatial.open() as f:
            data = list(csv.DictReader(f, delimiter="\t"))
        if data:
            limits = sum(r.get("at_limit") == "True" for r in data)
            parts.append("<h2>Regional alignment and coverage</h2>"
                         f"<p>{limits} of {len(data)} profiles reached the ±7 mm search limit. "
                         "Shift is the offset giving the highest gray–white contrast along one image axis. "
                         "A boundary maximum, negative contrast at zero or large change with the subset "
                         "indicates an unreliable estimate. No shifts were applied. The aligned subsets "
                         "require at least 70% median signal in the BOLD reference or time series respectively, and an absolute normal projection above 0.5. "
                         "Weak areas are below 40% of hemisphere median signal. Rest uses the weaker run. "
                         "The HCP label is projected from fsaverage. The posterior temporal cutoff uses "
                         "the inferior postcentral–supramarginal boundary.</p><details><summary>Show profiles</summary>"
                         + table(data, list(data[0])) + "</details>")
    check_pngs = sorted(checks.glob(f"sub-{sub}_check-*.png")) if checks.is_dir() else []
    if check_pngs:
        parts.append("<p>Positive-control slice figures (neurological convention: left hemisphere on the left — "
                     "L/R on coronal and axial, P/A on sagittal; |z| &gt; 3.1, uncorrected):</p>")
        for png in check_pngs:
            parts.append(f"<a href='{rel(png)}'><img src='{rel(png)}' style='width:49%'></a>")

    first = DERIV / "firstlevel" / f"sub-{sub}"
    motor = first / f"sub-{sub}_run_qc.tsv"
    if motor.exists():
        with motor.open() as f:
            q = list(csv.DictReader(f,delimiter="\t"))
        columns = ["run","motor_source","presses","status","spikes","start_time_s","aCompCor"]
        columns += [c for c in ("used", "exclusion_reason") if q and c in q[0]]  # absent in older results
        parts.append("<h2>Task regressors</h2><p>Press counts describe modeled motor events. "
                     "Missing logs leave motor confounding unresolved. Zero recorded presses do not establish inactivity. "
                     "EvLab probe timestamps and matched ALM diaries take precedence over scored-trial counts.</p>"
                     + excluded_runs(q) + table(q, columns))
    summary = first / f"sub-{sub}_summary.tsv"
    if summary.exists():
        with summary.open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        parts.append("<h2>Original AR(1) activation summary</h2><p>Voxels at z &gt; 3.1. LI = laterality index "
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
            parts.append("<h2>Original AR(1) maps on the cortical surface</h2><p>Each task's main contrast on this subject's own "
                         "pial surface (FreeSurfer, native T1w space, full resolution; not inflated or "
                         "normalized). z-values are averaged over 6 depths between the white and pial surfaces "
                         "and shown where |z| &gt; 3.1, uncorrected. Left: smoothed 5 mm in the volume; middle: fit on the "
                         "surface and smoothed 5 mm along the cortex, which doesn't blur across the two sides of a "
                         "sulcus; right: unsmoothed. "
                         "<b>Hatching</b> marks incomplete run coverage on surface fits, missing data or weak BOLD signal (signal loss near the sinuses and "
                         "skull base, mostly ventral temporal and orbitofrontal): no color there does not mean "
                         "no activation. "
                         + (f"The <a href='viewer.html#{sub_frag}'>3D viewer</a> can be turned and zoomed, and shows any "
                            "two conditions of a task against each other, not only the contrasts pictured here."
                            if has_viewer(sub) else "") + "</p>")
            for r in rows:
                pngs = [png for q, png in panels if q is r]  # fixed columns: volume, surface, unsmoothed
                if not any(png.exists() for png in pngs):
                    continue
                parts.append(f"<h3>{html.escape(r['task'])}: {html.escape(r['contrast'])}</h3><div class='pair'>"
                             + "".join(f"<a href='{rel(png)}'><img src='{rel(png)}'></a>" if png.exists() else "<div></div>"
                                       for png in pngs)
                             + "</div>")
        else:  # no FreeSurfer surfaces (fMRIPrep --fast): fall back to slices
            parts.append("<h2>Maps</h2><p>Slice views in native T1w space (neurological convention: left hemisphere "
                         "on the left — L/R on axial slices, P/A on sagittal slices; |z| &gt; 3.1, uncorrected).</p>")
            for r in rows:
                stem = f"sub-{sub}_task-{r['task']}_contrast-{r['contrast']}"
                parts.append(f"<h3>{html.escape(r['task'])}: {html.escape(r['contrast'])}</h3>")
                for suffix in ("", "_view-sagittal"):
                    png = first / "figures" / f"{stem}{suffix}.png"
                    if png.exists():
                        parts.append(f"<a href='{rel(png)}'><img src='{rel(png)}'></a>")

    parts.extend(rest_section(sub))

    myelin_png = DERIV / "surface" / f"sub-{sub}" / f"sub-{sub}_desc-myelin_surface.png"
    if myelin_png.exists():
        parts.append("<h2>Myelin map (T1w/T2w)</h2><p>Ratio of the T1w to the T2w image on this subject's own "
                     "surface, a standard proxy for cortical myelin (HCP approach: raw images, so the coil bias "
                     "cancels; a linear trend left in white matter is divided out; sampled at 20-80% cortical depth; "
                     "4 mm FWHM on the surface). 1 = the subject's median over cortex. Heavily myelinated cortex "
                     "(primary motor, somatosensory, auditory and visual) should stand out and can help mark the "
                     "precentral gyrus's borders. Also in the 3D viewer (last item in the task menu).</p>"
                     f"<a href='{rel(myelin_png)}'><img src='{rel(myelin_png)}' style='max-width:800px'></a>")

    style = (".warning{border-left:4px solid #b27325;background:#fff6e8;padding:12px}body{font-family:sans-serif;margin:2em;max-width:1600px} img{width:100%;margin:4px 0} "
             ".warning.fail{border-color:#b91c1c;background:#fee2e2;color:#881717}"
             "table{border-collapse:collapse;font-size:13px} td,th{border:1px solid #ccc;padding:3px 6px} "
             ".pair{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px} "
             ".restgrid{display:grid;grid-template-columns:1fr 1fr;gap:12px}")
    out.write_text(f"<!doctype html><meta charset='utf-8'><title>sub-{sub_html}</title><style>{style}</style>"
                   + "\n".join(parts))
    print(out)


if __name__ == "__main__":
    main(sys.argv[1].removeprefix("sub-"))
