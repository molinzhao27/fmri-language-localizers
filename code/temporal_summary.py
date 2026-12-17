"""Participant report section for experimental temporal models. Standard library only."""

import csv
import html
import math
import statistics

P = math.erfc(3.1 / math.sqrt(2)) / 2  # one-sided nominal tail probability for z > 3.1


# Read a TSV file into a list of row dicts.
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


# Build the HTML report section comparing AR(1), block GLS, run-t, and calibration checks.
def section(sub, deriv, rel, table):
    prefix = "sub-" + sub
    base = deriv / "validation" / prefix
    root = base / "temporal"
    if not root.exists():
        return ""
    out = [
        """<h2 id="temporal">Block GLS and repeatability</h2>
    <p><b>Exploratory maps. Site-level calibration remains unresolved.</b>
    The block model estimates how noise persists over time and allows different response
    variability for each condition. It estimates uncertainty from variation among blocks
    and uses only locations observed in every run. All maps use an uncorrected display cutoff.
    A shift shared across every block of a condition can look like a task effect.
    The run t comparison uses variation across whole runs. It assumes independent,
    comparable runs and has only one fewer degree of freedom than the number of runs.
    Runs from one visit can share artifacts. Neither analysis controls for searching many locations.</p>"""
    ]
    legacy = read(deriv / "firstlevel" / prefix / f"{prefix}_summary.tsv")
    counts = []
    stress = []
    agreement = []
    matched = read(root / "matched_agreement.tsv") if (root / "matched_agreement.tsv").exists() else []
    sim = []
    for domain in ("volume", "surface"):
        for task_dir in sorted((root / domain).glob("*/")):
            task = task_dir.name
            old_file = "ar1_volume" if domain == "volume" else "surface"
            old = read(base / f"{prefix}_task-{task}_{old_file}_draws.tsv")[1:]
            paired = read(task_dir / "draws-0.tsv")
            other = read(task_dir / "draws-805619.tsv")

            def ratio(rows, col):
                return f"{statistics.mean(float(r[col]) for r in rows) / P:.2f}×"

            stress.append(
                {
                    "Task": task,
                    "Space": domain,
                    "AR(1) +": ratio(old, "fraction"),
                    "GLS same +": ratio(paired, "positive"),
                    "GLS fresh +": ratio(other, "positive"),
                    "GLS fresh −": ratio(other, "negative"),
                }
            )
            rows = read(task_dir / "summary.tsv")
            if domain == "volume":
                for r in rows:
                    match = next(
                        (k for k in legacy if k["task"] == task and k["contrast"] == r["contrast"]), None
                    )
                    if match:
                        counts.append(
                            {
                                "Task": task,
                                "Contrast": r["contrast"],
                                "Runs": match["runs"],
                                "AR(1)": match["nvox_z>3.1"],
                                "GLS": r["positive"],
                                "Run t": r["run_t_positive"] or "—",
                                "Median GLS df": f"{float(r['median_df']):.1f}",
                            }
                        )
            if domain == "surface":
                for row in matched:
                    if row["task"] == task and row["contrast"] == rows[0]["contrast"]:
                        agreement.append(
                            {
                                "Task": task,
                                "Contrast": row["contrast"],
                                "First": row["first"]
                                .removeprefix(prefix + "_")
                                .replace("task-" + task + "_", ""),
                                "Second": row["second"]
                                .removeprefix(prefix + "_")
                                .replace("task-" + task + "_", ""),
                                "AR(1)": f"{float(row['legacy_ar1']):.2%}",
                                "GLS": f"{float(row['block_gls']):.2%}",
                            }
                        )
    out.append(
        "<p>Voxel counts above +3.1. All versions measure the same contrast. "
        "The number of highlighted voxels depends on the model, noise and signal strength.</p>"
    )
    out.append(table(counts, list(counts[0])))
    out.append("""<h3>Block stress test</h3><p>Each number is the observed fraction beyond +3.1 or −3.1
    divided by 0.09676%, the reference probability for one tail. Values near 1× match that reference.
    The first two columns of results use the same 100 draws. The last two use 500 newly seeded draws
    with replacement on the same scans. Regions and hemispheres share noise. The shuffled regressor
    measures residual variation within conditions. Mirrored production blocks make this primarily an
    early versus late comparison. These ratios cannot rescale a real contrast or certify any site.</p>""")
    out.append(table(stress, list(stress[0])))
    if agreement:
        out.append(
            """<h3>Repeat runs within visits</h3><p>Fraction of shared cortical vertices where
        the two run effects differ by more than the model’s two-sided 95% interval for their difference.
        About 5% is expected if the effect is stable and the uncertainty model holds. Genuine variation
        in performance can also change this fraction.</p>"""
            + table(agreement, list(agreement[0]))
        )
    if (root / "across_visits.tsv").exists():
        visits = read(root / "across_visits.tsv")
        for row in visits:
            for key in ("dice", "effect_r", "z_r"):
                row[key] = f"{float(row[key]):.3f}" if row[key] else "—"
        out.append(
            """<h3>Independent fits by visit</h3><p>Block GLS on identical cortex in both visits.
        Positive counts and Dice use the same +3.1 display threshold in each visit. Correlations describe
        the whole surface. A stricter model can reduce threshold overlap even for a reproducible effect.
        Similar maps can also reflect repeated confounds. Two visits alone give a minimum two-sided
        exact sign-flip p of 0.5 under independent symmetric visit errors.</p>"""
            + table(visits, list(visits[0]))
        )
    for p in sorted((root / "simulation").glob("*.tsv")):
        data = read(p)
        for scenario in dict.fromkeys(r["scenario"] for r in data):
            group = {r["method"]: r for r in data if r["scenario"] == scenario}

            def tails(key, group=group):
                if key not in group:
                    return "—"
                return " / ".join(f"{float(group[key][k]) / P:.2f}×" for k in ("positive", "negative"))

            sim.append(
                {
                    "Task": p.stem,
                    "Noise": scenario.replace("_", " "),
                    "AR(1) ±": tails("legacy_ar1"),
                    "GLS ±": tails("block_gls"),
                    "Run t ±": tails("run_t"),
                }
            )
    if sim:
        out.append("""<p class="warning"><b>Generalization warning.</b> Simulations with random shifts
        shared by runs in one visit can produce excessive threshold crossings even with the new models.
        This is a test of a possible failure mode. The actual size of any visit effect is unknown.</p>""")
        out.append(
            f"""<details><summary>Known-null simulations with the original task design</summary>
        <p>Positive / negative tail ratios for the first named contrast of each task, using {int(data[0]["n"]):,}
        simulated time series per scenario and separate covariance training data. No task effect was injected
        in these checks. A shared condition shift is a random change in a condition’s response across runs.
        It lies inside the fitted design and escapes within-run variance estimation. Shared visit shifts repeat across all runs of a visit and can also defeat the run t check. Single-run tasks have
        no run t check.</p>"""
            + table(sim, list(sim[0]))
            + "</details>"
        )
    if (root / "rest_challenge.tsv").exists():
        rows = read(root / "rest_challenge.tsv")
        challenge = []
        for task in sorted({r["task"] for r in rows}):
            group = [r for r in rows if r["task"] == task]
            item = {"Task": task, "Sets": sum(r["method"] == "block_gls" for r in group)}
            for key, label in [("legacy_ar1", "AR(1)"), ("block_gls", "GLS"), ("run_t", "Run t")]:
                a = [r for r in group if r["method"] == key]
                item[label] = (
                    " / ".join(
                        f"{statistics.mean(float(r[k]) for r in a):.3%}" for k in ("positive", "negative")
                    )
                    if a
                    else "—"
                )
            challenge.append(item)
        out.append(
            """<details><summary>Task designs applied to resting scans</summary>
        <p>Mean positive / negative tail fractions on sampled cortex. Each set uses nonoverlapping windows
        within a task. Tasks reuse scans. Rest differs in timing, echo time and distortion.
        The same design columns were applied to resampled rest, so the task motion columns do not remove
        rest motion. Few sets and spatially correlated vertices limit this check.</p>"""
            + table(challenge, list(challenge[0]))
            + "</details>"
        )
    panels = sorted((deriv / "surface" / prefix).glob("*_desc-blockGLS_surface.png"))
    if panels:
        out.append("<details><summary>Block GLS surface panels, 5 mm smoothing</summary>")
        for path in panels:
            out.append(
                f'<a href="{rel(path)}"><img style="max-width:100%" loading="lazy" alt="{html.escape(path.stem)}" src="{rel(path)}"></a>'
            )
        out.append("</details>")
    return "".join(out)
