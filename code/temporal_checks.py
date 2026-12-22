"""Check the actual map values against saved run estimates and validate diagnostic inventories."""

import json

import firstlevel as fl
import nibabel as nib
import numpy as np
import pandas as pd
import temporal
import temporal_model as tm
import validate as val
from temporal_simulation import N_TEST, SCENARIOS


# Load a saved volume or L/R surface map and check its grid/support against runs.npz.
def read_map(folder, stem, archive, domain):
    if domain == "volume":
        img = nib.load(folder / f"{stem}.nii.gz")
        mask = archive["mask"]
        data = img.get_fdata()
        if not np.allclose(img.affine, archive["affine"]) or np.any(data[~mask] != 0):
            raise ValueError(f"Grid or mask mismatch for {stem}")
        return data[mask]
    values = []
    for h in "LR":
        z = nib.load(folder / f"{stem}_hemi-{h}.shape.gii").darrays[0].data
        if not np.array_equal(np.isfinite(z), archive[h]):
            raise ValueError(f"Wrong surface support for {stem} {h}")
        values.append(z[archive[h]])
    return np.concatenate(values)


# Recompute z-maps from saved run estimates and verify diagnostic tables are complete.
def verify(sub, tasks, fast=False):
    root = val.OUT / f"sub-{sub}" / "temporal"
    count = 0
    for task in sorted(tasks):
        bolds = val.block_runs(sub, task)
        runs = [b.name.split("_space-")[0] for b in bolds]
        n = len(runs)
        if not runs:
            print(f"WARNING: sub-{sub} {task}: no run has enough blocks for the block GLS; nothing to check", flush=True)
            if any((fl.OUT / f"sub-{sub}" / "temporal").glob(f"*/{task}/*")):
                raise ValueError(f"Block GLS maps for {task} without a run to make them from")
            continue
        n_usable = len(fl.usable_runs(sub, task))
        names = list(fl.all_contrasts(fl.TASKS[task]))
        if not fast:
            visits = [val.session_of(p) or "unknown" for p in bolds]
            unique = set(visits)
            counts = [visits.count(v) for v in unique]
            for file, pairs in (
                ("across_visits", len(unique) * (len(unique) - 1) // 2),
                ("matched_agreement", sum(k * (k - 1) // 2 for k in counts)),
            ):
                if pairs:
                    df = pd.read_csv(root / f"{file}.tsv", sep="\t")
                    actual = df[df.task == task].contrast.value_counts().to_dict()
                    if actual != {name: pairs for name in fl.TASKS[task]["contrasts"]}:
                        raise ValueError(f"Missing repeatability checks for {task}")

        sim = pd.read_csv(root / "simulation" / f"{task}.tsv", sep="\t")
        methods = ["legacy_ar1", "block_gls"] + (["run_t"] if n > 1 else [])
        if (
            set(zip(sim.scenario, sim.method)) != {(s, m) for s in SCENARIOS for m in methods}
            or len(sim) != len(SCENARIOS) * len(methods)
            or not (sim.n == N_TEST).all()
            or not (sim.contrast == names[0]).all()
            or not (sim.task == task).all()
            or not sim[["positive", "negative", "central95"]].apply(lambda x: x.between(0, 1)).all().all()
        ):
            raise ValueError(f"Incomplete simulation for {task}")
        for domain in ["volume"] if fast else ["volume", "surface"]:
            maps = fl.OUT / f"sub-{sub}" / "temporal" / domain / task
            checks = root / domain / task
            tab = pd.read_csv(checks / "summary.tsv", sep="\t")
            models = json.loads((checks / "model.json").read_text())
            if (
                list(tab.contrast) != names
                or len(models) != 2 * n
                or [(m["run"], m["fold"]) for m in models] != [(r, j) for r in runs for j in range(2)]
            ):
                raise ValueError(f"Wrong task, contrast or fold inventory for {task}")
            for seed, draws in [(0, val.N_PERMUTATIONS), (temporal.SEED, temporal.DRAWS)]:
                d = pd.read_csv(checks / f"draws-{seed}.tsv", sep="\t")
                if (
                    list(d.draw) != list(range(draws))
                    or not np.isfinite(d).all().all()
                    or not (d.n == sum(m["train_sites"] for m in models[:2])).all()
                    or not d.positive.between(0, 1).all()
                    or not d.negative.between(0, 1).all()
                ):
                    raise ValueError(f"Incomplete {domain} stress diagnostic for {task}")
            with np.load(maps / "runs.npz") as a:
                if list(a["names"]) != names or list(a["runs"]) != runs:
                    raise ValueError(f"Incorrect archive for {task}")
                if domain == "surface":
                    for h in "LR":
                        path = (
                            maps.parents[2]
                            / "estimates"
                            / f"sub-{sub}_task-{task}_hemi-{h}_desc-runs.shape.gii"
                        )
                        # The count covers every usable run; the block GLS may have used fewer of them.
                        common = nib.load(path).darrays[0].data == n_usable
                        if not (np.array_equal(a[h], common) if n == n_usable else a[h][common].all()):
                            raise ValueError(f"Incomplete common mask for {task} {h}")
                e = a["effect"].astype(float)
                v = a["variance"].astype(float)
                if not np.isfinite(e).all() or not np.isfinite(v).all() or (v <= 0).any():
                    raise ValueError(f"Invalid {domain} run estimates")
                for i, row in tab.iterrows():
                    name = row.contrast
                    # Independently recompute combined Welch or run-t z-scores to check saved files.
                    for run_t in [False, True] if n > 1 else [False]:
                        if run_t:
                            stat = e[:, i].mean(0) / e[:, i].std(0, ddof=1) * np.sqrt(n)
                            df = n - 1
                        else:
                            s = v[:, i].sum(0)
                            stat = e[:, i].sum(0) / np.sqrt(s)
                            df = s**2 / ((v[:, i] ** 2) / a["df"][:, None]).sum(0)
                        predicted = tm.t_to_z(stat, df)
                        stem = name + ("_run-t" if run_t else "") + "_stat-z"
                        actual = read_map(maps, stem, a, domain)
                        np.testing.assert_allclose(
                            actual, predicted, atol=1e-6, rtol=1e-6, err_msg=f"{domain}/{task}/{stem}"
                        )
                        total = row.run_t_positive if run_t else row.positive
                        if len(actual) != row.n or not (
                            np.sum(actual > fl.Z_THRESHOLD + 1e-6)
                            <= total
                            <= np.sum(actual > fl.Z_THRESHOLD - 1e-6)
                        ):
                            raise ValueError(f"Incorrect extent in {task} {stem}")
                        count += 1 if domain == "volume" else 2
    print(f"Checked {count} temporal map files against run estimates", flush=True)
