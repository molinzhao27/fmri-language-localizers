"""Known-null and injected-signal checks using actual run designs, synthetic time series only."""

import argparse
from functools import lru_cache

import firstlevel as fl
import numpy as np
import pandas as pd
import temporal
import temporal_model as tm
import validate as val
from nilearn.glm.contrasts import compute_contrast
from nilearn.glm.first_level import run_glm
from scipy.stats import binomtest, norm

SCENARIOS = [
    "white",
    "AR40",
    "mixed",
    "variable_blocks",
    "heterogeneous_AR",
    "unequal_blocks",
    "unequal_blocks_hetero",
    "shared_condition",
    "shared_visit",
]
N_TEST = 65536
N_TRAIN = 4096
SEED = 379421
INJECTION = 0.5
RESPONSE = 3.0  # mean response to every block, in noise SDs (about what visual cortex shows in smoothed data)


@lru_cache(maxsize=64)
def _ar1_cholesky(n, rho):
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    return np.linalg.cholesky(rho**lag)


@lru_cache(maxsize=64)
def _mixed_cholesky(n):
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    return np.linalg.cholesky(0.64 * np.eye(n) + 0.36 * 0.85**lag)


def simulate(r, scenario, rng, n):
    """Synthetic series: noise of the given scenario plus one response shared by every block of every
    condition, control blocks included. The response cancels in a contrast between conditions, unless
    the model leaves one of them out and lets it leak in."""
    return noise_series(r, scenario, rng, n) + RESPONSE * r.b.sum(axis=1)[:, None]


# Generate noise for a given autocorrelation or block-variability scenario.
def noise_series(r, scenario, rng, n):
    u = rng.standard_normal((r.n, n))
    if scenario == "white":
        return u
    if scenario == "mixed":
        return _mixed_cholesky(r.n) @ u
    if scenario == "heterogeneous_AR":
        for j, rho in enumerate([0.1, 0.7]):
            u[:, j::2] = _ar1_cholesky(r.n, rho) @ u[:, j::2]
        return u
    y = _ar1_cholesky(r.n, 0.4) @ u
    if scenario in ("variable_blocks", "unequal_blocks", "unequal_blocks_hetero"):
        noise = 0.5 * rng.standard_normal((r.b.shape[1], n))
        if scenario in ("unequal_blocks", "unequal_blocks_hetero"):
            # Stress failure of a common block variance. Normalize signal by r.c[0].max()
            # so fractional contrasts (e.g. (a + b + c)/3 - (d + e)/2) still select positive blocks.
            pos_scale = float(np.max(r.c[0]))
            if pos_scale <= 0:
                raise ValueError("Contrast has no positive weight for unequal_blocks scenario")
            signal = (r.x @ r.c[0]) / pos_scale
            selected = (r.b.T @ signal) / (r.b * r.b).sum(0) > 0.5
            if not np.any(selected):
                raise ValueError("No blocks selected in unequal_blocks scenario")
            if scenario == "unequal_blocks":
                noise[selected] *= 3
            else:
                # Spatially heterogeneous block-variance imbalance: complementary halves inflate
                # opposite block subsets so a single pooled condition variance cannot match all sites.
                noise[selected, 0::2] *= 3
                if np.any(~selected):
                    noise[~selected, 1::2] *= 3
        y += r.b @ noise
    if scenario == "shared_condition":
        # A run-specific shift shared by every block of one condition lies
        # entirely inside the fitted design and defeats residual calibration.
        for col in np.flatnonzero(r.c[0]):
            y += r.x[:, col, None] * rng.normal(0, 0.3, size=n)
    return y


# Benchmark AR(1), block GLS, and run-t tail rates and signal recovery across scenarios.
def run(sub, task, n=N_TEST):
    runs, _ = temporal.designs(sub, task)
    if not runs:
        return
    if any(abs(r.c[0].sum()) > 1e-9 for r in runs):
        raise ValueError(f"The first contrast of {task} is not a difference between conditions; its null isn't simulated")
    rows = []
    for ix, scenario in enumerate(SCENARIOS):
        rng = np.random.default_rng([SEED, list(fl.TASKS).index(task), ix])
        fits = []
        old = None
        rho = []
        visit_effects = {}
        for r in runs:
            train = simulate(r, scenario, rng, N_TRAIN)
            y = simulate(r, scenario, rng, n)
            c = r.c[0]
            if scenario == "shared_visit":
                # The same random deviation recurs in every run of one visit, keyed by
                # (visit, column name) so differing column order across runs still aligns.
                col_names = getattr(r, "x_cols", [str(i) for i in range(r.x.shape[1])])
                for col in np.flatnonzero(c):
                    key = (r.visit, col_names[col])
                    if key not in visit_effects:
                        visit_effects[key] = (
                            rng.normal(0, 0.3, size=N_TRAIN),
                            rng.normal(0, 0.3, size=n),
                        )
                    train += r.x[:, col, None] * visit_effects[key][0]
                    y += r.x[:, col, None] * visit_effects[key][1]
            W, _ = tm.whitening(r.x, train, r.groups.values(), tr=r.tr)
            op = tm.operators(r.x, r.b, c, W, r.groups.values())
            fits.append(tm.fit(op, y))
            # The added signal is in the model space and leaves the residual scale unchanged.
            injected = y[:, :30] + (r.x @ c)[:, None] * INJECTION / (c @ c)
            b, v, _ = tm.fit(op, injected)
            np.testing.assert_allclose(b, fits[-1][0][:, :30] + INJECTION, atol=1e-9)
            np.testing.assert_allclose(v, fits[-1][1][:, :30], atol=1e-9)
            labels, results = run_glm(y, r.x, noise_model="ar1", random_state=0)
            rho.append(labels.astype(float).mean())
            con = compute_contrast(labels, results, c)
            old = con if old is None else old + con
            del labels, results, con
        b, v, _df, new = tm.combine(fits)
        methods = [("legacy_ar1", old.z_score()), ("block_gls", new.ravel())]
        if len(runs) > 1:
            methods.append(("run_t", tm.run_z([e for e, _, _ in fits]).ravel()))
        for method, z in methods:
            if not np.isfinite(z).all():
                raise ValueError("Invalid simulated z")
            count = int((z > fl.Z_THRESHOLD).sum())
            ci = binomtest(count, n).proportion_ci()
            rows.append(
                {
                    "task": task,
                    "contrast": next(iter(runs[0].contrasts)),
                    "scenario": scenario,
                    "method": method,
                    "n": n,
                    "positive": count / n,
                    "negative": (z < -fl.Z_THRESHOLD).mean(),
                    "ci_low": ci.low,
                    "ci_high": ci.high,
                    "central95": (abs(z) <= norm.isf(0.025)).mean(),
                    "estimated_ar1": np.mean(rho) if method == "legacy_ar1" else np.nan,
                    "recovered_effect": b.mean() + INJECTION if method == "block_gls" else np.nan,
                    "detected": (
                        tm.combine([(e + INJECTION, var, d) for e, var, d in fits])[3] > fl.Z_THRESHOLD
                    ).mean()
                    if method == "block_gls"
                    else np.nan,
                }
            )
        print(
            task,
            scenario,
            [
                (
                    row["method"],
                    round(row["positive"] / temporal.NOMINAL, 2),
                    round(row["negative"] / temporal.NOMINAL, 2),
                )
                for row in rows[-len(methods) :]
            ],
            flush=True,
        )
    out = val.OUT / f"sub-{sub}" / "temporal" / "simulation"
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(out / f"{task}.tsv", sep="\t", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("subject")
    p.add_argument("--task", choices=list(fl.TASKS))
    args = p.parse_args()
    for task in [args.task] if args.task else fl.TASKS:
        run(args.subject.removeprefix("sub-"), task)
