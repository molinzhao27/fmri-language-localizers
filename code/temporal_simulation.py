"""Known-null and injected-signal checks using actual run designs, synthetic time series only."""

import argparse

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
    "shared_condition",
    "shared_visit",
]
N_TEST = 65536
N_TRAIN = 4096
SEED = 379421
INJECTION = 0.5


# Generate synthetic time series for a given autocorrelation or block-variability scenario.
def simulate(r, scenario, rng, n):
    lag = np.abs(np.subtract.outer(np.arange(r.n), np.arange(r.n)))
    u = rng.standard_normal((r.n, n))
    if scenario == "white":
        return u
    if scenario == "mixed":
        cov = 0.64 * np.eye(r.n) + 0.36 * 0.85**lag
        return np.linalg.cholesky(cov) @ u
    if scenario == "heterogeneous_AR":
        for j, rho in enumerate([0.1, 0.7]):
            u[:, j::2] = np.linalg.cholesky(rho**lag) @ u[:, j::2]
        return u
    y = np.linalg.cholesky(0.4**lag) @ u
    if scenario in ("variable_blocks", "unequal_blocks"):
        noise = 0.5 * rng.standard_normal((r.b.shape[1], n))
        if scenario == "unequal_blocks":
            # Stress failure of a common block variance. Inflate response variation
            # on blocks overlapping the first contrast's positive canonical column.
            signal = r.x @ r.c[0]
            noise[(r.b.T @ signal) / (r.b * r.b).sum(0) > 0.5] *= 3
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
                # The same random deviation recurs in every run of one visit.
                # A single-visit task cannot separate it from a stable response.
                cols = np.flatnonzero(c)
                if r.visit not in visit_effects:
                    visit_effects[r.visit] = [rng.normal(0, 0.3, (len(cols), k)) for k in (N_TRAIN, n)]
                for signals, shifts in zip((train, y), visit_effects[r.visit]):
                    signals += r.x[:, cols] @ shifts
            W, _ = tm.whitening(r.x, train, r.groups.values())
            op = tm.operators(r.x, r.b, c, W)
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
