"""Exploratory temporal GLS with uncertainty estimated in residual block directions.

The covariance shape is learned from other locations, after projecting the
covariance components through the design's residual space. This is a pooled,
energy-normalized restricted likelihood criterion, not exact per-site REML.
Conditional on a fixed correct whitening transform and Gaussian noise, the
residual block projection supplies an independent chi-square scale estimate.
Neither that assumption nor between-run independence is guaranteed in vivo.
"""

import numpy as np
from scipy import special
from scipy.linalg import cho_solve, cholesky, null_space, orth, solve_triangular
from scipy.optimize import minimize

AR = (-0.35, 0.2, 0.4, 0.65, 0.85, 0.95)
GAUSS = (1.2, 3, 7)


# Candidate lag-covariance basis: white noise, AR(1) decays, and Gaussian kernels.
def components(n):
    lag = abs(np.subtract.outer(np.arange(n), np.arange(n)))
    return np.stack([np.eye(n)] + [a**lag for a in AR] + [np.exp(-0.5 * (lag / s) ** 2) for s in GAUSS])


def whitening(x, training, groups=()):
    """Learn a positive definite covariance mixture in units of TR."""
    if np.linalg.matrix_rank(x) != x.shape[1] or len(x) <= x.shape[1] + 2:
        raise ValueError("Insufficient design rank or residual degrees of freedom")
    # Project onto the residual subspace so fitted task effects do not bias noise estimation.
    P = null_space(x.T)
    u = P.T @ training
    k = len(u)
    scale = np.sqrt((u * u).mean(0))
    if not np.isfinite(scale).all() or np.any(scale <= 1e-10) or not len(scale):
        raise ValueError("Invalid training series")
    u /= scale
    S = u @ u.T / u.shape[1]
    basis = list(components(len(x)))
    # Separate random amplitude component for each repeated condition.
    # Singletons have no identifiable variance in the residual subspace.
    for group in groups:
        cov = group @ group.T
        if group.shape[1] < 2 or np.trace(P.T @ cov @ P) < 1e-9:
            raise ValueError("Unidentifiable block variance component")
        basis.append(cov * len(x) / np.trace(cov))
    basis = np.stack(basis)
    m = (P.T @ basis @ P).reshape(len(basis), -1)

    def f(theta):
        v = (theta @ m).reshape(k, k)
        l = cholesky(v, lower=True, check_finite=False)
        inv = cho_solve((l, True), np.eye(k), check_finite=False)
        loss = 2 * np.log(np.diag(l)).sum() + (inv * S).sum()
        grad = inv - inv @ S @ inv
        return loss / k, (m @ grad.ravel()) / k

    r = minimize(
        f,
        np.ones(len(m)) / len(m),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.001, 4)] + [(0, 4)] * (len(m) - 1),
        options={"ftol": 1e-10, "gtol": 1e-7, "maxls": 50},
    )
    if not r.success or not np.isfinite(r.fun):
        raise ValueError(r.message)
    w = r.x / r.x.sum()
    v = np.einsum("i,ijk->jk", w, basis)
    # Lower-triangular inverse Cholesky factor gives the whitening matrix W.
    return solve_triangular(cholesky(v, lower=True), np.eye(len(v)), lower=True), w


def operators(x, b, c, W):
    """Return linear effect and residual projections plus variance multipliers."""
    xw = W @ x
    if np.linalg.matrix_rank(xw) != xw.shape[1]:
        raise ValueError("Rank-deficient whitened model")
    pinv = np.linalg.pinv(xw)
    a = np.atleast_2d(c) @ pinv
    wb = W @ b
    residual = wb - xw @ (pinv @ wb)
    # Orthonormal basis for block-to-block variation left after removing the mean design.
    basis = orth(residual, rcond=1e-6)
    if basis.shape[1] < 2 or np.linalg.norm(basis.T @ xw) > 1e-6 * np.linalg.norm(xw):
        raise ValueError("Insufficient independent residual block directions")
    return a @ W, basis.T @ W, (a * a).sum(1)[:, None]


# Compute whitened contrast effects and block-scale variance per site.
def fit(op, y):
    effect, residual, scale = op
    var = scale * np.mean((residual @ y) ** 2, axis=0)
    if np.any(var <= 0) or not np.isfinite(var).all():
        raise ValueError("Invalid block variance")
    return effect @ y, var, len(residual)


def combine(results):
    """Equal run weights. Return effect, variance, Welch df and signed normal equivalent."""
    n = len(results)
    effect = sum(b for b, v, d in results) / n
    var = sum(v for b, v, d in results) / n**2
    df = var**2 / (sum(v**2 / d for b, v, d in results) / n**4)
    t = effect / np.sqrt(var)
    # Map Welch t-statistics to equivalent normal z-scores preserving sign.
    z = -np.sign(t) * special.ndtri(special.stdtr(df, -abs(t)))
    if np.any(var <= 0) or not np.isfinite(z).all() or not np.isfinite(df).all():
        raise ValueError("Invalid combined statistics")
    return effect, var, df, z


def run_z(effects):
    """Sensitivity analysis only. Requires independent, identically distributed normal run effects."""
    if len(effects) < 2:
        raise ValueError("Run t requires repeated runs")
    sd = np.std(effects, axis=0, ddof=1)
    if np.any(sd <= 0):
        raise ValueError("Degenerate between-run scale")
    t = np.mean(effects, axis=0) * np.sqrt(len(effects)) / sd
    return -np.sign(t) * special.ndtri(special.stdtr(len(effects) - 1, -abs(t)))
