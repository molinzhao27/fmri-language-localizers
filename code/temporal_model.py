"""Exploratory temporal GLS with uncertainty estimated in residual block directions.

The covariance shape is learned from other locations, after projecting the
covariance components through the design's residual space. This is a pooled,
energy-normalized restricted likelihood criterion, not exact per-site REML.
Conditional on a fixed correct whitening transform and Gaussian noise, the
residual block projection supplies an independent chi-square scale estimate.
Neither that assumption nor between-run independence is guaranteed in vivo.
"""

import numpy as np
from scipy import special, stats
from scipy.linalg import cho_solve, cholesky, null_space, orth, solve_triangular
from scipy.optimize import minimize

AR = (-0.35, 0.2, 0.4, 0.65, 0.85, 0.95)
GAUSS = (1.2, 3, 7)


# Candidate lag-covariance basis: white noise, AR(1) decays, and Gaussian kernels.
def components(n):
    lag = abs(np.subtract.outer(np.arange(n), np.arange(n)))
    return np.stack([np.eye(n)] + [a**lag for a in AR] + [np.exp(-0.5 * (lag / s) ** 2) for s in GAUSS])


def _residual_space(x, groups=()):
    """Orthonormal basis orthogonal to x and any implicit-baseline condition means."""
    P = null_space(x.T)
    extra = []
    for group in groups:
        r = P.T @ group.sum(axis=1)
        norm = np.linalg.norm(r)
        if norm > 1e-6 * np.linalg.norm(group):
            extra.append(r / norm)
    if extra:
        P = P @ null_space(np.column_stack(extra).T, rcond=1e-6)
    return P


def _t_logsf_tail(x, df):
    """Exact log survival function log P(T_df > x) for finite x > 0, df > 0 via Lentz's beta CF."""
    a = 0.5 * df
    b = 0.5
    log_r = np.log(x) - 0.5 * np.log(df)
    small = log_r <= 0.0
    x_s = np.where(small, x, 0.0)
    x_l = np.where(small, 1.0, x)
    r2 = (x_s / df) * x_s
    inv_r2 = np.where(small, 0.0, (df / x_l) / x_l)
    log_u = np.where(small, -np.log1p(r2), -2.0 * log_r - np.log1p(inv_r2))
    log_1mu = np.where(small, 2.0 * log_r - np.log1p(r2), -np.log1p(inv_r2))
    u = np.where(small, 1.0 / (1.0 + r2), np.exp(log_u))
    one_minus_u = np.where(small, r2 / (1.0 + r2), 1.0 / (1.0 + inv_r2))

    tiny = 1e-300
    c = np.ones_like(u)
    d = one_minus_u + (1.0 - b) * u / (a + 1.0)
    d = 1.0 / np.where(np.abs(d) < tiny, tiny, d)
    h = d.copy()
    for m in range(1, 200):
        num = (m / (a + 2 * m - 1.0)) * ((b - m) / (a + 2 * m)) * u
        d = 1.0 + num * d
        d = 1.0 / np.where(np.abs(d) < tiny, tiny, d)
        c = 1.0 + num / c
        c = np.where(np.abs(c) < tiny, tiny, c)
        h *= d * c
        num = -((a + m) / (a + 2 * m)) * ((a + b + m) / (a + 2 * m + 1.0)) * u
        d = 1.0 + num * d
        d = 1.0 / np.where(np.abs(d) < tiny, tiny, d)
        c = 1.0 + num / c
        c = np.where(np.abs(c) < tiny, tiny, c)
        delta = d * c
        h *= delta
        if np.max(np.abs(delta - 1.0)) < 1e-15:
            break
    # Asymptotic log B(a, 1/2) avoids cancellation in gammaln(a) - gammaln(a + 1/2) for large a.
    a_big = np.where(a >= 100.0, a, 100.0)
    inv_a = 1.0 / a_big
    inv_a2 = inv_a * inv_a
    betaln_asym = (
        0.5 * np.log(np.pi)
        - 0.5 * np.log(a_big)
        + inv_a * (1.0 / 8.0 - inv_a2 * (1.0 / 192.0 - inv_a2 / 640.0))
    )
    log_beta = np.where(a >= 100.0, betaln_asym, special.betaln(a, 0.5))
    return a * log_u + 0.5 * log_1mu - np.log(df) - log_beta + np.log(h)


def t_to_z(t, df):
    """Map Student's t-statistics to signed standard normal z-scores without tail underflow."""
    t, df = np.broadcast_arrays(np.asarray(t, dtype=float), np.asarray(df, dtype=float))
    abs_t = np.abs(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = stats.t.logsf(abs_t, df)
    # Replace extreme finite tails where sf approaches float64 underflow (sf -> 0, logsf -> -inf).
    tail = (
        np.isfinite(abs_t)
        & np.isfinite(df)
        & (df > 0)
        & (abs_t > 0)
        & (~np.isfinite(log_p) | (log_p < -500.0))
    )
    if np.any(tail):
        log_p = np.array(log_p, dtype=float, copy=True)
        log_p[tail] = _t_logsf_tail(abs_t[tail], df[tail])
    with np.errstate(invalid="ignore"):
        z = -np.sign(t) * special.ndtri_exp(log_p)
    z = np.where(np.isposinf(df) & np.isfinite(t), t, z)
    return np.where((t == 0) & (df > 0), 0.0, z)


def whitening(x, training, groups=()):
    """Learn a positive definite covariance mixture in units of TR."""
    x = np.asarray(x, dtype=float)
    groups = [np.asarray(group, dtype=float) for group in groups]
    if np.linalg.matrix_rank(x) != x.shape[1] or len(x) <= x.shape[1] + 2:
        raise ValueError("Insufficient design rank or residual degrees of freedom")
    for group in groups:
        if group.ndim != 2 or group.shape[0] != len(x) or group.shape[1] < 2:
            raise ValueError("Unidentifiable block variance component")
    # Project onto the residual subspace orthogonal to x and any implicit-baseline condition
    # means so deterministic mean responses do not bias noise estimation.
    P = _residual_space(x, groups)
    k = P.shape[1]
    if k <= 2:
        raise ValueError("Insufficient design rank or residual degrees of freedom")
    u = P.T @ training
    scale = np.sqrt((u * u).mean(0))
    if not np.isfinite(scale).all() or np.any(scale <= 1e-10) or not len(scale):
        raise ValueError("Invalid training series")
    u /= scale
    S = u @ u.T / u.shape[1]
    basis = list(components(len(x)))
    # Separate random amplitude component for each repeated condition.
    # Singletons have no identifiable variance in the residual subspace.
    # Retaining full G G' in the covariance preserves the condition-mean random block variance
    # in W while P' (G G') P isolates zero-mean within-condition variance in the likelihood.
    for group in groups:
        cov = group @ group.T
        if np.trace(P.T @ cov @ P) < 1e-9:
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


def operators(x, b, c, W, groups=()):
    """Return linear effect and residual projections plus variance multipliers."""
    x = np.asarray(x, dtype=float)
    b = np.asarray(b, dtype=float)
    if b.ndim != 2 or b.shape[0] != len(x):
        raise ValueError("Invalid block basis shape")
    xw = W @ x
    if np.linalg.matrix_rank(xw) != xw.shape[1]:
        raise ValueError("Rank-deficient whitened model")
    pinv = np.linalg.pinv(xw)
    a = np.atleast_2d(c) @ pinv
    wb = W @ b
    # Remove the whitened design and any implicit-baseline condition means so deterministic
    # mean responses cannot leak into the block-scale residual variance.
    q = orth(xw)
    means = [np.asarray(group, dtype=float) for group in groups]
    if not means:
        means = [b]
    extra = []
    for group in means:
        if group.ndim != 2 or group.shape[0] != len(x):
            raise ValueError("Invalid block group shape")
        ws = W @ group.sum(axis=1)
        r = ws - q @ (q.T @ ws)
        r -= q @ (q.T @ r)
        norm = np.linalg.norm(r)
        if norm > 1e-6 * np.linalg.norm(W @ group):
            extra.append(r / norm)
    if extra:
        u = orth(np.column_stack(extra), rcond=1e-6)
        u -= q @ (q.T @ u)
        q = np.column_stack([q, orth(u, rcond=1e-6)])
    residual = wb - q @ (q.T @ wb)
    residual -= q @ (q.T @ residual)
    # Orthonormal basis for block-to-block variation left after removing the mean design
    # and any implicit-baseline condition means.
    basis = orth(residual, rcond=1e-6)
    if (
        basis.shape[1] < 2
        or np.linalg.norm(basis.T @ xw) > 1e-6 * np.linalg.norm(xw)
        or (q.size and np.linalg.norm(basis.T @ q) > 1e-6 * np.linalg.norm(q))
    ):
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
    z = t_to_z(t, df)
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
    z = t_to_z(t, len(effects) - 1)
    if not np.isfinite(z).all():
        raise ValueError("Invalid run z-scores")
    return z
