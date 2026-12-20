"""Exploratory temporal GLS with uncertainty estimated in residual block directions.

The covariance shape is learned from other locations via profiled restricted
maximum likelihood (profiled REML) in the design's residual subspace, removing
per-site scale nuisance parameters iteratively without spectral-flattening bias.
Conditional on a fixed correct whitening transform and Gaussian noise, the
residual block projection supplies an independent chi-square scale estimate.
Neither that assumption nor between-run independence is guaranteed in vivo.
"""

import numpy as np
from scipy import special, stats
from scipy.linalg import cho_solve, cholesky, null_space, orth, qr, solve_triangular
from scipy.optimize import minimize

AR = (-0.35, 0.2, 0.4, 0.65, 0.85, 0.95)
GAUSS = (1.2, 3, 7)
EXP_SECONDS = (0.6, 1.5, 4.0, 12.0, 30.0)
MATERN32_SECONDS = (2.0, 8.0)
REML_ITERS = 4
WHITE_FLOOR = 1e-3


# Candidate lag-covariance basis: legacy TR-unit AR/Gaussian (tr=None) or seconds-based exp/Matern-3/2.
def components(n, tr=None):
    if n <= 0:
        raise ValueError("Series length must be positive")
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    if tr is None:
        return np.stack(
            [np.eye(n)] + [a**lag for a in AR] + [np.exp(-0.5 * (lag / s) ** 2) for s in GAUSS]
        )
    tr = float(tr)
    if not np.isfinite(tr) or tr <= 0:
        raise ValueError("TR must be a finite positive number")
    tau = lag * tr
    s3 = np.sqrt(3.0)
    mats = [np.eye(n)]
    mats += [np.exp(-tau / s) for s in EXP_SECONDS]
    mats += [(1.0 + s3 * tau / s) * np.exp(-s3 * tau / s) for s in MATERN32_SECONDS]
    return np.stack(mats)


def basis_matrices(n, groups=(), tr=None):
    """Temporal lag-covariance components plus normalized per-condition block covariances."""
    mats = list(components(n, tr=tr))
    for group in groups:
        g = np.asarray(group, dtype=float)
        if g.ndim != 2 or g.shape[0] != n or g.shape[1] < 2 or not np.isfinite(g).all():
            raise ValueError("Unidentifiable block variance component")
        cov = g @ g.T
        tr_cov = float(np.trace(cov))
        if not np.isfinite(tr_cov) or tr_cov <= 0:
            raise ValueError("Unidentifiable block variance component")
        mats.append(cov * n / tr_cov)
    return np.stack(mats)


def _residual_space(x, groups=()):
    """Orthonormal basis orthogonal to x and any implicit-baseline condition means."""
    x = np.asarray(x, dtype=float)
    norms = np.linalg.norm(x, axis=0)
    x_scaled = x / np.where(norms > 0, norms, 1.0)
    P = null_space(x_scaled.T)
    extra = []
    for group in groups:
        r = P.T @ np.asarray(group, dtype=float).sum(axis=1)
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


def whitening(x, training, groups=(), tr=None):
    """Learn a positive definite covariance mixture via iterative profiled REML.

    When `tr` is provided (seconds), the temporal basis uses well-conditioned
    exponential and Matern-3/2 kernels parameterized in seconds; otherwise it
    uses the legacy TR-unit AR/Gaussian basis.
    """
    x = np.asarray(x, dtype=float)
    groups = [np.asarray(group, dtype=float) for group in groups]
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Invalid design matrix")
    col_norms = np.linalg.norm(x, axis=0)
    if (
        np.any(col_norms <= 0)
        or np.linalg.matrix_rank(x / col_norms) != x.shape[1]
        or len(x) <= x.shape[1] + 2
    ):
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
    training = np.asarray(training, dtype=float)
    if training.ndim != 2 or training.shape[0] != len(x) or training.shape[1] == 0:
        raise ValueError("Invalid training series")
    # Filter degenerate (non-finite or zero-variance) training sites; fail only if none remain.
    finite_cols = np.isfinite(training).all(0)
    if not np.any(finite_cols):
        raise ValueError("Invalid training series")
    u = P.T @ training[:, finite_cols]
    scale = np.linalg.norm(u, axis=0) / np.sqrt(k)
    valid = np.isfinite(u).all(0) & np.isfinite(scale) & (scale > 1e-10)
    if not np.any(valid):
        raise ValueError("Invalid training series")
    u = u[:, valid] / scale[valid]
    # Separate random amplitude component for each repeated condition.
    # Singletons have no identifiable variance in the residual subspace.
    # Retaining full G G' in the covariance preserves the condition-mean random block variance
    # in W while P' (G G') P isolates zero-mean within-condition variance in the likelihood.
    for group in groups:
        if np.trace(P.T @ (group @ group.T) @ P) < 1e-9:
            raise ValueError("Unidentifiable block variance component")
    basis = basis_matrices(len(x), groups, tr=tr)
    m = (P.T @ basis @ P).reshape(len(basis), -1)
    n_basis = len(m)
    lower = np.array([WHITE_FLOOR] + [0.0] * (n_basis - 1))
    bounds = [(WHITE_FLOOR, None)] + [(0.0, None)] * (n_basis - 1)
    uniform = np.ones(n_basis) / n_basis
    theta = uniform.copy()
    s = np.ones(u.shape[1])
    eye_k = np.eye(k)

    # Outer profiled-REML iterations: alternate whitening-reweighted sample covariance S(V)
    # with L-BFGS-B optimization of V = sum_j theta_j M_j, removing spectral-flattening bias.
    for it in range(REML_ITERS):
        us = u / s
        S = (us @ us.T) / u.shape[1]

        def f(th):
            v = (th @ m).reshape(k, k)
            try:
                l = cholesky(v, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return np.inf, np.zeros_like(th)
            inv = cho_solve((l, True), eye_k, check_finite=False)
            loss = 2 * np.log(np.diag(l)).sum() + (inv * S).sum()
            grad = inv - inv @ S @ inv
            return loss / k, (m @ grad.ravel()) / k

        def _solve(start):
            return minimize(
                f,
                start,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"ftol": 1e-12, "gtol": 1e-9, "maxls": 50},
            )

        r = _solve(theta)
        if not r.success or not np.isfinite(r.fun):
            r_cold = _solve(uniform)
            if r_cold.success and np.isfinite(r_cold.fun):
                r = r_cold
            elif np.isfinite(r.fun) and r.fun <= f(theta)[0] + 1e-12:
                _, g = f(r.x)
                pg = np.where((r.x <= lower + 1e-12) & (g > 0), 0.0, g)
                if np.max(np.abs(pg)) > 1e-5:
                    raise ValueError(r.message)
            else:
                raise ValueError(r.message)

        w = r.x / r.x.sum()
        theta = np.maximum(w, lower)
        if it < REML_ITERS - 1:
            V = (w @ m).reshape(k, k)
            L_v = cholesky(V, lower=True, check_finite=False)
            z = solve_triangular(L_v, u, lower=True, check_finite=False)
            s = np.linalg.norm(z, axis=0) / np.sqrt(k)
            if not np.isfinite(s).all() or np.any(s <= 0):
                raise ValueError("Invalid whitened training scale")

    v = np.einsum("i,ijk->jk", w, basis)
    # Lower-triangular inverse Cholesky factor gives the whitening matrix W.
    return solve_triangular(cholesky(v, lower=True), np.eye(len(v)), lower=True), w


def operators(x, b, c, W, groups=()):
    """Return linear effect and residual projections plus variance multipliers.

    Pass `W=None` when `x`, `b`, and `groups` have already been pre-multiplied by `W`.
    """
    x = np.asarray(x, dtype=float)
    b = np.asarray(b, dtype=float)
    c2d = np.atleast_2d(np.asarray(c, dtype=float))
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Invalid design matrix")
    if b.ndim != 2 or b.shape[0] != len(x) or not np.isfinite(b).all():
        raise ValueError("Invalid block basis shape")
    if c2d.shape[1] != x.shape[1] or not np.isfinite(c2d).all():
        raise ValueError("Invalid contrast shape")
    if W is None:
        xw = x
        wb = b
    else:
        W = np.asarray(W, dtype=float)
        xw = W @ x
        wb = W @ b
    if xw.shape[0] < xw.shape[1]:
        raise ValueError("Rank-deficient whitened model")
    col_norms = np.linalg.norm(xw, axis=0)
    if not np.isfinite(col_norms).all() or np.any(col_norms <= 0):
        raise ValueError("Rank-deficient whitened model")
    # Column-equilibrated reduced QR avoids squaring condition numbers or losing
    # precision on unscaled confounds.
    xw_scaled = xw / col_norms
    q, r_mat = qr(xw_scaled, mode="economic", check_finite=False)
    svals = np.linalg.svd(r_mat, compute_uv=False)
    tol = svals[0] * max(xw_scaled.shape) * np.finfo(float).eps
    if svals.size != xw.shape[1] or svals[0] <= 0 or int(np.sum(svals > tol)) != xw.shape[1]:
        raise ValueError("Rank-deficient whitened model")
    z = solve_triangular(r_mat, (c2d / col_norms).T, trans="T", lower=False, check_finite=False)
    a = z.T @ q.T
    # Remove the whitened design and any implicit-baseline condition means so deterministic
    # mean responses cannot leak into the block-scale residual variance.
    means = [np.asarray(group, dtype=float) for group in groups]
    if not means:
        means = [b]
    extra = []
    for group in means:
        if group.ndim != 2 or group.shape[0] != len(x):
            raise ValueError("Invalid block group shape")
        wg = group if W is None else (W @ group)
        ws = wg.sum(axis=1)
        r = ws - q @ (q.T @ ws)
        r -= q @ (q.T @ r)
        norm = np.linalg.norm(r)
        if norm > 1e-6 * np.linalg.norm(wg):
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
        or np.linalg.norm(basis.T @ xw_scaled) > 1e-6 * np.linalg.norm(xw_scaled)
        or (q.size and np.linalg.norm(basis.T @ q) > 1e-6 * np.linalg.norm(q))
    ):
        raise ValueError("Insufficient independent residual block directions")
    scale = (z * z).sum(axis=0)[:, None]
    if W is None:
        return a, basis.T, scale
    return a @ W, basis.T @ W, scale


# Compute whitened contrast effects and block-scale variance per site.
def fit(op, y):
    effect, residual, scale = op
    var = scale * np.mean((residual @ y) ** 2, axis=0)
    if np.any(var <= 0) or not np.isfinite(var).all():
        raise ValueError("Invalid block variance")
    return effect @ y, var, len(residual)


def combine(results):
    """Equal run weights. Return effect, variance, Welch df and signed normal equivalent."""
    if not results:
        raise ValueError("combine requires at least one run result")
    n = len(results)
    effect = sum(np.asarray(b, dtype=float) for b, v, d in results) / n
    vs = [np.asarray(v, dtype=float) for _, v, _ in results]
    ds = [np.asarray(d, dtype=float) for _, _, d in results]
    if any(np.any(v <= 0) or not np.isfinite(v).all() for v in vs):
        raise ValueError("Invalid combined statistics")
    if any(np.any(d <= 0) or not np.isfinite(d).all() for d in ds):
        raise ValueError("Invalid combined statistics")
    s = sum(vs)
    var = s / (n * n)
    if np.any(var <= 0) or not np.isfinite(var).all():
        raise ValueError("Invalid combined statistics")
    # Scale-invariant Welch-Satterthwaite degrees of freedom avoiding v**2 / n**4 underflow/overflow.
    df = 1.0 / sum((v / s) ** 2 / d for v, d in zip(vs, ds))
    t = effect / np.sqrt(var)
    # Map Welch t-statistics to equivalent normal z-scores preserving sign.
    z = t_to_z(t, df)
    if not np.isfinite(z).all() or not np.isfinite(df).all():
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
