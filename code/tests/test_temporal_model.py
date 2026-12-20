"""Independent checks of the block-scale GLS calculations on synthetic data only."""

import unittest

import numpy as np
import temporal_model as tm
from scipy import special, stats
from scipy.linalg import null_space


class TemporalModelTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(9143)
        n = 48
        # Eight separate blocks, two conditions, fixation gaps, intercept and drift.
        self.blocks = np.repeat(np.eye(8), 6, axis=0)
        self.blocks[::3] = 0
        self.x = np.column_stack(
            [np.ones(n), np.linspace(-1, 1, n), self.blocks[:, ::2].sum(1), self.blocks[:, 1::2].sum(1)]
        )
        self.c = np.array([[0, 0, 1, -1], [0, 0, 1, 0]])
        self.cov = 0.4 ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
        self.L = np.linalg.cholesky(self.cov)
        self.W = np.linalg.inv(self.L)

    def test_gls_against_weighted_normal_equations_and_nested_rss(self):
        y = self.rng.normal(size=(len(self.x), 7))
        op = tm.operators(self.x, self.blocks, self.c, self.W)
        effect, variance, df = tm.fit(op, y)
        precision = np.linalg.inv(self.cov)

        def direct_fit(design):
            v = np.linalg.inv(design.T @ precision @ design)
            beta = v @ design.T @ precision @ y
            residual = y - design @ beta
            return beta, v, (residual * (precision @ residual)).sum(axis=0)

        beta, v, rss = direct_fit(self.x)
        # The added block space has six dimensions. Its sum of squares is
        # the reduction in weighted residual energy when fitting every block.
        full = np.column_stack([self.x[:, :2], self.blocks])
        _, _, rss_full = direct_fit(full)
        self.assertEqual(df, 6)
        ref = np.diag(self.c @ v @ self.c.T)[:, None] * (rss - rss_full) / 6
        np.testing.assert_allclose(effect, self.c @ beta, atol=1e-11)
        np.testing.assert_allclose(variance, ref, atol=1e-11)
        np.testing.assert_allclose(op[1] @ self.x, 0.0, atol=1e-11)
        np.testing.assert_allclose(op[1] @ self.cov @ op[1].T, np.eye(df), atol=1e-11)
        np.testing.assert_allclose(op[0] @ self.cov @ op[1].T, 0.0, atol=1e-11)

    def test_combination_has_equal_run_weights_and_welch_tails(self):
        a = np.array([[4.0, -7.0, 1.0, 40.0]])
        b = np.array([[2.0, 1.0, -1.0, 20.0]])
        va = np.array([[2.0, 5.0, 1.0, 0.2]])
        vb = np.array([[3.0, 1.0, 2.0, 0.3]])
        effect, variance, df, z = tm.combine([(a, va, 5), (b, vb, 13)])
        ref_df = 1 / ((va / (va + vb)) ** 2 / 5 + (vb / (va + vb)) ** 2 / 13)
        ref_t = (a + b) / np.sqrt(va + vb)
        np.testing.assert_allclose(effect, (a + b) / 2)
        np.testing.assert_allclose(variance, (va + vb) / 4)
        np.testing.assert_allclose(df, ref_df)
        np.testing.assert_allclose(stats.norm.sf(abs(z)), stats.t.sf(abs(ref_t), ref_df), rtol=1e-10)
        np.testing.assert_array_equal(np.sign(z), np.sign(ref_t))

    def test_pooled_whitening_on_known_ar1(self):
        train = self.L @ self.rng.normal(size=(len(self.x), 4096))
        w, weights = tm.whitening(self.x, train)
        self.assertTrue(np.all(weights >= 0))
        self.assertAlmostEqual(weights.sum(), 1.0)
        fitted = np.einsum("i,ijk->jk", weights, tm.components(len(self.x)))
        np.testing.assert_allclose(w @ fitted @ w.T, np.eye(len(w)), atol=1e-11)
        self.assertAlmostEqual(fitted[0, 1], 0.4, delta=0.06)
        # Residual covariance estimation must ignore both fitted signal and
        # arbitrary changes in scale from location to location.
        changed = train * self.rng.uniform(0.2, 3, train.shape[1])
        changed += self.x @ self.rng.normal(size=(self.x.shape[1], train.shape[1]))
        w2, _ = tm.whitening(self.x, changed)
        np.testing.assert_allclose(w, w2, atol=2e-5)

    def test_known_whitening_single_run_null_and_injected_signal(self):
        n = 32768
        y = self.L @ self.rng.normal(size=(len(self.x), n))
        op = tm.operators(self.x, self.blocks, self.c[0], self.W)
        fit = tm.fit(op, y)
        _, _, df, z = tm.combine([fit])
        np.testing.assert_allclose(df, 6)
        for threshold in (1.96, 3.1):
            p = stats.norm.sf(threshold)
            for tail in (z, -z):
                self.assertLess(abs((tail > threshold).mean() - p), 5 * np.sqrt(p * (1 - p) / n))
        injected = tm.fit(op, y + self.x[:, [2]] * 1.75)
        np.testing.assert_allclose(injected[0] - fit[0], 1.75, atol=1e-11)
        np.testing.assert_allclose(injected[1], fit[1], atol=1e-11)

    def test_rejects_degenerate_inputs(self):
        singular = np.column_stack([self.x, self.x[:, 0]])
        with self.assertRaises(ValueError):
            tm.whitening(singular, self.blocks)
        with self.assertRaises(ValueError):
            tm.whitening(self.x, np.zeros((len(self.x), 3)))
        with self.assertRaises(ValueError):
            tm.operators(singular, self.blocks, np.ones(5), self.W)
        with self.assertRaises(ValueError):
            tm.operators(self.x, self.blocks[:, :1], self.c, self.W)
        with self.assertRaises(ValueError):
            tm.fit(tm.operators(self.x, self.blocks, self.c, self.W), np.zeros((len(self.x), 2)))

    def test_repeated_condition_components_and_invisible_run_effect(self):
        groups = [self.blocks[:, ::2], self.blocks[:, 1::2]]
        train = self.rng.normal(size=(len(self.x), 4096))
        train += groups[0] @ self.rng.normal(size=(4, 4096))
        w, weights = tm.whitening(self.x, train, groups)
        self.assertGreater(weights[-2], weights[-1])
        op = tm.operators(self.x, self.blocks, self.c, w)
        y = self.rng.normal(size=(len(self.x), 80))
        shift = self.rng.normal(size=80)
        a = tm.fit(op, y)
        b = tm.fit(op, y + self.x[:, 2, None] * shift)
        np.testing.assert_allclose(b[0] - a[0], np.vstack([shift, shift]), atol=1e-10)
        np.testing.assert_allclose(b[1], a[1], atol=1e-10)

    def test_run_t_reference(self):
        e = self.rng.normal(size=(4, 300))
        test = stats.ttest_1samp(e, popmean=0, axis=0)
        expected = stats.norm.isf(test.pvalue / 2) * np.sign(test.statistic)
        np.testing.assert_allclose(tm.run_z(e), expected, atol=1e-10)
        with self.assertRaises(ValueError):
            tm.run_z(e[:1])

    def test_t_to_z_matches_stdtr_and_handles_extreme_tails(self):
        # Normal range matches ndtri(stdtr) to < 1e-11 across small and large df.
        ts = np.array([-20.0, -8.0, -3.1, -1.0, -1e-6, -0.0, 0.0, 1e-6, 1.0, 3.1, 8.0, 20.0])
        for df in (1, 2, 5, 18, 100, 300):
            ref = np.where(ts == 0, 0.0, -np.sign(ts) * special.ndtri(special.stdtr(df, -np.abs(ts))))
            np.testing.assert_allclose(tm.t_to_z(ts, df), ref, atol=1e-11, rtol=1e-11)

        # Extreme tails at df = 300 where stdtr / t.sf underflow float64 to 0.
        df = 300.0
        extreme = np.array([-500.0, -50.0, 50.0, 500.0])
        z = tm.t_to_z(extreme, df)
        self.assertTrue(np.isfinite(z).all())
        np.testing.assert_allclose(z[:2], -z[3:1:-1], atol=1e-13)
        self.assertGreater(z[3], z[2])
        # Independent exact power-series check for log P(T_300 > 500): u = 300 / (300 + 500^2).
        a = df / 2.0
        u = df / (df + 500.0**2)
        poch, series = 1.0, 0.0
        for k in range(25):
            series += poch * (a / (a + k)) * (u**k)
            poch *= (0.5 + k) / (k + 1.0)
        log_p_500 = -a * np.log1p(500.0**2 / df) - np.log(df) - special.betaln(a, 0.5) + np.log(series)
        z_500_ref = -special.ndtri_exp(log_p_500)
        np.testing.assert_allclose(z[3], z_500_ref, rtol=1e-12, atol=1e-12)
        # Normal-tail match for |t| = 50, df = 300 where stdtr is still finite.
        z_50_ref = -special.ndtri(special.stdtr(df, -50.0))
        np.testing.assert_allclose(z[2], z_50_ref, rtol=1e-11, atol=1e-11)

        # combine() stays finite and accurate for extreme |t| = 50, 500 at df = 300.
        eff = np.array([[50.0, -50.0, 500.0, -500.0]])
        var = np.ones_like(eff)
        _, _, df_out, z_comb = tm.combine([(eff, var, 300)])
        np.testing.assert_allclose(df_out, 300.0)
        self.assertTrue(np.isfinite(z_comb).all())
        np.testing.assert_allclose(z_comb[0], [z[2], z[1], z[3], z[0]], rtol=1e-12, atol=1e-12)

        # run_z() stays finite and accurate for 301 runs (df = 300) at |t| = 50 and 500.
        centered = np.linspace(-1.0, 1.0, 301)
        centered /= np.std(centered, ddof=1)
        targets = np.array([50.0, -50.0, 500.0, -500.0])
        effects = centered[:, None] + (targets / np.sqrt(301.0))[None, :]
        z_run = tm.run_z(effects)
        self.assertTrue(np.isfinite(z_run).all())
        np.testing.assert_allclose(z_run, [z[2], z[1], z[3], z[0]], rtol=1e-11, atol=1e-11)

        # Edge cases: zero, infinite df, invalid inputs.
        np.testing.assert_allclose(tm.t_to_z(0.0, 10.0), 0.0)
        np.testing.assert_allclose(tm.t_to_z(50.0, np.inf), 50.0)
        self.assertTrue(np.isnan(tm.t_to_z(np.nan, 10.0)))
        self.assertTrue(np.isnan(tm.t_to_z(0.0, -1.0)))
        bad_effects = effects.copy()
        bad_effects[0, 0] = np.nan
        with self.assertRaises(ValueError):
            tm.run_z(bad_effects)

    def test_alm_implicit_baseline_deterministic_control_mean_does_not_leak(self):
        # 20 alternating blocks (10 task + 10 implicit control) with start/end boundary gaps
        # and smooth HRF-like convolution so sum(B_control) is NOT in col(X).
        n = 210
        kernel = stats.gamma.pdf(np.arange(16), a=6.0, scale=1.0)
        kernel /= kernel.sum()
        b_cols = []
        for idx in range(20):
            box = np.zeros(n)
            start = 4 + idx * 10
            box[start : start + 9] = 1.0
            b_cols.append(np.convolve(box, kernel)[:n])
        blocks = np.column_stack(b_cols)
        b_task = blocks[:, ::2]
        b_ctrl = blocks[:, 1::2]
        g_task = b_task.sum(axis=1)
        g_ctrl = b_ctrl.sum(axis=1)
        # Design X models only task, drift, and intercept (control is implicit baseline).
        x = np.column_stack([np.ones(n), np.linspace(-1, 1, n), g_task])
        c = np.array([[0.0, 0.0, 1.0]])
        groups = [b_ctrl, b_task]

        # Confirm g_ctrl genuinely leaks outside col(X) without implicit-mean projection.
        self.assertGreater(np.linalg.norm(null_space(x.T).T @ g_ctrl), 1.0)

        lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
        L = np.linalg.cholesky(0.4**lag)
        train = L @ self.rng.normal(size=(n, 2048))
        train += b_task @ self.rng.normal(0.0, 1.2, size=(10, 2048))
        train += b_ctrl @ self.rng.normal(0.0, 0.4, size=(10, 2048))
        y = L @ self.rng.normal(size=(n, 200))
        y += b_task @ self.rng.normal(0.0, 1.2, size=(10, 200))
        y += b_ctrl @ self.rng.normal(0.0, 0.4, size=(10, 200))

        # Adding a huge deterministic control response (+100 * sum(B_control)) to training
        # must have zero effect on whitening W and covariance weights w.
        w_clean, weights_clean = tm.whitening(x, train, groups)
        w_shift, weights_shift = tm.whitening(x, train + 100.0 * g_ctrl[:, None], groups)
        np.testing.assert_allclose(weights_shift, weights_clean, atol=1e-7)
        np.testing.assert_allclose(w_shift, w_clean, atol=1e-7)

        # Both explicit-groups and 4-argument operators() yield df = 18 (20 - 2)
        # and exact orthogonality to both X and g_ctrl.
        op_groups = tm.operators(x, blocks, c, w_clean, groups)
        op_nogroups = tm.operators(x, blocks, c, w_clean)
        e_clean, v_clean, df_clean = tm.fit(op_groups, y)
        e_nog, v_nog, df_nog = tm.fit(op_nogroups, y)
        self.assertEqual(df_clean, 18)
        self.assertEqual(df_nog, 18)
        np.testing.assert_allclose(op_groups[1] @ x, 0.0, atol=1e-11)
        np.testing.assert_allclose(op_groups[1] @ g_ctrl, 0.0, atol=1e-11)
        np.testing.assert_allclose(op_nogroups[1] @ g_ctrl, 0.0, atol=1e-11)
        np.testing.assert_allclose(e_nog, e_clean, atol=1e-12)
        np.testing.assert_allclose(v_nog, v_clean, atol=1e-12)

        # Adding +100 * g_ctrl to test data must leave variance and df completely unchanged.
        e_ctrl, v_ctrl, df_ctrl = tm.fit(op_groups, y + 100.0 * g_ctrl[:, None])
        self.assertEqual(df_ctrl, 18)
        np.testing.assert_allclose(v_ctrl, v_clean, atol=1e-10)
        expected_shift = np.broadcast_to((op_groups[0] @ (100.0 * g_ctrl))[:, None], e_clean.shape)
        np.testing.assert_allclose(e_ctrl - e_clean, expected_shift, atol=1e-10)

        # With W trained on shifted data, test-fold effect, var, df, and z are all invariant.
        op_from_shift = tm.operators(x, blocks, c, w_shift, groups)
        fit_clean = tm.fit(op_groups, y)
        fit_from_shift = tm.fit(op_from_shift, y)
        comb_clean = tm.combine([fit_clean])
        comb_shift = tm.combine([fit_from_shift])
        for arr_a, arr_b in zip(comb_clean, comb_shift):
            np.testing.assert_allclose(arr_a, arr_b, rtol=1e-6, atol=1e-6)

        # Retaining full G G' in the whitened covariance keeps variance calibrated under unequal block SDs.
        y_cal = L @ self.rng.normal(size=(n, 4096))
        y_cal += b_task @ self.rng.normal(0.0, 1.2, size=(10, 4096))
        y_cal += b_ctrl @ self.rng.normal(0.0, 0.4, size=(10, 4096))
        e_cal, v_cal, df_cal = tm.fit(op_groups, y_cal)
        _, _, _, z_cal = tm.combine([(e_cal, v_cal, df_cal)])
        self.assertAlmostEqual(z_cal.std(), 1.0, delta=0.1)

    def test_explicit_two_condition_task_unchanged_by_group_projection(self):
        # 16 explicit blocks (8 + 8) with fixation gaps, both condition sums in X -> df stays 14.
        n = 168
        blocks = np.repeat(np.eye(16), 10, axis=0)
        blocks = np.vstack([np.zeros((4, 16)), blocks, np.zeros((4, 16))])
        blocks[::5] = 0
        g1, g2 = blocks[:, ::2], blocks[:, 1::2]
        x = np.column_stack([np.ones(n), np.linspace(-1, 1, n), g1.sum(1), g2.sum(1)])
        c = np.array([[0.0, 0.0, 1.0, -1.0]])
        groups = [g1, g2]

        lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
        L = np.linalg.cholesky(0.4**lag)
        train = L @ self.rng.normal(size=(n, 1024))
        train += g1 @ self.rng.normal(0.0, 0.8, size=(8, 1024))
        y = L @ self.rng.normal(size=(n, 64))

        w_with, weights_with = tm.whitening(x, train, groups)
        # Since all group sums are already in col(X), _residual_space matches null_space(x.T).
        self.assertEqual(tm._residual_space(x, groups).shape, null_space(x.T).shape)
        op_with = tm.operators(x, blocks, c, w_with, groups)
        op_without = tm.operators(x, blocks, c, w_with)
        e1, v1, df1 = tm.fit(op_with, y)
        e2, v2, df2 = tm.fit(op_without, y)
        self.assertEqual(df1, 14)
        self.assertEqual(df2, 14)
        np.testing.assert_allclose(e1, e2, atol=1e-12)
        np.testing.assert_allclose(v1, v2, atol=1e-12)
        self.assertAlmostEqual(weights_with.sum(), 1.0)


if __name__ == "__main__":
    unittest.main()
