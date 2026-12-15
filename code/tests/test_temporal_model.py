"""Independent checks of the block-scale GLS calculations on synthetic data only."""

import unittest

import numpy as np
import temporal_model as tm
from scipy import stats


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


if __name__ == "__main__":
    unittest.main()
