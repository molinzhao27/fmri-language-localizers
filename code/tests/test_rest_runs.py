"""Synthetic HCP Lifespan runs, with no participant files."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd

import make_report
import resting_state as rest


class RestRuns(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.func = self.root / "derivatives/fmriprep/sub-X/func"
        self.func.mkdir(parents=True)
        self.raw = self.root / "rawdata/sub-X/func"
        self.raw.mkdir(parents=True)
        self.rng = np.random.default_rng(41)
        self.gs = self.rng.normal(size=488)
        cols = [p + a + suffix for p in ("trans_", "rot_") for a in "xyz"
                for suffix in ("", "_derivative1", "_power2", "_derivative1_power2")]
        cols += [f"a_comp_cor_{i:02d}" for i in range(10)]
        self.nuisance = pd.DataFrame(self.rng.normal(size=(488, len(cols))), columns=cols)

    def run_input(self, spikes):
        stem = f"sub-X_task-hcprest_run-{spikes:02d}"
        conf = self.nuisance.copy()
        conf["framewise_displacement"] = 0.
        conf["std_dvars"] = 1.
        conf["non_steady_state_outlier00"] = 0
        conf.loc[0, "non_steady_state_outlier00"] = 1
        conf.loc[np.linspace(8, 480, spikes, dtype=int), "std_dvars"] = 2.
        conf.to_csv(self.func / f"{stem}_desc-confounds_timeseries.tsv", sep="\t", index=False)
        (self.raw / f"{stem}_bold.json").write_text('{"PhaseEncodingDirection":"j","RepetitionTime":0.8}')
        return tuple(self.func / f"{stem}_hemi-{h}_space-fsnative_bold.func.gii" for h in "LR")

    def test_projection_hierarchy(self):
        for spikes, censored, dim, motion, acc in [(4, 13, 21, 24, 10), (5, 6, 28, 24, 10),
                                                   (15, 16, 23, 24, 5), (20, 21, 30, 12, 5)]:
            with self.subTest(spikes=spikes):
                path, _ = self.run_input(spikes)
                q, bad, _, _, qc = rest.confounds_matrix(path, 488, .8, self.gs)
                self.assertEqual((q.shape[1], qc["residual_dim"], bad.sum()), (dim, dim, censored))
                self.assertTrue(bad[0])
                np.testing.assert_allclose(q[bad], 0., atol=1e-10)
                self.assertEqual((qc["motion_terms"], qc["acompcor_terms"]), (motion, acc))
                self.assertIn("Low residual DOF", qc["note"])
                self.assertEqual("Fallback" in qc["note"], spikes > 4)
                self.assertEqual(qc["censor_mode"], "spikes ±1" if spikes == 4 else "spikes only")
                _, no_gsr_bad, *_ = rest.confounds_matrix(path, 488, .8, None, model=qc["model"])
                np.testing.assert_array_equal(no_gsr_bad, bad)

    def test_subject_skips_and_residual_weighting(self):
        runs = [self.run_input(k) for k in (50, 31, 5, 15)]
        # Tiny bilateral cortex. Control the correlations to isolate the real run aggregation.
        def image(*arrays):
            return nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(a.astype("f4")) for a in arrays])

        for pair in runs:
            for path in pair:
                nib.save(image(*self.rng.normal(100., 1., (488, 8))), path)
        anatomy = self.func / "anat.gii"
        nib.save(image(np.ones((8, 3))), anatomy)
        mask = self.func / "mask.gii"
        nib.save(image(np.ones(8)), mask)
        valid = np.ones(8, bool)
        maps = [{h: np.linspace(r, r + .1, 8) for h in "LR"} for r in (.1, .7)]
        errors = io.StringIO()
        with ExitStack() as stack:
            stack.enter_context(redirect_stderr(errors))
            stack.enter_context(redirect_stdout(io.StringIO()))
            def replace(obj, key, value):
                return stack.enter_context(patch.object(obj, key, value))
            replace(rest.fl, "ROOT", self.root)
            replace(rest, "OUT", self.root)
            replace(rest, "CORROB_TASKS", [])
            replace(rest, "freesurfer_dir", lambda sub: self.root)
            replace(rest, "seeds_for", lambda sub: rest.SEEDS[:1])
            replace(rest, "regions", lambda sub, h: ({}, np.ones(8)))
            replace(rest, "read_annot", lambda path: (np.zeros(8), None, [b"region"]))
            replace(rest, "roi_mask", lambda *args: valid)
            replace(rest, "buffered_masks", lambda sub, h, masks: {k: ~valid for k in masks})
            replace(rest.sf, "anat", lambda sub, name: mask if "mask" in name else anatomy)
            replace(rest.surface_glm, "smoother", lambda *args: (None, None))
            replace(rest.surface_glm, "smooth", lambda y, *args: y)
            stack.enter_context(patch.object(rest, "corr_map", side_effect=[maps[0]] * 3 + [maps[1]] * 3))
            scans = stack.enter_context(patch.object(rest, "rest_runs", return_value=runs))
            rest.fit_subject("X")
            out = self.root / "sub-X"
            qc = pd.read_csv(out / "sub-X_rest_runs.tsv", sep="\t")
            self.assertEqual(qc.status.tolist(), ["skipped", "skipped", "used", "used"])
            self.assertIn("30%", errors.getvalue())
            self.assertIn("Below 20", errors.getvalue())
            self.assertEqual(qc.residual_dim.tolist()[1:], [19, 28, 23])
            self.assertEqual(len(pd.read_csv(out / "sub-X_seed_coverage.tsv", sep="\t")), 2)
            summary = pd.read_csv(out / "sub-X_rest_summary.tsv", sep="\t").iloc[0]
            self.assertEqual((summary.runs, summary.good_trs), (2, 2 * 488 - 6 - 16))
            actual = nib.load(next(out.glob("*hemi-L*stat-r.shape.gii"))).darrays[0].data
            expected = np.tanh(np.average(np.arctanh([m["L"] for m in maps]), axis=0, weights=[28, 23]))
            np.testing.assert_allclose(actual, expected, atol=1e-7)
            html = "".join(make_report.rest_section("X", out))
            self.assertIn("Low residual DOF (&lt;40)", html)
            self.assertIn("Fallback without padding", html)
            self.assertIn("More than 30% censored", html)
            scans.return_value = runs[:2]
            with self.assertRaisesRegex(ValueError, "no usable resting runs"):
                rest.fit_subject("X")
