"""Synthetic HCP Lifespan, stroke-lesion, and screening tests, with no participant files."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd

import check_hcp_rest as hcp
import lesion_seg
import make_report
import resting_state as rest


def _gii(*arrays):
    return nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(np.asarray(a, dtype="f4")) for a in arrays])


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

    def run_input(self, spikes, *, stem=None, tr=0.8, te=None, pe="j", n_trs=488):
        stem = stem or f"sub-X_task-hcprest_run-{spikes:03d}"
        conf = self.nuisance.iloc[:n_trs].copy()
        conf["framewise_displacement"] = 0.0
        conf["std_dvars"] = 1.0
        conf["non_steady_state_outlier00"] = 0
        conf.loc[0, "non_steady_state_outlier00"] = 1
        if spikes > 0:
            conf.loc[np.linspace(8, n_trs - 8, spikes, dtype=int), "std_dvars"] = 2.0
        conf.to_csv(self.func / f"{stem}_desc-confounds_timeseries.tsv", sep="\t", index=False)
        meta = {"PhaseEncodingDirection": pe, "RepetitionTime": tr}
        if te is not None:
            meta["EchoTime"] = te
        (self.raw / f"{stem}_bold.json").write_text(json.dumps(meta))
        return tuple(self.func / f"{stem}_hemi-{h}_space-fsnative_bold.func.gii" for h in "LR")

    def test_projection_hierarchy(self):
        for spikes, censored, dim, motion, acc in [(4, 13, 21, 24, 10), (5, 6, 28, 24, 10),
                                                   (15, 16, 23, 24, 5), (20, 21, 30, 12, 5)]:
            with self.subTest(spikes=spikes):
                path, _ = self.run_input(spikes)
                q, bad, _, _, qc = rest.confounds_matrix(path, 488, 0.8, self.gs)
                self.assertEqual((q.shape[1], qc["residual_dim"], bad.sum()), (dim, dim, censored))
                self.assertTrue(bad[0])
                np.testing.assert_allclose(q[bad], 0.0, atol=1e-10)
                self.assertEqual((qc["motion_terms"], qc["acompcor_terms"]), (motion, acc))
                self.assertIn("Low residual DOF", qc["note"])
                self.assertEqual("Fallback" in qc["note"], spikes > 4)
                self.assertEqual(qc["censor_mode"], "spikes ±1" if spikes == 4 else "spikes only")
                _, no_gsr_bad, *_ = rest.confounds_matrix(path, 488, 0.8, None, model=qc["model"])
                np.testing.assert_array_equal(no_gsr_bad, bad)

    def test_stage0_over_30pct_steps_down_to_unpadded_stage1(self):
        # 50 non-adjacent spikes on 488 TRs: padded = 151/488 (30.9% > 30%), unpadded = 51/488 (10.5% <= 30%).
        path, _ = self.run_input(50, stem="sub-X_task-hcprest_run-stepdown")
        # Standard bandpass at TR=2.0 (plenty of passband bins): must step down to stage 1, NOT abort at stage 0!
        q, bad, _, _, qc = rest.confounds_matrix(path, 488, 2.0, self.gs)
        self.assertIsNotNone(q)
        self.assertEqual(qc["status"], "used")
        self.assertEqual(qc["model"], 1)
        self.assertEqual(qc["censor_mode"], "spikes only")
        self.assertEqual((qc["motion_terms"], qc["acompcor_terms"]), (24, 10))
        self.assertEqual(int(bad.sum()), 51)
        self.assertIn("Fallback without padding", qc["note"])

        # Fast-TR high-pass-only at TR=0.8 also steps down cleanly to stage 1.
        q_hp, bad_hp, _, _, qc_hp = rest.confounds_matrix(path, 488, 0.8, self.gs, low_pass_hz=None)
        self.assertIsNotNone(q_hp)
        self.assertEqual(qc_hp["model"], 1)
        self.assertEqual(qc_hp["status"], "used")
        self.assertEqual(int(bad_hp.sum()), 51)
        self.assertGreater(q_hp.shape[1], 380)

        # >30% censored even unpadded (150 spikes + 1 startup = 151/488 = 30.9%) MUST still be skipped.
        heavy, _ = self.run_input(150, stem="sub-X_task-hcprest_run-heavy")
        q_bad, bad_heavy, _, _, qc_bad = rest.confounds_matrix(heavy, 488, 0.8, self.gs, low_pass_hz=None)
        self.assertIsNone(q_bad)
        self.assertEqual(qc_bad["status"], "skipped")
        self.assertIn("More than 30%", qc_bad["note"])
        self.assertGreater(bad_heavy.mean(), 0.30)

    def test_rebound_motion_derivatives_zeroed(self):
        # 6 spikes at TR=0.8 forces pad=False (stage 1), leaving spike+1 frames uncensored.
        path_a, _ = self.run_input(6, stem="sub-X_task-hcprest_run-reboundA")
        q_a, bad_a, _, _, qc_a = rest.confounds_matrix(path_a, 488, 0.8, self.gs)
        self.assertEqual(qc_a["model"], 1)
        rebound_idx = np.flatnonzero(np.r_[False, bad_a[:-1]] & ~bad_a)
        self.assertGreater(len(rebound_idx), 0)

        # Inject extreme rebound values into *_derivative1 and *_derivative1_power2 at post-spike frames.
        tsv_a = self.func / "sub-X_task-hcprest_run-reboundA_desc-confounds_timeseries.tsv"
        conf_b = pd.read_csv(tsv_a, sep="\t")
        for col in ("trans_x_derivative1", "rot_z_derivative1",
                    "trans_x_derivative1_power2", "rot_z_derivative1_power2"):
            conf_b.loc[rebound_idx, col] = 1e6
        stem_b = "sub-X_task-hcprest_run-reboundB"
        conf_b.to_csv(self.func / f"{stem_b}_desc-confounds_timeseries.tsv", sep="\t", index=False)
        path_b = self.func / f"{stem_b}_hemi-L_space-fsnative_bold.func.gii"
        q_b, bad_b, _, _, _ = rest.confounds_matrix(path_b, 488, 0.8, self.gs)
        np.testing.assert_array_equal(bad_a, bad_b)
        # Orthogonal projector Q @ Q.T must be identical because post-spike rebound derivatives were zeroed.
        np.testing.assert_allclose(q_a @ q_a.T, q_b @ q_b.T, atol=1e-10)

        # Sanity check: injecting 1e6 at a normal non-post-spike frame DOES change Q @ Q.T.
        normal_idx = int(np.flatnonzero(~bad_a & ~np.r_[False, bad_a[:-1]])[10])
        conf_c = pd.read_csv(tsv_a, sep="\t")
        conf_c.loc[normal_idx, "trans_x_derivative1"] = 1e6
        stem_c = "sub-X_task-hcprest_run-reboundC"
        conf_c.to_csv(self.func / f"{stem_c}_desc-confounds_timeseries.tsv", sep="\t", index=False)
        path_c = self.func / f"{stem_c}_hemi-L_space-fsnative_bold.func.gii"
        q_c, _, _, _, _ = rest.confounds_matrix(path_c, 488, 0.8, self.gs)
        self.assertGreater(np.max(np.abs(q_a @ q_a.T - q_c @ q_c.T)), 1e-3)

    def test_high_pass_only_retains_high_dof_at_15pct_spikes(self):
        # 15% spikes = 73 spikes on 488 TRs at TR=0.8 s.
        path, _ = self.run_input(73, stem="sub-X_task-hcprest_run-hp15")
        # Default 0.01-0.10 Hz bandpass fails (<20 DOF) at 73 spikes.
        q_bp, _, _, _, qc_bp = rest.confounds_matrix(path, 488, 0.8, self.gs)
        self.assertIsNone(q_bp)
        self.assertEqual(qc_bp["status"], "skipped")

        # High-pass-only (low_pass_hz=None) steps down to stage 1 and retains >350 residual DOF!
        q_hp, bad_hp, _, _, qc_hp = rest.confounds_matrix(path, 488, 0.8, self.gs, low_pass_hz=None)
        self.assertIsNotNone(q_hp)
        self.assertEqual(qc_hp["status"], "used")
        self.assertEqual(qc_hp["model"], 1)
        self.assertIsNone(qc_hp["low_pass_hz"])
        self.assertGreater(q_hp.shape[1], 350)
        np.testing.assert_allclose(q_hp.T @ q_hp, np.eye(q_hp.shape[1]), atol=1e-10)
        np.testing.assert_allclose(q_hp[bad_hp], 0.0, atol=1e-10)
        np.testing.assert_allclose(q_hp.sum(0), 0.0, atol=1e-10)

        # Verify spectral effective_dof distinguishes white noise from strongly autocorrelated AR(1) noise.
        rng = np.random.default_rng(123)
        white = rng.normal(size=(200, 488))
        ar1 = rng.normal(size=(200, 488))
        for t in range(1, 488):
            ar1[:, t] += 0.8 * ar1[:, t - 1]
        valid = {"L": np.ones(200, bool), "R": np.ones(200, bool)}
        c_white = rest.clean_timeseries({"L": white, "R": white}, valid, q_hp, bad_hp, 0.8)
        c_ar1 = rest.clean_timeseries({"L": ar1, "R": ar1}, valid, q_hp, bad_hp, 0.8)
        neff_white = rest.effective_dof(c_white, q_hp)
        neff_ar1 = rest.effective_dof(c_ar1, q_hp)
        self.assertGreater(neff_white, 340.0)
        self.assertLessEqual(neff_white, float(q_hp.shape[1]))
        self.assertLess(neff_ar1, 0.5 * neff_white)
        self.assertGreater(neff_ar1, 40.0)

        # Verify CLI --high-pass-only flag passes low_pass_hz=None to fit_subject.
        with patch.object(rest, "fit_subject") as mock_fit:
            rest.main(["--high-pass-only", "sub-X"])
        mock_fit.assert_called_once_with("X", low_pass_hz=None)

    def test_incompatible_tr_and_te_stratum_rejected(self):
        # Incompatible TR (0.8 vs 1.079 s) must fail closed before pooling.
        runs_tr = [
            self.run_input(5, stem="sub-X_task-hcprest_run-01", tr=0.800, te=0.037),
            self.run_input(5, stem="sub-X_task-hcprest_run-02", tr=1.079, te=0.037),
        ]
        with patch.object(rest.fl, "ROOT", self.root), \
                patch.object(rest, "freesurfer_dir", return_value=self.root), \
                patch.object(rest, "rest_runs", return_value=runs_tr):
            with self.assertRaisesRegex(ValueError, "RepetitionTime.*stratum"):
                rest.fit_subject("X")

        # Incompatible TE (0.037 vs 0.0542 s) must fail closed before pooling.
        runs_te = [
            self.run_input(5, stem="sub-X_task-hcprest_run-03", tr=0.800, te=0.037),
            self.run_input(5, stem="sub-X_task-hcprest_run-04", tr=0.800, te=0.0542),
        ]
        with patch.object(rest.fl, "ROOT", self.root), \
                patch.object(rest, "freesurfer_dir", return_value=self.root), \
                patch.object(rest, "rest_runs", return_value=runs_te):
            with self.assertRaisesRegex(ValueError, "EchoTime.*stratum"):
                rest.fit_subject("X")

    def test_subject_skips_and_residual_weighting(self):
        # 150 spikes (>30% even unpadded), 31 spikes (<20 residual dims), 5 spikes (dim=28), 15 spikes (dim=23).
        runs = [self.run_input(k) for k in (150, 31, 5, 15)]
        for pair in runs:
            for path in pair:
                nib.save(_gii(*self.rng.normal(100.0, 1.0, (488, 8))), path)
        anatomy = self.func / "anat.gii"
        nib.save(_gii(np.ones((8, 3))), anatomy)
        mask = self.func / "mask.gii"
        nib.save(_gii(np.ones(8)), mask)
        valid = np.ones(8, bool)
        maps = [{h: np.linspace(r, r + 0.1, 8) for h in "LR"} for r in (0.1, 0.7)]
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
            seen_neff = []
            orig_neff = rest.effective_dof

            def spy_neff(*args, **kwargs):
                val = orig_neff(*args, **kwargs)
                seen_neff.append(val)
                return val

            replace(rest, "effective_dof", spy_neff)
            # Pairwise dof of the two used runs, for hemispheres L and R in turn.
            stack.enter_context(patch.object(rest, "pair_dof", side_effect=[np.full(8, n) for n in (12, 12, 8, 8)]))
            stack.enter_context(patch.object(rest, "corr_map", side_effect=[maps[0]] * 3 + [maps[1]] * 3))
            scans = stack.enter_context(patch.object(rest, "rest_runs", return_value=runs))
            rest.fit_subject("X")
            out = self.root / "sub-X"
            qc = pd.read_csv(out / "sub-X_rest_runs.tsv", sep="\t")
            self.assertEqual(qc.status.tolist(), ["skipped", "skipped", "used", "used"])
            self.assertIn("30%", errors.getvalue())
            self.assertIn("Below 20", errors.getvalue())
            self.assertEqual(qc.residual_dim.tolist()[1:], [19, 28, 23])
            # Uniform schema across skipped and used runs.
            for col in ("effective_dof", "additional_frames_dvars", "low_pass_hz"):
                self.assertIn(col, qc.columns)
            self.assertTrue(qc.effective_dof.iloc[:2].isna().all())
            self.assertTrue(qc.effective_dof.iloc[2:].notna().all())
            eff_dofs = qc.effective_dof.iloc[2:].to_numpy(float)
            self.assertTrue(np.all((eff_dofs >= 1.0) & (eff_dofs <= np.array([28.0, 23.0]))))
            self.assertEqual(len(pd.read_csv(out / "sub-X_seed_coverage.tsv", sep="\t")), 2)
            sens = pd.read_csv(out / "sub-X_gsr_sensitivity.tsv", sep="\t")
            self.assertIn("mean_delta_r", sens.columns)
            summary = pd.read_csv(out / "sub-X_rest_summary.tsv", sep="\t").iloc[0]
            self.assertEqual((summary.status, summary.runs, summary.good_trs), ("ok", 2, 2 * 488 - 6 - 16))
            # seen_neff order per used run: [gsr_run1, nogsr_run1, gsr_run2, nogsr_run2].
            self.assertEqual(len(seen_neff), 4)
            w_gsr = np.maximum([seen_neff[0] - 3.0, seen_neff[2] - 3.0], 1.0)
            w_nogsr = np.maximum([seen_neff[1] - 3.0, seen_neff[3] - 3.0], 1.0)
            actual = nib.load(out / f"sub-X_seed-lang_ifg_hemi-L_{rest.SUFFIX}").darrays[0].data
            fz_mean = np.average(np.arctanh([m["L"] for m in maps]), axis=0, weights=w_gsr)
            np.testing.assert_allclose(actual, np.tanh(fz_mean), atol=1e-6)
            # The no-GSR r keeps its own run weights. Z divides the same weighted mean by its own standard error.
            nogsr = nib.load(out / f"sub-X_seed-lang_ifg_hemi-L_{rest.NOGSR_SUFFIX}").darrays[0].data
            fz_nogsr = np.average(np.arctanh([m["L"] for m in maps]), axis=0, weights=w_nogsr)
            np.testing.assert_allclose(nogsr, np.tanh(fz_nogsr), atol=1e-6)
            zmap = nib.load(out / f"sub-X_seed-lang_ifg_hemi-L_{rest.Z_SUFFIX}").darrays[0].data
            standard_error = np.sqrt(w_gsr[0] ** 2 / (12 - 3) + w_gsr[1] ** 2 / (8 - 3)) / w_gsr.sum()
            np.testing.assert_allclose(zmap, fz_mean / standard_error, atol=1e-5)
            self.assertAlmostEqual(summary.z_dof_median, 1 / standard_error ** 2, places=1)
            np.testing.assert_allclose(qc.run_weight.iloc[2:].to_numpy(float), w_gsr, atol=0.006)
            html = "".join(make_report.rest_section("X", out))
            self.assertIn("Low residual DOF (&lt;40)", html)
            self.assertIn("Fallback without padding", html)
            self.assertIn("More than 30% censored", html)
            scans.return_value = runs[:2]
            with self.assertRaisesRegex(ValueError, "no usable resting runs"):
                rest.fit_subject("X")
            # Beside usable task runs, only the reasons are kept.
            self.assertGreater(len(list(out.iterdir())), 1)
            replace(rest.fl, "usable_runs", lambda sub, task: ["run"] if task == "production" else [])
            with redirect_stdout(io.StringIO()) as printed:
                rest.fit_subject("X")
            self.assertIn("NOTE: sub-X: no usable resting runs", printed.getvalue())
            self.assertEqual([path.name for path in out.iterdir()], ["sub-X_rest_runs.tsv"])
            qc = pd.read_csv(out / "sub-X_rest_runs.tsv", sep="\t")
            self.assertEqual(qc.status.tolist(), ["skipped", "skipped"])
            self.assertTrue(qc.note.str.len().all())
            html = "".join(make_report.rest_section("X", out))
            self.assertIn("No resting-state run is usable, so there are no maps", html)
            self.assertEqual(html.count("<li>"), 2)
            self.assertIn("More than 30% censored", html)

    def test_stroke_lesion_exclusion_before_smoothing_and_destroyed_seed_skip(self):
        # 16 vertices per hemisphere:
        # L: 0..5 = seed1 (DESTROYED by lesion 0..5!), 6..13 = seed2 (intact, vertex 13 constant/zero-var),
        #    14 = intact cortex, 15 = medial wall.
        # R: 0..5 = homolog1 (intact), 6..13 = homolog2 (vertices 6,7 lesioned => 25% contra overlap),
        #    14 = intact cortex, 15 = medial wall.
        n_v = 16
        run_pair = self.run_input(4, stem="sub-X_task-hcprest_run-01", tr=0.8, te=0.037, pe="j-")
        rng = np.random.default_rng(99)
        yL = rng.normal(100.0, 2.0, (n_v, 488))
        yR = rng.normal(100.0, 2.0, (n_v, 488))
        # Huge necrotic/CSF spike inside lesioned vertices on L (0..5) and R (6..7).
        lesion_spike = 1e6 * np.sin(np.linspace(0, 20 * np.pi, 488))
        yL[0:6] = 500.0 + lesion_spike[None, :]
        yR[6:8] = 500.0 + lesion_spike[None, :]
        # Constant zero-variance intact vertex (13 on L) must yield NaN, not 0.0!
        yL[13, :] = 100.0
        nib.save(_gii(*yL.T), run_pair[0])
        nib.save(_gii(*yR.T), run_pair[1])

        anatomy = self.func / "anat.gii"
        nib.save(_gii(np.ones((n_v, 3))), anatomy)
        cortex_mask = np.array([1] * 15 + [0], dtype=np.float32)
        mask_path = self.func / "mask.gii"
        nib.save(_gii(cortex_mask), mask_path)

        lesion_masks = {
            "L": np.array([True] * 6 + [False] * 10),
            "R": np.array([False] * 6 + [True, True] + [False] * 8),
        }
        # Create active lesion mask on disk so rest_lesion.json metadata can be written.
        deriv = self.root / "derivatives"
        lmask_path = lesion_seg.mask_path(deriv, "X", "nnunet")
        lmask_path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.uint8), np.eye(4)), lmask_path)

        # Real 1D neighbor smoothing step that WOULD bleed vertex 5 (lesion) into vertex 6 (intact)
        # if lesion were not excluded from `valid` BEFORE smoothing!
        from scipy import sparse
        adj = np.eye(n_v) * 0.5
        for i in range(n_v):
            adj[i, max(0, i - 1)] += 0.25
            adj[i, min(n_v - 1, i + 1)] += 0.25
        step = sparse.csr_matrix(adj)

        seen_smooth_valid = []
        orig_smooth = rest.surface_glm.smooth

        def spy_smooth(data, valid, s, iters):
            seen_smooth_valid.append((data.copy(), valid.copy()))
            return orig_smooth(data, valid, s, iters)

        seed_destroyed = ("lang_ifg", "Destroyed seed", "L", ("aparc", ["seed1"]), ("R", "aparc", ["seed1"]))
        seed_intact = ("auditory_L", "Intact seed", "L", ("aparc", ["seed2"]), ("R", "aparc", ["seed2"]))
        annot_lab = np.array([1] * 6 + [2] * 8 + [0, 0], dtype=int)
        annot_names = [b"unknown", b"seed1", b"seed2", b"precentral", b"bankssts", b"entorhinal",
                       b"fusiform", b"inferiortemporal", b"middletemporal", b"parahippocampal",
                       b"superiortemporal", b"temporalpole", b"transversetemporal"]
        areas = np.linspace(1.0, 2.0, n_v)
        errors = io.StringIO()
        with ExitStack() as stack:
            stack.enter_context(redirect_stderr(errors))
            stack.enter_context(redirect_stdout(io.StringIO()))

            def replace(obj, key, value):
                return stack.enter_context(patch.object(obj, key, value))

            replace(rest.fl, "ROOT", self.root)
            replace(rest, "OUT", self.root / "derivatives/rest")
            replace(rest, "CORROB_TASKS", [])
            replace(rest, "freesurfer_dir", lambda sub: self.root)
            replace(rest, "seeds_for", lambda sub: [seed_destroyed, seed_intact])
            replace(rest, "regions", lambda sub, h: ({}, areas))
            replace(rest, "read_annot", lambda path: (annot_lab, None, annot_names))
            replace(rest, "buffered_masks", lambda sub, h, masks: {k: np.zeros(n_v, bool) for k in masks})
            replace(rest.sf, "anat", lambda sub, name: mask_path if "mask" in name else anatomy)
            replace(rest.surface_glm, "smoother", lambda *args: (step, 2))
            replace(rest.surface_glm, "smooth", spy_smooth)
            replace(rest.lesion_seg, "surface_lesion", lambda *args: lesion_masks)
            replace(rest, "rest_runs", lambda sub: [run_pair])
            rest.fit_subject("X")

        # 1. Lesion excluded BEFORE smoothing AND raw BOLD (median ~100, NOT pre-normalized ~1) passed to smooth!
        self.assertGreater(len(seen_smooth_valid), 0)
        first_data_L, first_valid_L = seen_smooth_valid[0]
        self.assertFalse(first_valid_L[0:6].any())
        self.assertGreater(float(np.median(first_data_L[first_valid_L])), 50.0)

        out = self.root / "derivatives/rest/sub-X"
        # 2. Destroyed seed skipped gracefully: warning logged, no GIFTI written, marked lesioned_empty/NaN.
        self.assertIn("skipping seed lang_ifg", errors.getvalue())
        self.assertFalse((out / f"sub-X_seed-lang_ifg_hemi-L_{rest.SUFFIX}").exists())
        self.assertFalse((out / f"sub-X_seed-lang_ifg_hemi-R_{rest.SUFFIX}").exists())
        # 3. Intact seed wrote all three GIFTIs, with lesioned and zero-variance vertices guarded as NaN.
        rL = nib.load(out / f"sub-X_seed-auditory_L_hemi-L_{rest.SUFFIX}").darrays[0].data
        rR = nib.load(out / f"sub-X_seed-auditory_L_hemi-R_{rest.SUFFIX}").darrays[0].data
        self.assertTrue(np.isnan(rL[0:6]).all())   # lesioned L vertices NaN
        self.assertTrue(np.isnan(rR[6:8]).all())   # lesioned R vertices NaN
        self.assertTrue(np.isnan(rL[15]))          # medial wall NaN
        # Verify summary TSV lesion columns including contra_lesion_overlap_pct.
        summary = pd.read_csv(out / "sub-X_rest_summary.tsv", sep="\t").set_index("seed")
        self.assertEqual(summary.loc["lang_ifg", "status"], "lesioned_empty")
        self.assertEqual(summary.loc["lang_ifg", "runs"], 0)
        self.assertTrue(np.isnan(summary.loc["lang_ifg", "contra_homolog_mean_r"]))
        self.assertAlmostEqual(summary.loc["lang_ifg", "lesion_overlap_pct"], 100.0)
        self.assertTrue(bool(summary.loc["lang_ifg", "lesion_flagged"]))
        self.assertAlmostEqual(summary.loc["lang_ifg", "contra_lesion_overlap_pct"], 0.0)
        self.assertEqual(summary.loc["auditory_L", "status"], "ok")
        self.assertAlmostEqual(summary.loc["auditory_L", "lesion_overlap_pct"], 0.0)
        self.assertAlmostEqual(summary.loc["auditory_L", "contra_lesion_overlap_pct"], 25.0)
        # Verify zero-variance vertex is directly guarded as NaN in clean_timeseries / corr_map.
        q_small = np.linalg.qr(rng.normal(size=(40, 10)))[0]
        y_zv = {"L": rng.normal(size=(7, 40)), "R": rng.normal(size=(7, 40))}
        y_zv["L"][6, :] = 0.0  # exact zero-variance vertex
        val_zv = {"L": np.ones(7, bool), "R": np.ones(7, bool)}
        cl_zv = rest.clean_timeseries(y_zv, val_zv, q_small, np.zeros(40, bool), 0.8)
        self.assertTrue(np.isnan(cl_zv["L"][6]).all())
        rmap_zv = rest.corr_map(cl_zv, val_zv, {"L": 7, "R": 7}, "L", np.array([True] * 6 + [False]))
        self.assertTrue(np.isnan(rmap_zv["L"][6]))
        self.assertTrue(np.isfinite(rmap_zv["L"][:6]).all())

    def test_area_weighted_corr_map(self):
        # 5 seed vertices: v0 has signal [1, 0], v1..v4 have signal [0, 1].
        # With uniform weights, seed mean points mostly along [0, 1]; with huge weight on v0, it points along [1, 0].
        valid = {"L": np.ones(6, bool), "R": np.ones(6, bool)}
        clean = {
            "L": np.array([[1, 0], [0, 1], [0, 1], [0, 1], [0, 1], [1, 0]], dtype=np.float32),
            "R": np.array([[1, 0]] * 6, dtype=np.float32),
        }
        seed = np.array([True, True, True, True, True, False])
        unif = rest.corr_map(clean, valid, {"L": 6, "R": 6}, "L", seed)
        weighted = rest.corr_map(clean, valid, {"L": 6, "R": 6}, "L", seed,
                                 weights=np.array([100.0, 1.0, 1.0, 1.0, 1.0, 1.0]))
        self.assertLess(unif["L"][5], 0.3)
        self.assertGreater(weighted["L"][5], 0.99)

    def test_split_half_ap_pa_vs_odd_even_and_corrob_l_precentral(self):
        # 4 runs: [j-, j, j-, j]. Make AP runs agree with each other (+x) and PA runs agree (+x),
        # while run 0 and run 1 individually have opposite noise that cancels when pooling AP vs PA!
        v = np.linspace(-0.5, 0.5, 40)
        n1 = np.sin(np.arange(40) * 1.7) * 0.4
        fz_ap1 = {"L": np.arctanh(v + n1), "R": np.arctanh(v - n1)}
        fz_pa1 = {"L": np.arctanh(v - n1), "R": np.arctanh(v + n1)}
        fz_ap2 = {"L": np.arctanh(v - n1), "R": np.arctanh(v + n1)}
        fz_pa2 = {"L": np.arctanh(v + n1), "R": np.arctanh(v - n1)}
        valid_all = {"L": np.ones(40, bool), "R": np.ones(40, bool)}
        excl = np.zeros(40, bool)
        entries_appa = [(20.0, fz_ap1, "j-"), (20.0, fz_pa1, "j"),
                        (20.0, fz_ap2, "j-"), (20.0, fz_pa2, "j")]
        # Pooled AP (ap1+ap2 -> pure v) vs pooled PA (pa1+pa2 -> pure v) gives r = 1.0!
        self.assertAlmostEqual(rest.split_half_correlation(entries_appa, valid_all, excl, "L"), 1.0, places=3)
        # Same-PE runs [j, j, j, j] fall back to even (0+2 -> pure v) vs odd (1+3 -> pure v) -> r = 1.0!
        entries_same = [(20.0, fz_ap1, "j"), (20.0, fz_pa1, "j"),
                        (20.0, fz_ap2, "j"), (20.0, fz_pa2, "j")]
        self.assertAlmostEqual(rest.split_half_correlation(entries_same, valid_all, excl, "L"), 1.0, places=3)

        # Verify r_L_precentral is written in rest_task_corrob.tsv alongside r_R_precentral.
        n_v = 60
        run_pair = self.run_input(4, stem="sub-X_task-hcprest_run-corrob", tr=0.8)
        for path in run_pair:
            nib.save(_gii(*self.rng.normal(100.0, 1.0, (488, n_v))), path)
        anatomy = self.func / "anat.gii"
        nib.save(_gii(np.ones((n_v, 3))), anatomy)
        mask_path = self.func / "mask.gii"
        nib.save(_gii(np.ones(n_v)), mask_path)
        task_dir = self.root / "derivatives/firstlevel/sub-X"
        task_dir.mkdir(parents=True)
        for h in "LR":
            nib.save(
                _gii(np.linspace(-2.0, 2.0, n_v)),
                task_dir / f"sub-X_task-production_contrast-sprod_gt_fix_hemi-{h}_{rest.surface_glm.SUFFIX}",
            )
        valid = np.ones(n_v, bool)
        with ExitStack() as stack:
            stack.enter_context(redirect_stdout(io.StringIO()))
            for obj, key, value in [
                (rest.fl, "ROOT", self.root),
                (rest.fl, "OUT", self.root / "derivatives/firstlevel"),
                (rest, "OUT", self.root / "derivatives/rest"),
                (rest, "CORROB_TASKS", [("production", "sprod_gt_fix")]),
                (rest, "freesurfer_dir", lambda sub: self.root),
                (rest, "seeds_for", lambda sub: rest.SEEDS[:1]),
                (rest, "regions", lambda sub, h: ({}, np.ones(n_v))),
                (rest, "read_annot", lambda path: (np.zeros(n_v, int), None, [b"precentral"])),
                (rest, "roi_mask", lambda *args: valid),
                (rest, "buffered_masks", lambda sub, h, masks: {k: np.zeros(n_v, bool) for k in masks}),
                (rest.sf, "anat", lambda sub, name: mask_path if "mask" in name else anatomy),
                (rest.surface_glm, "smoother", lambda *args: (None, None)),
                (rest.surface_glm, "smooth", lambda y, *args: y),
                (rest, "rest_runs", lambda sub: [run_pair]),
            ]:
                stack.enter_context(patch.object(obj, key, value))
            rest.fit_subject("X")
        corrob = pd.read_csv(self.root / "derivatives/rest/sub-X/sub-X_rest_task_corrob.tsv", sep="\t")
        self.assertIn("r_L_precentral", corrob.columns)
        self.assertIn("r_R_precentral", corrob.columns)
        self.assertTrue(np.isfinite(corrob["r_L_precentral"].iloc[0]))


class HcpRestChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_new_field_and_header_checks(self):
        expected = (104, 104, 72, 488)
        zooms = (2.0, 2.0, 2.0, 0.8)
        # Baseline with valid SliceTiming (72 slices) and ParallelReductionFactorInPlane=1 passes.
        good = dict(hcp.TARGET, ParallelReductionFactorInPlane=1,
                    SliceTiming=list(np.linspace(0.0, 0.72, 72)))
        self.assertEqual(list(hcp.differences(good, expected, zooms)), [])

        # PartialFourier is written only when it is used, so a missing field means off.
        absent = {k: v for k, v in good.items() if k != "PartialFourier"}
        self.assertEqual(list(hcp.differences(absent, expected, zooms)), [])
        self.assertEqual(list(hcp.differences(dict(good, PartialFourier=1), expected, zooms)), [])
        self.assertTrue(any("PartialFourier" in m for m in hcp.differences(dict(good, PartialFourier=0.75), expected, zooms)))
        self.assertTrue(any("PartialFourier" in m for m in hcp.differences(dict(good, PartialFourier=True), expected, zooms)))

        # ParallelReductionFactorInPlane != 1.
        self.assertTrue(any("ParallelReductionFactorInPlane" in m
                            for m in hcp.differences(dict(good, ParallelReductionFactorInPlane=2), expected, zooms)))

        # MagneticFieldStrength != 3.
        self.assertTrue(any("MagneticFieldStrength" in m
                            for m in hcp.differences(dict(good, MagneticFieldStrength=1.5), expected, zooms)))

        # SliceTiming wrong length or out-of-range.
        self.assertTrue(any("SliceTiming" in m for m in hcp.differences(dict(good, SliceTiming=[0.1] * 60), expected, zooms)))
        self.assertTrue(any("SliceTiming" in m for m in hcp.differences(dict(good, SliceTiming=[1.5] * 72), expected, zooms)))

        # NIfTI header TR zoom disagrees with JSON RepetitionTime.
        self.assertTrue(any("NIfTI TR zoom" in m for m in hcp.differences(good, expected, (2.0, 2.0, 2.0, 1.0))))

    def test_pair_grid_affine_missing_json_and_symmetric_pe(self):
        # Symmetric PE polarity mapping across all 6 axes on RAS+ and LPS+ affines.
        ras = np.diag([2.0, 2.0, 2.0, 1.0])
        self.assertEqual(
            {pe: hcp.pe_direction(ras, pe) for pe in ("i", "i-", "j", "j-", "k", "k-")},
            {"i": "R", "i-": "L", "j": "A", "j-": "P", "k": "S", "k-": "I"},
        )
        lps = np.diag([-2.0, -2.0, 2.0, 1.0])
        self.assertEqual(
            {pe: hcp.pe_direction(lps, pe) for pe in ("i", "i-", "j", "j-", "k", "k-")},
            {"i": "L", "i-": "R", "j": "P", "j-": "A", "k": "S", "k-": "I"},
        )
        self.assertIsNone(hcp.pe_direction(ras, "x"))

        ap = self.root / "ap.nii.gz"
        pa = self.root / "pa.nii.gz"

        class FakeImg:
            def __init__(self, shape, affine, zooms):
                self.shape = shape
                self.affine = affine
                self.header = type("H", (), {"get_zooms": lambda _s: zooms})()

        # Missing JSON sidecar yields graceful message (no FileNotFoundError).
        fake_good = FakeImg((104, 104, 72, 488), ras, (2.0, 2.0, 2.0, 0.8))
        with patch.object(hcp.nib, "load", return_value=fake_good):
            issues = list(hcp.check_pair([ap, pa]))
        self.assertTrue(any("missing JSON sidecar" in m for m in issues))

        # Write matching JSONs, then mismatch AP/PA affine -> flagged.
        (self.root / "ap.json").write_text(json.dumps(dict(hcp.TARGET, PhaseEncodingDirection="j-")))
        (self.root / "pa.json").write_text(json.dumps(dict(hcp.TARGET, PhaseEncodingDirection="j")))
        shifted = ras.copy()
        shifted[0, 3] = 5.0
        with patch.object(hcp.nib, "load", side_effect=[fake_good, FakeImg((104, 104, 72, 488), shifted, (2.0, 2.0, 2.0, 0.8))]):
            issues = list(hcp.check_pair([ap, pa]))
        self.assertTrue(any("affine mismatch" in m for m in issues))

        # Mismatch AP/PA spatial grid -> flagged.
        with patch.object(hcp.nib, "load", side_effect=[fake_good, FakeImg((104, 100, 72, 488), ras, (2.0, 2.0, 2.0, 0.8))]):
            issues = list(hcp.check_pair([ap, pa]))
        self.assertTrue(any("spatial grid mismatch" in m for m in issues))


if __name__ == "__main__":
    unittest.main()
