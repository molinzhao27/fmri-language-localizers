"""Small, synthetic regression cases. Run in the analysis image, no participant data."""

import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.io import savemat
from nilearn.glm.contrasts import Contrast

import block_check
import check_hcp_rest as hcp
import calibration
import firstlevel as fl
import make_report
import motor_events
import native_regions
import preprocess as prep
import resting_state as rest
import surface_glm as sg
import surface_report as report
import validate


class PipelineChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.raw = self.base / "rawdata"
        self.sub = self.raw / "sub-X"
        self.run = self.sub / "ses-01/func"
        self.run.mkdir(parents=True)
        self.logs = self.raw / "sourcedata/sub-X/ses-01/behavior/func"
        self.logs.mkdir(parents=True)

    def test_probe_relative(self):
        raw = self.run / "sub-X_ses-01_task-readinglocalizer_run-01_events.tsv"
        ev = pd.DataFrame(
            dict(onset=[1.0, 7.0], rt=[0.3, np.nan], response=[1, 0], trial_type=["sentence", "nonword"])
        )
        self.assertTrue(motor_events.design_events(motor_events.attach(ev.copy(), raw)).empty)
        savemat(
            self.logs / "kan_langloc_X_fmri_run1_set1_data.mat",
            {
                "subj_data": dict(
                    run_onset=100.0,
                    trial_onsets=[101.0, 107.0],
                    probe_onset=[106.0, 112.0],
                    probe_response=[106.3, 0.0],
                )
            },
        )
        t = motor_events.design_events(motor_events.attach(ev.copy(), raw))
        np.testing.assert_allclose(t.onset, [6.3])
        with self.assertRaises(ValueError):
            motor_events.attach(ev.assign(rt=[0.4, np.nan]), raw)

    def test_extra_keys(self):
        raw = self.run / "sub-X_ses-01_task-almrhymevisual_run-01_events.tsv"
        raw.with_suffix(".json").write_text('{"AlmRunId":7}')
        (self.logs / "task_diary.txt").write_text(
            "runId 7 time 0.700 keyDown 1!\nrunId 7 time 1.200 keyDown 1!\n"
        )
        ev = pd.DataFrame(dict(onset=[0.2], duration=[2.0], response=[1], rt=[0.5]))
        np.testing.assert_allclose(motor_events.design_events(motor_events.attach(ev, raw)).onset, [0.7, 1.2])

    def test_compcor_numeric_retained(self):
        tsv = self.base / "confounds.tsv"
        names = [f"a_comp_cor_{i:02d}" for i in (100, 11, 9, 2, 0)]
        side = {k: {"Mask": "combined"} for k in names}
        side[names[-1]]["Retained"] = False
        side[names[2]]["Mask"] = "WM"
        tsv.with_suffix(".json").write_text(json.dumps(side))
        self.assertEqual(fl.acompcor_columns(tsv, names, 2), ["a_comp_cor_02", "a_comp_cor_11"])

    def test_session_hand_takes_precedence(self):
        (self.raw / "participants.tsv").write_text("participant_id\tresponse_hand\nsub-X\tright\n")
        (self.sub / "sub-X_sessions.tsv").write_text("session_id\tresponse_hand\nses-02\tleft\n")
        with patch.object(fl, "ROOT", self.base):
            self.assertEqual(validate.expected_hand("X", "ses-02"), "left")
            self.assertEqual(validate.hand_record("X", "ses-02"), ("left", "sessions.tsv"))
            self.assertEqual(validate.hand_record("X", "ses-01"), ("right", "participants.tsv"))
            self.assertIn("participants.tsv", validate.hand_check(60, 40, *validate.hand_record("X", "ses-01"))[1])

    def test_hand_lateralization(self):
        for left, right in [(34, 234), (205, 11), (99, 176), (140, 12), (327, 54),
                            (62, 320), (123, 319), (20, 0), (60, 40)]:
            result, note = validate.hand_check(left, right, None, None)
            self.assertEqual(result, "PASS")
            self.assertIn("right hand" if left > right else "left hand", note)
        for left, right in [(23, 14), (19, 0), (20, 1), (61, 41), (80, 80)]:
            result, note = validate.hand_check(left, right, None, None)
            self.assertEqual(result, "WARN")
            self.assertIn("indeterminate", note)
            self.assertEqual(validate.hand_check(left, right, "right", "participants.tsv")[0], "FAIL")
        result, note = validate.hand_check(99, 176, "right", "sessions.tsv")
        self.assertEqual(result, "FAIL")
        self.assertIn("MISMATCH with sessions.tsv", note)

    def test_subject_directory_boundary(self):
        fs = self.base / "sourcedata/freesurfer"
        with patch.object(fl, "FMRIPREP", self.base):
            for label in ("sub-P10", "sub-P1_ses-02", "sub-P1"):
                annot = fs / label / "label/lh.aparc.annot"
                annot.parent.mkdir(parents=True)
                annot.touch()
                expected = None if label == "sub-P10" else fs / label
                self.assertEqual(native_regions.freesurfer_dir("P1"), expected)

    def test_report_prioritizes_unexplained_failures(self):
        checks = self.base / "validation/sub-X"
        checks.mkdir(parents=True)
        (checks / "sub-X_validation.tsv").write_text(
            "check\tresult\tdetail\nnull\tWARN\tAR(1)\nsound\tFAIL (known cause)\tearbuds\n"
            "hand\tFAIL\tMISMATCH <test>\n")
        with patch.object(make_report, "DERIV", self.base):
            make_report.main("X")
        page = (self.base / "reports/sub-X.html").read_text()
        banner = page.split("class='warning fail'")[1].split("class='warning'")[0]
        self.assertIn("MISMATCH &lt;test&gt;", banner)
        self.assertNotIn("earbuds", banner)
        self.assertNotIn("AR(1)", banner)

    def test_task_signal_skips_rest_and_ignores_nan_in_median(self):
        (self.run / "sub-X_task-hcprest_space-T1w_boldref.nii.gz").touch()
        task = self.run / "sub-X_task-production_space-T1w_boldref.nii.gz"
        nib.save(nib.Nifti1Image(np.ones((4, 4, 4)), np.eye(4)), task)
        hemis = {h: {"cortex": np.ones(3, bool)} for h in "LR"}
        with patch.object(fl, "FMRIPREP", self.raw), patch.object(
                report.sf, "sample", side_effect=[[np.nan, .2, 2.], [2., 3., 4.]]):
            ratios = report.signal_ratios("X", hemis)
        np.testing.assert_allclose(ratios["L"], [np.nan, .1, 1.])

    def test_myelin_corrects_partial_mask_coverage(self):
        anat = self.sub / "anat"
        anat.mkdir()
        # Constant ratio of two, with a mask boundary between x=0 and x=1.
        t2 = np.indices((5, 5, 5))[0].astype("f4")
        for suffix, data in [("T1w", 2*t2), ("desc-preproc_T1w", 2*t2), ("desc-preproc_T2w", t2),
                             ("desc-aparcaseg_dseg", np.full_like(t2, 2))]:
            nib.save(nib.Nifti1Image(data, np.eye(4)), anat / f"sub-X_{suffix}.nii.gz")
        verts = np.array([[.25, 1, 2], [.5, 2, 2], [.75, 1, 2], [1., 2, 2]], "f4")
        faces = np.array([[0, 1, 2], [1, 2, 3]], "i4")
        for h in "LR":
            for kind, dz in (("pial", 1), ("midthickness", 0), ("white", -1)):
                mesh = nib.gifti.GiftiImage(darrays=[
                    nib.gifti.GiftiDataArray(verts + np.array([0, 0, dz], "f4"), intent="pointset"),
                    nib.gifti.GiftiDataArray(faces, intent="triangle")])
                nib.save(mesh, anat / f"sub-X_hemi-{h}_{kind}.surf.gii")
        with patch.object(fl, "ROOT", self.base), patch.object(fl, "FMRIPREP", self.raw), patch.object(
                report, "smooth_on_surface", side_effect=lambda values, *args: values):
            result = report.myelin("X")
        for values in result.values():
            np.testing.assert_allclose(values, [np.nan, 1., 1., 1.])

    def test_run_names(self):
        paths = [Path(f"sub-X_ses-{s}_task-production_run-01_space-T1w_bold.nii.gz") for s in ("01", "02")]
        self.assertEqual(fl.run_labels(paths), ["ses-01_run-01", "ses-02_run-01"])

    def test_bandpass_and_censor(self):
        n = 400
        x = np.random.default_rng(5).normal(size=(n, 6))
        bad = np.zeros(n, bool)
        bad[[0, 1, 150, 151, 152]] = True
        q = rest.band_basis(n, 1.0, x, bad)
        np.testing.assert_allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-10)
        np.testing.assert_allclose(q[bad], 0, atol=1e-11)
        np.testing.assert_allclose(q.T @ x, 0, atol=1e-10)
        np.testing.assert_allclose(q.sum(0), 0, atol=1e-10)
        with self.assertRaises(ValueError):
            rest.band_basis(20, 1.0, x[:20], bad[:20])

    def test_hcp_screen(self):
        expected = (104, 104, 72, 488)
        self.assertFalse(list(hcp.differences(hcp.TARGET, expected, (2, 2, 2))))
        actual = dict(hcp.TARGET, RepetitionTime=1.079, EchoTime=.0542, ReconMatrixPE=188)
        self.assertEqual(len(list(hcp.differences(actual, (104, 188, 72, 1100), (2, 2, 2)))), 4)
        with patch.object(hcp.nib, "load") as load:
            img = load.return_value
            img.shape = expected
            img.affine = np.diag([2., 2., 2., 1.])
            img.header.get_zooms.return_value = (2., 2., 2., .8)
            paths = [self.base / f"{key}.nii.gz" for key in ("ap", "pa")]
            for path, pe in zip(paths, ["j-", "j"]):
                path.with_suffix("").with_suffix(".json").write_text(
                    json.dumps(dict(hcp.TARGET, PhaseEncodingDirection=pe)))
            self.assertFalse(list(hcp.check_pair(paths)))
            self.assertTrue(list(hcp.check_pair(paths[::-1])))

    def test_bilateral_rest_seeds(self):
        with patch.object(fl, "ROOT", self.base):
            self.assertEqual(len(rest.seeds_for("X")), 18)
            atlas = self.base / "atlases/HCP-MMP1"
            atlas.mkdir(parents=True)
            (atlas / "lh.HCP-MMP1.annot").touch()
            with self.assertRaisesRegex(ValueError, "Both"):
                rest.seeds_for("X")
            (atlas / "rh.HCP-MMP1.annot").touch()
            seeds = rest.seeds_for("X")
            self.assertEqual(len({s[0] for s in seeds}), 24)
            self.assertEqual(seeds[:7], rest.SEEDS)
            for key, title, h, spec, (other, kind, arg) in seeds:
                self.assertNotEqual(h, other)
                self.assertEqual(spec, (kind, arg))
                self.assertEqual(sum(r[2] == other and r[3] == spec for r in seeds), 1)

    def test_seed_map_uses_only_valid_vertices(self):
        mask = np.array([True] * 6 + [False])
        valid = {"L": np.array([False] + [True] * 6), "R": np.ones(7, bool)}
        clean = {"L": np.array([[1, 0]] * 5 + [[0, 1]]), "R": np.array([[-1, 0]] * 7)}
        result = rest.corr_map(clean, valid, {"L": 7, "R": 7}, "L", mask)
        np.testing.assert_allclose(result["L"], [np.nan] + [1] * 5 + [0])
        np.testing.assert_allclose(result["R"], -1)
        mask[1] = False
        self.assertIsNone(rest.corr_map(clean, valid, {"L": 7, "R": 7}, "L", mask))

    def test_censor_neighbors_and_startup(self):
        n = 400
        fake = self.base / "test_hemi-L_space-fsnative_bold.func.gii"
        conf = pd.DataFrame(
            {"non_steady_state_outlier00": [1] + [0] * (n - 1), "framewise_displacement": np.zeros(n)}
        )
        conf["std_dvars"] = 1.0
        conf.loc[90, "std_dvars"] = 2.0
        conf.loc[[0, 22], "framewise_displacement"] = 2
        conf.to_csv(self.base / "test_desc-confounds_timeseries.tsv", sep="\t", index=False)
        _, bad, *_ = rest.confounds_matrix(fake, n, 1.0, np.arange(n, dtype=float))
        np.testing.assert_array_equal(np.flatnonzero(bad), [0, 21, 22, 23, 89, 90, 91])

    def test_variable_surface_support(self):
        def c(v):
            return Contrast(
                effect=np.array([v], float), variance=np.ones(len(v)), dof=40, stat_type="t", dim=1
            )

        a, b = c([1, 2]), c([3, 4])
        result = sg.pooled_z([(a, np.array([1, 1, 0, 0], bool)), (b, np.array([0, 1, 1, 0], bool))])
        expected = [a.z_score()[0], (c([2]) + c([3])).z_score()[0], b.z_score()[1], np.nan]
        np.testing.assert_allclose(result, expected, rtol=1e-6, equal_nan=True)

    def test_geodesic_width_and_no_wall_bleed(self):
        i, j = np.mgrid[0:25, 0:25]
        verts = np.column_stack([i.ravel(), j.ravel(), np.zeros(i.size)])
        x = (i * 25 + j)[:-1, :-1].ravel()
        faces = np.vstack([np.column_stack([x, x + 1, x + 25]), np.column_stack([x + 1, x + 25, x + 26])])
        step, iters, width = sg.mesh_smoother(verts, faces, 4.0)
        self.assertLess(abs(width - 4.0), 0.25)
        data = np.ones((len(verts), 1))
        data[128] = 1e8
        ok = data[:, 0] == 1.0
        sm = sg.smooth(data, ok, step, iters)
        np.testing.assert_allclose(sm[ok], 1.0)
        self.assertEqual(sm[128, 0], 0)

    def test_sign_resolution(self):
        self.assertTrue(np.isnan(block_check.sign_check(np.ones((1, 1)))).all())
        np.testing.assert_allclose(block_check.sign_check(np.array([[1.0, -1.0], [1.0, 1.0]])), [1.0, 1.0])
        np.testing.assert_allclose(block_check.sign_check(np.ones((2, 1))), [0.5])

    def test_all_tasks_have_diagnostics(self):
        self.assertEqual(set(fl.TASKS), set(calibration.SPECS))
        for task, pair in calibration.SPECS.items():
            self.assertFalse(set(pair) - {None} - set(fl.TASKS[task]["labels"]))

    def image(self, rel, meta):
        image = self.sub / rel
        image.parent.mkdir(exist_ok=True, parents=True)
        image.write_bytes(gzip.compress(b"test"))
        image.with_suffix("").with_suffix(".json").write_text(json.dumps(meta))
        return image

    def test_mixed_views_and_duplicate_safety(self):
        t1 = self.image("ses-01/anat/sub-X_ses-01_T1w.nii.gz", {})
        t1.with_suffix("").write_bytes(b"test")
        for ses, task, pair in [
            ("01", "production", None),
            ("02", "production", "task"),
            ("02", "hcprest", "hcp"),
        ]:
            meta = {"PhaseEncodingDirection": "j-"}
            if pair:
                meta["B0FieldSource"] = pair
            b = self.image(f"ses-{ses}/func/sub-X_ses-{ses}_task-{task}_run-01_bold.nii.gz", meta)
            if task != "hcprest":
                b.with_name(b.name.replace("_bold.nii.gz", "_events.tsv")).touch()
            if pair:
                for direction, axis in [("AP", "j-"), ("PA", "j")]:
                    m = self.image(
                        f"ses-02/fmap/sub-X_ses-02_acq-{pair}_dir-{direction}_epi.nii.gz",
                        dict(
                            B0FieldIdentifier=pair,
                            PhaseEncodingDirection=axis,
                            SliceTiming=[12],
                            RepetitionTime=7,
                        ),
                    )
        with patch.object(prep, "RAW", self.raw):
            plan = prep.plan("X")
            self.assertTrue(any("SliceTiming tag stripped" in w for w in plan["warnings"]))
            batches = plan["passes"]
            self.assertEqual([b["correction"] for b in batches], ["SyN", "PEPOLAR", "PEPOLAR"])
            for k, batch in enumerate(batches):
                view = prep.build_view(batch, self.base / str(k))
                self.assertEqual(len(list(view.rglob("*bold.nii.gz"))), 1)
                self.assertEqual(len(list(view.rglob("*epi.nii.gz"))), 2 if k else 0)
                for side in view.rglob("*epi.json"):
                    self.assertNotIn("SliceTiming", json.loads(side.read_text()))
                self.assertFalse(list(view.rglob("*.nii")))
            self.assertIn("SliceTiming", prep.metadata(m))
            t1.with_suffix("").write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "conflicting"):
                prep.plan("X")
            t1.with_suffix("").unlink()
            m.unlink()
            with self.assertRaisesRegex(ValueError, "reversed pair"):
                prep.plan("X")
