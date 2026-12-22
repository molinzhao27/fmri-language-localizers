"""Small, synthetic regression cases. Run in the analysis image, no participant data."""

import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.io import savemat
from nilearn.glm.contrasts import Contrast

import block_check
import check_hcp_rest as hcp
import check_outputs
import calibration
import firstlevel as fl
import lesion_seg
import make_report
import motor_events
import native_regions
import package_reports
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
            self.assertFalse(set(pair) - set(fl.block_conditions(fl.TASKS[task])))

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

    def test_safe_json_and_xss_escaping(self):
        payload = {"x": "</script><img src=x onerror=alert(1)>&"}
        encoded = report.safe_json(payload)
        self.assertNotIn("<", encoded)
        self.assertNotIn(">", encoded)
        self.assertNotIn("&", encoded)
        self.assertIn("\\u003c/script\\u003e", encoded)
        self.assertIn("\\u0026", encoded)
        self.assertEqual(json.loads(encoded), payload)

        # Verify viewer() embeds safe_json and escapes dynamic labels in showPick.
        hemis = {}
        for h in "LR":
            hemis[h] = {
                "verts": np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float),
                "faces": np.array([[0, 1, 2]], int),
                "gray": np.full(3, 0.6),
                "cortex": np.array([True, True, False]),
                "weak": None,
                "rest_weak": None,
            }
        viewer_path = self.base / "viewer.html"
        report.viewer("X</script><b>", hemis, [], {}, {}, viewer_path)
        html_text = viewer_path.read_text()
        meta_line = html_text.split("const META = ", 1)[1].split(";\n", 1)[0]
        self.assertNotIn("</script>", meta_line)
        self.assertEqual(json.loads(meta_line)["subject"], "X</script><b>")
        self.assertIn("const escHtml =", html_text)
        self.assertIn("escHtml(label(selA))", html_text)
        self.assertIn("escHtml(label(selB))", html_text)

        # Verify make_report escapes sub in title/h1 and quotes viewer fragment.
        deriv = self.base / "deriv_xss"
        sub = "X'<b>&"
        (deriv / "surface" / f"sub-{sub}").mkdir(parents=True)
        (deriv / "surface" / f"sub-{sub}" / f"sub-{sub}_desc-3d_viewer.html").write_text("ok")
        (deriv / "rest" / f"sub-{sub}").mkdir(parents=True)
        (deriv / "rest" / f"sub-{sub}" / f"sub-{sub}_rest_summary.tsv").write_text(
            "seed\ttitle\truns\ttotal_min\tsplit_half_r\tcontra_homolog_mean_r\t"
            "contra_homolog_peak_r\tpct_cortex_r>0.25\ttop_task_match\n"
        )
        with patch.object(make_report, "DERIV", deriv), patch.object(make_report, "ROOT", self.base), patch("sys.stdout"):
            make_report.main(sub)
        page = (deriv / "reports" / f"sub-{sub}.html").read_text()
        self.assertIn("<title>sub-X&#x27;&lt;b&gt;&amp;</title>", page)
        self.assertIn("<h1>sub-X&#x27;&lt;b&gt;&amp;</h1>", page)
        self.assertIn("viewer.html#X%27%3Cb%3E%26", page)
        self.assertNotIn("<h1>sub-X'<b>&</h1>", page)

    def test_package_reports_security_manifest_and_lesion_filter(self):
        proj = self.base / "proj"
        deriv = proj / "derivatives"
        reports_dir = deriv / "reports"
        reports_dir.mkdir(parents=True)

        # Empty reports directory fails closed with ValueError.
        out_empty = self.base / "empty.zip"
        with patch.object(package_reports, "ROOT", proj), patch.object(package_reports, "DERIV", deriv):
            with self.assertRaises(ValueError):
                package_reports.main([str(out_empty)])
        self.assertFalse(out_empty.exists())

        # Out-of-root link (even to an existing file outside ROOT) is rejected as missing.
        outside = self.base / "outside_secret.txt"
        outside.write_text("secret")
        (reports_dir / "sub-X.html").write_text("<a href='../../../outside_secret.txt'>leak</a>")
        out_bad = self.base / "bad.zip"
        with patch.object(package_reports, "ROOT", proj), patch.object(package_reports, "DERIV", deriv), \
                patch("sys.stdout"):
            with self.assertRaises(SystemExit) as cm:
                package_reports.main([str(out_bad)])
        self.assertEqual(cm.exception.code, 1)
        self.assertFalse(out_bad.exists())

        # Lesion filtering (.tsv/.npz/.txt blocked), conditional viewer/guide links, ZIP_STORED viewer,
        # privacy warning on stderr, and SHA256SUMS verification.
        lesion_anat = deriv / "lesion/sub-X/anat"
        lesion_anat.mkdir(parents=True)
        (lesion_anat / "sub-X_desc-lesion_qc.png").write_bytes(b"\x89PNG\r\n\x1a\nqc")
        for blocked in ("sub-X_extra.tsv", "sub-X_extra.npz", "sub-X_notes.txt", "sub-X_metrics.json"):
            (lesion_anat / blocked).write_text("blocked")

        # Without viewer.html or guide.html linked -> neither link emitted in index.html.
        (reports_dir / "sub-X.html").write_text(
            "<img src='../lesion/sub-X/anat/sub-X_desc-lesion_qc.png'>"
            "<a href='../lesion/sub-X/anat/sub-X_extra.tsv'>t</a>"
            "<a href='../lesion/sub-X/anat/sub-X_extra.npz'>n</a>"
            "<a href='../lesion/sub-X/anat/sub-X_notes.txt'>x</a>"
            "<a href='../lesion/sub-X/anat/sub-X_metrics.json'>j</a>"
        )
        out1 = self.base / "bundle1.zip"
        stderr_buf = io.StringIO()
        with patch.object(package_reports, "ROOT", proj), patch.object(package_reports, "DERIV", deriv), \
                patch("sys.stdout"), patch("sys.stderr", stderr_buf):
            package_reports.main([str(out1)])
        self.assertIn("PRIVACY WARNING", stderr_buf.getvalue())
        with zipfile.ZipFile(out1) as zf:
            names = set(zf.namelist())
            self.assertIn("derivatives/lesion/sub-X/anat/sub-X_desc-lesion_qc.png", names)
            self.assertNotIn("derivatives/lesion/sub-X/anat/sub-X_extra.tsv", names)
            self.assertNotIn("derivatives/lesion/sub-X/anat/sub-X_extra.npz", names)
            self.assertNotIn("derivatives/lesion/sub-X/anat/sub-X_notes.txt", names)
            self.assertNotIn("derivatives/lesion/sub-X/anat/sub-X_metrics.json", names)
            index_html = zf.read("index.html").decode("utf-8")
            self.assertNotIn("viewer.html", index_html)
            self.assertNotIn("guide.html", index_html)
            # Verify SHA256SUMS manifest covers every member sorted by arcname (excluding SHA256SUMS).
            self.assertIn("SHA256SUMS", names)
            manifest_lines = zf.read("SHA256SUMS").decode("utf-8").splitlines()
            expected_members = sorted(n for n in names if n != "SHA256SUMS")
            self.assertEqual([line.split("  ", 1)[1] for line in manifest_lines], expected_members)
            for line in manifest_lines:
                digest, arcname = line.split("  ", 1)
                self.assertEqual(digest, hashlib.sha256(zf.read(arcname)).hexdigest())

        # With --no-lesion-qc, viewer.html, guide.html, and 3D viewer HTML -> QC PNG excluded,
        # viewer/guide links present, and 3D viewer stored uncompressed (ZIP_STORED).
        surf_dir = deriv / "surface/sub-X"
        surf_dir.mkdir(parents=True)
        (surf_dir / "sub-X_desc-3d_viewer.html").write_text("<html>viewer</html>" * 50)
        (reports_dir / "viewer.html").write_text("<a href='../surface/sub-X/sub-X_desc-3d_viewer.html'>X</a>")
        (reports_dir / "guide.html").write_text("<p>guide</p>")
        (reports_dir / "sub-X.html").write_text(
            "<a href='viewer.html#X'>v</a><a href='guide.html'>g</a>"
            "<img src='../lesion/sub-X/anat/sub-X_desc-lesion_qc.png'>"
        )
        out2 = self.base / "bundle2.zip"
        stderr_buf2 = io.StringIO()
        with patch.object(package_reports, "ROOT", proj), patch.object(package_reports, "DERIV", deriv), \
                patch("sys.stdout"), patch("sys.stderr", stderr_buf2):
            package_reports.main(["--no-lesion-qc", str(out2)])
        self.assertEqual(stderr_buf2.getvalue(), "")
        with zipfile.ZipFile(out2) as zf:
            names = set(zf.namelist())
            self.assertNotIn("derivatives/lesion/sub-X/anat/sub-X_desc-lesion_qc.png", names)
            self.assertIn("derivatives/reports/viewer.html", names)
            self.assertIn("derivatives/reports/guide.html", names)
            self.assertEqual(
                zf.getinfo("derivatives/surface/sub-X/sub-X_desc-3d_viewer.html").compress_type,
                zipfile.ZIP_STORED,
            )
            index_html = zf.read("index.html").decode("utf-8")
            self.assertIn("derivatives/reports/viewer.html", index_html)
            self.assertIn("derivatives/reports/guide.html", index_html)

    def test_check_outputs_validation_preprocessing_and_rest_lesion(self):
        # 1. validation.tsv checks: unacknowledged FAIL fails closed; FAIL (known cause) passes.
        v_fail = self.base / "val_fail.tsv"
        v_fail.write_text("subject\tcheck\tresult\tdetail\nX\thand\tFAIL\tmismatch\n")
        with self.assertRaisesRegex(ValueError, "Validation failures"):
            check_outputs.check_validation_table(v_fail)
        check_outputs.check_validation_table(v_fail, allow_known_fail=True)

        v_known = self.base / "val_known.tsv"
        v_known.write_text(
            "subject\tcheck\tresult\tdetail\n"
            "X\tsound\tFAIL (known cause)\tearbuds\n"
            "X\tnull\tWARN\tinflated\n"
            "X\tvisual\tPASS\tok\n"
        )
        check_outputs.check_validation_table(v_known)

        # 2. preprocessing.tsv checks: verify raw_sha256 and confounds_sha256 when files exist locally.
        deriv = self.base / "derivatives"
        stem = "sub-X_ses-01_task-production_run-01"
        raw_bold = self.run / f"{stem}_bold.nii.gz"
        raw_bold.write_bytes(b"raw-bold-bytes")
        conf_dir = deriv / "fmriprep/sub-X/ses-01/func"
        conf_dir.mkdir(parents=True)
        conf_tsv = conf_dir / f"{stem}_desc-confounds_timeseries.tsv"
        conf_tsv.write_text("trans_x\n0.0\n")
        prep_tsv = self.base / "sub-X_preprocessing.tsv"
        prep_tsv.write_text(
            "run\traw_sha256\tconfounds_sha256\n"
            f"{stem}\t{prep.digest(raw_bold)}\t{prep.digest(conf_tsv)}\n"
        )
        with patch.object(prep, "RAW", self.raw), patch.object(check_outputs, "D", deriv):
            check_outputs.check_preprocessing_table(prep_tsv, "X")
            # Tamper confounds -> fail closed.
            conf_tsv.write_text("trans_x\n1.0\n")
            with self.assertRaisesRegex(ValueError, "Confounds SHA-256 mismatch"):
                check_outputs.check_preprocessing_table(prep_tsv, "X")
            # Restore confounds, tamper raw BOLD -> fail closed.
            conf_tsv.write_text("trans_x\n0.0\n")
            raw_bold.write_bytes(b"tampered-bold")
            with self.assertRaisesRegex(ValueError, "Raw BOLD SHA-256 mismatch"):
                check_outputs.check_preprocessing_table(prep_tsv, "X")
            # Missing local raw BOLD is skipped cleanly if not present locally.
            raw_bold.unlink()
            check_outputs.check_preprocessing_table(prep_tsv, "X")

        # 3. rest_lesion.json check when active lesion exists.
        lesion_mask = lesion_seg.mask_path(deriv, "X", "nnunet")
        lesion_mask.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.uint8), np.eye(4)), lesion_mask)
        rest_dir = deriv / "rest/sub-X"
        rest_dir.mkdir(parents=True)
        summary_df = pd.DataFrame([{"seed": "lang_ifg", "lesion_overlap_pct": 0.0, "lesion_flagged": False}])
        with patch.object(check_outputs, "D", deriv):
            with self.assertRaises(FileNotFoundError):
                check_outputs.check_rest_lesion("X", rest_dir, {"lang_ifg"}, summary_df)
            rl_path = rest_dir / "sub-X_rest_lesion.json"
            rl_path.write_text(json.dumps({
                "lesion_source": "nnunet",
                "mask_sha256": lesion_seg.sha256(lesion_mask),
                "gsr_excluded_vertices": {"L": 0, "R": 0},
                "seeds": {"lang_ifg": {"lesion_overlap_pct": 0.0, "lesion_flagged": False}},
            }))
            check_outputs.check_rest_lesion("X", rest_dir, {"lang_ifg"}, summary_df)
            rl_path.write_text(json.dumps({
                "lesion_source": "nnunet",
                "mask_sha256": "stale",
                "gsr_excluded_vertices": {"L": 0, "R": 0},
                "seeds": {"lang_ifg": {"lesion_overlap_pct": 0.0, "lesion_flagged": False}},
            }))
            with self.assertRaisesRegex(ValueError, "stale"):
                check_outputs.check_rest_lesion("X", rest_dir, {"lang_ifg"}, summary_df)

    def test_check_outputs_viewer_compare_and_full_verify(self):
        # 1. Strict NO_DATA (-32768) vs -32767 comparison in compare_packed().
        cortical = np.array([True, True, True, False])
        check_outputs.compare_packed(
            np.array([np.nan, 1.23, -3.45, np.nan]),
            np.array([-32768, 124, -345, 0], dtype=np.int16),  # atol=1 allowed on valid vertex (123 vs 124)
            cortical,
            100,
        )
        # Expected NO_DATA (-32768), packed -32767 -> MUST fail despite |diff| == 1!
        with self.assertRaisesRegex(ValueError, "NO_DATA"):
            check_outputs.compare_packed(
                np.array([np.nan, 1.0, 2.0, np.nan]),
                np.array([-32767, 100, 200, 0], dtype=np.int16),
                cortical,
                100,
            )
        # Expected valid value, packed NO_DATA (-32768) -> MUST fail!
        with self.assertRaisesRegex(ValueError, "NO_DATA"):
            check_outputs.compare_packed(
                np.array([-327.0, 1.0, 2.0, np.nan]),
                np.array([-32768, 100, 200, 0], dtype=np.int16),
                cortical,
                100,
            )
        # Valid vertices differing by > 1 -> MUST fail!
        with self.assertRaisesRegex(ValueError, "differ"):
            check_outputs.compare_packed(
                np.array([1.0, 2.0, 3.0, np.nan]),
                np.array([102, 200, 300, 0], dtype=np.int16),
                cortical,
                100,
            )
        # Myelin strict 0 (off-cortex/NaN) vs 1 check.
        check_outputs.compare_myelin(np.array([np.nan, 1.0, 1.25]), np.array([0, 1002, 1251], dtype=np.uint16))
        with self.assertRaisesRegex(ValueError, "off-cortex"):
            check_outputs.compare_myelin(np.array([np.nan, 1.0]), np.array([1, 1001], dtype=np.uint16))

        # 2. End-to-end synthetic verify_viewer checking smoothed, unsmoothed, myelin, bit 0, and bit 3.
        deriv = self.base / "vderiv"
        anat = deriv / "fmriprep/sub-X/ses-01/anat"
        first = deriv / "firstlevel/sub-X"
        surf = deriv / "surface/sub-X"
        vol_dir = first / "temporal/volume/almsemanticvisual"
        surf_dir_t = first / "temporal/surface/almsemanticvisual"
        est_dir = first / "estimates"
        for d in (anat, surf, vol_dir, surf_dir_t, est_dir):
            d.mkdir(parents=True, exist_ok=True)

        affine = np.eye(4)
        z_sm = np.full((6, 6, 6), 4.0, dtype=np.float32)
        z_un = np.full((6, 6, 6), -2.5, dtype=np.float32)
        z_bv = np.full((6, 6, 6), 3.0, dtype=np.float32)
        mask = np.ones((6, 6, 6), dtype=bool)
        mask[:, :, 0] = False
        z_sm[:, :, 0] = 0.0
        z_un[:, :, 0] = 0.0
        z_bv[:, :, 0] = 0.0
        stem = "sub-X_task-almsemanticvisual"
        nib.save(nib.Nifti1Image(z_sm, affine), first / f"{stem}_contrast-language_gt_control_stat-z.nii.gz")
        nib.save(nib.Nifti1Image(z_un, affine), first / f"{stem}_contrast-language_gt_control_desc-unsmoothed_stat-z.nii.gz")
        nib.save(nib.Nifti1Image(z_bv, affine), vol_dir / "language_gt_control_stat-z.nii.gz")
        np.savez(vol_dir / "runs.npz", mask=mask, affine=affine)
        np.savez(surf / f"{stem}_desc-coverage.npz", smoothed=mask, smoothed_affine=affine,
                 unsmoothed=mask, unsmoothed_affine=affine)

        # 4 vertices per hemisphere: v0 inside mask & lesion & weak BOLD, v1 outside mask (z=0), v2 normal, v3 medial wall.
        verts_w = np.array([[2.0, 2.0, 2.0], [2.0, 2.0, 0.0], [3.0, 3.0, 3.0], [4.0, 4.0, 4.0]], np.float32)
        verts_p = verts_w + np.array([0.0, 0.0, 0.5], np.float32)
        faces = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
        cortex_arr = np.array([1, 1, 1, 0], np.int32)
        bold_sig = np.array([0.2, 0.8, 1.0, 0.1], np.float32)
        myelin_arr = np.array([0.9, 1.1, 1.3, np.nan], np.float32)
        surf_z = np.array([5.0, np.nan, -1.5, np.nan], np.float32)
        blk_z = np.array([4.5, np.nan, -1.2, np.nan], np.float32)
        runs_arr = np.array([1, 0, 1, 0], np.int32)

        # Create active lesion mask + projected surface lesion (vertex 0 is lesioned).
        lesion_vol = np.zeros((6, 6, 6), np.uint8)
        lesion_vol[2, 2, 2] = 1
        lesion_mask_path = lesion_seg.mask_path(deriv, "X", "nnunet")
        lesion_mask_path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(lesion_vol, affine), lesion_mask_path)

        hemis = {}
        for h in "LR":
            for kind, coords in (("white", verts_w), ("pial", verts_p)):
                nib.save(
                    nib.gifti.GiftiImage(darrays=[
                        nib.gifti.GiftiDataArray(coords, intent="NIFTI_INTENT_POINTSET"),
                        nib.gifti.GiftiDataArray(faces, intent="NIFTI_INTENT_TRIANGLE"),
                    ]),
                    anat / f"sub-X_ses-01_hemi-{h}_{kind}.surf.gii",
                )
            nib.save(
                nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(cortex_arr, intent="NIFTI_INTENT_LABEL")]),
                anat / f"sub-X_ses-01_hemi-{h}_desc-cortex_mask.label.gii",
            )
            nib.save(
                nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(bold_sig, intent="NIFTI_INTENT_SHAPE")]),
                surf / f"sub-X_hemi-{h}_desc-boldSignal.shape.gii",
            )
            nib.save(
                nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(myelin_arr, intent="NIFTI_INTENT_SHAPE")]),
                surf / f"sub-X_hemi-{h}_desc-myelin.shape.gii",
            )
            nib.save(
                nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(runs_arr, intent="NIFTI_INTENT_SHAPE")]),
                est_dir / f"{stem}_hemi-{h}_desc-runs.shape.gii",
            )
            nib.save(
                nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(surf_z, intent="NIFTI_INTENT_SHAPE")]),
                first / f"{stem}_contrast-language_gt_control_hemi-{h}_{sg.SUFFIX}",
            )
            nib.save(
                nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(blk_z, intent="NIFTI_INTENT_SHAPE")]),
                surf_dir_t / f"language_gt_control_stat-z_hemi-{h}.shape.gii",
            )
            # Project lesion GIFTI with valid metadata matching lesion_mask_path.
            meta_gii = nib.gifti.GiftiMetaData({
                "LesionSource": "nnunet",
                "LesionMaskSHA256": lesion_seg.sha256(lesion_mask_path),
            })
            lesion_surf_path = lesion_seg.surface_path(deriv, "X", h)
            lesion_surf_path.parent.mkdir(parents=True, exist_ok=True)
            nib.save(
                nib.gifti.GiftiImage(
                    darrays=[nib.gifti.GiftiDataArray(np.array([1, 0, 0, 0], np.float32), intent="NIFTI_INTENT_SHAPE")],
                    meta=meta_gii,
                ),
                lesion_surf_path,
            )
            cortex_b = cortex_arr > 0
            hemis[h] = {
                "verts": verts_p.astype(float),
                "faces": faces.astype(int),
                "gray": np.full(4, 0.6),
                "cortex": cortex_b,
                "weak": (bold_sig < report.WEAK_SIGNAL) & cortex_b,
                "rest_weak": None,
                "lesion": np.array([True, False, False, False]) & cortex_b,
                "lesion_source": "nnunet",
                "counts": {"almsemanticvisual": runs_arr},
            }

        with patch.object(fl, "ROOT", self.base), patch.object(fl, "FMRIPREP", deriv / "fmriprep"), \
                patch.object(fl, "OUT", deriv / "firstlevel"), patch.object(check_outputs, "D", deriv), \
                patch.object(rest, "OUT", deriv / "rest"), \
                patch.object(fl, "usable_runs", return_value=["run1"]), \
                patch.object(fl, "runs_for", return_value=["run1"]):
            # Compute sampled & no_data exactly as surface_report.subject() does.
            tasks = report.viewer_tasks("X")
            sampled, no_data = {}, {}
            for _, _, _, _, found in tasks:
                for _, _, cname, paths in found:
                    for v, p in paths.items():
                        if v in ("surface", "block", "runT"):
                            z = {h: nib.load(str(p).replace("_hemi-L", f"_hemi-{h}")).darrays[0].data.astype(float) for h in "LR"}
                            no_data["almsemanticvisual", cname, v] = {h: np.isnan(z[h]) & hemis[h]["cortex"] for h in "LR"}
                            sampled["almsemanticvisual", cname, v] = {h: np.where(hemis[h]["cortex"], np.nan_to_num(z[h]), 0.0) for h in "LR"}
                        else:
                            inside_img = nib.Nifti1Image(mask.astype(np.float32), affine)
                            s_map, nd_map = {}, {}
                            for h in "LR":
                                cov = np.asarray(report.sf.sample("X", inside_img, h), float)
                                raw_z = np.asarray(report.sf.sample("X", p, h), float)
                                ok = hemis[h]["cortex"] & (cov >= 0.5)
                                s_map[h] = np.where(ok, raw_z / np.maximum(cov, 0.5), 0.0)
                                nd_map[h] = hemis[h]["cortex"] & (cov < 0.5)
                            sampled["almsemanticvisual", cname, v] = s_map
                            no_data["almsemanticvisual", cname, v] = nd_map
            my = {h: myelin_arr.astype(float) for h in "LR"}
            viewer_html = surf / "sub-X_desc-3d_viewer.html"
            report.viewer("X", hemis, tasks, sampled, no_data, viewer_html, my=my, my_range=(0.9, 1.3))

            with patch("sys.stdout"):
                check_outputs.verify_viewer("X", ["almsemanticvisual"])

            # Tamper smoothed volume -> verify_viewer must catch it!
            nib.save(nib.Nifti1Image(z_sm + 2.0, affine), first / f"{stem}_contrast-language_gt_control_stat-z.nii.gz")
            with self.assertRaisesRegex(ValueError, "differ"):
                check_outputs.verify_viewer("X", ["almsemanticvisual"])
            nib.save(nib.Nifti1Image(z_sm, affine), first / f"{stem}_contrast-language_gt_control_stat-z.nii.gz")

            # Tamper unsmoothed volume -> verify_viewer must catch it!
            nib.save(nib.Nifti1Image(z_un - 2.0, affine), first / f"{stem}_contrast-language_gt_control_desc-unsmoothed_stat-z.nii.gz")
            with self.assertRaisesRegex(ValueError, "differ"):
                check_outputs.verify_viewer("X", ["almsemanticvisual"])
            nib.save(nib.Nifti1Image(z_un, affine), first / f"{stem}_contrast-language_gt_control_desc-unsmoothed_stat-z.nii.gz")

            # Tamper myelin GIFTI -> verify_viewer must catch it!
            nib.save(
                nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(myelin_arr + 0.5, intent="NIFTI_INTENT_SHAPE")]),
                surf / "sub-X_hemi-L_desc-myelin.shape.gii",
            )
            with self.assertRaisesRegex(ValueError, "myelin"):
                check_outputs.verify_viewer("X", ["almsemanticvisual"])
            nib.save(
                nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(myelin_arr, intent="NIFTI_INTENT_SHAPE")]),
                surf / "sub-X_hemi-L_desc-myelin.shape.gii",
            )

            # Tamper boldSignal (bit 0) -> verify_viewer must catch it!
            nib.save(
                nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(np.ones(4, np.float32), intent="NIFTI_INTENT_SHAPE")]),
                surf / "sub-X_hemi-L_desc-boldSignal.shape.gii",
            )
            with self.assertRaisesRegex(ValueError, "weak BOLD"):
                check_outputs.verify_viewer("X", ["almsemanticvisual"])
            nib.save(
                nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(bold_sig, intent="NIFTI_INTENT_SHAPE")]),
                surf / "sub-X_hemi-L_desc-boldSignal.shape.gii",
            )

            # Tamper lesion projection (bit 3) -> verify_viewer must catch it!
            nib.save(
                nib.gifti.GiftiImage(
                    darrays=[nib.gifti.GiftiDataArray(np.array([0, 0, 1, 0], np.float32), intent="NIFTI_INTENT_SHAPE")],
                    meta=meta_gii,
                ),
                lesion_seg.surface_path(deriv, "X", "L"),
            )
            with self.assertRaisesRegex(ValueError, "lesion flags"):
                check_outputs.verify_viewer("X", ["almsemanticvisual"])
