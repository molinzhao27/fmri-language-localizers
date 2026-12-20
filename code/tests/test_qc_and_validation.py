"""Synthetic unit tests for temporal.py, validate.py, surface_validation.py, regional_qc.py, and surface_figures.py."""

import contextlib
import io
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.glm.first_level import make_first_level_design_matrix

import firstlevel as fl
import regional_qc
import resting_state as rest
import surface_figures as sf
import surface_glm as sg
import surface_validation as sv
import temporal
import validate as val


def _grid_mesh(nx=8, ny=8, spacing=2.0):
    xs, ys = np.meshgrid(np.arange(nx) * spacing, np.arange(ny) * spacing, indexing="ij")
    verts = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(nx * ny)]).astype(np.float32)
    faces = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            v00 = i * ny + j
            v10 = (i + 1) * ny + j
            v01 = i * ny + (j + 1)
            v11 = (i + 1) * ny + (j + 1)
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])
    return verts, np.asarray(faces, dtype=np.int32)


def _save_surf_gii(path, verts, faces):
    nib.save(
        nib.gifti.GiftiImage(
            darrays=[
                nib.gifti.GiftiDataArray(verts.astype(np.float32), intent="NIFTI_INTENT_POINTSET"),
                nib.gifti.GiftiDataArray(faces.astype(np.int32), intent="NIFTI_INTENT_TRIANGLE"),
            ]
        ),
        path,
    )


def _save_shape_gii(path, values, intent="NIFTI_INTENT_ZSCORE"):
    nib.save(
        nib.gifti.GiftiImage(
            darrays=[nib.gifti.GiftiDataArray(np.asarray(values, dtype=np.float32), intent=intent)]
        ),
        path,
    )


def _save_label_gii(path, labels):
    nib.save(
        nib.gifti.GiftiImage(
            darrays=[nib.gifti.GiftiDataArray(np.asarray(labels, dtype=np.int32), intent="NIFTI_INTENT_LABEL")]
        ),
        path,
    )


def _save_func_gii(path, data_v_by_t):
    darrays = [
        nib.gifti.GiftiDataArray(data_v_by_t[:, t].astype(np.float32), intent="NIFTI_INTENT_TIME_SERIES")
        for t in range(data_v_by_t.shape[1])
    ]
    nib.save(nib.gifti.GiftiImage(darrays=darrays), path)


class TemporalAnalyzeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / "rawdata"
        self.deriv = self.root / "derivatives"
        self.fmriprep = self.deriv / "fmriprep"
        self.events = self.deriv / "events"
        self.fl_out = self.deriv / "firstlevel"
        self.val_out = self.deriv / "validation"

    def test_end_to_end_surface_block_gls_lesion_interleaved_folds_and_zero_variance(self):
        sub = "S1"
        task = "auditorylocalizer"
        anat = self.fmriprep / f"sub-{sub}" / "anat"
        func_fp = self.fmriprep / f"sub-{sub}" / "ses-01" / "func"
        func_ev = self.events / f"sub-{sub}" / "ses-01" / "func"
        func_raw = self.raw / f"sub-{sub}" / "ses-01" / "func"
        for d in (anat, func_fp, func_ev, func_raw):
            d.mkdir(parents=True)

        verts, faces = _grid_mesh(nx=8, ny=8, spacing=2.0)
        n_verts = len(verts)
        n_vols = 84
        tr = 2.0
        frames = (np.arange(n_vols) + 0.5) * tr

        # 8 alternating 12 s blocks (4 intact, 4 degraded) separated by 6 s fixation.
        ev = pd.DataFrame(
            {
                "onset": [6.0, 24.0, 42.0, 60.0, 78.0, 96.0, 114.0, 132.0],
                "duration": [12.0] * 8,
                "trial_type": ["intact", "degraded"] * 4,
            }
        )
        dm_ref = make_first_level_design_matrix(
            frames, ev, hrf_model=fl.HRF_MODEL, drift_model="cosine", high_pass=1.0 / 128.0
        )
        sig_wave = dm_ref["intact"].to_numpy() - dm_ref["degraded"].to_numpy()

        lesion_L = np.zeros(n_verts, dtype=bool)
        lesion_L[[0, 1, 2, 3]] = True
        const_L, const_R = 10, 11
        signal_verts = [35, 36, 43, 44]

        for hemi in "LR":
            _save_surf_gii(anat / f"sub-{sub}_hemi-{hemi}_midthickness.surf.gii", verts, faces)
            _save_label_gii(anat / f"sub-{sub}_hemi-{hemi}_desc-cortex_mask.label.gii", np.ones(n_verts, np.int32))

        rng = np.random.default_rng(2026)
        dummy_vol = nib.Nifti1Image(np.ones((2, 2, 2, n_vols), dtype=np.float32), np.eye(4))
        dummy_mask = nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.uint8), np.eye(4))

        for run_idx in (1, 2):
            stem = f"sub-{sub}_ses-01_task-{task}_run-0{run_idx}"
            bold = func_fp / f"{stem}_space-T1w_desc-preproc_bold.nii.gz"
            nib.save(dummy_vol, bold)
            nib.save(dummy_mask, func_fp / f"{stem}_space-T1w_desc-brain_mask.nii.gz")
            (func_fp / f"{stem}_space-T1w_desc-preproc_bold.json").write_text(
                json.dumps({"RepetitionTime": tr, "SliceTimingCorrected": True, "StartTime": 1.0})
            )
            pd.DataFrame({"framewise_displacement": np.zeros(n_vols)}).to_csv(
                func_fp / f"{stem}_desc-confounds_timeseries.tsv", sep="\t", index=False
            )
            ev.to_csv(func_ev / f"{stem}_events.tsv", sep="\t", index=False)
            ev.to_csv(func_raw / f"{stem}_events.tsv", sep="\t", index=False)

            for hemi in "LR":
                y = 1000.0 + rng.normal(0.0, 2.0, size=(n_verts, n_vols))
                # Strong intact > degraded signal at interior vertices.
                y[signal_verts, :] += 40.0 * sig_wave[None, :]
                if hemi == "L":
                    # Massive signal inside lesion must be excluded and never bleed.
                    y[lesion_L, :] = 1e6 + 5e5 * sig_wave[None, :]
                    # Zero-variance vertex must be filtered out.
                    y[const_L, :] = 1000.0
                else:
                    y[const_R, :] = 1000.0
                _save_func_gii(func_fp / f"{stem}_hemi-{hemi}_space-fsnative_bold.func.gii", y)

        def fake_lesion(_deriv, _sub, hemi):
            return lesion_L if hemi == "L" else None

        buf = io.StringIO()
        with patch.object(fl, "ROOT", self.root), patch.object(fl, "FMRIPREP", self.fmriprep), patch.object(
            fl, "EVENTS", self.events
        ), patch.object(fl, "OUT", self.fl_out), patch.object(val, "OUT", self.val_out), patch.object(
            val, "N_PERMUTATIONS", 2
        ), patch.object(temporal, "DRAWS", 2), patch.object(
            temporal.lesion_seg, "active_surface_lesion_mask", side_effect=fake_lesion
        ):
            # First inspect load_runs directly to verify interleaved L+R folds and filtering.
            kernels = {}
            runs_check, _ = temporal.designs(sub, task)
            with contextlib.redirect_stdout(buf):
                (left_mask, right_mask), folds = temporal.load_runs(sub, task, "surface", runs_check, kernels)

            self.assertFalse(left_mask[lesion_L].any())
            self.assertFalse(left_mask[const_L])
            self.assertFalse(right_mask[const_R])

            n_left = int(left_mask.sum())
            n_right = int(right_mask.sum())
            for fold in folds:
                n_in_L = int((fold < n_left).sum())
                n_in_R = int((fold >= n_left).sum())
                self.assertGreater(n_in_L, 0)
                self.assertGreater(n_in_R, 0)
                self.assertLessEqual(abs(n_in_L - n_left / 2), 1)
                self.assertLessEqual(abs(n_in_R - n_right / 2), 1)

            # Now run full end-to-end analyze().
            with contextlib.redirect_stdout(buf):
                temporal.analyze(sub, task, "surface", kernels)

        maps_dir = self.fl_out / f"sub-{sub}" / "temporal" / "surface" / task
        checks_dir = self.val_out / f"sub-{sub}" / "temporal" / "surface" / task

        # Verify model.json metadata.
        details = json.loads((checks_dir / "model.json").read_text())
        self.assertEqual(len(details), 4)  # 2 runs x 2 spatial folds
        self.assertTrue(all(d["fold_scheme"] == "symmetric_interleaved" for d in details))

        # Verify runs.npz excludes lesion and zero-variance vertices.
        with np.load(maps_dir / "runs.npz") as npz:
            self.assertEqual(npz["effect"].shape[0], 2)
            self.assertFalse(npz["L"][lesion_L].any())
            self.assertFalse(npz["L"][const_L])
            self.assertFalse(npz["R"][const_R])

        # Verify output z-maps: NaN on lesion/zero-variance, strong positive z on signal vertices.
        z_L = nib.load(maps_dir / "intact_gt_degraded_stat-z_hemi-L.shape.gii").darrays[0].data
        z_R = nib.load(maps_dir / "intact_gt_degraded_stat-z_hemi-R.shape.gii").darrays[0].data
        self.assertTrue(np.isnan(z_L[lesion_L]).all())
        self.assertTrue(np.isnan(z_L[const_L]))
        self.assertTrue(np.isnan(z_R[const_R]))
        self.assertGreater(float(z_L[signal_verts].mean()), 3.1)
        self.assertGreater(float(z_R[signal_verts].mean()), 3.1)

        # Verify companion summary, agreement, run-t, and stress draw TSVs exist.
        self.assertTrue((maps_dir / "intact_gt_degraded_run-t_stat-z_hemi-L.shape.gii").is_file())
        self.assertTrue((checks_dir / "summary.tsv").is_file())
        self.assertTrue((checks_dir / "agreement.tsv").is_file())
        self.assertTrue((checks_dir / "draws-0.tsv").is_file())
        self.assertTrue((checks_dir / f"draws-{temporal.SEED}.tsv").is_file())

    def test_volume_zero_variance_filter_and_interleaved_folds(self):
        rng = np.random.default_rng(11)
        data = np.column_stack(
            [
                100.0 + rng.normal(0.0, 2.0, size=30),  # valid
                np.full(30, 100.0),                     # zero variance
                np.full(30, -5.0),                      # non-positive mean
                np.r_[np.nan, np.full(29, 100.0)],      # non-finite
            ]
        )
        steady = np.ones(30, dtype=bool)
        _, valid = temporal._scale_steady_state(data, steady)
        np.testing.assert_array_equal(valid, [True, False, False, False])

        # 3D checkerboard folds balance across left (x < 2) and right (x >= 2) halves.
        xyz = np.argwhere(np.ones((4, 4, 4), dtype=bool))
        split = temporal._interleaved_volume_folds(xyz)
        for fold in (0, 1):
            in_fold = split == fold
            self.assertEqual(int((in_fold & (xyz[:, 0] < 2)).sum()), 16)
            self.assertEqual(int((in_fold & (xyz[:, 0] >= 2)).sum()), 16)


class ValidateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / "rawdata"
        (self.raw / "sub-X").mkdir(parents=True)

    def test_split_merged_empty_zero_duration_and_per_condition_modes(self):
        # 1) Empty input -> empty DataFrame with expected columns, no IndexError.
        empty = pd.DataFrame(columns=["onset", "duration", "trial_type"])
        res_empty = val.split_merged(empty)
        self.assertTrue(res_empty.empty)
        self.assertEqual(list(res_empty.columns), ["onset", "duration", "trial_type"])

        # 2) Zero-duration blocks -> safe (no ZeroDivisionError).
        zeros = pd.DataFrame({"onset": [0.0, 5.0], "duration": [0.0, 0.0], "trial_type": ["a", "b"]})
        res_zero = val.split_merged(zeros)
        self.assertEqual(len(res_zero), 2)
        np.testing.assert_allclose(res_zero["duration"], [0.0, 0.0])

        # 3) Per-condition modal durations:
        #    B has mode 6.0 (4x 6.0 + 1x 12.0 merged => 6 blocks of 6.0)
        #    A has mode 12.0 (2x 12.0 + 1x 24.0 merged => 4 blocks of 12.0)
        #    Global mode would be 6.0 and wrongly split A's 12.0 blocks into halves!
        mixed = pd.DataFrame(
            {
                "onset": [0.0, 8.0, 16.0, 24.0, 32.0, 50.0, 64.0, 78.0],
                "duration": [6.0, 6.0, 6.0, 6.0, 12.0, 12.0, 12.0, 24.0],
                "trial_type": ["B", "B", "B", "B", "B", "A", "A", "A"],
            }
        )
        split = val.split_merged(mixed)
        a_rows = split[split["trial_type"] == "A"]
        b_rows = split[split["trial_type"] == "B"]
        self.assertEqual(len(a_rows), 4)
        np.testing.assert_allclose(a_rows["duration"], [12.0] * 4)
        self.assertEqual(len(b_rows), 6)
        np.testing.assert_allclose(b_rows["duration"], [6.0] * 6)

    def test_hand_record_and_hand_check_reject_unrecognized_typos(self):
        participants = self.raw / "participants.tsv"
        sessions = self.raw / "sub-X" / "sub-X_sessions.tsv"

        with patch.object(fl, "ROOT", self.root):
            # Explicit n/a in sessions.tsv cleanly overrides participants.tsv without error.
            participants.write_text("participant_id\tresponse_hand\nsub-X\tright\n")
            sessions.write_text("session_id\tresponse_hand\nses-01\tn/a\n")
            self.assertEqual(val.hand_record("X", "ses-01"), (None, None))
            self.assertEqual(val.hand_record("X", "ses-02"), ("right", "participants.tsv"))

            # Unrecognized non-empty typo in sessions.tsv must be rejected cleanly (not silently treated as None/PASS).
            sessions.write_text("session_id\tresponse_hand\nses-01\trght\n")
            with self.assertRaises(ValueError):
                val.hand_record("X", "ses-01")

            # Unrecognized non-empty typo in participants.tsv must also be rejected cleanly.
            sessions.unlink()
            participants.write_text("participant_id\tresponse_hand\nsub-X\tlef\n")
            with self.assertRaises(ValueError):
                val.hand_record("X", "ses-01")

        # Direct hand_check mismatch against an unexpected label never reports PASS.
        result, _ = val.hand_check(60, 40, "rght", "participants.tsv")
        self.assertEqual(result, "FAIL")


class SurfaceValidationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _write_visit_pair(self, est, sub, task, contrast, ses, left_vals, right_vals):
        _save_shape_gii(est / f"sub-{sub}_{ses}_task-{task}_contrast-{contrast}_hemi-L_stat-z.shape.gii", left_vals)
        _save_shape_gii(est / f"sub-{sub}_{ses}_task-{task}_contrast-{contrast}_hemi-R_stat-z.shape.gii", right_vals)

    def test_compare_handles_short_and_constant_arrays_without_warnings(self):
        est = self.root / "estimates"
        est.mkdir()
        fmriprep = self.root / "fmriprep"
        fmriprep.mkdir()

        with patch.object(fl, "FMRIPREP", fmriprep):
            # 1) Normal correlated pair
            x = np.array([0.0, 1.0, 2.0, 4.0, 5.0, np.nan])
            y = np.array([0.5, 1.5, 2.5, 4.5, 5.5, 1.0])
            self._write_visit_pair(est, "S1", "readinglocalizer", "c1", "ses-01", x[:3], x[3:])
            self._write_visit_pair(est, "S1", "readinglocalizer", "c1", "ses-02", y[:3], y[3:])
            rows = list(sv.compare("S1", "readinglocalizer", "c1", ["ses-01", "ses-02"], est))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["n"], 5)
            self.assertAlmostEqual(rows[0]["spatial_r"], 1.0, places=5)
            self.assertAlmostEqual(rows[0]["dice"], 1.0, places=5)

            # 2) len == 0 (all NaN) and len == 1 -> no crash, no RuntimeWarning, spatial_r is NaN.
            for label, a_vals, b_vals, exp_n, exp_dice in [
                ("empty", [np.nan, np.nan], [np.nan, np.nan], 0, np.nan),
                ("single", [4.0, np.nan], [4.0, np.nan], 1, 1.0),
                ("const_pos", [5.0, 5.0, 5.0, 5.0], [5.0, 5.0, 5.0, 5.0], 4, 1.0),
                ("const_zero", [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], 4, np.nan),
            ]:
                with self.subTest(case=label):
                    mid = len(a_vals) // 2
                    self._write_visit_pair(est, "S1", "readinglocalizer", label, "ses-01", a_vals[:mid], a_vals[mid:])
                    self._write_visit_pair(est, "S1", "readinglocalizer", label, "ses-02", b_vals[:mid], b_vals[mid:])
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", RuntimeWarning)
                        res = list(sv.compare("S1", "readinglocalizer", label, ["ses-01", "ses-02"], est))
                    self.assertEqual([w for w in caught if issubclass(w.category, RuntimeWarning)], [])
                    self.assertEqual(res[0]["n"], exp_n)
                    self.assertTrue(np.isnan(res[0]["spatial_r"]))
                    if np.isnan(exp_dice):
                        self.assertTrue(np.isnan(res[0]["dice"]))
                    else:
                        self.assertAlmostEqual(res[0]["dice"], exp_dice)

    def test_check_empty_rows_writes_valid_tsv_header(self):
        fmriprep = self.root / "derivatives" / "fmriprep"
        fl_out = self.root / "derivatives" / "firstlevel"
        val_out = self.root / "derivatives" / "validation"
        fmriprep.mkdir(parents=True)

        with patch.object(fl, "ROOT", self.root), patch.object(fl, "FMRIPREP", fmriprep), patch.object(
            fl, "OUT", fl_out
        ), patch.object(val, "OUT", val_out):
            sv.check("EMPTY")

        tsv = val_out / "sub-EMPTY" / "sub-EMPTY_surface_calibration.tsv"
        self.assertTrue(tsv.is_file())
        df = pd.read_csv(tsv, sep="\t")
        self.assertEqual(len(df), 0)
        self.assertGreaterEqual(len(df.columns), 3)
        self.assertEqual(list(df.columns), ["check", "result", "detail"])


class RegionalQcAndSurfaceFiguresTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_regional_qc_pe_shift_probe_excludes_out_of_fov_nans(self):
        sub = "S1"
        fmriprep = self.root / "derivatives" / "fmriprep"
        raw = self.root / "rawdata"
        rest_out = self.root / "derivatives" / "rest"
        anat = fmriprep / f"sub-{sub}" / "anat"
        func_fp = fmriprep / f"sub-{sub}" / "func"
        func_raw = raw / f"sub-{sub}" / "func"
        for d in (anat, func_fp, func_raw):
            d.mkdir(parents=True)

        # 30x30x30 volume (1 mm isotropic) with a clean GM ribbon peak at y = 15 (background WM = 100).
        vol = np.full((30, 30, 30), 100.0, dtype=np.float32)
        vol[:, 14, :] = 120.0
        vol[:, 15, :] = 160.0
        vol[:, 16, :] = 120.0
        affine = np.eye(4)

        stem = f"sub-{sub}_task-production_run-01"
        bold_fp = func_fp / f"{stem}_space-T1w_desc-preproc_bold.nii.gz"
        bold_fp.touch()
        nib.save(nib.Nifti1Image(vol, affine), func_fp / f"{stem}_space-T1w_boldref.nii.gz")
        nib.save(nib.Nifti1Image(vol[..., None], affine), func_raw / f"{stem}_bold.nii.gz")
        (func_raw / f"{stem}_bold.json").write_text(json.dumps({"PhaseEncodingDirection": "j"}))
        pd.DataFrame({"framewise_displacement": np.zeros(4)}).to_csv(
            func_fp / f"{stem}_desc-confounds_timeseries.tsv", sep="\t", index=False
        )

        # 20 interior vertices at y_white=14, y_pial=16 (gm=15, wm=12.5 => in-FOV for all shifts [-7..+7])
        # + 10 FOV-edge vertices at y_white=3, y_pial=5 (gm=4, wm=1.5 => wm exits FOV for s <= -2, which
        # would create fake +2.0 boundary contrast spikes if out-of-FOV were filled with 0 instead of NaN!).
        n_in, n_edge = 20, 10
        n_v = n_in + n_edge
        white = np.zeros((n_v, 3), dtype=np.float32)
        pial = np.zeros((n_v, 3), dtype=np.float32)
        for i in range(n_in):
            x = 10.0 + (i % 5)
            z = 10.0 + (i // 5)
            white[i] = [x, 14.0, z]
            pial[i] = [x, 16.0, z]
        for i in range(n_edge):
            x = 10.0 + (i % 5)
            z = 10.0 + (i // 5)
            white[n_in + i] = [x, 3.0, z]
            pial[n_in + i] = [x, 5.0, z]
        faces = np.array([[0, 1, 2]], dtype=np.int32)

        _save_surf_gii(anat / f"sub-{sub}_hemi-L_white.surf.gii", white, faces)
        _save_surf_gii(anat / f"sub-{sub}_hemi-L_pial.surf.gii", pial, faces)
        _save_label_gii(anat / f"sub-{sub}_hemi-L_desc-cortex_mask.label.gii", np.ones(n_v, np.int32))
        _save_func_gii(
            func_fp / f"{stem}_hemi-L_space-fsnative_bold.func.gii",
            np.full((n_v, 4), 100.0, dtype=np.float32),
        )

        masks = {"precentral": np.ones(n_v, dtype=bool)}
        area = np.ones(n_v, dtype=float)

        with patch.object(fl, "ROOT", self.root), patch.object(fl, "FMRIPREP", fmriprep), patch.object(
            fl, "OUT", self.root / "derivatives" / "firstlevel"
        ), patch.object(rest, "OUT", rest_out), patch.object(
            regional_qc, "regions", return_value=(masks, area)
        ), warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rows = list(regional_qc.spatial(sub, [bold_fp], "L"))

        all_row = next(r for r in rows if r["region"] == "cortex" and r["subset"] == "all")
        # Edge vertices that leave the FOV across shifts are excluded cleanly (only the 20 interior remain).
        self.assertEqual(all_row["vertices"], n_in)
        self.assertAlmostEqual(all_row["shift_mm"], 0.0, delta=0.5)
        self.assertFalse(all_row["at_limit"])
        self.assertGreater(all_row["contrast_zero"], 0.25)

    def test_surface_figures_sample_boundary_coverage_no_zero_dilution(self):
        sub = "S1"
        fmriprep = self.root / "derivatives" / "fmriprep"
        anat = fmriprep / f"sub-{sub}" / "anat"
        anat.mkdir(parents=True)

        # Constant z = 6.0 inside z <= 3, zero outside (z > 3).
        data = np.zeros((7, 7, 7), dtype=np.float32)
        data[:, :, :4] = 6.0
        affine = np.eye(4)
        zmap_img = nib.Nifti1Image(data, affine)
        mask_img = nib.Nifti1Image((data > 0).astype(np.uint8), affine)
        nib.save(mask_img, anat / f"sub-{sub}_desc-brain_mask.nii.gz")

        # Vertices 0..2: cortical ribbon spans z = 2.0 (white) to z = 4.4 (pial) (~61% inside mask,
        # ~39% outside in zeros; unnormalized vol_to_surf dilutes 6.0 down to ~3.64!).
        # Vertex 3: medial wall (cortex_mask = 0) => must be zeroed out.
        verts_w = np.array([[3, 3, 2.0], [3, 4, 2.0], [4, 3, 2.0], [4, 4, 2.0]], dtype=np.float32)
        verts_p = np.array([[3, 3, 4.4], [3, 4, 4.4], [4, 3, 4.4], [4, 4, 4.4]], dtype=np.float32)
        faces = np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int32)
        _save_surf_gii(anat / f"sub-{sub}_hemi-L_white.surf.gii", verts_w, faces)
        _save_surf_gii(anat / f"sub-{sub}_hemi-L_pial.surf.gii", verts_p, faces)
        _save_label_gii(anat / f"sub-{sub}_hemi-L_desc-cortex_mask.label.gii", [1, 1, 1, 0])

        with patch.object(fl, "FMRIPREP", fmriprep), warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            raw = sf.sample(sub, zmap_img, "L")
            norm_implicit = sf.sample_masked(sub, zmap_img, "L")
            norm_explicit = sf.sample_masked(sub, zmap_img, "L", mask=mask_img)

        # Raw sampling suffers heavy boundary zero-dilution (~3.64 instead of 6.0).
        self.assertLess(float(raw[0]), 4.5)
        # Coverage-normalized sampling eliminates zero-dilution on cortex and zeroes medial wall.
        np.testing.assert_allclose(norm_implicit[:3], 6.0, atol=0.1)
        np.testing.assert_allclose(norm_explicit[:3], 6.0, atol=0.1)
        self.assertEqual(float(norm_implicit[3]), 0.0)
        self.assertEqual(float(norm_explicit[3]), 0.0)


if __name__ == "__main__":
    unittest.main()
