"""Synthetic unit tests for firstlevel.py, surface_glm.py, native_regions.py, and group_tables.py."""

import contextlib
import csv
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
from nibabel.freesurfer import write_annot, write_geometry
from nilearn.glm.first_level import make_first_level_design_matrix

import firstlevel as fl
import group_tables
import native_regions
import surface_glm as sg


def _grid_mesh(nx=11, ny=11, spacing=2.0):
    """Build a flat regular triangulated surface mesh in 3D."""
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
    img = nib.gifti.GiftiImage(
        darrays=[
            nib.gifti.GiftiDataArray(verts.astype(np.float32), intent="NIFTI_INTENT_POINTSET"),
            nib.gifti.GiftiDataArray(faces.astype(np.int32), intent="NIFTI_INTENT_TRIANGLE"),
        ]
    )
    nib.save(img, path)


def _save_label_gii(path, labels):
    img = nib.gifti.GiftiImage(
        darrays=[nib.gifti.GiftiDataArray(np.asarray(labels, dtype=np.int32), intent="NIFTI_INTENT_LABEL")]
    )
    nib.save(img, path)


def _save_func_gii(path, data_v_by_t):
    darrays = [
        nib.gifti.GiftiDataArray(data_v_by_t[:, t].astype(np.float32), intent="NIFTI_INTENT_TIME_SERIES")
        for t in range(data_v_by_t.shape[1])
    ]
    nib.save(nib.gifti.GiftiImage(darrays=darrays), path)


class FirstLevelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.fmriprep = self.root / "derivatives" / "fmriprep"
        self.events = self.root / "derivatives" / "events"
        self.out = self.root / "derivatives" / "firstlevel"
        self.raw = self.root / "rawdata"

    def test_usable_runs_drops_incomplete_runs(self):
        func_fp = self.fmriprep / "sub-S1" / "ses-01" / "func"
        func_ev = self.events / "sub-S1" / "ses-01" / "func"
        func_raw = self.raw / "sub-S1" / "ses-01" / "func"
        for d in (func_fp, func_ev, func_raw):
            d.mkdir(parents=True)

        run1 = func_fp / "sub-S1_ses-01_task-readinglocalizer_run-01_space-T1w_desc-preproc_bold.nii.gz"
        run2 = func_fp / "sub-S1_ses-01_task-readinglocalizer_run-02_space-T1w_desc-preproc_bold.nii.gz"
        for bold in (run1, run2):
            nib.save(nib.Nifti1Image(np.zeros((1, 1, 1, 30), np.uint8), np.eye(4)), bold)
            bold.with_name(bold.name.replace(".nii.gz", ".json")).write_text(
                json.dumps({"RepetitionTime": 2.0, "SliceTimingCorrected": True, "StartTime": 1.0})
            )

        # Run 1 has both sentence and nonword; run 2 is missing nonword.
        (func_ev / "sub-S1_ses-01_task-readinglocalizer_run-01_events.tsv").write_text(
            "onset\tduration\ttrial_type\n0.0\t12.0\tsentence\n24.0\t12.0\tnonword\n"
        )
        (func_ev / "sub-S1_ses-01_task-readinglocalizer_run-02_events.tsv").write_text(
            "onset\tduration\ttrial_type\n0.0\t12.0\tsentence\n24.0\t12.0\tfixation\n"
        )

        with patch.object(fl, "ROOT", self.root), patch.object(fl, "FMRIPREP", self.fmriprep), patch.object(
            fl, "EVENTS", self.events
        ):
            kept, dropped = fl.filter_usable_runs("S1", "readinglocalizer")
            self.assertEqual(kept, [run1])
            self.assertEqual(dropped, [(run2, ["no nonword blocks scanned"])])
            self.assertEqual(fl.usable_runs("S1", "readinglocalizer"), [run1])

    def test_timing_slice_timing_and_null_start_time_warnings(self):
        bold = self.root / "sub-S1_task-test_bold.nii.gz"
        side = self.root / "sub-S1_task-test_bold.json"

        # Valid SliceTimingCorrected + StartTime -> no warning, StartTime / TR.
        side.write_text(json.dumps({"RepetitionTime": 2.0, "SliceTimingCorrected": True, "StartTime": 0.6}))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            tr, sr = fl.timing(bold)
        self.assertEqual(w, [])
        self.assertAlmostEqual(tr, 2.0)
        self.assertAlmostEqual(sr, 0.3)

        # StartTime: null with SliceTimingCorrected: true -> warns and defaults to 0.5.
        side.write_text(json.dumps({"RepetitionTime": 1.5, "SliceTimingCorrected": True, "StartTime": None}))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            tr, sr = fl.timing(bold)
        self.assertEqual(len(w), 1)
        self.assertIn("StartTime", str(w[0].message))
        self.assertAlmostEqual(tr, 1.5)
        self.assertAlmostEqual(sr, 0.5)

        # SliceTimingCorrected: false -> warns and defaults to 0.5.
        side.write_text(json.dumps({"RepetitionTime": 1.5, "SliceTimingCorrected": False, "StartTime": 0.2}))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            tr, sr = fl.timing(bold)
        self.assertEqual(len(w), 1)
        self.assertIn("SliceTimingCorrected", str(w[0].message))
        self.assertAlmostEqual(sr, 0.5)

        # SliceTimingCorrected absent -> warns and defaults to 0.5.
        side.write_text(json.dumps({"RepetitionTime": 1.2}))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            tr, sr = fl.timing(bold)
        self.assertEqual(len(w), 1)
        self.assertAlmostEqual(tr, 1.2)
        self.assertAlmostEqual(sr, 0.5)

    def test_blocks_breaks_across_gt_2s_gap(self):
        ev = pd.DataFrame(
            {
                "onset": [0.0, 2.0, 5.5, 10.0, 12.0, 18.0],
                "duration": [2.0, 1.5, 2.0, 2.0, 2.0, 2.0],
                "trial_type": ["sentence", "sentence", "sentence", "sentence", "sentence", "nonword"],
            }
        )
        # Gaps between consecutive sentence trials:
        # 2.0 - 2.0 = 0.0 s (merge), 5.5 - 3.5 = 2.0 s (merge, <= 2.0), 10.0 - 7.5 = 2.5 s (BREAK > 2.0!), 12.0 - 12.0 = 0.0 (merge)
        blks = fl.blocks(ev, {"sentence": ["sentence"], "nonword": ["nonword"]})
        self.assertEqual(blks["trial_type"].tolist(), ["sentence", "sentence", "nonword"])
        np.testing.assert_allclose(blks["onset"], [0.0, 10.0, 18.0])
        np.testing.assert_allclose(blks["duration"], [7.5, 4.0, 2.0])

    def test_instruction_screens_per_type_mode_fixation_clamping_fallback_and_attrs(self):
        # 1) Per-type modal duration + fixation clamping + attrs preservation.
        ev = pd.DataFrame(
            {
                "onset": [0.0, 1.0, 5.0, 9.0, 15.0, 17.0, 19.0, 23.0],
                "duration": [1.0, 4.0, 4.0, 6.0, 2.0, 2.0, 4.0, 2.0],
                "trial_type": ["fix", "sprod", "sprod", "sprod", "wprod", "wprod", "wprod", "artic"],
            }
        )
        # sprod mode = 4.0 -> last sprod (dur 6.0) splits 2.0 s instruction at 13.0
        # wprod mode = 2.0 -> last wprod (dur 4.0) splits 2.0 s instruction at 21.0
        # fix before sprod has dur 1.0 < screen (2.0) -> clamped to 1.0 instruction, fix dur becomes 0.0 (no negative!)
        ev.attrs["motor_onsets"] = [2.5, 16.0]
        ev.attrs["motor_source"] = "recorded"

        out = fl.instruction_screens(ev)
        self.assertEqual(out.attrs["motor_onsets"], [2.5, 16.0])
        self.assertEqual(out.attrs["motor_source"], "recorded")
        self.assertTrue((out["duration"] >= 0).all())

        instr = out[out["trial_type"] == "instruction"]
        np.testing.assert_allclose(instr["onset"], [0.0, 13.0, 21.0])
        np.testing.assert_allclose(instr["duration"], [1.0, 2.0, 2.0])

        sprod_durs = out.loc[out["trial_type"] == "sprod", "duration"].to_numpy()
        wprod_durs = out.loc[out["trial_type"] == "wprod", "duration"].to_numpy()
        np.testing.assert_allclose(sprod_durs, [4.0, 4.0, 4.0])
        np.testing.assert_allclose(wprod_durs, [2.0, 2.0, 2.0])
        np.testing.assert_allclose(out.loc[out["trial_type"] == "fix", "duration"], [0.0])

        # 2) Fallback to 2.0 s when after_trial is empty (blocks only preceded by fixation).
        ev_fix_only = pd.DataFrame(
            {
                "onset": [0.0, 6.0, 10.0, 10.0],
                "duration": [6.0, 4.0, 0.0, 4.0],
                "trial_type": ["fix", "sprod", "fix", "wprod"],
            }
        )
        ev_fix_only.attrs["motor_source"] = "trial RT"
        out2 = fl.instruction_screens(ev_fix_only)
        self.assertEqual(out2.attrs["motor_source"], "trial RT")
        self.assertTrue((out2["duration"] >= 0).all())
        instr2 = out2[out2["trial_type"] == "instruction"]
        # First fix (6.0) carves 2.0 fallback at onset 4.0; zero-duration fix carves nothing.
        np.testing.assert_allclose(instr2["onset"], [4.0])
        np.testing.assert_allclose(instr2["duration"], [2.0])

        # 3) All-fixation dataframe still preserves attrs cleanly.
        all_fix = pd.DataFrame({"onset": [0.0], "duration": [5.0], "trial_type": ["fix"]})
        all_fix.attrs["motor_source"] = "none"
        out3 = fl.instruction_screens(all_fix)
        self.assertEqual(out3.attrs["motor_source"], "none")

    def test_acompcor_columns_strict_sidecar_and_fallback(self):
        tsv = self.root / "sub-S1_desc-confounds_timeseries.tsv"
        conf = pd.DataFrame({f"a_comp_cor_{i:02d}": [0.0, 1.0] for i in range(6)})

        # No sidecar -> falls back to a_comp_cor_00..04.
        self.assertEqual(fl.acompcor_columns(tsv, conf, n=5), [f"a_comp_cor_{i:02d}" for i in range(5)])

        # Sidecar exists with only WM/CSF or unretained components -> strict [] (NO fallback to 00..04!).
        side = tsv.with_suffix(".json")
        side.write_text(
            json.dumps(
                {
                    "a_comp_cor_00": {"Mask": "WM", "Retained": True},
                    "a_comp_cor_01": {"Mask": "CSF", "Retained": True},
                    "a_comp_cor_02": {"Mask": "combined", "Retained": False},
                }
            )
        )
        self.assertEqual(fl.acompcor_columns(tsv, conf, n=5), [])

        # Sidecar with combined retained components picks only those, sorted numerically.
        side.write_text(
            json.dumps(
                {
                    "a_comp_cor_00": {"Mask": "WM", "Retained": True},
                    "a_comp_cor_03": {"Mask": "combined", "Retained": True},
                    "a_comp_cor_01": {"Mask": "combined", "Retained": True},
                    "a_comp_cor_05": {"Mask": "combined", "Retained": False},
                }
            )
        )
        self.assertEqual(fl.acompcor_columns(tsv, conf, n=5), ["a_comp_cor_01", "a_comp_cor_03"])

    def test_fit_volume_glm_two_runs_lesion_excluded_smoothing_and_rank_check(self):
        rng = np.random.default_rng(123)
        shape = (5, 5, 5)
        affine = np.diag([2.0, 2.0, 2.0, 1.0])
        n_vols = 60
        tr = 2.0
        frames = (np.arange(n_vols) + 0.5) * tr
        ev = pd.DataFrame(
            {
                "onset": [10.0, 34.0, 58.0, 82.0],
                "duration": [12.0, 12.0, 12.0, 12.0],
                "trial_type": ["task", "task", "task", "task"],
            }
        )
        nss = np.zeros((n_vols, 1), dtype=float)
        nss[0, 0] = 1.0
        dm = make_first_level_design_matrix(
            frames,
            ev,
            hrf_model=fl.HRF_MODEL,
            drift_model="cosine",
            high_pass=1.0 / 128.0,
            add_regs=nss,
            add_reg_names=["non_steady_state_outlier00"],
        )
        task_reg = dm["task"].to_numpy()

        # Lesion at center (2, 2, 2); neighbor at (2, 2, 3); true signal at (0, 0, 0).
        lesion = np.zeros(shape, dtype=bool)
        lesion[2, 2, 2] = True
        brain = np.ones(shape, dtype=bool)
        fit_mask = brain & ~lesion
        fit_mask_img = nib.Nifti1Image(fit_mask.astype(np.uint8), affine)

        bolds_bright, bolds_zero = [], []
        steady_masks = []
        for r in range(2):
            base = 1000.0 + rng.normal(0.0, 1.0, size=(*shape, n_vols)).astype(np.float32)
            # True 5% task activation across corner block far from lesion
            base[0:2, 0:2, 0:2, :] += (50.0 * task_reg).astype(np.float32)
            # Huge non-steady-state artifact on frame 0 excluded via steady_masks + NSS column
            base[..., 0] += 50000.0
            steady = np.ones(n_vols, dtype=bool)
            steady[0] = False
            steady_masks.append(steady)

            # Dataset A: lesion voxel carries massive +50000 task-locked signal
            bright = base.copy()
            bright[2, 2, 2, :] += (50000.0 * task_reg).astype(np.float32)
            p_bright = self.root / f"run{r}_bright.nii.gz"
            nib.save(nib.Nifti1Image(bright, affine), p_bright)
            bolds_bright.append(p_bright)

            # Dataset B: identical everywhere outside lesion, lesion voxel zeroed
            zero = base.copy()
            zero[2, 2, 2, :] = 0.0
            p_zero = self.root / f"run{r}_zero.nii.gz"
            nib.save(nib.Nifti1Image(zero, affine), p_zero)
            bolds_zero.append(p_zero)

        dms = [dm, dm]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            glm_les = fl.fit_volume_glm(
                bolds_bright, dms, fit_mask_img, smoothing_fwhm=5.0, lesion_mask=lesion, steady_masks=steady_masks
            )
            glm_zero = fl.fit_volume_glm(
                bolds_zero, dms, fit_mask_img, smoothing_fwhm=5.0, lesion_mask=lesion, steady_masks=steady_masks
            )
            glm_naive = fl.fit_volume_glm(
                bolds_bright, dms, fit_mask_img, smoothing_fwhm=5.0, lesion_mask=None, steady_masks=steady_masks
            )
            glm_unsm_steady = fl.fit_volume_glm(
                [bolds_zero[0]], [dm], fit_mask_img, smoothing_fwhm=None, steady_masks=[steady_masks[0]]
            )
            glm_unsm_all = fl.fit_volume_glm(
                [bolds_zero[0]], [dm], fit_mask_img, smoothing_fwhm=None, steady_masks=None
            )

        # Single-pass run_contrast exposes effect_size, effect_variance, and positive dof.
        con0 = glm_les.run_contrast(0, "task")
        con1 = glm_les.run_contrast(1, "task")
        self.assertEqual(con0.effect_size().shape, (int(fit_mask.sum()),))
        self.assertTrue(np.all(con0.effect_variance() > 0))
        self.assertGreater(float(con0.dof), 0.0)
        self.assertEqual(float(con0.dof), float(con1.dof))

        # Steady-state mean scaling preserves the true ~5% PSC despite +50000 startup frame.
        eff_steady = glm_unsm_steady.masker_.inverse_transform(
            glm_unsm_steady.run_contrast(0, "task").effect_size()
        ).get_fdata()
        eff_all = glm_unsm_all.masker_.inverse_transform(
            glm_unsm_all.run_contrast(0, "task").effect_size()
        ).get_fdata()
        self.assertAlmostEqual(float(eff_steady[0, 0, 0]), 5.0, delta=0.5)
        self.assertLess(float(eff_all[0, 0, 0]), 3.5)

        # Pooled z-map detects strong activation at (0, 0, 0).
        z_les = glm_les.compute_contrast("task", output_type="z_score").get_fdata()
        self.assertGreater(z_les[0, 0, 0], 5.0)
        self.assertEqual(z_les[2, 2, 2], 0.0)

        # Lesion-excluded smoothing has ZERO bleed from bright lesion voxel (2,2,2) into neighbor (2,2,3).
        eff_les = glm_les.masker_.inverse_transform(con0.effect_size()).get_fdata()
        eff_zero = glm_zero.masker_.inverse_transform(glm_zero.run_contrast(0, "task").effect_size()).get_fdata()
        eff_naive = glm_naive.masker_.inverse_transform(glm_naive.run_contrast(0, "task").effect_size()).get_fdata()

        np.testing.assert_allclose(eff_les[2, 2, 3], eff_zero[2, 2, 3], atol=1e-5)
        self.assertGreater(abs(eff_naive[2, 2, 3] - eff_zero[2, 2, 3]), 50.0)

        # Frame-count mismatch raises ValueError.
        with self.assertRaises(ValueError):
            fl.fit_volume_glm([bolds_bright[0]], [dm.iloc[:-1]], fit_mask_img, smoothing_fwhm=None)

        # Full-rank enforcement in fit_subject rejects rank-deficient design matrices upfront.
        func_fp = self.fmriprep / "sub-S1" / "func"
        func_ev = self.events / "sub-S1" / "func"
        func_fp.mkdir(parents=True)
        func_ev.mkdir(parents=True)
        bold_path = func_fp / "sub-S1_task-almwordgeneration_space-T1w_desc-preproc_bold.nii.gz"
        mask_path = func_fp / "sub-S1_task-almwordgeneration_space-T1w_desc-brain_mask.nii.gz"
        bold_path.with_name(bold_path.name.replace(".nii.gz", ".json")).write_text(
            json.dumps({"RepetitionTime": tr, "SliceTimingCorrected": True, "StartTime": 1.0})
        )
        nib.save(nib.Nifti1Image(np.full((*shape, n_vols), 100.0, dtype=np.float32), affine), bold_path)
        nib.save(nib.Nifti1Image(brain.astype(np.uint8), affine), mask_path)
        control = ev.assign(onset=ev.onset + 12.0, trial_type="control")
        pd.concat([ev, control]).sort_values("onset").to_csv(
            func_ev / "sub-S1_task-almwordgeneration_events.tsv", sep="\t", index=False
        )
        # Constant-zero confound makes design matrix rank-deficient (collinear with constant intercept).
        pd.DataFrame({"trans_x": np.zeros(n_vols), "framewise_displacement": np.zeros(n_vols)}).to_csv(
            func_fp / "sub-S1_task-almwordgeneration_desc-confounds_timeseries.tsv", sep="\t", index=False
        )
        with patch.object(fl, "ROOT", self.root), patch.object(fl, "FMRIPREP", self.fmriprep), patch.object(
            fl, "EVENTS", self.events
        ), patch.object(fl, "OUT", self.out), warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with self.assertRaisesRegex(ValueError, "rank-deficient"):
                fl.fit_subject("S1")


class SurfaceGlmTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_mesh_smoother_calibration_and_zero_lesion_bleed(self):
        verts, faces = _grid_mesh(nx=13, ny=13, spacing=2.0)
        n_verts = len(verts)

        # fwhm=0 returns 0 iterations.
        step0, iters0, width0 = sg.mesh_smoother(verts, faces, fwhm=0.0)
        self.assertEqual(iters0, 0)
        self.assertEqual(width0, 0.0)
        np.testing.assert_allclose(step0 @ np.ones(n_verts), np.ones(n_verts), atol=1e-12)

        # fwhm=5.0 calibrates to ~5 mm along the mesh and preserves row-stochasticity.
        step, iters, width = sg.mesh_smoother(verts, faces, fwhm=5.0)
        self.assertGreater(iters, 0)
        self.assertLess(abs(width - 5.0), 1.5)
        np.testing.assert_allclose(step @ np.ones(n_verts), np.ones(n_verts), atol=1e-12)

        # Zero lesion bleed: lesion vertex at center has massive value 1e6; neighbors stay exactly 100.0.
        center = 6 * 13 + 6
        lesion = np.zeros(n_verts, dtype=bool)
        lesion[center] = True
        valid = ~lesion

        data = np.full((n_verts, 5), 100.0, dtype=np.float64)
        data[center, :] = 1e6
        smoothed = sg.smooth(data, valid, step, iters)

        np.testing.assert_allclose(smoothed[valid], 100.0, atol=1e-10)
        np.testing.assert_allclose(smoothed[lesion], 0.0, atol=1e-12)

        # Sanity check: without excluding the lesion vertex, neighbors receive huge bleed.
        leaked = sg.smooth(data, np.ones(n_verts, dtype=bool), step, iters)
        neighbor = 6 * 13 + 7
        self.assertGreater(leaked[neighbor, 0], 1000.0)

    def test_surface_fit_subject_steady_state_nss_scaling_and_lesion_exclusion(self):
        fmriprep = self.root / "derivatives" / "fmriprep"
        events = self.root / "derivatives" / "events"
        out = self.root / "derivatives" / "firstlevel"
        anat = fmriprep / "sub-S1" / "anat"
        func = fmriprep / "sub-S1" / "func"
        ev_dir = events / "sub-S1" / "func"
        for d in (anat, func, ev_dir):
            d.mkdir(parents=True)

        verts, faces = _grid_mesh(nx=9, ny=9, spacing=2.0)
        n_verts = len(verts)
        n_vols = 50
        tr = 2.0

        rng = np.random.default_rng(7)
        ev = pd.DataFrame(
            {
                "onset": [2.0, 14.0, 26.0, 38.0, 50.0, 62.0, 74.0, 86.0],
                "duration": [12.0] * 8,
                "trial_type": ["task", "control"] * 4,
            }
        )
        ev.to_csv(ev_dir / "sub-S1_task-almwordgeneration_events.tsv", sep="\t", index=False)

        bold_t1w = func / "sub-S1_task-almwordgeneration_space-T1w_desc-preproc_bold.nii.gz"
        nib.save(nib.Nifti1Image(np.zeros((1, 1, 1, n_vols), np.uint8), np.eye(4)), bold_t1w)
        bold_t1w.with_name(bold_t1w.name.replace(".nii.gz", ".json")).write_text(
            json.dumps({"RepetitionTime": tr, "SliceTimingCorrected": True, "StartTime": 1.0})
        )
        # Mark frame 0 as a non-steady-state outlier.
        nss = np.zeros(n_vols, dtype=float)
        nss[0] = 1.0
        pd.DataFrame(
            {"non_steady_state_outlier00": nss, "framewise_displacement": np.zeros(n_vols)}
        ).to_csv(func / "sub-S1_task-almwordgeneration_desc-confounds_timeseries.tsv", sep="\t", index=False)

        lesion_idx = 4 * 9 + 4
        lesion_L = np.zeros(n_verts, dtype=bool)
        lesion_L[lesion_idx] = True

        for hemi in "LR":
            _save_surf_gii(anat / f"sub-S1_hemi-{hemi}_midthickness.surf.gii", verts, faces)
            _save_label_gii(anat / f"sub-S1_hemi-{hemi}_desc-cortex_mask.label.gii", np.ones(n_verts, dtype=np.int32))
            series = 1000.0 + rng.normal(0.0, 1.0, size=(n_verts, n_vols))
            # Huge NSS startup transient on frame 0 (+5000): steady-state mean scaling must ignore it!
            series[:, 0] += 5000.0
            if hemi == "L":
                # Huge signal in lesioned vertex should never bleed into cortical neighbors.
                series[lesion_idx, :] = 1e6
            _save_func_gii(
                func / f"sub-S1_task-almwordgeneration_hemi-{hemi}_space-fsnative_bold.func.gii",
                series,
            )

        def fake_lesion(_deriv, _sub, hemi):
            return lesion_L if hemi == "L" else None

        buf = io.StringIO()
        with patch.object(fl, "ROOT", self.root), patch.object(fl, "FMRIPREP", fmriprep), patch.object(
            fl, "EVENTS", events
        ), patch.object(fl, "OUT", out), patch.object(
            sg.lesion_seg, "active_surface_lesion_mask", side_effect=fake_lesion
        ), warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with contextlib.redirect_stdout(buf):
                sg.fit_subject("S1")

        # Steady-state frames (t >= 1) in saved sample must have mean ~0% (not ~-10% from frame-0 NSS spike!).
        sample = np.load(out / "sub-S1" / "estimates" / "sub-S1_task-almwordgeneration_hemi-L_sample.npz")
        valid_rows = sample["valid"]
        y_steady_mean = sample["y"][valid_rows, 1:].mean(axis=1)
        np.testing.assert_allclose(y_steady_mean, 0.0, atol=1e-4)
        # Frame 0 itself reflects the ~+500% startup jump relative to steady-state mean.
        self.assertGreater(float(sample["y"][valid_rows, 0].mean()), 400.0)

        # Lesion vertex on hemi-L must be NaN in the output z-map; non-lesion neighbor must be finite.
        z_L = nib.load(
            out / "sub-S1" / f"sub-S1_task-almwordgeneration_contrast-task_gt_control_hemi-L_{sg.SUFFIX}"
        ).darrays[0].data
        self.assertTrue(np.isnan(z_L[lesion_idx]))
        self.assertTrue(np.isfinite(z_L[lesion_idx + 1]))


class NativeRegionsAndGroupTablesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_freesurfer_dir_prefers_unsessioned_over_ses01(self):
        fmriprep = self.root / "derivatives" / "fmriprep"
        fs = fmriprep / "sourcedata" / "freesurfer"
        ses_dir = fs / "sub-P1_ses-01"
        base_dir = fs / "sub-P1"
        for d in (ses_dir, base_dir):
            (d / "label").mkdir(parents=True)
            (d / "label" / "lh.aparc.annot").touch()

        with patch.object(fl, "FMRIPREP", fmriprep):
            self.assertEqual(native_regions.freesurfer_dir("P1"), base_dir)

    def test_regions_raises_when_freesurfer_dir_missing(self):
        fmriprep = self.root / "derivatives" / "fmriprep"
        fmriprep.mkdir(parents=True)
        with patch.object(fl, "ROOT", self.root), patch.object(fl, "FMRIPREP", fmriprep):
            with self.assertRaises(FileNotFoundError):
                native_regions.regions("MISSING", "L")

    def test_regions_computes_masks_and_area_with_empty_border_fallback(self):
        fmriprep = self.root / "derivatives" / "fmriprep"
        fs_sub = fmriprep / "sourcedata" / "freesurfer" / "sub-P2"
        (fs_sub / "label").mkdir(parents=True)
        (fs_sub / "surf").mkdir(parents=True)

        verts, faces = _grid_mesh(nx=5, ny=5, spacing=2.0)
        write_geometry(fs_sub / "surf" / "lh.white", verts, faces)
        write_geometry(fs_sub / "surf" / "lh.pial", verts + np.array([0, 0, 2.0], np.float32), faces)

        # Assign labels without any postcentral-supramarginal border -> exercises median-Y fallback.
        labels = np.zeros(len(verts), dtype=np.int32)
        labels[:8] = 1  # precentral
        labels[8:16] = 2  # middletemporal
        labels[16:] = 3  # superiortemporal
        ctab = np.array(
            [
                [0, 0, 0, 0, 0],
                [255, 0, 0, 0, 1],
                [0, 255, 0, 0, 2],
                [0, 0, 255, 0, 3],
            ],
            dtype=np.int32,
        )
        names = [b"unknown", b"precentral", b"middletemporal", b"superiortemporal"]
        write_annot(fs_sub / "label" / "lh.aparc.annot", labels, ctab, names)

        with patch.object(fl, "ROOT", self.root), patch.object(fl, "FMRIPREP", fmriprep):
            masks, area = native_regions.regions("P2", "L")
        self.assertEqual(int(masks["precentral"].sum()), 8)
        self.assertGreater(int(masks["pMTG"].sum()), 0)
        self.assertGreater(int(masks["pSTG"].sum()), 0)
        # Total area of 4x4 grid of 2x2 mm squares = 64 mm^2.
        self.assertAlmostEqual(float(area.sum()), 64.0, places=3)

    def test_group_tables_refresh_atomic_and_unlinks_stale_when_empty(self):
        deriv = self.root / "derivatives"
        fl_dir = deriv / "firstlevel"
        val_dir = deriv / "validation"
        for sub, peak in [("sub-01", "5.2"), ("sub-02", "6.1")]:
            d = fl_dir / sub
            d.mkdir(parents=True)
            (d / f"{sub}_summary.tsv").write_text(f"subject\tpeak_z\n{sub}\t{peak}\n")
            (d / f"{sub}_task-overlap.tsv").write_text(f"subject\tdice\n{sub}\t0.5\n")
            # Mismatched filename inside subject dir should be ignored.
            (d / "sub-OTHER_summary.tsv").write_text("subject\tpeak_z\nOTHER\t99.9\n")
        (val_dir / "sub-01").mkdir(parents=True)
        (val_dir / "sub-01" / "sub-01_validation.tsv").write_text("subject\tresult\nsub-01\tPASS\n")

        group_tables.refresh(self.root)

        # No leftover temporary files.
        self.assertEqual(list(deriv.rglob("*.tmp")), [])

        with (fl_dir / "summary.tsv").open(newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual([r["subject"] for r in rows], ["sub-01", "sub-02"])
        self.assertTrue((fl_dir / "task_overlap.tsv").is_file())
        self.assertTrue((val_dir / "validation.tsv").is_file())

        # Remove all per-subject validation files -> stale cohort validation.tsv must be unlinked!
        (val_dir / "sub-01" / "sub-01_validation.tsv").unlink()
        group_tables.refresh(self.root)
        self.assertFalse((val_dir / "validation.tsv").exists())
        # Remaining cohort tables stay intact.
        self.assertTrue((fl_dir / "summary.tsv").is_file())


if __name__ == "__main__":
    unittest.main()
