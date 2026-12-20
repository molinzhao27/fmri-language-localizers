"""Synthetic checks of the stroke lesion pipeline (lesion_seg.py and its consumers). No participant data.

Run: PYTHONPATH=code viewer/.venv/bin/python -m unittest code/tests/test_lesion_seg.py -v
The core tests need only NumPy, SciPy and Nibabel (Pillow optional). Tests that import the analysis
modules (resting_state, surface_report) are skipped where pandas, Nilearn or Matplotlib are missing.
"""

import base64
import gzip
import hashlib
import importlib.util
import json
import pickle
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np

import lesion_seg as ls
import make_report
import preprocess as prep

ANALYSIS = all(importlib.util.find_spec(m) for m in ("pandas", "nilearn", "matplotlib"))
ENS = ("ensemble___nnUNetTrainer__nnUNetPlans__3d_fullres___nnUNetTrainer__nnUNetPlans__3d_fullres_resenc"
       "___0_1_2_3_4")


def save(data, path, affine=None, dtype=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(np.asarray(data, dtype=dtype), np.eye(4) if affine is None else affine)
    nib.save(img, path)
    return path


def centered(shape, voxel=1.0):
    """Affine with the volume centred on scanner RAS (0, 0, 0)."""
    affine = np.diag([voxel, voxel, voxel, 1.0])
    affine[:3, 3] = -voxel * (np.asarray(shape) - 1) / 2
    return affine


class LesionTestCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.raw = self.root / "rawdata"
        self.deriv = self.root / "derivatives"
        for target in (patch.object(ls, "ROOT", self.root), patch.object(ls, "RAW", self.raw),
                       patch.object(ls, "DERIV", self.deriv)):
            target.start()
            self.addCleanup(target.stop)
        self.shape = (20, 24, 22)
        self.affine = centered(self.shape)
        self.t1w = save(np.random.default_rng(0).random(self.shape).astype(np.float32) * 100 + 50,
                        self.raw / "sub-X/ses-01/anat/sub-X_ses-01_T1w.nii.gz", self.affine)

    def lesion_mask(self, desc="nnunet", region=(slice(3, 8), slice(5, 10), slice(5, 10))):
        data = np.zeros(self.shape, np.uint8)
        data[region] = 1
        return save(data, ls.mask_path(self.deriv, "X", desc), self.affine, np.uint8)

    def nnunet_outputs(self, **region):
        mask = self.lesion_mask(**region)
        save(np.zeros(self.shape, np.float32), ls.probseg_path(self.deriv, "X"), self.affine, np.float32)
        brain = np.zeros(self.shape, np.uint8)
        brain[1:-1, 1:-1, 1:-1] = 1
        save(brain, ls.mask_path(self.deriv, "X", "synthstrip"), self.affine, np.uint8)
        ls.write_metrics(self.deriv, "X", "nnunet", mask, self.t1w, ls.probseg_path(self.deriv, "X"),
                         ls.brain_volume(self.deriv, "X"), 7, True)
        return mask


class NnunetReplica(LesionTestCase):
    def test_chronic_commands_match_upstream(self):
        steps = dict(ls.build_nnunet_commands("/w/input", "/w", "/res", device="cuda", npp=12, nps=12, np_=12))
        folds = ["-f", "0", "1", "2", "3", "4"]
        self.assertEqual(steps["predict_3d_fullres"], [
            "nnUNetv2_predict", "-d", "Dataset013_ATLASv2", "-i", "/w/input", "-o", "/w/MODEL_1", *folds,
            "-tr", "nnUNetTrainer", "-c", "3d_fullres", "-p", "nnUNetPlans", "--save_probabilities",
            "-npp", "12", "-nps", "12", "-device", "cuda"])
        self.assertEqual(steps["predict_3d_fullres_resenc"][:13] + steps["predict_3d_fullres_resenc"][13:], [
            "nnUNetv2_predict", "-d", "Dataset013_ATLASv2", "-i", "/w/input", "-o", "/w/MODEL_2", *folds,
            "-tr", "nnUNetTrainer", "-c", "3d_fullres_resenc", "-p", "nnUNetPlans", "--save_probabilities",
            "-npp", "12", "-nps", "12", "-device", "cuda"])
        self.assertEqual(steps["ensemble"], ["nnUNetv2_ensemble", "-i", "/w/MODEL_1", "/w/MODEL_2",
                                             "-o", "/w/ENSEMBLE", "-np", "12"])
        ens = f"/res/Dataset013_ATLASv2/ensembles/{ENS}"
        self.assertEqual(steps["postprocessing"], [
            "nnUNetv2_apply_postprocessing", "-i", "/w/ENSEMBLE", "-o", "/w/PP", "-np", "12",
            "-pp_pkl_file", f"{ens}/postprocessing.pkl", "-plans_json", f"{ens}/plans.json"])
        self.assertEqual(list(steps), ["predict_3d_fullres", "predict_3d_fullres_resenc", "ensemble", "postprocessing"])

    def test_acute_commands_use_soop_dwi(self):
        steps = ls.build_nnunet_commands("/w/input", "/w", "/res", acute=True, device="cpu", npp=4, nps=4, np_=4)
        self.assertTrue(all("Dataset110_SOOPDWI" in argv for _, argv in steps[:2]))
        self.assertEqual([argv[argv.index("-c") + 1] for _, argv in steps[:2]], ["3d_fullres", "3d_fullres_resenc"])
        self.assertIn(f"/res/Dataset110_SOOPDWI/ensembles/{ENS}/postprocessing.pkl", steps[3][1])
        self.assertEqual(steps[0][1][-2:], ["-device", "cpu"])

    def test_model_layout_and_checksums(self):
        res = self.root / "results"
        base = res / "Dataset013_ATLASv2"
        for config in ls.CONFIGS:
            folder = base / f"nnUNetTrainer__nnUNetPlans__{config}"
            for f in ls.FOLDS:
                (folder / f"fold_{f}").mkdir(parents=True)
                (folder / f"fold_{f}" / "checkpoint_final.pth").write_bytes(b"w")
            (folder / "dataset.json").write_text("{}")
            (folder / "plans.json").write_text(json.dumps({"configurations": {c: {} for c in ls.CONFIGS}}))
        (base / "ensembles" / ENS).mkdir(parents=True)
        (base / "ensembles" / ENS / "postprocessing.pkl").write_bytes(b"pp")
        (base / "ensembles" / ENS / "plans.json").write_text("{}")
        strip = self.root / "synthstrip.1.pt"
        strip.write_bytes(b"s")
        self.assertEqual(ls.check_models(res, strip), [])
        self.assertTrue(ls.check_models(res, strip, acute=True))
        ckpt = base / "nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth"
        (res / "SHA256SUMS").write_text(f"{hashlib.sha256(b'w').hexdigest()}  {ckpt.relative_to(res)}\n")
        self.assertEqual(ls.check_models(res, strip), [])
        ckpt.write_bytes(b"tampered")
        self.assertTrue(any("SHA-256 mismatch" in p for p in ls.check_models(res, strip)))
        (base / "nnUNetTrainer__nnUNetPlans__3d_fullres_resenc/plans.json").write_text('{"configurations": {}}')
        self.assertTrue(any("no 3d_fullres_resenc" in p for p in ls.check_models(res, strip)))

    def test_sitk_affine_is_lps_to_ras(self):
        a = ls.sitk_affine((1, 2, 3), (10, 20, 30), np.eye(3).ravel())
        np.testing.assert_allclose(a, [[-1, 0, 0, -10], [0, -2, 0, -20], [0, 0, 3, 30], [0, 0, 0, 1]])

    def test_probability_average_orientation(self):
        xyz = (5, 6, 7)
        rng = np.random.default_rng(1)
        p = [rng.random((2, *xyz[::-1])).astype(np.float32) for _ in range(2)]  # (class, z, y, x)
        p[0][1, 3, 2, 1] = p[1][1, 3, 2, 1] = 0.9  # foreground voxel at x=1, y=2, z=3
        # A typical LPS -> RAS header: direction diag(-1, -1, 1) is RAS+ in nibabel terms.
        stuff = {"spacing": (1.0, 1.5, 2.0), "origin": (12.0, 30.0, -8.0), "direction": (-1, 0, 0, 0, -1, 0, 0, 0, 1)}
        dirs = []
        for i, probs in enumerate(p, 1):
            d = self.root / f"MODEL_{i}"
            d.mkdir()
            np.savez_compressed(d / "sub-X.npz", probabilities=probs)
            (d / "sub-X.pkl").write_bytes(pickle.dumps({"sitk_stuff": stuff}))
            dirs.append(d)
        data, affine = ls.average_nnunet_probabilities(dirs, "sub-X", xyz)
        self.assertEqual(data.shape, xyz)
        self.assertEqual(data.dtype, np.float32)
        np.testing.assert_allclose(data, ((p[0][1] + p[1][1]) / 2).transpose(2, 1, 0))
        self.assertAlmostEqual(float(data[1, 2, 3]), 0.9, places=6)
        np.testing.assert_allclose(affine[:3, :3], np.diag([1.0, 1.5, 2.0]))
        np.testing.assert_allclose(affine[:3, 3], [-12.0, -30.0, -8.0])
        with self.assertRaises(ValueError):
            ls.average_nnunet_probabilities(dirs, "sub-X", (7, 6, 5))
        try:
            import SimpleITK as sitk
        except ImportError:
            return
        img = sitk.GetImageFromArray(p[0][1])  # upstream write path
        img.SetSpacing(stuff["spacing"]); img.SetOrigin(stuff["origin"]); img.SetDirection(stuff["direction"])
        out = self.root / "sitk.nii.gz"
        sitk.WriteImage(img, str(out))
        ref = nib.load(out)
        np.testing.assert_allclose(ref.affine, affine, atol=1e-5)
        np.testing.assert_allclose(ref.get_fdata(dtype=np.float32), p[0][1].transpose(2, 1, 0))

    def test_brain_masking_counts_removed_voxels(self):
        pred = np.zeros((4, 4, 4), np.uint8)
        pred[0:2, 0:2, 0:2] = 1  # 8 voxels, 4 outside the brain
        brain = np.zeros((4, 4, 4))
        brain[1:, :, :] = 1
        final, removed = ls.brain_mask_prediction(pred, brain)
        self.assertEqual(final.dtype, np.uint8)
        self.assertEqual(int(final.sum()), 4)
        self.assertEqual(removed, 4)
        self.assertFalse(final[0].any())

    def test_dry_run_needs_no_models(self):
        with patch("sys.stdout") as out:
            self.assertIsNone(ls.run("X", device="cpu", dry_run=True, results=self.root / "none"))
        printed = "".join(c.args[0] for c in out.write.call_args_list)
        plan = json.loads(printed)
        self.assertEqual(plan["inputs"], [str(self.t1w)])
        self.assertTrue(plan["model_problems"])


class Metrics(LesionTestCase):
    def test_volume_hemispheres_components_and_flags(self):
        shape = (40, 40, 40)
        affine = centered(shape, 2.0)  # 8 mm3 voxels, x < 0 for i < 20
        m = np.zeros(shape, np.uint8)
        m[2:7, 10:15, 10:15] = 1  # left, 125 voxels = 1.0 cm3
        m[30:33, 10:13, 10:13] = 1  # right, 27 voxels = 0.216 cm3
        r = ls.compute_lesion_metrics(m, affine, brain_volume_cm3=1200)
        self.assertEqual(r["voxel_count"], 152)
        self.assertAlmostEqual(r["volume_mm3"], 1216)
        self.assertAlmostEqual(r["volume_cm3"], 1.216)
        self.assertAlmostEqual(r["hemisphere_cm3"]["left"], 1.0)
        self.assertAlmostEqual(r["hemisphere_cm3"]["right"], 0.216)
        self.assertAlmostEqual(r["pct_brain_volume"], 100 * 1.216 / 1200, places=4)
        self.assertEqual(r["component_count"], 2)
        self.assertEqual([c["voxel_count"] for c in r["components"]], [125, 27])
        np.testing.assert_allclose(r["components"][0]["centroid_ras"], affine[:3, :3] @ [4, 12, 12] + affine[:3, 3])
        self.assertTrue(r["small_lesion_lt20cm3"] and r["very_small_lesion_lt10cm3"])
        self.assertEqual(r["caution_flags"], ["small_lesion_lt20cm3", "very_small_lesion_lt10cm3"])
        big = np.zeros(shape, np.uint8)
        big[5:20, 5:20, 5:20] = 1  # 3375 * 8 mm3 = 27 cm3
        r = ls.compute_lesion_metrics(big, affine)
        self.assertEqual(r["caution_flags"], [])
        self.assertIsNone(r["pct_brain_volume"])
        mid = np.zeros(shape, np.uint8)
        mid[5:20, 5:20, 5:12] = 1  # 1575 * 8 = 12.6 cm3: small but not very small
        self.assertEqual(ls.compute_lesion_metrics(mid, affine)["caution_flags"], ["small_lesion_lt20cm3"])
        self.assertIn("no_lesion_detected", ls.compute_lesion_metrics(np.zeros(shape), affine)["caution_flags"])

    def test_metrics_record_contract(self):
        (self.deriv / "mriqc/sub-X/ses-01/anat").mkdir(parents=True)
        (self.deriv / "mriqc/sub-X/ses-01/anat/sub-X_ses-01_T1w.json").write_text(
            json.dumps({"snr_total": 11.5, "cnr": 3.2, "efc": 0.5, "fber": 900, "fwhm_avg": 3.1,
                        "inu_med": 0.9, "qi_1": 0.001, "cjv": 0.4, "other": 1}))
        self.nnunet_outputs()
        r = json.loads(ls.metrics_path(self.deriv, "X", "nnunet").read_text())
        for key in ("schema_version", "subject", "source", "model_dataset", "nnunet_version", "configs", "folds",
                    "plans", "trainer", "modality", "brain_masked", "brain_mask_voxels_removed", "input_t1w",
                    "input_t1w_sha256", "mask_path", "mask_sha256", "probseg_path", "probseg_sha256",
                    "voxel_count", "volume_mm3", "volume_cm3", "brain_volume_cm3", "pct_brain_volume",
                    "hemisphere_cm3", "component_count", "components", "small_lesion_lt20cm3",
                    "very_small_lesion_lt10cm3", "caution_flags", "mriqc_t1w"):
            self.assertIn(key, r)
        self.assertEqual((r["schema_version"], r["source"], r["nnunet_version"]), (1, "nnunet", "2.3.1"))
        self.assertEqual(r["model_dataset"], "Dataset013_ATLASv2")
        self.assertEqual(r["configs"], ["3d_fullres", "3d_fullres_resenc"])
        self.assertEqual(r["brain_mask_voxels_removed"], 7)
        self.assertEqual(r["input_t1w"], "rawdata/sub-X/ses-01/anat/sub-X_ses-01_T1w.nii.gz")
        self.assertEqual(r["mask_sha256"], ls.sha256(ls.mask_path(self.deriv, "X", "nnunet")))
        self.assertEqual(r["voxel_count"], 125)
        self.assertAlmostEqual(r["brain_volume_cm3"], 18 * 22 * 20 / 1000)
        self.assertEqual(set(r["mriqc_t1w"]), set(ls.MRIQC_T1W_KEYS))
        self.assertEqual(ls.nifti_shape(self.t1w), self.shape)

    def test_reviewed_mask_takes_precedence(self):
        auto = self.nnunet_outputs()
        before = ls.sha256(auto)
        self.assertEqual(ls.active_lesion_mask(self.deriv, "X"), (auto, "nnunet"))
        self.assertFalse(ls.active_lesion_metrics(self.deriv, "X")["stale"])
        reviewed = self.lesion_mask("reviewed", (slice(3, 13), slice(5, 15), slice(5, 15)))
        active = ls.active_lesion_mask(self.deriv, "X")
        self.assertEqual((active.path, active.source), (reviewed, "reviewed"))
        self.assertTrue(ls.active_lesion_metrics(self.deriv, "X")["stale"])  # not yet recomputed
        with patch("sys.stdout"):
            record = ls.metrics("X", self.deriv)
        self.assertEqual(record["source"], "reviewed")
        self.assertEqual(record["voxel_count"], 1000)
        self.assertFalse(record["brain_masked"])
        self.assertIsNone(record["brain_mask_voxels_removed"])
        self.assertEqual(record["reviewed_from_sha256"], before)
        current = ls.active_lesion_metrics(self.deriv, "X")
        self.assertEqual((current["source"], current["stale"]), ("reviewed", False))
        self.assertTrue(ls.qc_png_path(self.deriv, "X").read_bytes().startswith(b"\x89PNG"))
        self.assertEqual(ls.sha256(auto), before)  # the automated mask is untouched
        save(np.ones(self.shape, np.uint8), reviewed, self.affine, np.uint8)  # a later edit
        self.assertTrue(ls.active_lesion_metrics(self.deriv, "X")["stale"])

    def test_qc_png_with_and_without_pillow(self):
        mask = self.lesion_mask()
        out = ls.render_lesion_qc_png(self.t1w, mask, self.root / "qc.png", "title")
        data = out.read_bytes()
        self.assertTrue(data.startswith(b"\x89PNG"))
        with patch.dict("sys.modules", {"PIL": None}):
            out2 = ls.render_lesion_qc_png(self.t1w, mask, self.root / "qc2.png")
        raw = out2.read_bytes()
        self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
        width, height = np.frombuffer(raw[16:24], ">u4")
        self.assertGreater(width, height)  # three panels side by side
        with self.assertRaises(ValueError):
            ls.render_lesion_qc_png(self.t1w, save(np.zeros((3, 3, 3)), self.root / "small.nii.gz"),
                                    self.root / "bad.png")

    def test_verify_outputs(self):
        self.assertIsNone(ls.verify_lesion_outputs(self.deriv, "Y"))
        self.nnunet_outputs()
        with patch("sys.stdout"):
            ls.metrics("X", self.deriv)
        self.assertEqual(ls.verify_lesion_outputs(self.deriv, "X", fast=True)["source"], "nnunet")
        path = ls.metrics_path(self.deriv, "X", "nnunet")
        record = json.loads(path.read_text())
        path.write_text(json.dumps({**record, "voxel_count": 1}))
        with self.assertRaises(ValueError):
            ls.verify_lesion_outputs(self.deriv, "X", fast=True)


class BidsView(LesionTestCase):
    def setUp(self):
        super().setUp()
        func = self.raw / "sub-X/ses-01/func"
        func.mkdir(parents=True)
        stem = "sub-X_ses-01_task-readinglocalizer_run-01"
        save(np.zeros((2, 2, 2, 3)), func / f"{stem}_bold.nii.gz")
        (func / f"{stem}_bold.json").write_text('{"RepetitionTime": 2}')
        (func / f"{stem}_events.tsv").write_text("onset\tduration\ttrial_type\n")
        (self.raw / "dataset_description.json").write_text('{"Name": "t", "BIDSVersion": "1.8.0"}')
        for target in (patch.object(prep, "RAW", self.raw), patch.object(prep, "DERIV", self.deriv),
                       patch.object(prep, "ROOT", self.root)):
            target.start()
            self.addCleanup(target.stop)

    def snapshot(self):
        return {str(p): ls.sha256(p) for p in sorted(self.raw.rglob("*")) if p.is_file()}

    def test_lesion_roi_in_view_only(self):
        recipe = prep.plan("X")
        self.assertNotIn("lesion_mask", recipe)
        folder = self.root / "work/passes/sub-X/00_tasks_ses-01"
        bids = prep.build_view(recipe["passes"][0], folder)
        self.assertFalse(list(bids.rglob("*_roi.nii.gz")))
        self.assertFalse((folder / "lesion.json").exists())
        mask = self.nnunet_outputs()
        before = self.snapshot()
        recipe = prep.plan("X")
        self.assertEqual(recipe["lesion_source"], "nnunet")
        self.assertEqual(recipe["lesion_mask"], str(mask.relative_to(self.root)))
        bids = prep.build_view(recipe["passes"][0], folder)
        roi = bids / "sub-X/ses-01/anat/sub-X_ses-01_label-lesion_roi.nii.gz"
        self.assertTrue(roi.is_file())
        self.assertEqual(ls.sha256(roi), ls.sha256(mask))
        record = json.loads((folder / "lesion.json").read_text())
        self.assertEqual((record["lesion_source"], record["roi"]),
                         ("nnunet", "sub-X/ses-01/anat/sub-X_ses-01_label-lesion_roi.nii.gz"))
        self.assertEqual(self.snapshot(), before)  # rawdata untouched
        self.assertFalse(list(self.raw.rglob("*_roi*")))
        reviewed = self.lesion_mask("reviewed")
        with self.assertRaisesRegex(ValueError, "Missing validated metrics"):
            prep.build_view(prep.plan("X")["passes"][0], folder)
        with patch("sys.stdout"):
            ls.metrics("X", self.deriv)
        prep.build_view(prep.plan("X")["passes"][0], folder)
        self.assertEqual(json.loads((folder / "lesion.json").read_text())["lesion_source"], "reviewed")
        save(np.zeros((5, 5, 5), np.uint8), reviewed, dtype=np.uint8)  # wrong grid / stale metrics: fail closed
        with self.assertRaises(ValueError):
            prep.build_view(prep.plan("X")["passes"][0], folder)

    def test_existing_raw_roi_never_overwritten_and_extra_t1w_excluded(self):
        # Critical #1: pre-existing raw *_label-lesion_roi.nii.gz must never be overwritten via hard link.
        anat = self.raw / "sub-X/ses-01/anat"
        raw_roi = anat / "sub-X_ses-01_label-lesion_roi.nii.gz"
        save(np.ones((20, 20, 20), np.uint8), raw_roi, dtype=np.uint8)
        raw_roi_sha = ls.sha256(raw_roi)
        # High #5: extra T1w acquisition in the same anat/ folder must be excluded from lesion-enabled views.
        extra_t1 = anat / "sub-X_ses-01_run-02_T1w.nii.gz"
        save(np.full((20, 20, 20), 50, np.float32), extra_t1, dtype=np.float32)
        extra_t1.with_name("sub-X_ses-01_run-02_T1w.json").write_text("{}")
        mask = self.nnunet_outputs()
        folder = self.root / "work/passes/sub-X/00_tasks_ses-01"
        bids = prep.build_view(prep.plan("X")["passes"][0], folder)
        self.assertEqual(ls.sha256(raw_roi), raw_roi_sha)  # rawdata untouched!
        view_anat = bids / "sub-X/ses-01/anat"
        self.assertEqual(ls.sha256(view_anat / "sub-X_ses-01_label-lesion_roi.nii.gz"), ls.sha256(mask))
        self.assertFalse((view_anat / extra_t1.name).exists())

    def test_same_shape_affine_mismatch_and_nonbinary_rejected(self):
        mask = self.nnunet_outputs()
        t1w = ls.default_t1w("X", self.raw)
        # High #3: same shape (20,20,20) but flipped X affine must fail closed.
        flipped = nib.load(t1w).affine.copy()
        flipped[0, 0] *= -1
        reviewed = ls.mask_path(self.deriv, "X", "reviewed")
        arr = np.zeros((20, 20, 20), np.uint8)
        arr[4:8, 4:8, 4:8] = 1
        nib.save(nib.Nifti1Image(arr, flipped), reviewed)
        with self.assertRaises(ValueError):
            prep.build_view(prep.plan("X")["passes"][0], self.root / "work/passes/sub-X/00_tasks_ses-01")
        with self.assertRaises(ValueError):
            ls.metrics("X", self.deriv)
        # High #7: 0/255 reviewed mask must fail closed.
        arr255 = arr * 255
        nib.save(nib.Nifti1Image(arr255, nib.load(t1w).affine), reviewed)
        with self.assertRaisesRegex(ValueError, "binary"):
            ls.metrics("X", self.deriv)
        # Medium #10: modified source T1w digest must fail closed when refreshing metrics.
        nib.save(nib.Nifti1Image(arr, nib.load(t1w).affine), reviewed)
        save(np.full((20, 20, 20), 99, np.float32), t1w, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            ls.metrics("X", self.deriv)

    def test_verify_requires_matching_lesion_registration_provenance(self):
        mask = self.nnunet_outputs()
        recipe = prep.plan("X")
        # Minimal mock fMRIPrep outputs so verify reaches the lesion registration provenance check.
        func = self.deriv / "fmriprep/sub-X/ses-01/func"
        figs = self.deriv / "fmriprep/sub-X/figures"
        func.mkdir(parents=True)
        figs.mkdir(parents=True)
        stem = "sub-X_ses-01_task-readinglocalizer_run-01"
        for suffix in ("_desc-confounds_timeseries.tsv", "_desc-confounds_timeseries.json",
                       "_space-T1w_desc-preproc_bold.nii.gz", "_space-T1w_desc-brain_mask.nii.gz",
                       "_space-T1w_desc-preproc_bold.json", "_space-T1w_boldref.nii.gz"):
            (func / (stem + suffix)).write_bytes(b"ok")
        (figs / (stem + "_desc-summary_bold.html")).write_text("Susceptibility distortion correction: SyN")
        with self.assertRaisesRegex(ValueError, "provenance"):
            prep.verify("X", recipe, fast=True)
        prep.lesion_registration_path("X").write_text(json.dumps({"completed": True, "mask_sha256": "old"}))
        with self.assertRaisesRegex(ValueError, "different lesion mask"):
            prep.verify("X", recipe, fast=True)
        prep.lesion_registration_path("X").write_text(json.dumps({"completed": True, "mask_sha256": ls.sha256(mask)}))
        prep.verify("X", recipe, fast=True)

    def test_lesion_roi_requires_fresh_validated_metrics(self):
        folder = self.root / "work/passes/sub-X/00_tasks_ses-01"
        # Active nnunet mask without metrics JSON must fail closed.
        self.lesion_mask("nnunet")
        with self.assertRaisesRegex(ValueError, "Missing validated metrics"):
            prep.build_view(prep.plan("X")["passes"][0], folder)
        # Valid nnunet outputs allow build_view.
        self.nnunet_outputs()
        prep.build_view(prep.plan("X")["passes"][0], folder)
        # Adding an unvalidated (including 0/255) reviewed mask must fail closed even though nnunet metrics exist.
        reviewed = ls.mask_path(self.deriv, "X", "reviewed")
        bad = np.zeros(self.shape, np.uint8)
        bad[3:8, 5:10, 5:10] = 255
        save(bad, reviewed, self.affine, np.uint8)
        with self.assertRaisesRegex(ValueError, "Missing validated metrics"):
            prep.build_view(prep.plan("X")["passes"][0], folder)
        with self.assertRaisesRegex(ValueError, "binary"):
            ls.metrics("X", self.deriv)
        # Validating a binary reviewed mask allows build_view; editing it afterwards invalidates metrics.
        self.lesion_mask("reviewed", (slice(3, 8), slice(5, 10), slice(5, 10)))
        with patch("sys.stdout"):
            ls.metrics("X", self.deriv)
        prep.build_view(prep.plan("X")["passes"][0], folder)
        self.lesion_mask("reviewed", (slice(3, 10), slice(5, 10), slice(5, 10)))
        with self.assertRaisesRegex(ValueError, "Stale metrics"):
            prep.build_view(prep.plan("X")["passes"][0], folder)
        with patch("sys.stdout"):
            ls.metrics("X", self.deriv)
        prep.build_view(prep.plan("X")["passes"][0], folder)

    def test_verify_rejects_stale_lesion_registration_after_mask_removed(self):
        recipe = prep.plan("X")
        func = self.deriv / "fmriprep/sub-X/ses-01/func"
        figs = self.deriv / "fmriprep/sub-X/figures"
        func.mkdir(parents=True)
        figs.mkdir(parents=True)
        stem = "sub-X_ses-01_task-readinglocalizer_run-01"
        for suffix in ("_desc-confounds_timeseries.tsv", "_desc-confounds_timeseries.json",
                       "_space-T1w_desc-preproc_bold.nii.gz", "_space-T1w_desc-brain_mask.nii.gz",
                       "_space-T1w_desc-preproc_bold.json", "_space-T1w_boldref.nii.gz"):
            (func / (stem + suffix)).write_bytes(b"ok")
        (figs / (stem + "_desc-summary_bold.html")).write_text("Susceptibility distortion correction: SyN")
        # Healthy subject without provenance or with null mask_sha256 passes.
        prep.verify("X", recipe, fast=True)
        prep.lesion_registration_path("X").write_text(json.dumps({"completed": True, "mask_sha256": None}))
        prep.verify("X", recipe, fast=True)
        # Stale non-null mask_sha256 when no active lesion mask remains must fail closed.
        prep.lesion_registration_path("X").write_text(json.dumps({"completed": True, "mask_sha256": "abc123"}))
        with self.assertRaisesRegex(ValueError, "no active lesion mask"):
            prep.verify("X", recipe, fast=True)


class Surface(LesionTestCase):
    def test_ribbon_projection(self):
        mask = np.zeros((10, 10, 10), np.uint8)
        mask[4:6, 4:6, 4:6] = 1
        affine = np.eye(4)
        white = np.array([[4.0, 4, 4], [0, 0, 0], [4, 4, 1], [5, 5, 8], [-30, 0, 0]])
        pial = np.array([[4.0, 4, 6], [0, 0, 2], [4, 4, 5], [5, 5, 12], [-30, 0, 2]])
        hit = ls.project_lesion_to_surface(mask, affine, white, pial)
        self.assertEqual(hit.dtype, np.float32)
        np.testing.assert_array_equal(hit, [1, 0, 1, 0, 0])  # vertex 2 only at the pial end
        shift = np.eye(4)
        shift[:3, 3] = [0, 0, -4]  # surface z = mask z + 4
        np.testing.assert_array_equal(
            ls.project_lesion_to_surface(mask, affine, white + [0, 0, 4], pial + [0, 0, 4], t1w_to_mask=shift),
            hit)

    def test_itk_transform_to_ras(self):
        xfm = self.root / "xfm.txt"
        xfm.write_text("#Insight Transform File V1.0\n#Transform 0\nTransform: MatrixOffsetTransformBase_double_3_3\n"
                       "Parameters: 1 0 0 0 1 0 0 0 1 2 3 4\nFixedParameters: 0 0 0\n")
        m = ls.itk_affine_ras(xfm)  # LPS translation (2, 3, 4) is RAS (-2, -3, 4)
        np.testing.assert_allclose(m @ [1, 1, 1, 1], [-1, -2, 5, 1])

    def write_surfaces(self):
        anat = self.deriv / "fmriprep/sub-X/ses-01/anat"
        anat.mkdir(parents=True)
        faces = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
        for h, x in (("L", -5.0), ("R", 5.0)):
            white = np.array([[x, 0, 0], [x, 3, 0], [x, 3, 3], [x, -9, -9]], np.float32)
            pial = white + np.float32([0, 0, 1.5])
            for name, coords in (("white", white), ("pial", pial)):
                img = nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(coords, "NIFTI_INTENT_POINTSET"),
                                                    nib.gifti.GiftiDataArray(faces, "NIFTI_INTENT_TRIANGLE")])
                nib.save(img, anat / f"sub-X_ses-01_hemi-{h}_{name}.surf.gii")

    def test_project_writes_fresh_fsnative_masks(self):
        region = (slice(0, 10), slice(10, 16), slice(9, 17))  # x < 0 around y, z = 0..3
        self.nnunet_outputs(region=region)
        self.write_surfaces()
        with patch("sys.stdout"):
            counts = ls.project("X", self.deriv)
        left = ls.active_surface_lesion_mask(self.deriv, "X", "L")
        np.testing.assert_array_equal(left, [True, True, True, False])
        self.assertEqual(counts, {"L": 3, "R": 0})
        gii = nib.load(ls.surface_path(self.deriv, "X", "L"))
        self.assertEqual(gii.darrays[0].data.dtype, np.float32)
        self.assertEqual(ls._gifti_meta(gii)["LesionSource"], "nnunet")
        self.assertEqual(set(ls.surface_lesion(self.deriv, "X", {"L": 4, "R": 4})), {"L", "R"})
        with self.assertRaises(ValueError):
            ls.surface_lesion(self.deriv, "X", {"L": 5, "R": 4})
        self.lesion_mask("reviewed")  # a new reviewed mask makes the projection stale
        with self.assertRaises(ValueError):
            ls.active_surface_lesion_mask(self.deriv, "X", "L")
        # M11: missing projections when an active lesion exists must fail closed, not return None.
        for h in "LR":
            ls.surface_path(self.deriv, "X", h).unlink()
        with self.assertRaises(FileNotFoundError):
            ls.surface_lesion(self.deriv, "X", {"L": 4, "R": 4})
        self.assertIsNone(ls.surface_lesion(self.deriv, "Y", {"L": 4, "R": 4}))


class AnalysisConsumers(LesionTestCase):
    def test_parcel_and_seed_overlap(self):
        parcel = np.zeros(10, bool)
        parcel[:4] = True
        lesion = np.zeros(10, bool)
        lesion[3:6] = True
        self.assertAlmostEqual(ls.lesion_overlap_pct(parcel, lesion), 25.0)  # regional_qc lesion_pct
        self.assertTrue(np.isnan(ls.lesion_overlap_pct(np.zeros(10, bool), lesion)))
        self.assertEqual(ls.lesion_columns(parcel, lesion), {"lesion_overlap_pct": 25.0, "lesion_flagged": True})
        lesion[3] = False
        self.assertEqual(ls.lesion_columns(parcel, lesion), {"lesion_overlap_pct": 0.0, "lesion_flagged": False})
        empty_cols = ls.lesion_columns(np.zeros(10, bool), lesion)
        self.assertEqual(empty_cols, {"lesion_overlap_pct": None, "lesion_flagged": False})
        json.dumps(empty_cols, allow_nan=False)

    def test_metrics_fails_before_overwrite_when_source_t1w_missing(self):
        self.nnunet_outputs()
        m_path = ls.metrics_path(self.deriv, "X", "nnunet")
        before = m_path.read_text()
        ls.default_t1w("X", self.raw).unlink()
        with self.assertRaises(FileNotFoundError):
            ls.metrics("X", self.deriv)
        self.assertEqual(m_path.read_text(), before)

    @unittest.skipUnless(ANALYSIS, "needs pandas, Nilearn and Matplotlib")
    def test_global_signal_leaves_out_lesioned_vertices(self):
        import resting_state as rest

        y = {"L": np.array([[1.0, 2.0], [100.0, 100.0], [3.0, 4.0]]), "R": np.array([[5.0, 6.0]])}
        valid = {"L": np.array([True, True, True]), "R": np.array([True])}
        lesion = {"L": np.array([False, True, False]), "R": np.array([False])}
        np.testing.assert_allclose(rest.global_signal(y, valid), [109 / 4, 112 / 4])
        np.testing.assert_allclose(rest.global_signal(y, valid, lesion), [3.0, 4.0])

    def test_report_lesion_section(self):
        self.assertEqual(make_report.lesion_section("X", self.deriv), [])
        self.nnunet_outputs()
        with patch("sys.stdout"):
            ls.metrics("X", self.deriv)
        with patch.object(make_report, "DERIV", self.deriv):
            page = "".join(make_report.lesion_section("X", self.deriv))
        self.assertIn('id="lesion"', page)
        self.assertIn("nnU-Net ATLASv2", page)
        self.assertIn("Small-lesion caution", page)
        self.assertIn("&lt; 10 cm³", page)
        self.assertIn("periventricular", page)
        self.assertIn("sub-X_desc-lesion_qc.png", page)
        self.lesion_mask("reviewed")
        with patch.object(make_report, "DERIV", self.deriv):
            stale = "".join(make_report.lesion_section("X", self.deriv))
            self.assertIn("out of date", stale)
            with patch("sys.stdout"):
                ls.metrics("X", self.deriv)
            reviewed = "".join(make_report.lesion_section("X", self.deriv))
        self.assertIn("Reviewed (human-edited mask)", reviewed)

    def test_rest_table_lesion_columns_only_with_lesion(self):
        rest = self.deriv / "rest/sub-X"
        rest.mkdir(parents=True)
        head = "subject\tseed\ttitle\truns\ttotal_min\tsplit_half_r\tcontra_homolog_mean_r\tcontra_homolog_peak_r\tpct_cortex_r>0.25\ttop_task_match"
        row = "X\tlang_ifg\tL IFG\t2\t10\t0.5\t0.3\t0.6\t12\t"
        (rest / "sub-X_rest_summary.tsv").write_text(f"{head}\n{row}\n")
        with patch.object(make_report, "DERIV", self.deriv):
            plain = "".join(make_report.rest_section("X", rest))
            (rest / "sub-X_rest_summary.tsv").write_text(f"{head}\tlesion_overlap_pct\tlesion_flagged\n{row}\t40.0\tTrue\n")
            flagged = "".join(make_report.rest_section("X", rest))
        self.assertNotIn("lesion", plain)
        self.assertIn("<th>lesion_flagged</th>", flagged)

    def test_package_includes_qc_png_not_volumes(self):
        import zipfile
        import package_reports

        self.nnunet_outputs()
        with patch("sys.stdout"):
            ls.metrics("X", self.deriv)
        (self.deriv / "reports").mkdir(parents=True)
        # M15: unlinked (e.g. stale) QC PNG is NOT packaged; linked QC PNG IS packaged; lesion JSON is blocked.
        (self.deriv / "reports/sub-X.html").write_text("<p>report</p>")
        out = self.root / "bundle_unlinked.zip"
        with patch.object(package_reports, "ROOT", self.root), patch.object(package_reports, "DERIV", self.deriv), \
                patch("sys.argv", ["package_reports.py", str(out)]), patch("sys.stdout"):
            package_reports.main()
        self.assertNotIn("derivatives/lesion/sub-X/anat/sub-X_desc-lesion_qc.png", zipfile.ZipFile(out).namelist())
        (self.deriv / "reports/sub-X.html").write_text(
            "<img src='../lesion/sub-X/anat/sub-X_desc-lesion_qc.png'>"
            "<a href='../lesion/sub-X/anat/sub-X_space-T1w_desc-nnunet_metrics.json'>m</a>"
        )
        out2 = self.root / "bundle.zip"
        with patch.object(package_reports, "ROOT", self.root), patch.object(package_reports, "DERIV", self.deriv), \
                patch("sys.argv", ["package_reports.py", str(out2)]), patch("sys.stdout"):
            package_reports.main()
        names = zipfile.ZipFile(out2).namelist()
        self.assertIn("derivatives/lesion/sub-X/anat/sub-X_desc-lesion_qc.png", names)
        self.assertFalse([n for n in names if n.endswith((".nii.gz", ".gii", ".json"))])


@unittest.skipUnless(ANALYSIS, "needs pandas, Nilearn and Matplotlib")
class ViewerAndPanels(unittest.TestCase):
    def hemis(self, lesion):
        hemis = {}
        for h, x in (("L", -10.0), ("R", 10.0)):
            verts = np.array([[x, 0, 0], [x, 10, 0], [x, 10, 10], [x, 0, 10]], float)
            d = {"verts": verts, "faces": np.array([[0, 1, 2], [0, 2, 3]]), "gray": np.full(4, 0.6),
                 "cortex": np.array([True, True, True, False]), "weak": None, "rest_weak": None}
            if lesion:
                d["lesion"], d["lesion_source"] = np.array([True, False, False, False]), "nnunet"
            hemis[h] = d
        return hemis

    def page(self, lesion):
        import surface_report as report

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "viewer.html"
            report.viewer("X", self.hemis(lesion), [], {}, {}, path)
            return path.read_text()

    def test_viewer_lesion_toggle_and_flags(self):
        plain, lesioned = self.page(False), self.page(True)
        self.assertNotIn("__LESION", plain)
        self.assertNotIn('id="lesion"', plain)
        self.assertNotIn("Lesion:", plain)
        self.assertIn('<input type="checkbox" id="lesion" checked> Lesion', lesioned)
        self.assertIn("Lesion: <b>${(hemis[h].weak[i] & 8) ? \"yes\" : \"no\"}</b>", lesioned)
        self.assertIn('$("lesion").addEventListener("change", recolor)', lesioned)
        self.assertNotIn("__LESION", lesioned)
        meta = json.loads(re.search(r"^const META = (.*);$", lesioned, re.M).group(1))
        self.assertEqual(meta["lesion"], {"source": "nnunet"})
        self.assertNotIn("lesion", json.loads(re.search(r"^const META = (.*);$", plain, re.M).group(1)))
        payload = re.search(r'<script id="payload" type="application/octet-stream">([^<]*)</script>', lesioned)
        data = gzip.decompress(base64.b64decode(payload.group(1)))
        flags = meta["hemis"]["L"]["weak"]
        values = np.frombuffer(data, np.uint8, flags["length"], flags["offset"])
        np.testing.assert_array_equal(values, [8, 0, 0, 2])  # bit 3 lesion, bit 1 medial wall

    def test_panels_unchanged_without_lesion(self):
        import surface_report as report

        plain, lesioned = self.hemis(False)["L"], self.hemis(True)["L"]
        table = np.zeros((256, 3))
        z, none = np.zeros(4), np.zeros(4, bool)
        base = report.map_colors(plain, z, none, table)
        np.testing.assert_array_equal(base, np.repeat(plain["gray"][:, None], 3, 1))
        marked = report.map_colors(lesioned, z, none, table)
        np.testing.assert_array_equal(marked[1:], base[1:])
        self.assertFalse(np.allclose(marked[0], base[0]))
        self.assertGreater(marked[0, 2], marked[0, 1])  # purple, not gray hatching


if __name__ == "__main__":
    unittest.main()
