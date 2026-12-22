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

    def model_tree(self):
        """Minimal fake model files: (results folder, SynthStrip weights)."""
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
        return res, strip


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
        # Partial SHA256SUMS missing required model files must be rejected.
        (res / "SHA256SUMS").write_text(f"{hashlib.sha256(b'w').hexdigest()}  {ckpt.relative_to(res)}\n")
        self.assertTrue(any("not listed in" in p for p in ls.check_models(res, strip)))
        # Complete SHA256SUMS + synthstrip.sha256 passes.
        lines = [
            f"{ls.sha256(p)}  {p.relative_to(res)}"
            for p in sorted(base.rglob("*"))
            if p.is_file()
        ]
        (res / "SHA256SUMS").write_text("\n".join(lines) + "\n")
        strip_sums = strip.parent / "synthstrip.sha256"
        strip_sums.write_text(f"{hashlib.sha256(b's').hexdigest()}  ../{strip.name}\n")
        self.assertEqual(ls.check_models(res, strip), [])
        strip_sums.write_text(f"{'0' * 64}  {strip.name}\n")
        self.assertTrue(any("SHA-256 mismatch" in p for p in ls.check_models(res, strip)))
        self.assertEqual(ls.check_models(res, strip, require_synthstrip=False), [])
        strip_sums.unlink()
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

    def test_preflight_sform_qform_and_nii_gzip_staging(self):
        # Matching sform and qform (both codes > 0) passes pre-flight validation.
        good = self.root / "good.nii.gz"
        img = nib.Nifti1Image(np.zeros((6, 6, 6), np.float32), self.affine)
        img.set_sform(self.affine, code=1)
        img.set_qform(self.affine, code=1)
        nib.save(img, good)
        loaded = ls.validate_input_nifti(good)
        self.assertEqual(loaded.shape, (6, 6, 6))

        # Mismatched sform and qform when both codes > 0 must fail closed.
        bad_sq = self.root / "bad_sq.nii.gz"
        img_sq = nib.Nifti1Image(np.zeros((6, 6, 6), np.float32), self.affine)
        shifted = self.affine.copy()
        shifted[0, 3] += 1.0
        img_sq.set_sform(self.affine, code=1)
        img_sq.set_qform(shifted, code=1)
        nib.save(img_sq, bad_sq)
        with self.assertRaisesRegex(ValueError, "sform/qform"):
            ls.validate_input_nifti(bad_sq)

        # Singular affine must fail closed.
        singular = self.root / "singular.nii.gz"
        sing_hdr = nib.Nifti1Header()
        sing_aff = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        sing_hdr.set_sform(sing_aff, code=1)
        sing_hdr.set_qform(self.affine, code=0)
        nib.save(nib.Nifti1Image(np.zeros((6, 6, 6), np.float32), None, sing_hdr), singular)
        with self.assertRaisesRegex(ValueError, "Singular"):
            ls.validate_input_nifti(singular)

        # Uncompressed .nii must be gzip-compressed when staged as *_0000.nii.gz.
        raw_nii = self.root / "raw.nii"
        nib.save(img, raw_nii)
        staged_gz = self.root / "case_0000.nii.gz"
        ls._stage_nifti_gz(raw_nii, staged_gz)
        self.assertEqual(staged_gz.read_bytes()[:2], b"\x1f\x8b")
        np.testing.assert_allclose(nib.load(staged_gz).affine, self.affine, atol=1e-4)

    def test_single_case_workers_cpu_omp_no_brain_mask_and_cuda_probe(self):
        with patch("sys.stdout") as out:
            ls.run("X", device="cpu", threads=8, dry_run=True, results=self.root / "none", brain_mask=False)
        plan = json.loads("".join(c.args[0] for c in out.write.call_args_list))
        self.assertEqual(plan["env"]["OMP_NUM_THREADS"], "8")
        self.assertFalse(plan["brain_mask"])
        pred_cmd = plan["commands"][0]
        self.assertEqual(pred_cmd[pred_cmd.index("-npp") + 1], "2")
        self.assertEqual(pred_cmd[pred_cmd.index("-nps") + 1], "2")
        self.assertFalse(any("SynthStrip" in p for p in plan["model_problems"]))

        with patch("sys.stdout") as out:
            ls.run("X", device="cuda", threads=8, dry_run=True, results=self.root / "none")
        cuda_plan = json.loads("".join(c.args[0] for c in out.write.call_args_list))
        self.assertEqual(cuda_plan["env"]["OMP_NUM_THREADS"], "2")

        # CUDA probe failure in pick_device("auto") falls back cleanly to cpu.
        class _BrokenCuda:
            @staticmethod
            def is_available():
                return True

        class _FakeTorch:
            cuda = _BrokenCuda()

            @staticmethod
            def zeros(*_args, **_kwargs):
                raise RuntimeError("no kernel image is available for execution on the device")

        with patch.dict("sys.modules", {"torch": _FakeTorch()}), patch("sys.stderr"):
            self.assertEqual(ls.pick_device("auto"), "cpu")

    def test_run_atomic_staging_header_preservation_and_clip_warning(self):
        res, strip = self.model_tree()

        # Save input T1w with explicit spatial units so header copying is observable.
        ref_hdr = nib.Nifti1Header()
        ref_hdr.set_xyzt_units("mm", "sec")
        ref_img = nib.Nifti1Image(
            np.random.default_rng(2).random(self.shape).astype(np.float32) * 100 + 50,
            self.affine, ref_hdr,
        )
        nib.save(ref_img, self.t1w)

        pred = np.zeros(self.shape, np.uint8)
        pred[2:6, 5:9, 5:9] = 1  # 64 voxels
        prob_fg = np.where(pred > 0, 0.9, 0.05).astype(np.float32)
        probs_zyx = np.stack([1.0 - prob_fg.transpose(2, 1, 0), prob_fg.transpose(2, 1, 0)], axis=0)
        # Matching sitk_stuff for self.affine (diag(1, 1, 1), RAS origin -> LPS origin = (-ox, -oy, oz)).
        stuff = {
            "spacing": (1.0, 1.0, 1.0),
            "origin": (-float(self.affine[0, 3]), -float(self.affine[1, 3]), float(self.affine[2, 3])),
            "direction": (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0),
        }

        def fake_subproc(argv, check=True, env=None):
            out_dir = Path(argv[argv.index("-o") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            if argv[0] == "nnUNetv2_predict":
                np.savez_compressed(out_dir / "sub-X.npz", probabilities=probs_zyx)
                (out_dir / "sub-X.pkl").write_bytes(pickle.dumps({"sitk_stuff": stuff}))
            elif argv[0] == "nnUNetv2_apply_postprocessing":
                nib.save(nib.Nifti1Image(pred, self.affine), out_dir / "sub-X.nii.gz")

        def fake_synthstrip(image, folder, model, threads):
            # Brain mask removes half (50% > 25%) of the predicted lesion voxels!
            brain = np.zeros(self.shape, np.uint8)
            brain[4:-1, 1:-1, 1:-1] = 1
            out = Path(folder) / "T1_brain_mask.nii.gz"
            nib.save(nib.Nifti1Image(brain, self.affine), out)
            return out

        work = self.root / "work_run"
        with patch("lesion_seg.subprocess.run", side_effect=fake_subproc), \
                patch("lesion_seg.synthstrip_brain", side_effect=fake_synthstrip), \
                patch("sys.stdout"), patch("sys.stderr") as err:
            rec = ls.run("X", device="cpu", threads=4, deriv=self.deriv, results=res, synthstrip=strip, work=work)
        self.assertIn("brain_mask_clipped_gt25pct", rec["caution_flags"])
        err_text = "".join(c.args[0] for c in err.write.call_args_list)
        self.assertIn(">25%", err_text)
        # Verify reference.header spatial units copied to probseg and synthstrip outputs, and no .tmp files left.
        self.assertEqual(nib.load(ls.probseg_path(self.deriv, "X")).header.get_xyzt_units(), ("mm", "sec"))
        self.assertEqual(nib.load(ls.mask_path(self.deriv, "X", "synthstrip")).header.get_xyzt_units(), ("mm", "sec"))
        self.assertFalse(list(ls.lesion_dir(self.deriv, "X").rglob("*.tmp-*")))

        # --no-brain-mask skips SynthStrip and preserves all 64 voxels.
        with patch("lesion_seg.subprocess.run", side_effect=fake_subproc), \
                patch("lesion_seg.synthstrip_brain", side_effect=AssertionError("should not run")), \
                patch("sys.stdout"):
            rec_nb = ls.run("X", device="cpu", threads=4, deriv=self.deriv, results=res,
                            synthstrip=self.root / "absent.pt", work=work, brain_mask=False)
        self.assertFalse(rec_nb["brain_masked"])
        self.assertEqual(rec_nb["voxel_count"], 64)
        self.assertIsNone(rec_nb["brain_mask_voxels_removed"])
        self.assertNotIn("brain_mask_clipped_gt25pct", rec_nb["caution_flags"])

    def test_inference_sees_xyz_axes_and_outputs_return_to_the_stored_grid(self):
        res, strip = self.model_tree()
        shape = (18, 24, 22)
        ramp = np.random.default_rng(4).permutation(np.prod(shape)).reshape(shape).astype(np.int16)

        def oriented(axcodes, tilt=0.0):
            """Affine of a volume stored with these axes, turned by `tilt` degrees and centred on 0."""
            sin, cos = np.sin(np.radians(tilt)), np.cos(np.radians(tilt))
            affine = np.eye(4)
            directions = nib.orientations.inv_ornt_aff(nib.orientations.axcodes2ornt(axcodes), shape)[:3, :3].T
            turn = np.array([[1, 0, 0], [0, cos, -sin], [0, sin, cos]]) @ np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
            affine[:3, :3] = turn @ directions * [1.0, 0.9, 1.2]
            affine[:3, 3] = -affine[:3, :3] @ ((np.array(shape) - 1) / 2) + [3.0, -7.0, 11.0]
            self.assertEqual(nib.aff2axcodes(affine), tuple(axcodes))
            return affine

        staged = {}

        def fake_subproc(argv, check=True, env=None):
            """A "model" that labels bright voxels, so its answer can be checked voxel by voxel."""
            out_dir = Path(argv[argv.index("-o") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            source = out_dir.parent / "input/sub-X_0000.nii.gz"
            img = nib.load(source)
            staged["bytes"], staged["axes"] = source.read_bytes(), "".join(nib.aff2axcodes(img.affine))
            data = np.asarray(img.dataobj, np.float32)
            if argv[0] == "nnUNetv2_predict":
                p = (data / data.max()).transpose(2, 1, 0)
                np.savez_compressed(out_dir / "sub-X.npz", probabilities=np.stack([1 - p, p]))
                lps = np.diag([-1.0, -1.0, 1.0, 1.0]) @ img.affine
                spacing = np.linalg.norm(lps[:3, :3], axis=0)
                (out_dir / "sub-X.pkl").write_bytes(pickle.dumps({"sitk_stuff": {
                    "spacing": tuple(spacing), "origin": tuple(lps[:3, 3]),
                    "direction": tuple((lps[:3, :3] / spacing).ravel())}}))
            elif argv[0] == "nnUNetv2_apply_postprocessing":
                nib.save(nib.Nifti1Image((data > 9000).astype(np.uint8), img.affine), out_dir / "sub-X.nii.gz")

        def fake_synthstrip(image, folder, model, threads):
            img = nib.load(image)
            out = Path(folder) / "T1_brain_mask.nii.gz"
            nib.save(nib.Nifti1Image((np.asarray(img.dataobj) > 100).astype(np.uint8), img.affine), out)
            return out

        for axcodes, tilt, seen in (("PSR", 0, "RAS"), ("ASL", 14, "RAS"), ("SPR", 0, "RAS"), ("IRA", -20, "RAS"),
                                    ("LIP", 9, "RAS"), ("RAS", 11, "RAS"), ("LAS", 0, "LAS"), ("RPI", -12, "RPI")):
            with self.subTest(stored=axcodes, tilt=tilt):
                affine = oriented(axcodes, tilt)
                source = nib.Nifti1Image(ramp * 2.5 + 3, affine)
                source.header.set_data_dtype(np.int16)  # stored with a scale factor, as scanners often do
                nib.save(source, self.t1w)
                stored = np.asarray(nib.load(self.t1w).dataobj)
                with patch("lesion_seg.subprocess.run", side_effect=fake_subproc), \
                        patch("lesion_seg.synthstrip_brain", side_effect=fake_synthstrip), patch("sys.stdout"):
                    rec = ls.run("X", device="cpu", threads=2, deriv=self.deriv, results=res, synthstrip=strip,
                                 work=self.root / "work_axes")
                self.assertEqual(staged["axes"], seen)
                if axcodes == seen:  # nothing changes for images already stored in x, y, z order
                    self.assertEqual(staged["bytes"], self.t1w.read_bytes())
                self.assertEqual(rec["inference_axes"], {"stored": axcodes, "used": seen})
                outputs = {"mask": ls.mask_path(self.deriv, "X", "nnunet"), "prob": ls.probseg_path(self.deriv, "X"),
                           "brain": ls.mask_path(self.deriv, "X", "synthstrip")}
                images = {k: nib.load(v) for k, v in outputs.items()}
                for img in images.values():
                    self.assertEqual(img.shape, shape)
                    np.testing.assert_allclose(img.affine, affine, atol=1e-5)
                np.testing.assert_array_equal(np.asarray(images["mask"].dataobj), stored > 9000)
                np.testing.assert_array_equal(np.asarray(images["brain"].dataobj), stored > 100)
                np.testing.assert_allclose(np.asarray(images["prob"].dataobj), stored / stored.max(), atol=1e-6)
                with patch("sys.stdout"):
                    self.assertEqual(ls.metrics("X", self.deriv)["inference_axes"]["used"], seen)  # kept on refresh

    def test_run_lesion_seg_sh_launcher_hardening(self):
        import os
        import stat
        import subprocess

        script = Path(__file__).resolve().parent.parent / "run_lesion_seg.sh"
        bin_dir = self.root / "fakebin"
        bin_dir.mkdir()
        log = self.root / "apptainer_args.txt"
        appt = bin_dir / "apptainer"
        appt.write_text(f"#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > {str(log)!r}\n")
        appt.chmod(appt.stat().st_mode | stat.S_IXUSR)
        nvsmi = bin_dir / "nvidia-smi"
        nvsmi.write_text("#!/usr/bin/env bash\nexit 1\n")
        nvsmi.chmod(nvsmi.stat().st_mode | stat.S_IXUSR)

        proj = self.root / "proj"
        models = proj / "models" / "nnunet_lesion"
        (models / "results").mkdir(parents=True)
        (models / "synthstrip.1.pt").write_bytes(b"s")
        (proj / "containers").mkdir(parents=True)
        (proj / "containers" / "nnunet-lesion.sif").write_bytes(b"sif")
        ext_dir = self.root / "ext_scans"
        ext_dir.mkdir()
        ext_t1 = ext_dir / "custom_T1w.nii.gz"
        ext_t1.write_bytes(b"t1")

        env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            "PROJECT": str(proj),
            "SOFTWARE": str(proj),
        }
        # 1. --device cuda must fail fast when nvidia-smi fails.
        fail = subprocess.run(["bash", str(script), "X", "--device", "cuda"], env=env, capture_output=True, text=True)
        self.assertNotEqual(fail.returncode, 0)
        self.assertIn("nvidia-smi", fail.stderr)

        # 2. --device cpu with external --t1w works on Bash 3.2 (empty gpu array), deduplicates model :ro bind,
        #    and binds external --t1w parent dir :ro.
        ok = subprocess.run(
            ["bash", str(script), "X", "--device", "cpu", "--t1w", str(ext_t1)],
            env=env, capture_output=True, text=True,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        argv = log.read_text().splitlines()
        self.assertNotIn("--nv", argv)
        real_models = str(models.resolve())
        real_ext = str(ext_dir.resolve())
        self.assertEqual(argv.count(f"{real_models}:{real_models}:ro"), 1)
        self.assertIn(f"{real_ext}:{real_ext}:ro", argv)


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

    def test_brain_centroid_laterality_split_and_offset_flag(self):
        shape = (40, 20, 20)
        affine = centered(shape, 1.0)  # i in [0..39] -> x in [-19.5 .. +19.5]
        # Shift brain mask to the right so brain centroid x_mid = +6.0 mm (|x_mid| > 5 mm).
        # i in [18..33] has mean i = 25.5 -> x_mid = 25.5 - 19.5 = +6.0 mm.
        brain = np.zeros(shape, np.uint8)
        brain[18:34, 4:16, 4:16] = 1
        lesion = np.zeros(shape, np.uint8)
        # Lesion at i = 21..23 (x = +1.5..+3.5 mm): positive in scanner RAS, but LEFT of brain centroid (+6.0 mm)!
        lesion[21:24, 8:12, 8:12] = 1  # 48 voxels = 0.048 cm3
        no_bm = ls.compute_lesion_metrics(lesion, affine)
        self.assertEqual(no_bm["hemisphere_basis"], "scanner_ras_x")
        self.assertEqual(no_bm["hemisphere_x_mid_mm"], 0.0)
        self.assertAlmostEqual(no_bm["hemisphere_cm3"]["right"], 0.048)
        self.assertEqual(no_bm["hemisphere_cm3"]["left"], 0.0)
        self.assertNotIn("midsagittal_offset_gt5mm", no_bm["caution_flags"])

        with_bm = ls.compute_lesion_metrics(lesion, affine, brain_mask=brain)
        self.assertEqual(with_bm["hemisphere_basis"], "brain_centroid_ras_x")
        self.assertAlmostEqual(with_bm["hemisphere_x_mid_mm"], 6.0, places=3)
        self.assertAlmostEqual(with_bm["hemisphere_cm3"]["left"], 0.048)
        self.assertEqual(with_bm["hemisphere_cm3"]["right"], 0.0)
        self.assertIn("midsagittal_offset_gt5mm", with_bm["caution_flags"])

        # Centered brain mask (x_mid == 0.0) uses brain_centroid_ras_x without flagging offset.
        centered_brain = np.zeros(shape, np.uint8)
        centered_brain[10:30, 4:16, 4:16] = 1  # mean i = 19.5 -> x_mid = 0.0
        centered_res = ls.compute_lesion_metrics(lesion, affine, brain_mask=centered_brain)
        self.assertEqual(centered_res["hemisphere_basis"], "brain_centroid_ras_x")
        self.assertAlmostEqual(centered_res["hemisphere_x_mid_mm"], 0.0, places=3)
        self.assertNotIn("midsagittal_offset_gt5mm", centered_res["caution_flags"])

    def test_reviewed_from_sha256_and_input_t1w_preserved_across_reruns(self):
        auto1 = self.nnunet_outputs()
        h1 = ls.sha256(auto1)
        orig_t1w_rel = ls.project_relative(self.t1w)
        self.lesion_mask("reviewed", (slice(3, 11), slice(5, 13), slice(5, 13)))
        with patch("sys.stdout"):
            rev1 = ls.metrics("X", self.deriv)
        self.assertEqual(rev1["reviewed_from_sha256"], h1)
        self.assertEqual(rev1["input_t1w"], orig_t1w_rel)

        # Simulate a newer automated nnU-Net rerun on a different T1w producing a new nnunet mask hash H2.
        t1w_new = save(np.full(self.shape, 77.0, np.float32),
                       self.raw / "sub-X/ses-02/anat/sub-X_ses-02_T1w.nii.gz", self.affine)
        auto2 = self.lesion_mask("nnunet", (slice(1, 5), slice(1, 5), slice(1, 5)))
        h2 = ls.sha256(auto2)
        self.assertNotEqual(h1, h2)
        ls.write_metrics(self.deriv, "X", "nnunet", auto2, t1w_new, ls.probseg_path(self.deriv, "X"),
                         ls.brain_volume(self.deriv, "X"), 2, True)
        with patch("sys.stdout"):
            rev2 = ls.metrics("X", self.deriv)
        # reviewed_from_sha256 and input_t1w MUST remain from the original review, not the newer rerun!
        self.assertEqual(rev2["reviewed_from_sha256"], h1)
        self.assertEqual(rev2["input_t1w"], orig_t1w_rel)

    def test_redrawn_review_takes_provenance_from_the_current_segmentation(self):
        self.nnunet_outputs()
        self.lesion_mask("reviewed", (slice(4, 9), slice(5, 10), slice(5, 10)))
        with patch("sys.stdout"):
            ls.metrics("X", self.deriv)
        # The T1w is exported again and segmented again. The old review no longer belongs to it.
        save(np.random.default_rng(5).random(self.shape).astype(np.float32) * 100 + 50, self.t1w, self.affine)
        auto = self.nnunet_outputs(region=(slice(2, 8), slice(5, 10), slice(5, 10)))
        with patch("sys.stdout"), self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            ls.metrics("X", self.deriv)
        # A new review of the new segmentation needs no manual clean-up, and says what it was drawn from.
        self.lesion_mask("reviewed", (slice(3, 9), slice(5, 10), slice(5, 10)))
        with patch("sys.stdout") as out:
            record = ls.metrics("X", self.deriv)
        self.assertEqual(record["reviewed_from_sha256"], ls.sha256(auto))
        self.assertEqual(record["input_t1w_sha256"], ls.sha256(self.t1w))
        self.assertIn("reviewed mask changed", "".join(c.args[0] for c in out.write.call_args_list))
        self.assertFalse(ls.active_lesion_metrics(self.deriv, "X")["stale"])

    def test_redrawn_hand_mask_without_segmentation_keeps_its_t1w(self):
        self.lesion_mask("reviewed")
        path = ls.metrics_path(self.deriv, "X", "reviewed")
        other = save(np.full(self.shape, 9.0, np.float32), self.root / "scans/custom_T1w.nii.gz", self.affine)
        path.write_text(json.dumps({"input_t1w": str(other), "input_t1w_sha256": "old", "mask_sha256": "old",
                                    "reviewed_from_sha256": None}))
        with patch("sys.stdout"):
            record = ls.metrics("X", self.deriv)
        self.assertEqual(record["input_t1w_sha256"], ls.sha256(other))

    def test_qc_png_bitmap_markers_and_probseg_contour(self):
        import struct
        import zlib

        def decode_png_rgb(raw_bytes):
            w, h = struct.unpack(">II", raw_bytes[16:24])
            pos = 8
            idat = bytearray()
            while pos < len(raw_bytes):
                length = struct.unpack(">I", raw_bytes[pos:pos + 4])[0]
                tag = raw_bytes[pos + 4:pos + 8]
                if tag == b"IDAT":
                    idat.extend(raw_bytes[pos + 8:pos + 8 + length])
                pos += 12 + length
            buf = zlib.decompress(bytes(idat))
            stride = 1 + w * 3
            rows = np.frombuffer(buf, np.uint8).reshape(h, stride)[:, 1:]
            return rows.reshape(h, w, 3)

        mask = self.lesion_mask(region=(slice(6, 10), slice(8, 12), slice(8, 12)))
        prob = np.zeros(self.shape, np.float32)
        prob[4:12, 6:14, 6:14] = 0.35  # wider >= 0.2 sub-threshold margin around binary mask
        prob[6:10, 8:12, 8:12] = 0.90
        prob_path = save(prob, self.root / "prob.nii.gz", self.affine, np.float32)
        with patch.dict("sys.modules", {"PIL": None}):
            out = ls.render_lesion_qc_png(self.t1w, mask, self.root / "qc_fallback.png",
                                          panel_px=120, probseg=prob_path)
        rgb = decode_png_rgb(out.read_bytes())
        # Verify bitmap yellow (255, 255, 0) L/R orientation markers are painted in the top band of panels.
        top_band = rgb[30:55, :, :]
        yellow_px = ((top_band[..., 0] == 255) & (top_band[..., 1] == 255) & (top_band[..., 2] == 0)).sum()
        self.assertGreater(int(yellow_px), 50)
        # Verify cyan (0, 217, 255) sub-threshold probseg >= 0.2 contour pixels are painted.
        cyan_px = ((rgb[..., 0] == 0) & (rgb[..., 1] == 217) & (rgb[..., 2] == 255)).sum()
        self.assertGreater(int(cyan_px), 10)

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

        # Reject multi-transform ITK files.
        multi = self.root / "multi.txt"
        multi.write_text(
            "#Insight Transform File V1.0\n"
            "#Transform 0\nTransform: AffineTransform_double_3_3\n"
            "Parameters: 1 0 0 0 1 0 0 0 1 0 0 0\nFixedParameters: 0 0 0\n"
            "#Transform 1\nTransform: AffineTransform_double_3_3\n"
            "Parameters: 1 0 0 0 1 0 0 0 1 1 2 3\nFixedParameters: 0 0 0\n"
        )
        with self.assertRaisesRegex(ValueError, "single ITK affine"):
            ls.itk_affine_ras(multi)

        # Reject unsupported transform class.
        euler = self.root / "euler.txt"
        euler.write_text(
            "#Insight Transform File V1.0\n#Transform 0\nTransform: Euler3DTransform_double_3_3\n"
            "Parameters: 1 0 0 0 1 0 0 0 1 0 0 0\nFixedParameters: 0 0 0\n"
        )
        with self.assertRaisesRegex(ValueError, "Unsupported ITK transform class"):
            ls.itk_affine_ras(euler)

        # Reject wrong FixedParameters length.
        bad_fixed = self.root / "bad_fixed.txt"
        bad_fixed.write_text(
            "#Insight Transform File V1.0\n#Transform 0\nTransform: AffineTransform_double_3_3\n"
            "Parameters: 1 0 0 0 1 0 0 0 1 0 0 0\nFixedParameters: 0 0\n"
        )
        with self.assertRaisesRegex(ValueError, "FixedParameters"):
            ls.itk_affine_ras(bad_fixed)

        # Reject singular affine matrix.
        singular = self.root / "singular.txt"
        singular.write_text(
            "#Insight Transform File V1.0\n#Transform 0\nTransform: AffineTransform_double_3_3\n"
            "Parameters: 1 0 0 0 0 0 0 0 1 0 0 0\nFixedParameters: 0 0 0\n"
        )
        with self.assertRaisesRegex(ValueError, "Singular"):
            ls.itk_affine_ras(singular)

    def test_ribbon_integrity_qc_subcortical_undercutting_and_gifti_validation(self):
        mask = np.zeros((20, 20, 20), np.uint8)
        mask[5:15, 5:15, 5:8] = 1  # z in {5, 6, 7}
        affine = np.eye(4)
        # v0: normal cortical lesion (white z=6, pial z=10 -> 2/5 fractions hit at z=6, 7; thickness=4.0 mm)
        # v1: collapsed ribbon inside lesion (white z=6, pial z=6.2 -> thickness=0.2 mm < 0.5 mm)
        # v2: cavity-bridging ribbon inside lesion (white z=6, pial z=14 -> thickness=8.0 mm > 6.0 mm)
        # v3: subcortical undercutting (white z=9, pial z=11 -> ribbon_mask=0, inward 3.0mm lands at z=6 -> mask=1!)
        # v4: subcortical undercutting at 1.5 mm (white z=8.5, pial z=10.5 -> ribbon_mask=0, inward 1.5mm -> z=7 -> mask=1!)
        # v5: collapsed vertex FAR from lesion (white z=18, pial z=18 -> thickness=0.0, MUST NOT be counted!)
        white = np.array([
            [10.0, 10.0, 6.0],
            [10.0, 10.0, 6.0],
            [10.0, 10.0, 6.0],
            [10.0, 10.0, 9.0],
            [10.0, 10.0, 8.5],
            [10.0, 10.0, 18.0],
        ], float)
        pial = np.array([
            [10.0, 10.0, 10.0],
            [10.0, 10.0, 6.2],
            [10.0, 10.0, 14.0],
            [10.0, 10.0, 11.0],
            [10.0, 10.0, 10.5],
            [10.0, 10.0, 18.0],
        ], float)
        details = ls.project_lesion_to_surface(mask, affine, white, pial, return_details=True)
        np.testing.assert_array_equal(details["mask"], [1, 1, 1, 0, 0, 0])
        np.testing.assert_allclose(details["fraction"], [0.4, 1.0, 0.2, 0.0, 0.0, 0.0], atol=1e-6)
        self.assertEqual(details["ribbon_collapsed_vertices"], 1)
        self.assertEqual(details["ribbon_bridging_vertices"], 1)
        self.assertEqual(details["subcortical_undercutting_vertices"], 2)

        # End-to-end project() writes binary mask + companion depth-fraction GIFTI with QC metadata.
        region = (slice(0, 10), slice(10, 16), slice(9, 17))
        self.nnunet_outputs(region=region)
        anat = self.deriv / "fmriprep/sub-X/ses-01/anat"
        anat.mkdir(parents=True)
        faces = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
        # Left hemi: v0 collapsed in lesion, v1 bridging in lesion, v2 undercut (2 mm above lesion z=6.5), v3 normal outside.
        # Note self.shape=(20,24,22), centered origin=(-9.5, -11.5, -10.5) so z slice 9..16 -> RAS z in [-1.5..+5.5].
        l_white = np.array([[-5.0, 0.0, 0.0], [-5.0, 2.0, 0.0], [-5.0, 2.0, 7.0], [-5.0, -9.0, -9.0]], np.float32)
        l_pial = np.array([[-5.0, 0.0, 0.2], [-5.0, 2.0, 8.0], [-5.0, 2.0, 9.0], [-5.0, -9.0, -7.0]], np.float32)
        r_white = np.array([[5.0, 0.0, 0.0], [5.0, 2.0, 0.0], [5.0, 2.0, 3.0], [5.0, -9.0, -9.0]], np.float32)
        r_pial = r_white + np.float32([0.0, 0.0, 1.5])
        for h, w_arr, p_arr in (("L", l_white, l_pial), ("R", r_white, r_pial)):
            for kind, coords in (("white", w_arr), ("pial", p_arr)):
                img = nib.gifti.GiftiImage(darrays=[
                    nib.gifti.GiftiDataArray(coords, "NIFTI_INTENT_POINTSET"),
                    nib.gifti.GiftiDataArray(faces, "NIFTI_INTENT_TRIANGLE"),
                ])
                nib.save(img, anat / f"sub-X_ses-01_hemi-{h}_{kind}.surf.gii")
        with patch("sys.stdout"):
            counts = ls.project("X", self.deriv)
        self.assertEqual(counts, {"L": 2, "R": 0})
        gii_l = nib.load(ls.surface_path(self.deriv, "X", "L"))
        meta_l = ls._gifti_meta(gii_l)
        self.assertEqual(meta_l["RibbonCollapsedVertices"], "1")
        self.assertEqual(meta_l["RibbonBridgingVertices"], "1")
        self.assertEqual(meta_l["SubcorticalUndercuttingVertices"], "1")
        frac_path = ls.surface_fraction_path(self.deriv, "X", "L")
        self.assertTrue(frac_path.is_file())
        frac_gii = nib.load(frac_path)
        self.assertEqual(frac_gii.darrays[0].data.dtype, np.float32)
        self.assertEqual(ls._gifti_meta(frac_gii)["RibbonCollapsedVertices"], "1")
        self.assertTrue(np.all((frac_gii.darrays[0].data >= 0.0) & (frac_gii.darrays[0].data <= 1.0)))
        self.assertAlmostEqual(float(frac_gii.darrays[0].data[0]), 1.0, places=5)
        self.assertGreater(float(frac_gii.darrays[0].data[1]), 0.0)
        self.assertLess(float(frac_gii.darrays[0].data[1]), 1.0)
        self.assertAlmostEqual(float(frac_gii.darrays[0].data[2]), 0.0, places=5)

        # Reject surface GIFTI with non-identity coordsys.xform or missing POINTSET intent.
        bad_xform = anat / "sub-X_ses-01_hemi-L_white.surf.gii"
        cs = nib.gifti.GiftiCoordSystem(dataspace=3, xformspace=3, xform=np.diag([1.0, 1.0, 1.0, 1.0]) + np.array(
            [[0, 0, 0, 5.0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        ))
        nib.save(
            nib.gifti.GiftiImage(darrays=[
                nib.gifti.GiftiDataArray(l_white, "NIFTI_INTENT_POINTSET", coordsys=cs),
                nib.gifti.GiftiDataArray(faces, "NIFTI_INTENT_TRIANGLE"),
            ]),
            bad_xform,
        )
        with self.assertRaisesRegex(ValueError, "non-identity"):
            ls.project("X", self.deriv)

        nib.save(
            nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(faces, "NIFTI_INTENT_TRIANGLE")]),
            bad_xform,
        )
        with self.assertRaisesRegex(ValueError, "NIFTI_INTENT_POINTSET"):
            ls.project("X", self.deriv)

    def test_orig_to_t1w_transform_sha256_staleness_rejected(self):
        region = (slice(0, 10), slice(10, 16), slice(9, 17))
        self.nnunet_outputs(region=region)
        self.write_surfaces()
        xfm = self.deriv / "fmriprep/sub-X/ses-01/anat/sub-X_ses-01_from-orig_to-T1w_mode-image_xfm.txt"
        xfm_v1 = ("#Insight Transform File V1.0\n#Transform 0\nTransform: AffineTransform_double_3_3\n"
                  "Parameters: 1 0 0 0 1 0 0 0 1 0 0 0\nFixedParameters: 0 0 0\n")
        xfm.write_text(xfm_v1)
        with patch("sys.stdout"):
            ls.project("X", self.deriv)
        gii = nib.load(ls.surface_path(self.deriv, "X", "L"))
        self.assertEqual(ls._gifti_meta(gii)["OrigToT1wTransformSHA256"], ls.sha256(xfm))
        # Fresh transform passes.
        ls.active_surface_lesion_mask(self.deriv, "X", "L")
        # Modified transform must fail closed.
        xfm.write_text("#Insight Transform File V1.0\n#Transform 0\nTransform: AffineTransform_double_3_3\n"
                       "Parameters: 1 0 0 0 1 0 0 0 1 1 0 0\nFixedParameters: 0 0 0\n")
        with self.assertRaisesRegex(ValueError, "orig->T1w transform changed"):
            ls.active_surface_lesion_mask(self.deriv, "X", "L")
        # Missing transform must also fail closed.
        xfm.unlink()
        with self.assertRaisesRegex(ValueError, "Missing orig->T1w transform"):
            ls.active_surface_lesion_mask(self.deriv, "X", "L")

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
        self.assertIn("restricted to a SynthStrip brain mask", page)
        # The fixture's brain mask is centred on x = 0, so move the split to tell the two rules apart.
        metrics = ls.metrics_path(self.deriv, "X", "nnunet")
        metrics.write_text(json.dumps({**json.loads(metrics.read_text()), "hemisphere_x_mid_mm": 6.24}))
        with patch.object(make_report, "DERIV", self.deriv):
            page = "".join(make_report.lesion_section("X", self.deriv))
        self.assertIn("<th>left, x &lt; 6.2 mm (cm³)</th><th>right, x ≥ 6.2 mm (cm³)</th>", page)
        self.assertIn("centre of the brain mask", page)
        self.lesion_mask("reviewed")
        with patch.object(make_report, "DERIV", self.deriv):
            stale = "".join(make_report.lesion_section("X", self.deriv))
            self.assertIn("out of date", stale)
            with patch("sys.stdout"):
                ls.metrics("X", self.deriv)
            reviewed = "".join(make_report.lesion_section("X", self.deriv))
        self.assertIn("Reviewed (human-edited mask)", reviewed)

    def test_report_lesion_wording_without_brain_mask(self):
        mask = self.lesion_mask()
        ls.write_metrics(self.deriv, "X", "nnunet", mask, self.t1w, None, None, None, False)
        with patch.object(make_report, "DERIV", self.deriv):
            page = "".join(make_report.lesion_section("X", self.deriv))
            self.assertNotIn("restricted to a SynthStrip brain mask", page)
            self.assertIn("without a brain mask", page)
            self.assertIn("<th>left, x &lt; 0.0 mm (cm³)</th><th>right, x ≥ 0.0 mm (cm³)</th>", page)
            self.assertIn("scanner x = 0", page)
            # A hand-drawn mask says nothing about how the automated one was made.
            self.lesion_mask("reviewed")
            ls.metrics_path(self.deriv, "X", "nnunet").unlink()
            with patch("sys.stdout"):
                ls.metrics("X", self.deriv)
            page = "".join(make_report.lesion_section("X", self.deriv))
        self.assertNotIn("brain mask.", page)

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
