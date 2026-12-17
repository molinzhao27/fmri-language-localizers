"""Run from project root with PYTHONPATH=engine .venv/bin/python -m unittest discover -s tests -p test_brainsight_plan.py."""

import json
import tempfile
import unittest
import zipfile
from unittest.mock import patch
from pathlib import Path

import brainsight_plan as bp
import nibabel as nib
import numpy as np
from brainsight_picker import VIEWS, from_pixel, view_box


class PlanningTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        anat = self.root / "fmriprep/sub-X/ses-01/anat"
        func = self.root / "firstlevel/sub-X"
        anat.mkdir(parents=True)
        func.mkdir(parents=True)
        self.aff = np.eye(4)
        self.aff[:3, 3] = [-30.4, -32.0, -31.0]
        shape = (64, 64, 64)
        x, y, z = np.indices(shape)
        brain = (x - 32) ** 2 + (y - 32) ** 2 + (z - 32) ** 2 < 25**2
        labels = np.zeros(shape, dtype=np.int16)
        labels[10:14, 26:38, 26:38] = 1024
        labels[51:55, 26:38, 26:38] = 2024
        for suffix, data in [
            ("preproc_T1w", brain * 200.0),
            ("brain_mask", brain.astype("uint8")),
            ("aparcaseg_dseg", labels),
        ]:
            image = nib.Nifti1Image(data, self.aff)
            image.header.set_xyzt_units("mm")
            image.set_qform(self.aff, 1)
            image.set_sform(self.aff, 1)
            path = anat / f"sub-X_ses-01_desc-{suffix}.nii.gz"
            nib.save(image, path)
        self.meta = anat / "sub-X_ses-01_desc-preproc_T1w.json"
        self.meta.write_text('{"SkullStripped":false}')
        self.path = func / "sub-X_task-production_contrast-sprod_gt_evsem_stat-z.nii.gz"
        data = brain[::2, ::2, ::2].astype("float32")
        data[5:7, 14:18, 14:18] = 4
        data[6, 16, 16] = 7
        self.zdata = data
        self.zaff = self.aff @ np.diag([2, 2, 2, 1])
        nib.save(nib.Nifti1Image(data, self.zaff), self.path)
        nib.save(
            nib.Nifti1Image(data * 0.5, self.zaff),
            func / self.path.name.replace("_stat", "_ses-02_run-01_stat"),
        )

    def study(self):
        s = bp.Study("X", self.root)
        s.select(bp.DEFAULT_MAP)
        return s

    def test_peak_ras_survives_storage_orientation(self):
        # Use integral origins so every flipped NIfTI sform is exactly representable.
        images = {}
        for path in self.root.rglob("*.nii.gz"):
            source = nib.load(path)
            affine = source.affine.copy()
            affine[0, 3] = -30
            images[path] = nib.Nifti1Image(np.asarray(source.dataobj), affine, source.header)
        for codes in ("RAS", "LAS", "LPS", "PIR"):
            with self.subTest(orientation=codes):
                transform = nib.orientations.ornt_transform(
                    nib.orientations.axcodes2ornt(tuple("RAS")), nib.orientations.axcodes2ornt(tuple(codes)))
                for path, original in images.items():
                    image = original.as_reoriented(transform)
                    image.set_sform(image.affine, 1)
                    image.set_qform(image.affine, 1)
                    self.assertEqual(nib.aff2axcodes(image.affine), tuple(codes))
                    nib.save(image, path)
                study = self.study()
                peak = study.peak("L-precentral", 3.1)
                self.assertEqual(study.ras(peak), [-18., 0., 1.])
                self.assertEqual(study.z[tuple(peak)], 7.)

    def test_export_roundtrip(self):
        s = self.study()
        item = s.draft("L-precentral", 3.1)
        self.assertEqual(s.voxel(item["ras"]), (12, 32, 32))
        self.assertAlmostEqual(item["z"], 7.0, places=4)
        self.assertAlmostEqual(next(iter(item["run_z"].values())), 3.5, places=4)
        axes = np.array(item["axes"])
        np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-6)
        self.assertAlmostEqual(np.linalg.det(axes), 1.0)
        pts = list(bp.grid_points(item))
        self.assertEqual(len(pts), 9)
        np.testing.assert_allclose(pts[4][2], item["ras"])
        self.assertAlmostEqual(np.linalg.norm(pts[4][2] - pts[5][2]), 10.0)
        out = bp.export(s, [item], {}, self.root / "out", False)
        with zipfile.ZipFile(self.root / "out.zip") as archive:
            self.assertIsNone(archive.testzip())
            self.assertEqual(archive.read("out/plan.json"), (out / "plan.json").read_bytes())
        plan = json.loads((out / "plan.json").read_text())
        self.assertEqual(len(plan["images"]), 4)
        for name, digest in plan["images"].items():
            self.assertEqual(digest, bp.sha(out / name))
            image = nib.load(out / name)
            self.assertTrue(bp.same_grid(s.ref, image))
            self.assertEqual(image.header["qform_code"], 1)
            self.assertEqual(image.header["sform_code"], 1)
        self.assertTrue(next(out.glob("grid*.png")).is_file())
        with self.assertRaises(ValueError):
            bp.export(s, [item], {}, out, False)

    def test_refuses_unsafe_inputs(self):
        s = self.study()
        with self.assertRaisesRegex(ValueError, "No component"):
            s.draft("R-precentral", 3.1)
        with self.assertRaisesRegex(ValueError, "parcel"):
            s.draft("R-precentral", 3.1, [12, 32, 32])
        with self.assertRaisesRegex(ValueError, "four"):
            bp.check_landmarks(s, {"Nasion": [0, 0, 0]})
        with self.assertRaisesRegex(ValueError, "outside"):
            s.voxel([999, 0, 0])
        self.meta.write_text('{"SkullStripped":true}')
        with self.assertRaisesRegex(ValueError, "full-head"):
            self.study()

    def test_shifted_or_template_map(self):
        affine = self.zaff.copy()
        affine[0, 3] += 40
        img = nib.Nifti1Image(self.zdata, affine)
        nib.save(img, self.path)
        with self.assertRaisesRegex(ValueError, "inside T1"):
            self.study()
        img.set_qform(self.zaff, 1)
        nib.save(img, self.path)
        with self.assertRaisesRegex(ValueError, "conflict"):
            self.study()
        img.set_sform(affine, 4)
        nib.save(img, self.path)
        with self.assertRaisesRegex(ValueError, "template space"):
            self.study()

    def test_anatomy_bound_landmarks(self):
        s = self.study()
        marks = dict(zip(bp.LANDMARKS, [[0, 26, 4], [0, 29, -3], [-28, 1, 2], [28, 1, 2]]))
        # These coordinates passed ordering alone, but the fixture has no skin.
        with self.assertRaisesRegex(ValueError, "insufficient_scalp"):
            bp.check_landmarks(s, marks)
        saved = self.root / "prior.json"
        saved.write_text(json.dumps({"subject": "X", "t1_sha256": "wrong", "landmarks": []}))
        with self.assertRaisesRegex(ValueError, "different"):
            bp.restore(s, saved)

    def test_all_publication_failures_clean_the_private_draft(self):
        s = self.study()
        item = s.draft("L-precentral", 3.1, size=1)
        for name in ("brainsight_plan._write", "brainsight_v17.build", "brainsight_plan.write_checksums",
                     "brainsight_plan.package"):
            out = self.root / name
            def fail(*args):
                if name.endswith("package"):
                    out.with_name(out.name + ".zip").write_bytes(b"partial")
                raise RuntimeError("interrupted")
            with self.subTest(step=name), patch(name, side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    bp.export(s, [item], [], out, native=name.endswith("build"))
                self.assertFalse(out.exists())
                self.assertFalse(out.with_name(out.name + ".zip").exists())
        old = self.root / "old.zip"
        old.write_bytes(b"private existing archive")
        with self.assertRaisesRegex(ValueError, "already exists"):
            bp.export(s, [item], [], self.root / "old", False)
        self.assertEqual(old.read_bytes(), b"private existing archive")

    def test_export_rehashes_sources_after_selection(self):
        s = self.study()
        item = s.draft("L-precentral", 3.1, size=1)
        self.meta.write_text('{"SkullStripped":false,"changed":true}')
        with self.assertRaisesRegex(ValueError, "Source files changed"):
            bp.export(s, [item], [], self.root / "stale", False)
        self.assertFalse((self.root / "stale").exists())

    def test_oblique_nonunit_grid_preserves_scanner_world_coordinates(self):
        from scipy.spatial.transform import Rotation
        import brainsight_v17 as v17
        # Apply the same scanner transform to all images. Preserve physical left/right order.
        change = np.eye(4)
        change[:3, :3] = Rotation.from_euler("z", 12, degrees=True).as_matrix() @ np.diag([1.2, .95, 1.1])
        change[:3, 3] = [7.2, -4.3, 8.]
        reference = nib.affines.apply_affine(change @ self.aff, [12, 32, 32])
        for path in self.root.rglob("*.nii.gz"):
            old = nib.load(path)
            data = np.asarray(old.dataobj).copy()
            affine = change @ old.affine
            image = nib.Nifti1Image(data, affine)
            image.header.set_xyzt_units("mm")
            image.set_qform(affine, 1)
            image.set_sform(affine, 1)
            nib.save(image, path)
        s = self.study()
        self.assertTrue(s.resampled)
        # The resampled box includes corners outside the acquired oblique FOV.
        padded = s.ras([0, 0, 20])
        self.assertLess(s.source_margin_mm(padded), 0.)
        with self.assertRaisesRegex(ValueError, "outside the source T1"):
            s.voxel(padded)
        near = nib.affines.apply_affine(s.source_affine, [5., 30., 30.])
        self.assertAlmostEqual(s.source_margin_mm(near), 6., places=4)
        np.testing.assert_array_equal(s.ref.affine[:3, :3], np.eye(3))
        self.assertEqual(set(np.unique(s.labels)), {0, 1024, 2024})
        item = s.draft("L-precentral", 3.1, size=1)
        self.assertLess(np.linalg.norm(reference - item["ras"]), 1.)
        out = bp.export(s, [item], [], self.root / "oblique", False)
        proj = v17._load_plan(out)
        np.testing.assert_allclose(proj.targets["DRAFT_01_L-precentral"], item["ras"])
        raw = json.loads((out / "plan.json").read_text())
        self.assertTrue(raw["resampled"])
        np.testing.assert_allclose(raw["source_affine"], change @ self.aff, atol=1e-5)

    def test_pixel_orientation(self):
        shape = (192, 256, 256)
        point = [53, 121, 91]
        for view in VIEWS:
            _, x, y, *_ = view
            for zoom in (1, 2, 3):
                box = view_box(shape, point, view, 470, 512, zoom)
                a, b, w, h = box
                u = a + (point[x] + 0.5) * w / shape[x]
                v = b + (shape[y] - point[y] - 0.5) * h / shape[y]
                self.assertEqual(from_pixel(shape, point, view, box, u, v), point)
                self.assertGreater(from_pixel(shape, point, view, box, u + 10, v)[x], point[x])
                self.assertGreater(from_pixel(shape, point, view, box, u, v - 10)[y], point[y])
