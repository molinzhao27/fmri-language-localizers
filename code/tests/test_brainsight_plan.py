"""Run from project root with PYTHONPATH=code python -m unittest discover -s code/tests -p test_brainsight_plan.py."""

import json
import tempfile
import unittest
import zipfile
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
        bp.check_landmarks(s, marks)
        marks[bp.LANDMARKS[2]] = [28, 0, 0]
        with self.assertRaisesRegex(ValueError, "sides"):
            bp.check_landmarks(s, marks)
        saved = self.root / "prior.json"
        saved.write_text(json.dumps({"subject": "X", "t1_sha256": "wrong", "landmarks": []}))
        with self.assertRaisesRegex(ValueError, "different"):
            bp.restore(s, saved)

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
