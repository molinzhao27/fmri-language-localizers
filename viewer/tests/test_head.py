"""Accuracy and rejection gates against known 3-D anatomy, never a participant's MRI."""
from argparse import Namespace
from copy import copy
import json
from pathlib import Path
import shutil
import struct
import tempfile
import time
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import brainsight_cortex as cortex
import brainsight_demo as demo
import brainsight_head as head
import brainsight_plan as plan
import brainsight_surface as bridge


class AnatomicalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.tmp = Path(tmp.name).resolve()
        cls.info = demo.cmd_demo(Namespace(out=cls.tmp))
        cls.truth = cls.info["landmark_truth"]
        cls.canals = cls.info["canal_truth"]
        cls.study = plan.Study("DEMO", cls.tmp)
        cls.cache = cls.tmp / "cache"
        cls.args = Namespace(root=cls.tmp, cache=cls.cache, subject="DEMO", anat_session=None, _study=cls.study)
        start = time.perf_counter()
        cls.load = bridge.cmd_load(cls.args)
        cls.proposals = bridge.cmd_landmarks(cls.args)
        cls.elapsed = time.perf_counter() - start

    def variant(self, t1, brain=None):
        # Every variant computes its own mask, frame, skin, curvature and detection from scratch.
        study = copy(self.study)
        study.t1, study._head = t1, None
        if brain is not None:
            study.brain = brain
        return study

    def check_errors(self, study, truth, canals, nose=2., notch=3., canal=2.5):
        response = study.head.proposals
        self.assertLessEqual(response["frame"]["msp_rms_mm"], 2.)
        for i, entry in enumerate(response["landmarks"]):
            name = entry["name"]
            self.assertEqual(entry["status"], "proposed", entry)
            p = np.array(entry["ras"])
            self.assertLessEqual(np.linalg.norm(p - truth[name]), nose if i < 2 else notch, entry)
            self.assertAlmostEqual(np.linalg.norm(entry["normal"]), 1., places=5)
            self.assertLess(study.head.mesh.tree.query(p)[0], 1e-6)
            if i >= 2:
                entrance = np.array(entry["qc"]["canal_entrance"])
                self.assertLessEqual(np.linalg.norm(entrance - canals[name[0]]), canal, entry)
                self.assertGreaterEqual(entry["qc"]["canal_voxels"], 150)
                self.assertGreaterEqual(entry["qc"]["axis_dot_lr"], .75)
            else:
                self.assertGreaterEqual(entry["qc"]["saddle_depth_mm"], 3.)
        self.assertEqual(response["warnings"], [])

    def test_baseline_accuracy_canonical_rows_and_speed(self):
        self.check_errors(self.study, self.truth, self.canals)
        self.assertLess(self.elapsed, 2., "Cold reconstruction + proposals on the synthetic T1")
        self.assertEqual(self.load["landmark_names"], list(plan.LANDMARKS))
        self.assertEqual([e["name"] for e in self.proposals["landmarks"]], list(plan.LANDMARKS))
        for row in self.proposals["landmarks"]:
            self.assertIs(row["verified"], False)
            self.assertEqual(row["warnings"], [])
            self.assertIsNone(row["reason"])
        start = time.perf_counter()
        self.assertEqual(bridge.cmd_load(self.args), self.load)
        self.assertEqual(bridge.cmd_landmarks(self.args), self.proposals)
        self.assertLess(time.perf_counter() - start, .05)

    def test_mesh_closed_oriented_smooth_and_matches_mask(self):
        env, mesh = self.study.head.envelope, self.study.head.mesh
        v, n, f = mesh.verts, mesh.normals, mesh.faces
        a = f.ravel().astype(np.int64)
        b = f[:, [1, 2, 0]].ravel().astype(np.int64)
        unique, count = np.unique(np.minimum(a, b) * len(v) + np.maximum(a, b), return_counts=True)
        self.assertTrue(np.all(count == 2))
        np.testing.assert_array_equal(np.sort(a * len(v) + b), np.sort(b * len(v) + a))
        self.assertGreater(len(unique), len(v))
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1., atol=1e-5)
        # At the pinna, outward means toward air, which can be toward the head centre.
        field, lo = env.field
        vox = v - demo.OFFSET - lo
        front = ndi.map_coordinates(field, (vox + .75 * n).T, order=1)
        back = ndi.map_coordinates(field, (vox - .75 * n).T, order=1)
        self.assertGreaterEqual(float(np.mean(front < back)), .99)
        p0, p1, p2 = (v[ix].astype(float) for ix in f.T)
        volume = np.einsum("ij,ij->", p0, np.cross(p1, p2)) / 6.
        self.assertLess(abs(volume / env.mask.sum() - 1.), .02)
        boundary = np.argwhere(env.mask & ~ndi.binary_erosion(env.mask))
        distance = cKDTree(boundary).query(v - demo.OFFSET)[0]
        self.assertLessEqual(np.percentile(distance, 95), 1.)
        for h in "LR":
            coords = cortex.hemisphere(self.study, h).verts
            in_skin = ndi.map_coordinates(env.mask.view(np.uint8), (coords - demo.OFFSET).T, order=0)
            self.assertGreaterEqual(in_skin.mean(), .999)

    def test_mesh_binary_and_deterministic_reconstruction(self):
        entry = self.load["skin"]
        path = Path(entry["path"])
        self.assertEqual(path.name, "skin.bin")
        self.assertEqual(plan.sha(path), entry["sha256"])
        raw = path.read_bytes()
        n, k = struct.unpack_from("<II", raw)
        self.assertEqual((n, k), (entry["n_verts"], entry["n_faces"]))
        self.assertEqual(len(raw), 8 + 24 * n + 12 * k)
        for array, dtype, offset in ((self.study.head.mesh.verts, "<f4", 8),
                                     (self.study.head.mesh.normals, "<f4", 8 + 12*n),
                                     (self.study.head.mesh.faces, "<u4", 8 + 24*n)):
            np.testing.assert_array_equal(array.ravel(), np.frombuffer(raw, dtype, array.size, offset))
        other = self.variant(self.study.t1)
        self.assertEqual(raw, bridge._mesh_data(other.head.mesh))
        self.assertEqual(other.head.proposals, self.study.head.proposals)
        duplicate = self.variant(self.study.t1)
        with patch.object(head, "surface_nets", side_effect=AssertionError("cache miss")):
            self.assertEqual(bridge._skin_info(duplicate, path.parents[1]), entry)
        damaged = self.tmp / "damaged"
        damaged_path = damaged / path.parent.name / "skin.bin"
        damaged_path.parent.mkdir(parents=True)
        damaged_path.write_bytes(b"truncated")
        shutil.copyfile(path.with_suffix(".sha256"), damaged_path.with_suffix(".sha256"))
        fixed = bridge._skin_info(other, damaged)
        self.assertEqual(fixed["sha256"], entry["sha256"])
        self.assertEqual(damaged_path.read_bytes(), raw)

        damaged_path.with_suffix(".sha256").write_bytes(b"\xff")
        self.assertEqual(bridge._skin_info(other, damaged), fixed)
        self.assertEqual(damaged_path.with_suffix(".sha256").read_text().strip(), entry["sha256"])

    def test_no_signal_and_detached_ghost(self):
        blank = self.variant(np.zeros_like(self.study.t1))
        result = bridge.cmd_landmarks(Namespace(_study=blank))
        for entry in result["landmarks"]:
            self.assertEqual(entry["status"], "unavailable")
            self.assertIsNone(entry["ras"])
            self.assertFalse(entry["verified"])
            self.assertTrue(entry["reason"])
        ghost = self.study.t1.copy()
        # A bright disconnected object larger than 2% of the main component.
        ghost[10:52, 4:52, 5:50] = 130.
        env = self.variant(ghost).head.envelope
        self.assertFalse(env.mask[20, 20, 20])
        self.assertTrue(np.all(env.mask[self.study.brain]))

    def test_yaw_pitch_roll_and_combination(self):
        center = (np.array(demo.SHAPE) - 1) / 2
        for angles in ((10, 0, 0), (-15, 0, 0), (15, 0, 0), (0, -15, 0), (0, 15, 0),
                       (0, 0, 10), (0, 0, -15), (0, 0, 15), (8, -12, 5)):
            with self.subTest(angles=angles):
                rot = Rotation.from_euler("ZXY", angles, degrees=True).as_matrix()
                def rotate(array, order):
                    return ndi.affine_transform(array, rot.T, offset=center - rot.T @ center, order=order)
                def transform(pts):
                    return {k: rot @ (np.asarray(p) - demo.OFFSET - center) + center + demo.OFFSET
                            for k, p in pts.items()}
                study = self.variant(rotate(self.study.t1, 1), rotate(self.study.brain, 0))
                self.check_errors(study, transform(self.truth), transform(self.canals), nose=3.5, notch=4.)
                study._head = None

    def test_noise_ghosting_and_dark_skull(self):
        t1 = self.study.t1
        rng = np.random.default_rng(2026)
        sigma = .08 * float(np.median(t1[self.study.brain]))
        noisy = np.hypot(t1 + sigma * rng.standard_normal(t1.shape, dtype=np.float32),
                         sigma * rng.standard_normal(t1.shape, dtype=np.float32))
        noisy += .06 * np.roll(t1, 60, axis=1)
        study = self.variant(noisy)
        self.check_errors(study, self.truth, self.canals, nose=3.5, notch=4.)
        self.assertLess(abs(study.head.envelope.mask.sum() / self.study.head.envelope.mask.sum() - 1.), .01)
        self.assertLess(abs(len(study.head.mesh.verts) / len(self.study.head.mesh.verts) - 1.), .05)

    def test_defacing_and_cropped_field_of_view(self):
        t1 = self.study.t1.copy()
        t1[:, int(73-demo.OFFSET[1]):, :int(22-demo.OFFSET[2])] = 0
        result = self.variant(t1).head.proposals
        self.assertTrue(result["qc"]["defaced"])
        for entry in result["landmarks"][:2]:
            self.assertIsNone(entry["ras"])
            self.assertTrue(entry["reason"])
            self.assertEqual(entry["status"], "unavailable")
        for entry in result["landmarks"][2:]:
            self.assertEqual(entry["status"], "proposed")
        clipped = self.study.t1.copy()
        clipped[:, :, :int(-20-demo.OFFSET[2])] = 0
        result = self.variant(clipped).head.proposals
        for entry in result["landmarks"]:
            self.assertEqual(entry["reason"], "fov_clipped")
            self.assertIsNone(entry["ras"])
        one_side = self.study.t1.copy()
        one_side[:35] = 0
        result = self.variant(one_side).head.proposals
        self.assertEqual(result["landmarks"][2]["status"], "unavailable")
        self.assertIsNone(result["landmarks"][2]["ras"])
        self.assertEqual(result["landmarks"][3]["status"], "proposed")

    def test_helix_trap(self):
        t1, brain, _, truth, canals = demo.phantom(ear_y=4.)
        study = self.variant(t1, brain)
        self.check_errors(study, truth, canals, notch=4.)
        for e in study.head.proposals["landmarks"][2:]:
            self.assertLessEqual(abs(e["ras"][0]), 76.)

    def test_landmark_edit_validation_aliases_and_export_confirmation(self):
        rows = self.proposals["landmarks"]
        def check(marks):
            return bridge.cmd_check_landmarks(Namespace(_study=self.study, landmarks=marks))
        empty = check([])
        self.assertTrue(empty["can_export"])
        self.assertTrue(empty["valid"])
        self.assertFalse(empty["complete"])
        partial = check(rows[:1])
        self.assertTrue(partial["valid"])
        self.assertFalse(partial["can_export"])
        self.assertEqual(partial["missing"], list(plan.LANDMARKS[1:]))
        report = check(rows)
        self.assertTrue(report["complete"])
        self.assertFalse(report["can_export"])
        self.assertEqual(report["unverified"], list(plan.LANDMARKS))
        bad = check([*rows, {"name": "front", "ras": [0, 0, 0]}])
        self.assertEqual(bad["unexpected"], ["front"])
        self.assertIn("unexpected=", bad["errors"][0])
        self.assertFalse(check([*rows, rows[0]])["valid"])
        self.assertFalse(check([dict(rows[0], verified="true")])["valid"])
        self.assertFalse(check([dict(rows[0], ras=[0, 0, 0], source="manual")])["valid"])
        swapped = check([dict(rows[2], name=plan.LANDMARKS[3], source="manual")])
        self.assertIn("sides", " ".join(swapped["errors"]))
        aliases = ("NASION", "Tip Of Nose", "left tragus", "Right tragus")
        confirmed = [dict(row, name=alias, verified=True) for alias, row in zip(aliases, rows)]
        verified = check(confirmed)
        self.assertTrue(verified["can_export"])
        self.assertEqual([entry["name"] for entry in verified["landmarks"]], list(plan.LANDMARKS))
        legacy = {entry["name"]: entry["ras"] for entry in rows}
        self.assertFalse(check(legacy)["can_export"])
        # The old Swift dictionary has no operator attestation and must not bypass the gate.
        for payload in (legacy, rows[:2], rows):
            out = self.tmp / "unsafe"
            with self.subTest(count=len(payload)), self.assertRaisesRegex(ValueError, "Unverified|four"):
                plan.export(self.study, [{"not": "read"}], payload, out, False)
            self.assertFalse(out.exists())

    def test_standalone_head_does_not_read_atlas_and_upgrades_in_place(self):
        worker = bridge.Worker()
        common = {"root": str(self.tmp), "subject": "DEMO", "anat_session": "ses-01"}
        args = dict(common, cache=str(self.cache))
        with (patch.object(plan.src, "find_task_maps", side_effect=AssertionError("read task maps")),
              patch.object(head, "surface_nets", side_effect=AssertionError("disk cache miss"))):
            result = worker.run("head", args)
            self.assertTrue(worker.study.anatomy_only)
            self.assertEqual(len(worker.study.inputs), 3)
            self.assertEqual(result["skin"], self.load["skin"])
            self.assertEqual(result["landmarks"], self.proposals["landmarks"])
            self.assertTrue(worker.run("check_landmarks", dict(common, landmarks=result["landmarks"]))["valid"])
        head_before = worker.study.head
        loaded = worker.run("load", args)
        self.assertIs(worker.study.head, head_before)
        self.assertFalse(worker.study.anatomy_only)
        self.assertEqual(loaded, self.load)
        with patch.object(bridge, "_mesh_data", side_effect=AssertionError("unnecessary re-encode")):
            self.assertEqual(worker.run("load", args), loaded)
        mesh = loaded["meshes"]["R"]
        path = Path(mesh["path"])
        path.write_bytes(b"truncated")
        self.assertEqual(worker.run("load", args), loaded)
        self.assertEqual(plan.sha(path), mesh["sha256"])
        self.assertEqual(len(worker.study.inputs), 4)
        self.assertGreater(len(worker.study.maps), 0)

    def test_anatomy_only_without_atlas_or_functional_derivatives(self):
        folder = self.tmp / "only_anatomy"
        anat = folder / "fmriprep/sub-DEMO/ses-01/anat"
        anat.mkdir(parents=True)
        for p in self.study.inputs:
            if "aparcaseg" not in p.name:
                shutil.copyfile(p, anat / p.name)
        worker = bridge.Worker()
        common = {"root": str(folder), "subject": "DEMO", "anat_session": "ses-01"}
        loaded = worker.run("load", dict(common, cache=str(self.tmp / "only_cache")))
        self.assertIsNone(loaded["default_map"])
        self.assertEqual(loaded["tasks"], [])
        self.assertEqual(loaded["meshes"], {})
        self.assertTrue(Path(loaded["skin"]["path"]).is_file())
        result = worker.run("landmarks", common)
        self.assertEqual(result["landmarks"], self.proposals["landmarks"])
        partial = worker.run("check_landmarks", dict(common, landmarks=result["landmarks"][:1]))
        self.assertTrue(partial["valid"])
        self.assertFalse(partial["complete"])
        sl = worker.run("slices", dict(common, ras=result["landmarks"][0]["ras"], out=str(self.tmp / "slices"),
                                       landmarks=result["landmarks"]))
        self.assertFalse(sl["has_overlay"])
        self.assertIsNone(sl["key"])
        json.dumps(result, allow_nan=False)
        # A corrupt optional atlas must not break standalone head review.
        (anat / self.study.inputs[-1].name).write_bytes(b"invalid NIfTI")
        with self.assertRaises(nib.filebasedimages.ImageFileError):
            worker.run("load", dict(common, cache=str(self.cache)))
        self.assertTrue(worker.run("check_landmarks", dict(common, landmarks=partial["landmarks"]))["valid"])

    def test_manual_soft_warnings_propagate_to_export_and_readme(self):
        rows = [dict(r, source="manual", verified=True) for r in self.proposals["landmarks"]]
        # Shift right ear notch slightly along skin so reflected asymmetry > 10 mm while remaining on skin.
        mesh = self.study.head.mesh
        r0 = np.asarray(rows[3]["ras"], dtype=float)
        _, idx = mesh.tree.query(r0 + np.array([0., 12., 0.]))
        rows[3]["ras"] = mesh.verts[idx].tolist()
        checked = bridge.cmd_check_landmarks(Namespace(_study=self.study, landmarks=rows))
        self.assertTrue(checked["valid"])
        self.assertTrue(checked["can_export"])
        self.assertTrue(any("notch_asymmetry" in w for w in checked["warnings"]), checked["warnings"])
        self.assertIn("notch_asymmetry", checked["landmarks"][3]["warnings"])

        # Export must preserve landmark soft warnings in plan.json, return payload, and READ-ME.txt.
        peak = bridge.cmd_pick(Namespace(
            root=str(self.tmp), subject="DEMO", anat_session="ses-01", map=plan.DEFAULT_MAP,
            ras=None, peak_in_region="L-precentral", hemisphere=None, vertex=None,
            threshold=3.1, size=1, spacing=10., angle=0., _study=self.study,
        ))
        req = {
            "targets": [{k: peak[k] for k in ("key", "ras", "region", "threshold", "map_hash", "hemisphere", "vertex")}],
            "landmarks": rows,
        }
        out = self.tmp / "soft_warning_export"
        result = bridge.cmd_export(Namespace(
            root=str(self.tmp), subject="DEMO", anat_session="ses-01",
            request=req, out=out, images_only=True,
        ))
        saved = json.loads((Path(result["folder"]) / "plan.json").read_text())
        readme = (Path(result["folder"]) / "READ-ME.txt").read_text()
        self.assertTrue(any("notch_asymmetry" in w for w in result["warnings"]))
        self.assertTrue(any("notch_asymmetry" in w for w in saved["warnings"]))
        self.assertIn("notch_asymmetry", saved["landmarks"][3]["warnings"])
        self.assertIn("notch_asymmetry", readme)

        # Manual midline point 8 mm off-midline AND posterior must still trigger hard not_anterior.
        f = self.study.head.frame
        rear_query = f.origin + 8. * f.x - 90. * f.y
        _, rear_idx = mesh.tree.query(rear_query)
        bad_post = dict(rows[0], ras=mesh.verts[rear_idx].tolist())
        post_check = bridge.cmd_check_landmarks(Namespace(_study=self.study, landmarks=[bad_post]))
        self.assertFalse(post_check["valid"])
        self.assertTrue(any("not_anterior" in e for e in post_check["errors"]), post_check["errors"])

        # Missing landmark name in slices arg raises ValueError, not KeyError.
        with self.assertRaisesRegex(ValueError, "name"):
            bridge._parse_landmarks_arg([{"ras": [0., 0., 0.]}])
