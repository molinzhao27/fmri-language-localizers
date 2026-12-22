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
import brainsight_skin as skin
import brainsight_surface as bridge
import brainsight_v20 as v20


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

    def weak_nose(self, front=144):
        # A 7%-signal rounded tip reaches y=128, well beyond the 15% mask's crop.
        x, y, z = np.ogrid[-48:48, -50:front + 1, -80:64]
        brain = (x / 26.)**2 + (y / 38.)**2 + (z / 32.)**2 <= 1.
        scalp = (x / 37.)**2 + ((y - 23.) / 69.)**2 + (z / 56.)**2 <= 1.
        nose = (x / 11.)**2 + ((y - 98.) / 30.)**2 + ((z + 28.) / 12.)**2 <= 1.
        signal = np.interp(y, [95, 114, 124], [65, 22, 7])
        t1 = np.where(nose, signal, np.where(scalp, 70., .2)).astype(np.float32)
        t1[brain] = 100.
        study = self.variant(t1, brain)
        affine = np.eye(4)
        affine[:3, 3] = [-48., -50., -80.]
        study.ref = nib.Nifti1Image(t1, affine)
        study.inv_affine = np.linalg.inv(affine)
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
        self.assertEqual(entry["detector_version"], "1.1")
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

    def test_weak_tip_recovery_preserves_superior_scalp_before_pca_pitch(self):
        study = self.weak_nose()
        h = study.head
        original = skin.surface_nets(h.envelope, study.ref.affine)
        tip = np.array([0., 128., -28.])
        self.assertGreater(original.tree.query(tip)[0], 8.)
        self.assertLess(h.mesh.tree.query(tip)[0], .75)
        superior = (original.verts - h.frame.origin) @ h.frame.z > 35.
        self.assertGreater(superior.sum(), 1000)
        distance, indices = h.mesh.tree.query(original.verts[superior])
        self.assertLess(distance.max(), 1e-3)
        np.testing.assert_array_equal(h.mesh.normals[indices], original.normals[superior])
        # A detector-only pitch would move the tip outside the nasal weight window.
        pitched = copy(h.frame)
        pitched.y, pitched.z = Rotation.from_euler("x", 28., degrees=True).as_matrix()[1:]
        same = skin.surface_nets(h.envelope, study.ref.affine, study.t1, pitched)
        np.testing.assert_array_equal(same.verts, h.mesh.verts)

    def test_legacy_skin_cache_is_not_reused_for_a_weak_tip(self):
        old = self.weak_nose()
        old.head.mesh = skin.surface_nets(old.head.envelope, old.ref.affine)
        cache = self.tmp / "legacy"
        with patch.object(bridge, "DETECTOR_VERSION", "1.0"):
            legacy = bridge._skin_info(old, cache)
        current = self.weak_nose()
        rebuilt = bridge._skin_info(current, cache)
        self.assertNotEqual(legacy["path"], rebuilt["path"])
        self.assertNotEqual(legacy["sha256"], rebuilt["sha256"])
        self.assertLess(current.head.mesh.tree.query([0., 128., -28.])[0], .75)

    def test_defaced_head_with_detached_signal_does_not_gain_a_tip(self):
        study = self.weak_nose()
        study.t1[:, 150:] = .2  # Remove everything at y >= 100 mm.
        study.t1[44:52, 170:180, 48:56] = 7.  # A detached object in the adaptive window.
        original = skin.surface_nets(study.head.envelope, study.ref.affine)
        np.testing.assert_array_equal(study.head.mesh.verts, original.verts)
        self.assertLess(study.head.mesh.verts[:, 1].max(), 101.)

    def test_small_mask_without_a_symmetry_fit_still_has_a_skin(self):
        t1 = np.zeros((32, 32, 32), np.float32)
        t1[4:-4, 4:-4, 4:-4] = 100.
        brain = np.zeros_like(t1, bool)
        brain[15:18, 15:18, 15:18] = True
        study = self.variant(t1, brain)
        study.ref = nib.Nifti1Image(t1, np.eye(4))
        study.inv_affine = np.eye(4)
        original = skin.surface_nets(study.head.envelope, study.ref.affine)
        np.testing.assert_array_equal(study.head.mesh.verts, original.verts)
        report = head.validate_landmarks(study, {"Nose tip": [16., 27., 16.]})
        self.assertFalse(report["valid"])
        self.assertIn("poor_midline_symmetry", " ".join(report["errors"]))

    def test_surface_nets_keeps_only_outer_shell_and_exports_that_exact_skin(self):
        mask = np.zeros((40, 40, 40), bool)
        mask[4:-4, 4:-4, 4:-4] = True
        solid = skin.surface_nets(skin.Envelope(mask, 1., 0., True, ()), np.eye(4))
        mask[15:24, 15:24, 15:24] = False
        shell = skin.surface_nets(skin.Envelope(mask, 1., 0., True, ()), np.eye(4))
        for key in ("verts", "faces", "normals"):
            np.testing.assert_array_equal(getattr(shell, key), getattr(solid, key))

        study = self.weak_nose()
        with patch.object(cortex, "_native_hemispheres", return_value={}):
            meshes, _, _ = cortex.export_reconstructions(study)
        self.assertEqual([m.name for m in meshes], ["Skin"])
        mesh = meshes[0]
        world = v20._image_world(study.ref)
        mesh.metadata(world)  # Also checks positive volume, topology and winding.
        points, faces, _, _ = v20._mesh_buffers(mesh, world)
        np.testing.assert_array_equal(nib.affines.apply_affine(world, points), study.head.mesh.verts)
        np.testing.assert_array_equal(faces, study.head.mesh.faces)
        np.testing.assert_array_equal(mesh.normals, study.head.mesh.normals)

    def test_weak_signal_and_scan_edge_are_soft_and_never_move_the_pick(self):
        pick = {"name": "Nose tip", "ras": [0., 128., -28.], "source": "manual", "verified": True}
        for margin in (1, 3, 10):
            with self.subTest(margin=margin):
                study = self.weak_nose(front=128 + margin)
                report = bridge.cmd_check_landmarks(Namespace(_study=study, landmarks=[pick]))
                self.assertTrue(report["valid"], report)
                entry = report["landmarks"][0]
                self.assertTrue(entry["verified"])
                self.assertEqual(entry["ras"], pick["ras"])
                self.assertEqual(entry["qc"]["fov_margin_mm"], margin)
                self.assertIn("Nose tip: Weak local T1 signal (peak 7.0%", " ".join(report["warnings"]))
                warnings = entry["warnings"]
                self.assertEqual(len(warnings), 2 if margin < 10 else 1, warnings)
                if margin < 3:
                    self.assertIn("scan edge (1.00 mm", " ".join(warnings))
                    self.assertIn("cropped", " ".join(warnings))
                    self.assertNotIn("fov_clipped", warnings)
                elif margin < 10:
                    self.assertIn("fov_clipped", warnings)

    def test_t1_half_rise_disagreement_warns_without_overriding_confirmation(self):
        # Simulate an overextended Skin with the true tissue edge 4 mm farther inward.
        t1 = self.study.t1.copy()
        t1[:, int(110 - demo.OFFSET[1]):] = .1
        study = self.variant(t1)
        study.head.mesh = self.study.head.mesh
        rows = [dict(r, source="manual", verified=True) for r in self.proposals["landmarks"]]
        report = head.validate_landmarks(study, rows)
        self.assertTrue(report["can_export"], report)
        self.assertEqual([r["ras"] for r in report["landmarks"]], [r["ras"] for r in rows])
        warning, = [w for w in report["warnings"] if "T1 air–skin transition" in w]
        for text in ("Nose tip", "mm from Skin", "orthogonal 2D T1"):
            self.assertIn(text, warning)
        self.assertFalse(any("air–skin" in w for w in head.validate_landmarks(self.study, rows)["warnings"]))

    def test_half_rise_checks_the_triangle_even_when_the_pick_is_close_to_the_edge(self):
        study = self.weak_nose()
        # A flat 10% signal ends halfway between y=124 and y=125. The point is
        # 2 mm out from that edge and lies between the vertices of a Skin triangle.
        study.t1[44:53, 162:175, 48:57] = 10.
        study.t1[44:53, 175:, 48:57] = 0.
        point = [0., 126.5, -28.]
        for offset in (2.5, 3.):
            with self.subTest(offset=offset):
                y = 124.5 + offset
                verts = np.array([[-1., y, -29.], [0., y, -27.], [1., y, -29.]])
                study.head.mesh = skin.Skin(verts, np.tile([0., 1., 0.], (3, 1)), np.array([[0, 1, 2]]))
                report = head.validate_landmarks(study, {"Nose tip": point})
                warnings = report["landmarks"][0]["warnings"]
                if offset == 2.5:
                    self.assertEqual(warnings, [])
                else:
                    self.assertEqual(len(warnings), 1)
                    self.assertIn("2.00 mm from the landmark and 3.00 mm from Skin", warnings[0])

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
        left, right = (np.asarray(r["ras"]) for r in rows[2:])
        delta = left * [-1., 1., 1.] - right  # The phantom is symmetric about RAS x=0.
        advice, = [w for w in checked["warnings"] if "Mirrored ear" in w]
        self.assertIn(f"{np.linalg.norm(delta):.2f} mm total", advice)
        self.assertIn(f"{abs(delta[1]):.2f} mm anterior–posterior (A–P)", advice)
        self.assertIn("notch just above each tragus on 2D T1 slices", advice)
        self.assertIn("Earplugs", advice)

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
        self.assertIn(advice, readme)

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

    def test_swapped_manual_nasion_and_tip_rejected_in_soft_distance_bands(self):
        rows = [dict(r, source="manual", verified=True) for r in self.proposals["landmarks"]]
        mesh, frame = self.study.head.mesh, self.study.head.frame
        tip = np.asarray(rows[1]["ras"], dtype=float)
        rel = mesh.verts - frame.origin
        mid_ant = (np.abs(rel @ frame.x) < 1.5) & ((rel @ frame.y) > 40.) & (((mesh.verts - tip) @ frame.z) > 10.)
        candidates = mesh.verts[mid_ant]
        for target_mm, bounds in ((25., (15., 30.)), (70., (65., 90.))):
            with self.subTest(distance_mm=target_mm):
                dists = np.linalg.norm(candidates - tip, axis=1)
                upper = candidates[int(np.argmin(np.abs(dists - target_mm)))]
                actual = float(np.linalg.norm(upper - tip))
                self.assertGreater(actual, bounds[0])
                self.assertLess(actual, bounds[1])
                # Swapped: Nasion placed inferiorly at Nose tip, Nose tip placed superiorly.
                swapped = list(rows)
                swapped[0] = dict(rows[0], ras=tip.tolist())
                swapped[1] = dict(rows[1], ras=upper.tolist())
                report = head.validate_landmarks(self.study, swapped)
                self.assertFalse(report["valid"], report)
                self.assertFalse(report["can_export"], report)
                self.assertIn("Nasion: nose_orientation", report["errors"])
                self.assertIn("Nose tip: nose_orientation", report["errors"])
                self.assertIn("Nasion: nasion_tip_distance", report["warnings"])
                out = self.tmp / f"swapped_{int(target_mm)}"
                with self.assertRaisesRegex(ValueError, "nose_orientation"):
                    plan.export(self.study, [{"not": "read"}], swapped, out, False)
                self.assertFalse(out.exists())

    def test_unilateral_lesion_symmetry_frame_and_anisotropic_normal_transport(self):
        from types import SimpleNamespace
        # Carve a large unilateral left-hemisphere MCA stroke cavity out of brain_mask so brain-only
        # symmetry fails MAX_MSP_RMS.
        rx, ry, rz = [q.astype(np.float32) + float(o) for q, o in
                      zip(np.ogrid[tuple(slice(d) for d in demo.SHAPE)], demo.OFFSET)]
        cavity_region = (rx < -10.) & (ry > -35.) & (rz > -25.) & self.study.brain
        carved_brain = self.study.brain & ~cavity_region
        raw_frame = head.symmetry_frame(carved_brain, self.study.ref.affine)
        self.assertGreater(raw_frame.rms, head.MAX_MSP_RMS)

        # 1) With study.lesion filling the cavity, symmetry_frame recovers the true midline.
        s_lesion = self.variant(self.study.t1, carved_brain)
        s_lesion.lesion = SimpleNamespace(mask=cavity_region.astype(np.uint8))
        self.assertLessEqual(s_lesion.head.frame.rms, 1.0)
        np.testing.assert_allclose(s_lesion.head.frame.x, [1., 0., 0.], atol=1e-2)
        self.check_errors(s_lesion, self.truth, self.canals)

        # 2) Without a lesion mask, Head.frame falls back to the superior cranial scalp envelope.
        s_scalp = self.variant(self.study.t1, carved_brain)
        s_scalp.lesion = None
        self.assertLess(s_scalp.head.frame.rms, head.MAX_MSP_RMS)
        self.assertGreater(float(s_scalp.head.frame.x @ np.array([1., 0., 0.])), np.cos(np.deg2rad(3.)))
        self.check_errors(s_scalp, self.truth, self.canals, nose=3.5, notch=4.)

        # 3) Anisotropic 2x1x1 mm affine: plane normal must transport via inv(A).T, not A @ x.
        aniso_aff = np.diag([2., 1., 1., 1.])
        aniso_aff[:3, 3] = [-80., -90., -80.]
        ix, iy, iz = np.ogrid[0:81, 0:181, 0:161]
        X = 2. * ix - 80.
        Y = 1. * iy - 90.
        Z = 1. * iz - 80.
        yaw = np.deg2rad(12.)
        u = np.cos(yaw) * X + np.sin(yaw) * Y
        v = -np.sin(yaw) * X + np.cos(yaw) * Y
        aniso_brain = (u / 48.)**2 + (v / 66.)**2 + (Z / 52.)**2 <= 1.
        aniso_frame = head.symmetry_frame(aniso_brain, aniso_aff)
        expected_x = np.array([np.cos(yaw), np.sin(yaw), 0.])
        angle_err = np.rad2deg(np.arccos(np.clip(float(aniso_frame.x @ expected_x), -1., 1.)))
        self.assertLess(angle_err, 2.0, f"Anisotropic normal transport error {angle_err:.2f} deg")
        self.assertLess(aniso_frame.rms, 1.5)

    def test_background_zeroed_adult_occiput_not_falsely_defaced_and_thin_scalp_preserved(self):
        # Extend the phantom posteriorly to y=-115 mm (far past the old 93 mm rear probe)
        # inside a volume reaching y=-140 mm, with background air exact-zero and dark skull voxels.
        shape = (192, 270, 232)
        offset = np.array([-96., -140., -112.])
        rx, ry, rz = [q.astype(np.float32) + float(o) for q, o in
                      zip(np.ogrid[tuple(slice(d) for d in shape)], offset)]
        x = np.abs(rx)
        # Larger adult head reaching y=-115 mm posteriorly (center shifted -11 mm, semi-axis 104 mm).
        cranium = (rx / 72.)**2 + ((ry + 11.) / 104.)**2 + ((rz - 5.) / 88.)**2 <= 1.
        face = (rx / 58.)**2 + ((ry - 20.) / 80.)**2 + ((rz + 40.) / 62.)**2 <= 1.
        hmask = cranium | (face & (rz < 9.))
        hmask |= (rx / 22.)**2 + ((ry - 86.) / 8.)**2 + ((rz - 24.) / 10.)**2 <= 1.
        t = np.clip((12. - rz) / 34., 0., 1.)
        ridge = 86. + 28. * t**1.3
        width = 5. + 9. * t
        hmask |= (x <= width) & (ry >= 60.) & (ry <= ridge - 4. * (x / width)**2) & (rz <= 12.) & (rz >= -22.)
        hmask |= (rx / 12.)**2 + ((ry - 104.) / 10.)**2 + ((rz + 22.) / 7.)**2 <= 1.
        hmask &= ~((x < 9.) & (ry > 85. + 0.22 * (rz - 12.)**2) & (rz > 8.) & (rz < 17.))
        brain_r2 = (rx / 58.)**2 + ((ry + 5.) / 76.)**2 + ((rz - 5.) / 58.)**2
        brain = (brain_r2 <= 1.) & (x >= 1.5)
        t1 = np.zeros(shape, np.float32)
        t1[hmask] = 110.
        # Dark skull voxels in (0, 0.1 * med) on a background-zeroed T1.
        t1[hmask & ~brain & (brain_r2 <= 1.22)] = 10.
        t1[brain] = 200.

        study = self.variant(t1, brain)
        affine = np.eye(4)
        affine[:3, 3] = offset
        study.ref = nib.Nifti1Image(t1, affine)
        study.inv_affine = np.linalg.inv(affine)
        # 1) Rician sigma guard must see background-zeroed air and set sigma_bg == 0.
        self.assertEqual(study.head.envelope.sigma_bg, 0.)
        # 2) Even if sigma_bg were nonzero, dynamic posterior boundary probing must land in rear air
        # (outside y=-115 mm occiput), never falsely flagging "defaced".
        study.head.envelope.sigma_bg = 2.0
        pts, reason, qc = head.facial_points(study.head)
        self.assertIsNone(reason, qc)
        self.assertIsNotNone(pts)
        self.assertGreater(qc["posterior_zero_fraction"], .9)

        # 3) Thin temporal scalp / craniectomy: head_mask must not inflate 6 mm past true skin.
        sx, sy, sz = np.ogrid[-40:41, -40:41, -40:41]
        r2 = sx**2 + sy**2 + sz**2
        thin_brain = r2 <= 25.**2
        thin_scalp = (r2 <= 32.**2) & (sx <= 27.)  # Only 2 mm scalp on the +X side (x=25..27)
        thin_t1 = np.where(thin_brain, 100., np.where(thin_scalp, 70., 0.)).astype(np.float32)
        env = skin.head_mask(thin_t1, thin_brain)
        self.assertTrue(env.full)
        # At center (y=0, z=0), scalp ends at x=+27 (index 67); old ball(3) dilation reached x=+31 (index 71).
        self.assertFalse(env.mask[69, 40, 40])
        self.assertTrue(env.mask[66, 40, 40])

    def test_reflected_surface_nets_winding_and_skin_offset_non_vertex0(self):
        mask = np.zeros((36, 36, 36), bool)
        mask[8:28, 8:28, 8:28] = True
        env = skin.Envelope(mask, 1., 0., True, ())
        reflected = np.diag([-1., 1., 1., 1.])
        reflected[:3, 3] = [18., -18., -18.]
        mesh = skin.surface_nets(env, reflected)
        p0, p1, p2 = (mesh.verts[ix].astype(float) for ix in mesh.faces.T)
        signed_vol = float(np.einsum("ij,ij->", p0, np.cross(p1, p2)) / 6.)
        self.assertGreater(signed_vol, 0.)
        center = mesh.verts.mean(axis=0)
        self.assertGreater(float(np.mean(np.sum((mesh.verts - center) * mesh.normals, axis=1))), 0.9)

        # _skin_offset must find a triangle even when vertex 0 is >8 mm from the query point.
        verts = np.array([[-15., 0., 2.], [1., -1., 2.], [1., 1., 2.]], dtype=np.float32)
        normals = np.tile([0., 0., 1.], (3, 1)).astype(np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        tri_mesh = skin.Skin(verts, normals, faces)
        offset = head._skin_offset(tri_mesh, np.array([0., 0., 0.]), np.array([0., 0., 1.]))
        self.assertIsNotNone(offset)
        self.assertAlmostEqual(float(offset), 2.0, places=6)
