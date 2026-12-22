"""End-to-end tests for brainsight_surface.py, brainsight_pack.py, and brainsight_plan.py extensions."""

import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
from PIL import Image

import brainsight_plan as bp
import brainsight_surface as bs
import brainsight_v20 as v20

REPO_ROOT = Path(__file__).resolve().parents[1]
SURFACE_CLI = REPO_ROOT / "engine" / "brainsight_surface.py"
PACK_CLI = REPO_ROOT / "engine" / "brainsight_pack.py"


def _run_json(script: Path, *args: str) -> dict:
    proc = subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"CLI failed ({proc.returncode}): {proc.stderr}\nstdout: {proc.stdout}")
    return json.loads(proc.stdout)


def _save_rest_shape(path: Path, values: np.ndarray) -> None:
    da = nib.gifti.GiftiDataArray(
        np.asarray(values, dtype=np.float32),
        intent="NIFTI_INTENT_SHAPE",
        datatype="NIFTI_TYPE_FLOAT32",
    )
    nib.save(nib.gifti.GiftiImage(darrays=[da]), str(path))


class SurfaceBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._td.name).resolve()
        cls.demo_root = cls.tmp / "demo_project"
        cls.demo_info = _run_json(SURFACE_CLI, "demo", "--out", str(cls.demo_root))
        cls.deriv = Path(cls.demo_info["derivatives_root"])

        # Add one synthetic rest FC seed pair matching real fsnative vertex count
        gii_l = nib.load(cls.demo_info["surfaces"]["L"])
        gii_r = nib.load(cls.demo_info["surfaces"]["R"])
        n_l = len(gii_l.darrays[0].data)
        n_r = len(gii_r.darrays[0].data)
        rest_dir = cls.deriv / "rest" / "sub-DEMO"
        rest_dir.mkdir(parents=True, exist_ok=True)
        _save_rest_shape(
            rest_dir / "sub-DEMO_seed-55b_L_hemi-L_space-fsnative_desc-fc_stat-r.shape.gii",
            np.linspace(-0.2, 0.85, n_l, dtype=np.float32),
        )
        _save_rest_shape(
            rest_dir / "sub-DEMO_seed-55b_L_hemi-R_space-fsnative_desc-fc_stat-r.shape.gii",
            np.linspace(-0.15, 0.65, n_r, dtype=np.float32),
        )

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def check_capabilities(self, result):
        self.assertEqual(v20.TEMPLATE.name, "MNIICBM152-v20.bsproj")
        self.assertIs(result["has_v20_template"], v20.TEMPLATE.is_file())
        available = v20.TEMPLATE.is_file() and sys.platform == "darwin" and bool(shutil.which("swift"))
        self.assertIs(result["can_build_native"], available)

    def test_native_capabilities_require_template_mac_and_swift(self):
        for template, platform, swift, expected in (
            (True, "darwin", "/usr/bin/swift", True),
            (False, "darwin", "/usr/bin/swift", False),
            (True, "darwin", None, False),
            (True, "linux", "/usr/bin/swift", False),
        ):
            with self.subTest(template=template, platform=platform, swift=swift), \
                    patch.object(bs, "_has_v20_template", return_value=template), \
                    patch.object(sys, "platform", platform), patch.object(shutil, "which", return_value=swift):
                self.assertEqual(bs._capabilities(), {"has_v20_template": template, "can_build_native": expected})

    def test_01_discover_project_and_derivatives_roots(self):
        for root in (self.demo_root, self.deriv):
            out = _run_json(SURFACE_CLI, "discover", "--root", str(root))
            self.assertEqual(Path(out["derivatives_root"]).resolve(), self.deriv.resolve())
            self.check_capabilities(out)
            self.assertEqual(len(out["subjects"]), 1)
            sub = out["subjects"][0]
            self.assertEqual(sub["id"], "DEMO")
            self.assertEqual(sub["anat_session"], "ses-01")
            self.assertTrue(sub["has_surfaces"])
            self.assertEqual(sub["task_count"], 2)
            self.assertEqual(sub["map_count"], 2)
            self.assertEqual(sub["rest_seed_count"], 1)

    def test_02_load_binary_mesh_format_exact(self):
        cache = self.tmp / "cache_load"
        out = _run_json(
            SURFACE_CLI, "load", "--root", str(self.demo_root), "--subject", "DEMO", "--cache", str(cache)
        )
        self.assertEqual(out["subject"], "DEMO")
        self.check_capabilities(out)
        self.assertIs(out["supports_gyrus_alignment"], True)
        self.assertEqual(out["default_map"], "production/sprod_gt_evsem")
        self.assertEqual(len(out["t1_shape"]), 3)
        self.assertEqual(len(out["center_ras"]), 3)
        self.assertIn("1024", out["parcel_names"])
        self.assertEqual(out["parcel_names"]["1024"], "L-precentral")

        task_ids = [t["id"] for t in out["tasks"]]
        self.assertIn("production", task_ids)
        self.assertIn("almsemanticvisual", task_ids)
        self.assertIn("rest", task_ids)
        rest_task = next(t for t in out["tasks"] if t["id"] == "rest")
        self.assertEqual(rest_task["label"], "Rest FC")
        self.assertEqual(rest_task["contrasts"][0]["key"], "rest/55b_L")
        self.assertEqual(rest_task["contrasts"][0]["kind"], "rest")
        self.assertFalse(rest_task["contrasts"][0]["has_volume"])

        for hemi in ("L", "R"):
            info = out["meshes"][hemi]
            path = Path(info["path"])
            self.assertTrue(path.is_file())
            raw = path.read_bytes()
            n_verts, n_faces = struct.unpack_from("<II", raw, 0)
            self.assertEqual(n_verts, info["n_verts"])
            self.assertEqual(n_faces, info["n_faces"])
            expected_bytes = 8 + n_verts * 12 + n_verts * 12 + n_faces * 12 + n_verts * 4 + n_verts * 4
            self.assertEqual(len(raw), expected_bytes)

            off = 8
            verts = np.frombuffer(raw, dtype="<f4", count=n_verts * 3, offset=off).reshape(n_verts, 3)
            off += n_verts * 12
            normals = np.frombuffer(raw, dtype="<f4", count=n_verts * 3, offset=off).reshape(n_verts, 3)
            off += n_verts * 12
            faces = np.frombuffer(raw, dtype="<i4", count=n_faces * 3, offset=off).reshape(n_faces, 3)
            off += n_faces * 12
            sulc = np.frombuffer(raw, dtype="<f4", count=n_verts, offset=off)
            off += n_verts * 4
            aparc = np.frombuffer(raw, dtype="<i4", count=n_verts, offset=off)
            self.assertEqual(off + n_verts * 4, len(raw))

            self.assertTrue(np.isfinite(verts).all())
            # Unit outward normals
            norms = np.linalg.norm(normals, axis=1)
            np.testing.assert_allclose(norms, 1.0, atol=1e-4)
            center = verts.mean(axis=0)
            self.assertGreater(float(np.mean(np.sum((verts - center) * normals, axis=1))), 0.0)
            # Valid triangle indices
            self.assertGreaterEqual(int(faces.min()), 0)
            self.assertLess(int(faces.max()), n_verts)
            # Sulcal shading in [0, 1]
            self.assertGreaterEqual(float(sulc.min()), 0.0)
            self.assertLessEqual(float(sulc.max()), 1.0)
            self.assertGreater(float(sulc.std()), 0.05)
            # Valid hemisphere aparc labels
            lo, hi = (1001, 1035) if hemi == "L" else (2001, 2035)
            nonzero = aparc[aparc != 0]
            self.assertGreater(len(nonzero), n_verts // 2)
            self.assertTrue(np.all((nonzero >= lo) & (nonzero <= hi)))

    def test_03_overlay_task_and_rest_binary_exact(self):
        cache = self.tmp / "cache_ov"
        load_out = _run_json(
            SURFACE_CLI, "load", "--root", str(self.demo_root), "--subject", "DEMO", "--cache", str(cache)
        )
        n_l = load_out["meshes"]["L"]["n_verts"]
        n_r = load_out["meshes"]["R"]["n_verts"]

        # Task overlay
        ov = _run_json(
            SURFACE_CLI,
            "overlay",
            "--root",
            str(self.demo_root),
            "--subject",
            "DEMO",
            "--map",
            "production/sprod_gt_evsem",
            "--cache",
            str(cache),
        )
        self.assertEqual(ov["kind"], "task")
        self.assertEqual(ov["unit"], "z")
        self.assertAlmostEqual(ov["default_threshold"], 3.1)
        self.assertGreater(ov["max"], 4.0)
        raw_l = Path(ov["overlay_L"]).read_bytes()
        raw_r = Path(ov["overlay_R"]).read_bytes()
        self.assertEqual(len(raw_l), n_l * 4)
        self.assertEqual(len(raw_r), n_r * 4)
        arr_l = np.frombuffer(raw_l, dtype="<f4")
        arr_r = np.frombuffer(raw_r, dtype="<f4")
        self.assertTrue(np.isfinite(arr_l).all() and np.isfinite(arr_r).all())
        self.assertAlmostEqual(ov["max"], max(float(arr_l.max()), float(arr_r.max())), places=5)

        # Rest FC overlay
        ov_rest = _run_json(
            SURFACE_CLI,
            "overlay",
            "--root",
            str(self.demo_root),
            "--subject",
            "DEMO",
            "--map",
            "rest/55b_L",
            "--cache",
            str(cache),
        )
        self.assertEqual(ov_rest["kind"], "rest")
        self.assertEqual(ov_rest["unit"], "r")
        self.assertAlmostEqual(ov_rest["default_threshold"], 0.3)
        self.assertEqual(len(Path(ov_rest["overlay_L"]).read_bytes()), n_l * 4)
        self.assertAlmostEqual(ov_rest["max"], 0.85, places=4)

    def test_04_pick_peak_ras_coil_angle_and_rest(self):
        # Peak in L-precentral with angle 0 vs angle 45
        p0 = _run_json(
            SURFACE_CLI,
            "pick",
            "--root",
            str(self.demo_root),
            "--subject",
            "DEMO",
            "--map",
            "production/sprod_gt_evsem",
            "--peak-in-region",
            "L-precentral",
            "--threshold",
            "3.1",
            "--size",
            "3",
            "--spacing",
            "10",
            "--angle",
            "0",
        )
        self.assertEqual(p0["region"], "L-precentral")
        self.assertEqual((p0["angle_mode"], p0["coil_angle"]), ("manual", 0.))
        self.assertTrue(p0["in_roi"])
        self.assertGreater(p0["z"], 5.0)
        self.assertEqual(len(p0["run_z"]), 2)
        self.assertGreater(p0["depth_mm"], 5.0)
        self.assertLess(p0["depth_mm"], 40.0)
        self.assertEqual(len(p0["grid_points"]), 9)

        ax0 = np.array(p0["axes"])
        np.testing.assert_allclose(ax0 @ ax0.T, np.eye(3), atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.det(ax0)), 1.0, places=6)

        p45 = _run_json(
            SURFACE_CLI,
            "pick",
            "--root",
            str(self.demo_root),
            "--subject",
            "DEMO",
            "--map",
            "production/sprod_gt_evsem",
            "--peak-in-region",
            "L-precentral",
            "--threshold",
            "3.1",
            "--size",
            "3",
            "--spacing",
            "10",
            "--angle",
            "45",
        )
        ax45 = np.array(p45["axes"])
        np.testing.assert_allclose(ax45 @ ax45.T, np.eye(3), atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.det(ax45)), 1.0, places=6)
        # Normal unchanged; tangent x rotated by 45 degrees toward y
        np.testing.assert_allclose(ax45[2], ax0[2], atol=1e-6)
        expected_x = np.cos(np.deg2rad(45.0)) * ax0[0] + np.sin(np.deg2rad(45.0)) * ax0[1]
        np.testing.assert_allclose(ax45[0], expected_x, atol=1e-6)

        # Pick by negative RAS coordinates slightly shifted outward (~1.5 mm) -> snaps cleanly into cortex
        shifted = np.array(p0["ras"]) + 1.5 * ax0[2]
        p_ras = _run_json(
            SURFACE_CLI,
            "pick",
            "--root",
            str(self.demo_root),
            "--subject",
            "DEMO",
            "--map",
            "production/sprod_gt_evsem",
            "--ras",
            f"{shifted[0]:.2f}",
            f"{shifted[1]:.2f}",
            f"{shifted[2]:.2f}",
            "--threshold",
            "3.1",
        )
        self.assertNotEqual(p_ras["region"], "custom")
        self.assertLessEqual(float(np.linalg.norm(np.array(p_ras["ras"]) - shifted)), 3.1)

        # The rest pick preserves the seed and never inherits task run statistics.
        p_rest = _run_json(
            SURFACE_CLI,
            "pick",
            "--root",
            str(self.demo_root),
            "--subject",
            "DEMO",
            "--map",
            "rest/55b_L",
            "--ras",
            f"{p0['ras'][0]:.2f}",
            f"{p0['ras'][1]:.2f}",
            f"{p0['ras'][2]:.2f}",
            "--threshold",
            "0.3",
        )
        self.assertIn("rest_r", p_rest)
        self.assertTrue(np.isfinite(p_rest["rest_r"]))
        self.assertEqual(p_rest["key"], "rest/55b_L")
        self.assertEqual(p_rest["z"], p_rest["rest_r"])
        self.assertEqual(p_rest["unit"], "r")
        self.assertEqual(p_rest["run_z"], {})
        self.assertIsNone(p_rest["volume_map"])

    def test_cli_gyrus_pick_and_reviewed_angle_aliases(self):
        p = _run_json(SURFACE_CLI, "pick", "--root", str(self.demo_root), "--subject", "DEMO",
                      "--map", bp.DEFAULT_MAP, "--peak-in-region", "L-precentral", "--size", "1",
                      "--trajectory", "--angle-mode", "gyrus")
        self.assertEqual((p["angle_mode"], p["angle_sign"], p["input_coil_angle"]), ("gyrus", 1, 0.))
        self.assertEqual((p["alignment_method"], p["alignment_status"]), ("mid_normal_tensor_v1", "ok"))
        self.assertEqual((p["trajectory_version"], p["contact_status"]), ("skin_ray_v2", "ok"))
        self.assertEqual(p["alignment_vertex"], p["surface_vertex"])
        self.assertIsNone(p["vertex"])
        angle = p["coil_angle"]
        self.assertEqual(p["gyrus_angle"], angle)
        self.assertGreater(angle, 0.)
        self.assertLess(angle, 360.)
        self.assertEqual(p["grid_points"][0]["local_coil_angle"], angle)
        study = bp.Study("DEMO", self.deriv)
        entry = {k: p[k] for k in ("ras", "key", "map_hash", "hemisphere", "surface_vertex", "region",
                                     "angle_mode", "trajectory")}
        entry["size"] = 1
        for reviewed in ({"angle": 0., "coil_angle": angle}, {"angle": angle}, {"coil_angle": angle},
                         {"expected_coil_angle": angle - 360.}, {"expected_coil_angle": angle + 360. + 1e-5}):
            with self.subTest(reviewed=reviewed):
                draft = bs._draft_target(study, {**entry, **reviewed})
                self.assertEqual(draft["input_coil_angle"], 0.)
                self.assertEqual(draft["coil_angle"], angle)
                self.assertEqual(draft["axes"], p["axes"])
        for bad, reason in (
            ({"expected_coil_angle": angle - 360. + 1.1e-5}, "Stale expected_coil_angle"),
            ({"expected_coil_angle": angle + 180.}, "Stale expected_coil_angle"),
            ({"expected_coil_angle": True}, "Invalid expected_coil_angle"),
            ({"expected_coil_angle": None}, "Invalid expected_coil_angle"),
            ({"surface_vertex": p["surface_vertex"] + 1}, "Surface vertex changed"),
            ({"angle": angle + 1.}, "angle_mode"),
            ({"angle": 0., "coil_angle": angle + 1.}, "angle_mode"),
            ({"angle_mode": "manual", "angle": 0., "coil_angle": angle}, "Conflicting angle"),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, reason):
                bs._draft_target(study, {**entry, **bad})

        # The right demo peak lacks a usable vertex, so its automatic
        # fallback is exactly 0°. Compare across the actual 360° seam.
        fallback = {"key": bp.DEFAULT_MAP, "region": "R-precentral", "trajectory": True, "angle_mode": "gyrus",
                    "size": 1}
        wrapped = bs._draft_target(study, dict(fallback, expected_coil_angle=359.999999))
        self.assertEqual((wrapped["alignment_status"], wrapped["coil_angle"]), ("unavailable", 0.))
        with self.assertRaisesRegex(ValueError, "Stale expected_coil_angle"):
            bs._draft_target(study, dict(fallback, expected_coil_angle=359.99998))

    def test_angle_mode_and_input_types_are_strict_on_pick_and_export(self):
        worker = bs.Worker()
        geometry = {"size": 1, "trajectory": True, "angle_mode": "gyrus"}
        args = dict(geometry, root=str(self.demo_root), subject="DEMO", map=bp.DEFAULT_MAP,
                    peak_in_region="L-precentral")
        target = dict(geometry, key=bp.DEFAULT_MAP, region="L-precentral")
        study = bp.Study("DEMO", self.deriv)
        cases = [({"angle_mode": v}, "angle_mode") for v in (None, False, 1, {}, [], "", "Gyrus", "auto")]
        cases.extend(({"angle": v}, "Invalid grid angle") for v in (None, False, "0", [], float("inf")))
        cases.extend([({"trajectory": False}, "requires trajectory"), ({"angle": -1.}, "angle_mode")])
        for change, message in cases:
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, message):
                    worker.run("pick", {**args, **change})
                with self.assertRaisesRegex(ValueError, message):
                    bs._draft_target(study, {**target, **change})
        # Explicit zero remains a manual angle even with a usable advisory fit.
        zero = worker.run("pick", dict(args, angle_mode="manual", angle=0.))
        self.assertEqual((zero["angle_mode"], zero["coil_angle"]), ("manual", 0.))
        self.assertEqual(zero["alignment_status"], "ok")
        self.assertNotEqual(zero["gyrus_angle"], zero["coil_angle"])
        np.testing.assert_allclose(zero["axes"], bp.trajectory_axes(zero["axes"][2]), atol=1e-12)

    def test_05_landmarks_proposal_and_fallback(self):
        lm = _run_json(SURFACE_CLI, "landmarks", "--root", str(self.demo_root), "--subject", "DEMO")
        self.assertEqual(len(lm["landmarks"]), 4)
        marks = {entry["name"]: entry["ras"] for entry in lm["landmarks"]}
        self.assertEqual(set(marks.keys()), set(bp.LANDMARKS))
        study = bp.Study("DEMO", self.deriv)
        bp.check_landmarks(study, marks)

        for row in lm["landmarks"]:
            self.assertIs(row["verified"], False)
            self.assertEqual(row["status"], "proposed")
            self.assertIsNone(row["reason"])
        # A brain-only sphere has four explicitly unavailable results, never guessed points.
        sphere_root = self.tmp / "sphere_only"
        anat = sphere_root / "derivatives" / "fmriprep" / "sub-SPH" / "ses-01" / "anat"
        func = sphere_root / "derivatives" / "firstlevel" / "sub-SPH"
        anat.mkdir(parents=True)
        func.mkdir(parents=True)
        aff = np.eye(4)
        aff[:3, 3] = [-32.0, -32.0, -32.0]
        x, y, z = np.indices((64, 64, 64))
        brain = (x - 32) ** 2 + (y - 32) ** 2 + (z - 32) ** 2 < 24 ** 2
        labels = np.zeros((64, 64, 64), dtype=np.int16)
        labels[10:14, 26:38, 26:38] = 1024
        labels[50:54, 26:38, 26:38] = 2024
        for suf, dat in [("preproc_T1w", brain * 200.0), ("brain_mask", brain.astype("uint8")), ("aparcaseg_dseg", labels)]:
            im = nib.Nifti1Image(dat, aff)
            im.header.set_xyzt_units("mm")
            im.set_qform(aff, 1)
            im.set_sform(aff, 1)
            nib.save(im, anat / f"sub-SPH_ses-01_desc-{suf}.nii.gz")
        (anat / "sub-SPH_ses-01_desc-preproc_T1w.json").write_text('{"SkullStripped": false}')
        zimg = nib.Nifti1Image(brain[::2, ::2, ::2].astype("float32") * 5.0, aff @ np.diag([2, 2, 2, 1]))
        nib.save(zimg, func / "sub-SPH_task-production_contrast-sprod_gt_evsem_stat-z.nii.gz")
        lm_sph = _run_json(SURFACE_CLI, "landmarks", "--root", str(sphere_root), "--subject", "SPH")
        self.assertEqual([r["name"] for r in lm_sph["landmarks"]], list(bp.LANDMARKS))
        for r in lm_sph["landmarks"]:
            self.assertEqual(r["status"], "unavailable")
            self.assertFalse(r["verified"])
            self.assertTrue(r["reason"])
            self.assertIsNone(r["ras"])
        self.assertTrue(lm_sph["note"])

    def test_06_slices_png_and_radiological_click_math(self):
        out_dir = self.tmp / "slices_out"
        p0 = _run_json(
            SURFACE_CLI,
            "pick",
            "--root",
            str(self.demo_root),
            "--subject",
            "DEMO",
            "--map",
            "production/sprod_gt_evsem",
            "--peak-in-region",
            "L-precentral",
        )
        sl = _run_json(
            SURFACE_CLI,
            "slices",
            "--root",
            str(self.demo_root),
            "--subject",
            "DEMO",
            "--map",
            "production/sprod_gt_evsem",
            "--ras",
            *(f"{c:.2f}" for c in p0["ras"]),
            "--threshold",
            "3.1",
            "--out",
            str(out_dir),
        )
        shape = tuple(sl["shape"])
        ijk = sl["ijk"]
        for key in ("axial", "coronal", "sagittal"):
            vinfo = sl[key]
            png_path = Path(vinfo["path"])
            self.assertTrue(png_path.is_file())
            with Image.open(png_path) as im:
                self.assertEqual(im.size, (384, 384))
                self.assertEqual(im.mode, "RGB")

            axes = vinfo["axes"]
            flip_x = vinfo["flip_x"]
            box = vinfo["box"]
            h_axis, v_axis, _ = axes
            u, v = bs._voxel_to_slice_pixel(shape, tuple(ijk), h_axis, v_axis, flip_x, tuple(box))
            recovered = bs.slice_pixel_to_voxel(shape, ijk, axes, flip_x, box, u, v)
            self.assertEqual(recovered, ijk)

            if key in ("axial", "coronal"):
                self.assertEqual(vinfo["labels"][:2], ["R", "L"])
                left, top, width, height = box
                for fraction, sign in ((.25, 1), (.75, -1)):
                    voxel = bs.slice_pixel_to_voxel(shape, ijk, axes, flip_x, box,
                                                    left + fraction * width, top + height / 2)
                    ras = nib.affines.apply_affine(np.asarray(sl["affine"]), voxel)
                    self.assertGreater(sign * ras[0], 0)

            # Radiological direction checks
            right_vox = bs.slice_pixel_to_voxel(shape, ijk, axes, flip_x, box, u + 12, v)
            up_vox = bs.slice_pixel_to_voxel(shape, ijk, axes, flip_x, box, u, v - 12)
            self.assertIsNotNone(right_vox)
            self.assertIsNotNone(up_vox)
            if flip_x:
                # Axial & Coronal: moving right moves R -> L (smaller X)
                self.assertLess(right_vox[h_axis], ijk[h_axis])
            else:
                # Sagittal: moving right moves P -> A (larger Y)
                self.assertGreater(right_vox[h_axis], ijk[h_axis])
            self.assertGreater(up_vox[v_axis], ijk[v_axis])

    def test_07_export_images_only_with_angle_name_and_below_threshold(self):
        p0 = _run_json(
            SURFACE_CLI,
            "pick",
            "--root",
            str(self.demo_root),
            "--subject",
            "DEMO",
            "--map",
            "production/sprod_gt_evsem",
            "--peak-in-region",
            "L-precentral",
        )
        # Also pick an anatomical control site (below threshold in R-superiortemporal)
        p_ctrl = _run_json(
            SURFACE_CLI,
            "pick",
            "--root",
            str(self.demo_root),
            "--subject",
            "DEMO",
            "--map",
            "production/sprod_gt_evsem",
            "--peak-in-region",
            "R-superiortemporal",
        )
        lm = _run_json(SURFACE_CLI, "landmarks", "--root", str(self.demo_root), "--subject", "DEMO")
        req = {
            "targets": [
                {
                    "name": "SpeechMotor 55b!",
                    "map": "production/sprod_gt_evsem",
                    "region": "L-precentral",
                    "ras": p0["ras"],
                    "threshold": 3.1,
                    "size": 3,
                    "spacing": 10.0,
                    "coil_angle": 30.0,
                },
                {
                    "name": "Ctrl_RSTG",
                    "map": "production/sprod_gt_evsem",
                    "region": "R-superiortemporal",
                    "ras": p_ctrl["ras"],
                    "threshold": 3.1,
                    "size": 1,
                    "spacing": 10.0,
                    "allow_below_threshold": True,
                },
                {
                    "name": "CustomSite",
                    "map": "production/sprod_gt_evsem",
                    "region": "custom",
                    "ras": p_ctrl["ras"],
                    "threshold": 3.1,
                    "size": 1,
                    "spacing": 10.0,
                    "allow_below_threshold": True,
                },
            ],
            "landmarks": [dict(row, verified=True) for row in lm["landmarks"]],
        }
        req_path = self.tmp / "export_req.json"
        req_path.write_text(json.dumps(req))
        out_dir = self.tmp / "export_bundle"
        res = _run_json(
            SURFACE_CLI,
            "export",
            "--root",
            str(self.demo_root),
            "--subject",
            "DEMO",
            "--request",
            str(req_path),
            "--out",
            str(out_dir),
            "--images-only",
        )
        self.assertFalse(res["has_bsproj"])
        self.assertEqual(res["reconstructions"], [])
        self.assertFalse((out_dir / v20.DRAFT).exists())
        self.assertFalse((out_dir / "Relink.command").exists())
        self.assertEqual(res["summary"]["targets"], 3)
        self.assertEqual(res["summary"]["grids"], 1)
        self.assertEqual(res["summary"]["landmarks"], 4)
        self.assertEqual(res["summary"]["functional_overlays"], 1)
        self.assertTrue(Path(res["zip"]).is_file())

        with zipfile.ZipFile(res["zip"]) as zf:
            self.assertIsNone(zf.testzip())

        plan = json.loads((out_dir / "plan.json").read_text())
        self.assertEqual(plan["reconstructions"], [])
        self.assertEqual(plan["targets"][0]["name"], "DRAFT_01_SpeechMotor_55b")
        self.assertEqual(plan["grids"][0]["name"], "GRID_01_SpeechMotor_55b")
        self.assertEqual(plan["targets"][1]["name"], "DRAFT_02_Ctrl_RSTG")
        self.assertEqual(plan["targets"][2]["name"], "DRAFT_03_CustomSite")
        self.assertTrue((out_dir / "review_01_SpeechMotor_55b.png").is_file())
        self.assertTrue((out_dir / "grid_01_SpeechMotor_55b.png").is_file())
        self.assertTrue((out_dir / "review_02_Ctrl_RSTG.png").is_file())
        self.assertTrue((out_dir / "review_03_CustomSite.png").is_file())

    def test_export_selected_task_and_rest_keys_and_live_summary(self):
        task = "almsemanticvisual/language_gt_control"
        rest = "rest/55b_L"
        request = {"subject": "DEMO", "anat_session": "ses-01", "landmarks": [],
                   "targets": [{"key": bp.DEFAULT_MAP, "region": "L-precentral", "size": 1}],
                   "extra_overlays": [rest, {"key": bp.DEFAULT_MAP, "threshold": 7.},
                                      {"key": task, "threshold": None}, {"key": rest, "threshold": .7}],
                   "include_all_overlays": False}
        out = self.tmp / "selected"
        result = _run_json(SURFACE_CLI, "export", "--root", str(self.demo_root), "--subject", "DEMO",
                           "--request", json.dumps(request), "--out", str(out), "--images-only")
        self.assertEqual(result["summary"], {"subject": "DEMO", "targets": 1, "overrides": [],
                                             "lesion_overrides": [], "grids": 0,
                                             "landmarks": 0, "overlays": 5, "functional_overlays": 3})
        raw = json.loads((out / "plan.json").read_text())
        self.assertEqual([(m["key"], m["threshold"]) for m in raw["maps"]],
                         [(bp.DEFAULT_MAP, 3.1), (rest, .3), (task, 3.1)])
        self.assertEqual([o["kind"] for o in raw["overlays"]], ["atlas", "z", "roi", "r", "z"])
        self.assertEqual([o["name"] for o in raw["overlays"][-2:]],
                         ["extra_01_rest_55b_L", "extra_02_almsemanticvisual_language_gt_control"])
        self.assertEqual(len(raw["selection"]), 1)
        study = bp.Study("DEMO", self.deriv)
        for overlay, key in zip(raw["overlays"][-2:], (rest, task), strict=True):
            np.testing.assert_array_equal(nib.load(out / overlay["file"]).dataobj, study.volume(key).data)
        self.assertEqual(len(v20._load_plan(out).overlays), 5)

    def test_export_review_only_extra_is_not_counted_as_live(self):
        request = {"targets": [{"key": bp.DEFAULT_MAP, "region": "L-precentral", "size": 1}],
                   "extra_overlays": [{"key": "rest/55b_L", "threshold": 1.}]}
        out = self.tmp / "review-only"
        result = _run_json(SURFACE_CLI, "export", "--root", str(self.demo_root), "--subject", "DEMO",
                           "--request", json.dumps(request), "--out", str(out), "--images-only")
        self.assertEqual((result["summary"]["functional_overlays"], result["summary"]["overlays"]), (1, 3))
        raw = json.loads((out / "plan.json").read_text())
        extra = raw["maps"][-1]
        self.assertEqual((extra["unit"], extra["threshold"], extra["extra"]), ("r", 1., True))
        self.assertIn(extra["review_file"], raw["images"])
        self.assertTrue(any("rest/55b_L" in w and "without a live overlay" in w for w in result["warnings"]))
        self.assertEqual([o.kind for o in v20._load_plan(out).overlays], ["atlas", "z", "roi"])

    def test_08_pack_roundtrip(self):
        # Put an unrelated file in derivatives that should NOT be copied by pack
        junk = self.deriv / "fmriprep" / "sub-DEMO" / "ses-01" / "anat" / "sub-DEMO_space-MNI152_desc-preproc_T1w.nii.gz"
        junk.write_bytes(b"unused MNI file")
        self.addCleanup(lambda: junk.unlink(missing_ok=True))

        packed = self.tmp / "sub-DEMO.tmsdata"
        res = _run_json(PACK_CLI, "DEMO", "--derivatives", str(self.deriv), "--out", str(packed))
        self.assertEqual(res["subject"], "DEMO")
        self.assertGreater(res["file_count"], 10)
        manifest = json.loads(Path(res["manifest"]).read_text())
        self.assertEqual(manifest["file_count"], len(manifest["files"]))
        self.assertEqual(manifest["total_bytes"], sum(f["bytes"] for f in manifest["files"]))
        for entry in manifest["files"]:
            fp = packed / entry["path"]
            self.assertTrue(fp.is_file())
            self.assertEqual(bp.sha(fp), entry["sha256"])
            self.assertNotIn("MNI152", entry["path"])

        # Packed .tmsdata works directly with Study and brainsight_surface CLI
        study_packed = bp.Study("DEMO", packed)
        self.assertEqual(study_packed.subject, "DEMO")
        disc = _run_json(SURFACE_CLI, "discover", "--root", str(packed))
        self.assertEqual(disc["subjects"][0]["id"], "DEMO")
        self.assertTrue(disc["subjects"][0]["has_surfaces"])
        self.assertEqual(disc["subjects"][0]["rest_seed_count"], 1)

        cache_packed = self.tmp / "cache_packed"
        load_packed = _run_json(
            SURFACE_CLI, "load", "--root", str(packed), "--subject", "DEMO", "--cache", str(cache_packed)
        )
        self.assertEqual(load_packed["subject"], "DEMO")
        ov_packed = _run_json(
            SURFACE_CLI,
            "overlay",
            "--root",
            str(packed),
            "--subject",
            "DEMO",
            "--map",
            "almsemanticvisual/language_gt_control",
            "--cache",
            str(cache_packed),
        )
        self.assertGreater(ov_packed["max"], 4.0)

    def test_09_cli_errors_go_to_stderr(self):
        proc = subprocess.run(
            [sys.executable, str(SURFACE_CLI), "load", "--root", str(self.tmp / "nonexistent"), "--subject", "NOPE", "--cache", str(self.tmp / "c")],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout.strip(), "")
        self.assertTrue(proc.stderr.strip())

    def test_vertex_pick_ras_drift_rejected(self):
        study = bp.Study("DEMO", self.deriv)
        p = _run_json(
            SURFACE_CLI, "pick", "--root", str(self.demo_root), "--subject", "DEMO",
            "--map", "rest/55b_L", "--peak-in-region", "L-precentral", "--threshold", "0.3", "--size", "1",
        )
        self.assertIsInstance(p["vertex"], int)
        entry = {
            "key": "rest/55b_L",
            "region": p["region"],
            "ras": p["ras"],
            "hemisphere": p["hemisphere"],
            "vertex": p["vertex"],
            "map_hash": p["map_hash"],
            "threshold": 0.3,
            "size": 1,
        }
        drafted = bs._draft_target(study, entry)
        self.assertEqual(drafted["ras"], p["ras"])
        # Drift by 2 mm (within cortex.locate's 6 mm tolerance, but > 1e-4 mm strict export check).
        drifted = dict(entry, ras=[p["ras"][0] + 2.0, p["ras"][1], p["ras"][2]])
        with self.assertRaisesRegex(ValueError, "Target coordinate shifted during export"):
            bs._draft_target(study, drifted)

    def test_read_skin_copies_buffers_and_rejects_non_unit_normals(self):
        from brainsight_skin import Skin
        import hashlib

        verts = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], dtype=np.float32)
        normals = np.array([[0., 0., 1.], [0., 0., 1.], [0., 0., 1.]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        skin_path = self.tmp / "test_skin.bin"
        sha_path = self.tmp / "test_skin.sha256"
        blob = bs._mesh_data(Skin(verts, normals, faces))
        skin_path.write_bytes(blob)
        sha_path.write_text(hashlib.sha256(blob).hexdigest() + "\n")
        loaded = bs._read_skin(skin_path, sha_path)
        self.assertIsNotNone(loaded)
        self.assertIsNone(loaded.verts.base)
        self.assertIsNone(loaded.normals.base)

        bad_blob = bs._mesh_data(Skin(verts, normals * 2.5, faces))
        skin_path.write_bytes(bad_blob)
        sha_path.write_text(hashlib.sha256(bad_blob).hexdigest() + "\n")
        self.assertIsNone(bs._read_skin(skin_path, sha_path))

    def test_slices_continuous_crosshair_and_cmd_inspect_lesion_fields(self):
        from argparse import Namespace

        study = bp.Study("DEMO", self.deriv)
        p0 = _run_json(
            SURFACE_CLI, "pick", "--root", str(self.demo_root), "--subject", "DEMO",
            "--map", bp.DEFAULT_MAP, "--peak-in-region", "L-precentral",
        )
        subvoxel_ras = [p0["ras"][0] + 0.4, p0["ras"][1] + 0.4, p0["ras"][2]]
        sl_center = bs.cmd_slices(Namespace(
            _study=study, map=None, ras=p0["ras"], threshold=None,
            out=str(self.tmp / "sl_center"), landmarks=None, show_lesion=True,
        ))
        sl_shift = bs.cmd_slices(Namespace(
            _study=study, map=None, ras=subvoxel_ras, threshold=None,
            out=str(self.tmp / "sl_shift"),
            landmarks=[{"name": "Nasion", "ras": subvoxel_ras}], show_lesion=True,
        ))
        self.assertEqual(sl_center["ijk"], sl_shift["ijk"])
        self.assertEqual(sl_shift["ras"], subvoxel_ras)
        with Image.open(sl_center["axial"]["path"]) as im0, Image.open(sl_shift["axial"]["path"]) as im1:
            self.assertFalse(np.array_equal(np.asarray(im0), np.asarray(im1)))

        # cmd_inspect returns None lesion fields when study has no lesion.
        insp = bs.cmd_inspect(Namespace(_study=study, hemisphere="L", vertex=0, map=None, sign=1))
        self.assertIsNone(insp["in_lesion"])
        self.assertIsNone(insp["distance_to_lesion_mm"])

        # With a lesion mask overlapping vertex 0, cmd_inspect reports in_lesion and distance_to_lesion_mm.
        lesion_root = shutil.copytree(self.deriv, self.tmp / "demo_lesion_inspect")
        s_les = bp.Study("DEMO", lesion_root)
        import brainsight_cortex as cortex
        mesh_l = cortex.hemisphere(s_les, "L")
        v0_ijk = s_les.voxel(mesh_l.verts[0].tolist())
        mask = np.zeros(s_les.ref.shape, dtype=np.uint8)
        mask[max(0, v0_ijk[0] - 1):v0_ijk[0] + 2,
             max(0, v0_ijk[1] - 1):v0_ijk[1] + 2,
             max(0, v0_ijk[2] - 1):v0_ijk[2] + 2] = 1
        les_dir = lesion_root / "lesion/sub-DEMO/anat"
        les_dir.mkdir(parents=True)
        mask_path = les_dir / "sub-DEMO_space-T1w_desc-nnunet_mask.nii.gz"
        bp.save_nii(mask_path, mask, s_les.ref)
        (les_dir / "sub-DEMO_space-T1w_desc-nnunet_metrics.json").write_text(json.dumps({
            "subject": "DEMO", "source": "nnunet", "mask_sha256": bp.sha(mask_path),
            "input_t1w": s_les.inputs[0].name,
        }))
        s_with = bp.Study("DEMO", lesion_root)
        inside = bs.cmd_inspect(Namespace(_study=s_with, hemisphere="L", vertex=0, map=None, sign=1))
        self.assertIs(inside["in_lesion"], True)
        self.assertEqual(inside["distance_to_lesion_mm"], 0.0)
        # Vertex on opposite hemisphere is outside the left lesion.
        outside = bs.cmd_inspect(Namespace(_study=s_with, hemisphere="R", vertex=0, map=None, sign=1))
        self.assertIs(outside["in_lesion"], False)
        self.assertGreater(outside["distance_to_lesion_mm"], 0.0)

    def test_cmd_export_skips_dangling_symlink(self):
        from argparse import Namespace

        base_name = "Brainsight_sub-DEMO_20261220_120000"
        dangling_dir = self.tmp / base_name
        dangling_zip = self.tmp / f"{base_name}_2.zip"
        dangling_dir.symlink_to(self.tmp / "nonexistent_target_1")
        dangling_zip.symlink_to(self.tmp / "nonexistent_target_2")
        req = {"targets": [{"key": bp.DEFAULT_MAP, "region": "L-precentral", "size": 1}]}
        res = bs.cmd_export(Namespace(
            subject="DEMO", root=str(self.deriv), anat_session="ses-01",
            request=req, out=str(dangling_dir), images_only=True,
        ))
        self.assertEqual(Path(res["folder"]).name, f"{base_name}_3")
        self.assertTrue(Path(res["folder"]).is_dir())
        self.assertTrue(Path(res["zip"]).is_file())


if __name__ == "__main__":
    unittest.main()
