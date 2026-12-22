"""Run from project root with PYTHONPATH=engine .venv/bin/python -m unittest discover -s tests -p test_brainsight_plan.py."""

import csv
import errno
import json
import plistlib
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import brainsight_cortex as cortex
import brainsight_plan as bp
import brainsight_v20 as v20
import nibabel as nib
import numpy as np
from brainsight_demo import _save_gifti_surface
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

    def add_contrast(self, contrast, factor=1.):
        path = self.path.with_name(self.path.name.replace("sprod_gt_evsem", contrast))
        nib.save(nib.Nifti1Image(self.zdata * factor, self.zaff), path)
        return "production/" + contrast

    def write_shell(self, kind, offset, scale=1., *, radii=(.5, 2., 2.)):
        """Put a small closed shell at a known displacement from the left cortical block."""
        unit, faces = cortex._icosphere(1)
        scanner = self.aff[:3, 3] + [12. + offset, 32., 32.] + unit * radii
        transform = np.diag([scale, scale, scale, 1.])
        if scale != 1.:
            transform[:3, 3] = [100., -30., 15.]
        raw = nib.affines.apply_affine(np.linalg.inv(transform), scanner)
        path = self.meta.parent / f"sub-X_ses-01_hemi-L_{kind}.surf.gii"
        _save_gifti_surface(path, raw, faces)
        gii = nib.load(path)
        gii.darrays[0].coordsys.xform = transform
        nib.save(gii, path)
        return path

    def test_scaled_gifti_separations_are_checked_in_scanner_mm(self):
        # A separation of 0.8 file units becomes 8 mm in scanner space. The measured
        # mid remains exactly on the left ribbon and cannot vouch for the pial.
        self.write_shell("midthickness", 0., 10.)
        self.write_shell("pial", 8., 10.)
        with self.assertRaisesRegex(ValueError, "pial and midthickness surfaces disagree"):
            cortex.hemisphere(self.study(), "L")
        self.write_shell("pial", 1., 10.)
        self.write_shell("white", -13., 10.)
        with self.assertRaisesRegex(ValueError, "pial and white surfaces disagree"):
            cortex.hemisphere(self.study(), "L")
        # Conversely, large file-space separations are valid when they resolve
        # to a 2 mm pial-to-white distance on the scanner grid.
        for kind, offset in (("pial", 0.), ("midthickness", -1.), ("white", -2.)):
            self.write_shell(kind, offset, .1)
        mesh = cortex.hemisphere(self.study(), "L")
        self.assertEqual(mesh.alignment, 1.)
        np.testing.assert_allclose(np.linalg.norm(mesh.verts - mesh.white, axis=1), 2., atol=2e-5)

    def test_pial_alignment_is_checked_independently_of_mid(self):
        self.write_shell("pial", 5.)
        self.write_shell("midthickness", 0.)
        with self.assertRaisesRegex(ValueError, "pial surface alignment failed"):
            cortex.hemisphere(self.study(), "L")

    def test_invalid_gifti_transforms_fail_even_when_raw_points_align(self):
        path = self.write_shell("pial", 0.)
        for index, value in (((0, 0), 0.), ((3, 1), 1e-6), ((3, 3), 2.), ((0, 2), np.nan)):
            gii = nib.load(path)
            matrix = np.eye(4)
            matrix[index] = value
            gii.darrays[0].coordsys.xform = matrix
            nib.save(gii, path)
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "Invalid transform"):
                cortex.hemisphere(self.study(), "L")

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
        self.assertEqual(plan["reconstructions"], [])
        self.assertEqual(next(o["min"] for o in plan["overlays"] if o["kind"] == "atlas"), .5)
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

    def test_extra_maps_keep_target_windows_and_deduplicate_by_key(self):
        # Identical sanitized/truncated suffixes must still yield separate image files.
        first, second = [self.add_contrast("a" * 80 + suffix) for suffix in ("x", "y")]
        s = self.study()
        items = [s.draft("L-precentral", cutoff, size=1) for cutoff in (3.1, 4.)]
        extras = [{"key": bp.DEFAULT_MAP, "threshold": 1.}, {"key": second, "threshold": 7.},
                  first, {"key": second, "threshold": 2.}, first]
        out = bp.export(s, items, [], self.root / "selected", native=False, extra_overlays=extras)
        raw = json.loads((out / "plan.json").read_text())
        self.assertEqual([(m["key"], m["threshold"], m.get("extra")) for m in raw["maps"]],
                         [(bp.DEFAULT_MAP, 3.1, None), (bp.DEFAULT_MAP, 4., None),
                          (second, 7., True), (first, 3.1, True)])
        self.assertEqual(len(raw["targets"]), 2)
        self.assertEqual([o["kind"] for o in raw["overlays"]], ["atlas", "z", "roi", "z", "roi", "z", "z"])
        checked = v20._load_plan(out)
        extra, other = checked.overlays[-2:]
        self.assertTrue(extra.name.startswith("extra_01_"))
        self.assertTrue(other.name.startswith("extra_02_"))
        self.assertNotEqual(extra.path, other.path)
        self.assertEqual((extra.low, extra.high), (np.nextafter(7., 0.), 7.))
        self.assertEqual(s.key, bp.DEFAULT_MAP)
        for key in (first, second):
            self.assertEqual(raw["sources"][s.source_key(s.maps[key])], bp.sha(s.maps[key]))

    def test_all_overlays_preserves_review_only_maps_and_explicit_cutoffs(self):
        weak = self.add_contrast("weak", .25)
        strong = self.add_contrast("strong")
        s = self.study()
        item = s.draft("L-precentral", 8., size=1, allow_below_threshold=True)
        out = bp.export(s, [item], [], self.root / "review", native=False, include_all_overlays=True,
                        extra_overlays=[weak, {"key": strong, "threshold": 5.}, bp.DEFAULT_MAP])
        raw = json.loads((out / "plan.json").read_text())
        self.assertEqual([m["key"] for m in raw["maps"]], [bp.DEFAULT_MAP, strong, weak])
        self.assertEqual([m["threshold"] for m in raw["maps"]], [8., 5., 3.1])
        self.assertEqual([o.kind for o in v20._load_plan(out).overlays], ["atlas", "roi", "z"])
        review = raw["maps"][-1]
        self.assertIs(review["extra"], True)
        file = review["review_file"]
        self.assertEqual(raw["images"][file], bp.sha(out / file))
        np.testing.assert_array_equal(nib.load(out / file).dataobj, s.volume(weak).data)
        self.assertTrue(any(weak in w and file in w and "without a live overlay" in w for w in raw["warnings"]))

    @unittest.skipUnless(sys.platform == "darwin" and v20.TEMPLATE.is_file() and shutil.which("swift"),
                         "requires the Mac v20 template and Swift")
    def test_review_only_targets_identify_the_first_live_extra_in_native_draft(self):
        first, second = self.add_contrast("first"), self.add_contrast("second")
        s = self.study()
        item = s.draft("L-precentral", 8., size=1, allow_below_threshold=True)
        out = bp.export(s, [item], [], self.root / "native-review", extra_overlays=[first, second])
        self.assertEqual(v20.validate(out)["overlays"], 3)
        raw = json.loads((out / "plan.json").read_text())
        with closing(v20._open_readonly(out / v20.DRAFT)) as db:
            visible = [name for name, in db.execute(
                "SELECT d.ZNAME FROM ZDATASET d JOIN ZACTORPROPERTY p ON p.Z_PK=d.ZDEFAULTPROPERTY "
                "WHERE d.ZTYPE=1 AND p.ZVISIBILITY=1")]
        self.assertEqual(visible, ["extra_01_production_first"])
        warning = f"All target maps are review-only. Extra overlay {visible[0]} starts enabled."
        self.assertIn(warning, raw["warnings"])
        self.assertIn(warning, (out / "READ-ME.txt").read_text())

    def test_extra_overlay_validation_precedes_publication_even_for_duplicates(self):
        s = self.study()
        item = s.draft("L-precentral", 3.1, size=1)
        out = self.root / "invalid"
        invalid = [None, {}, bp.DEFAULT_MAP, [None], [[]], [True], [1], [""], ["   "], ["other/map"],
                   ["rest/missing"], [{}], [{"key": ["bad"]}], [{"key": bp.DEFAULT_MAP, "typo": 1}]]
        invalid.extend([bp.DEFAULT_MAP, {"key": bp.DEFAULT_MAP, "threshold": v}]
                       for v in (0, -1, True, "3", float("nan"), float("inf")))
        for overlays in invalid:
            with self.subTest(overlays=overlays), self.assertRaisesRegex(ValueError, "extra_overlays|Extra overlay"):
                bp.export(s, [item], [], out, native=False, extra_overlays=overlays, include_all_overlays=True)
        for flag in (0, 1, "false", None, [], {}):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "include_all_overlays must be boolean"):
                bp.export(s, [item], [], out, native=False, include_all_overlays=flag)
        self.assertFalse(out.exists())
        self.assertFalse(out.with_suffix(".zip").exists())

    def test_batch_cli_repeated_overlay_and_all_overlays_without_rest(self):
        first, second = self.add_contrast("aaa"), self.add_contrast("bbb")
        for name, options, keys in (
            ("selected", ["--overlay", second, "--overlay", bp.DEFAULT_MAP,
                          "--overlay", first, "--overlay", second], [second, first]),
            ("all", ["--all-overlays"], [first, second]),
        ):
            with self.subTest(mode=name):
                out = self.root / name
                run = subprocess.run([sys.executable, bp.__file__, "X", "--derivatives", str(self.root),
                                      "--region", "L-precentral", "--threshold", "5", "--size", "1",
                                      "--images-only", "--out", str(out), *options],
                                     capture_output=True, text=True, timeout=30, check=False)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(Path(run.stdout.strip()), out.resolve())
                raw = json.loads((out / "plan.json").read_text())
                self.assertEqual([m["key"] for m in raw["maps"]], [bp.DEFAULT_MAP, *keys])
                self.assertEqual([m["threshold"] for m in raw["maps"]], [5., *([3.1] * len(keys))])
                self.assertTrue(out.with_suffix(".zip").is_file())

    def test_batch_gyrus_flags_bind_task_volume_to_native_surfaces(self):
        paths = [self.write_shell(kind, offset, radii=(.5, 1., 2.))
                 for kind, offset in (("pial", .2), ("midthickness", 0.))]
        hashes = {p.relative_to(self.root).as_posix(): bp.sha(p) for p in paths}
        command = [sys.executable, bp.__file__, "X", "--derivatives", str(self.root),
                   "--region", "L-precentral", "--spacing", "6", "--size", "3", "--images-only"]
        plans = []
        for name, options in (("mode", ["--angle-mode", "gyrus"]), ("alias", ["--align-gyrus"])):
            out = self.root / name
            run = subprocess.run([*command, *options, "--out", str(out)],
                                 capture_output=True, text=True, timeout=30, check=False)
            self.assertEqual(run.returncode, 0, run.stderr)
            raw = json.loads((out / "plan.json").read_text())
            item, grid = raw["selection"][0], raw["grids"][0]
            self.assertNotIn("vertex", item)  # Batch volume peak, no clicked site.
            self.assertEqual(item["display_hash"], hashes)
            self.assertTrue(hashes.items() <= raw["sources"].items())
            self.assertTrue(item["trajectory"])
            for center in (item, raw["targets"][0], grid, grid["nodes"][4]):
                self.assertEqual(center["angle_mode"], "gyrus")
                self.assertEqual(center["input_coil_angle"], 0.)
                self.assertAlmostEqual(center["coil_angle"], 90., places=5)
                self.assertEqual(center["alignment_method"], "mid_normal_tensor_v1")
                self.assertEqual(center["alignment_status"], "ok")
                self.assertEqual(center["alignment_hemisphere"], "L")
                self.assertEqual(center["alignment_vertex"], item["alignment_vertex"])
                self.assertEqual(center["contact_status"], "fallback")
            with (out / "grid.tsv").open() as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual(len(rows), 9)
            for row in rows:
                self.assertEqual(row["angle_mode"], "gyrus")
                self.assertEqual(row["contact_status"], "fallback")
                for column in ("scalp_R_mm", "scalp_A_mm", "scalp_S_mm", "depth_mm", "tilt_deg",
                               "min_skin_distance_mm", "disk_rise_mm"):
                    self.assertEqual(row[column], "")
            plans.append(raw)
        self.assertEqual(plans[0]["grids"], plans[1]["grids"])
        rejected = self.root / "conflict"
        run = subprocess.run([*command, "--align-gyrus", "--angle", "1", "--out", str(rejected)],
                             capture_output=True, text=True, timeout=30, check=False)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("angle_mode", run.stderr)
        self.assertFalse(rejected.exists())

    def test_native_geometry_fallback_order_without_a_surface_click(self):
        for k, offset in (("pial", .2), ("white", -.2), ("midthickness", 0.)):
            self.write_shell(k, offset, radii=(.5, 1., 2.))
        for source, remove in (("midthickness", None), ("pial_white_mid", "midthickness"),
                               ("pial", "white"), (None, "pial")):
            with self.subTest(source=source):
                if remove:
                    next(self.meta.parent.glob(f"*_{remove}.surf.gii")).unlink()
                study = self.study()
                pose = study.draft("L-precentral", 3.1, size=1, trajectory=True, angle_mode="gyrus")
                self.assertEqual(pose["alignment_source"], source)
                self.assertEqual(pose["ras"], study.ras((12, 32, 32)))
                if source is None:
                    self.assertEqual(pose["alignment_status"], "unavailable")
                    self.assertIsNone(pose["alignment_vertex"])
                    self.assertIsNone(pose["gyrus_coherence"])
                    self.assertEqual(pose["coil_angle"], 0.)
                    self.assertIn("0° fallback", " ".join(pose["warnings"]))
                else:
                    self.assertEqual(pose["alignment_status"], "ok")
                    method = "pial_normal_tensor_v1" if source == "pial" else "mid_normal_tensor_v1"
                    self.assertEqual(pose["alignment_method"], method)
                    self.assertAlmostEqual(pose["coil_angle"], 90., places=5)

    def test_batch_recomputes_pose_and_rehashes_after_geometry(self):
        self.write_shell("pial", .2, radii=(.5, 1., 2.))
        mid = self.write_shell("midthickness", 0., radii=(.5, 1., 2.))
        study = self.study()
        item = study.draft("L-precentral", 3.1, spacing=6., trajectory=True, angle_mode="gyrus")
        wrapped = dict(item, coil_angle=item["coil_angle"] - 360.)
        reference = bp.export(study, [wrapped], [], self.root / "wrapped", native=False)
        saved = json.loads((reference / "plan.json").read_text())
        self.assertEqual(saved["selection"][0]["coil_angle"], item["coil_angle"])
        self.assertEqual(saved["targets"][0]["coil_angle"], item["coil_angle"])
        out = self.root / "stale"
        for change, reason in (({"coil_angle": item["coil_angle"] + 1.}, "Stale coil_angle"),
                               ({"axes": np.eye(3).tolist()}, "Stale grid axes"),
                               ({"alignment_vertex": item["alignment_vertex"] + 1}, "Stale trajectory"),
                               ({"nodes": item["nodes"][::-1]}, "Stale grid nodes"),
                               ({"display_hash": {}}, "Stale surface inputs")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                bp.export(study, [{**item, **change}], [], out, native=False)
        # Change the surface after recomputation, when all in-memory stamps
        # and geometry have passed. Only the final independent rehash can fail.
        def change_mid(*args):
            gii = nib.load(mid)
            gii.darrays[0].data[0, 0] += .125
            nib.save(gii, mid)

        with patch("brainsight_picker.grid_png", side_effect=change_mid) as draw, \
                self.assertRaisesRegex(ValueError, "Source files changed"):
            bp.export(study, [item], [], out, native=False)
        draw.assert_called_once()
        self.assertFalse(out.exists())
        self.assertFalse(out.with_suffix(".zip").exists())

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
        for name in ("brainsight_plan._write", "brainsight_v20.build", "brainsight_plan.finalize_bundle",
                     "brainsight_plan.package"):
            out = self.root / name
            with self.subTest(step=name), patch(name, side_effect=RuntimeError("interrupted")):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    bp.export(s, [item], [], out, native=name.endswith("build"))
                self.assertFalse(out.exists())
                self.assertFalse(out.with_name(out.name + ".zip").exists())
        old = self.root / "old.zip"
        old.write_bytes(b"private existing archive")
        with self.assertRaisesRegex(ValueError, "already exists"):
            bp.export(s, [item], [], self.root / "old", False)
        self.assertEqual(old.read_bytes(), b"private existing archive")

    def test_zip_failure_preserves_concurrent_archive_and_removes_own_partial_copy(self):
        s = self.study()
        item = s.draft("L-precentral", 3.1, size=1)
        out = self.root / "competing"
        dest = out.with_suffix(".zip")

        def interrupted():
            dest.write_bytes(b"published by someone else")
            raise OSError(errno.EIO, "zip check interrupted")

        with (patch.object(zipfile.ZipFile, "testzip", side_effect=interrupted),
              self.assertRaisesRegex(OSError, "zip check interrupted")):
            bp.export(s, [item], [], out, native=False)
        self.assertFalse(out.exists())
        self.assertEqual(dest.read_bytes(), b"published by someone else")
        partial = self.root / "partial.zip"
        with (patch.object(bp.os, "link", side_effect=OSError(errno.ENOTSUP, "no links")),
              patch.object(bp.shutil, "copyfileobj", side_effect=OSError(errno.ENOSPC, "copy failed")),
              self.assertRaisesRegex(OSError, "copy failed")):
            bp._publish_exclusive(dest, partial)
        self.assertFalse(partial.exists())
        self.assertEqual(dest.read_bytes(), b"published by someone else")

    def test_zip_rollback_leaves_a_replacement_at_the_same_path(self):
        s = self.study()
        item = s.draft("L-precentral", 3.1, size=1)
        out = self.root / "racing"
        dest = out.with_suffix(".zip")
        publish = bp._publish_exclusive

        def replace_published(src, dst):
            created = publish(src, dst)
            dst.unlink()
            dst.write_bytes(b"replacement")
            return created

        with (patch.object(bp, "_publish_exclusive", side_effect=replace_published),
              self.assertRaisesRegex(ValueError, "Transfer archive was replaced")):
            bp.export(s, [item], [], out, native=False)
        self.assertFalse(out.exists())
        self.assertEqual(dest.read_bytes(), b"replacement")

        partial = self.root / "partial.zip"

        def replace_partial(inp, output):
            partial.unlink()
            partial.write_bytes(b"another replacement")
            raise OSError(errno.ENOSPC, "copy failed")

        with (patch.object(bp.os, "link", side_effect=OSError(errno.ENOTSUP, "no links")),
              patch.object(bp.shutil, "copyfileobj", side_effect=replace_partial),
              self.assertRaisesRegex(OSError, "copy failed")):
            bp._publish_exclusive(dest, partial)
        self.assertEqual(partial.read_bytes(), b"another replacement")

    def test_functional_ceiling_includes_peak_without_promoting_subthreshold_voxels(self):
        s = self.study()
        for label, threshold in (("narrow", s.maximum - .01), ("peak", s.maximum),
                                 ("empty", s.maximum + .01)):
            with self.subTest(label=label):
                item = s.draft("L-precentral", threshold, size=1, allow_below_threshold=threshold > s.maximum)
                out = bp.export(s, [item], [], self.root / label, native=False)
                raw = json.loads((out / "plan.json").read_text())
                checked = v20._load_plan(out)
                self.assertEqual(raw["maps"][0]["threshold"], threshold)
                stats = [o for o in checked.overlays if o.kind == "z"]
                if threshold > s.maximum:
                    self.assertEqual(stats, [])
                    self.assertIn("without a live overlay", " ".join(raw["warnings"]))
                    file = raw["maps"][0]["review_file"]
                    self.assertEqual(bp.sha(out / file), raw["images"][file])
                    np.testing.assert_array_equal(nib.load(out / file).dataobj, s.z)
                    self.assertFalse(next(o for o in checked.overlays if o.kind == "roi").mask.any())
                    raw["maps"][0]["threshold"] = s.maximum
                    (out / "plan.json").write_text(json.dumps(raw))
                    with self.assertRaisesRegex(ValueError, "Invalid below-threshold review map"):
                        v20._load_plan(out)
                else:
                    stat, = stats
                    self.assertEqual(stat.high, s.maximum)
                    self.assertTrue(0. < stat.low < stat.high)
                    np.testing.assert_array_equal(s.z >= np.float64(stat.low), s.z >= np.float64(threshold))

    def test_export_rehashes_sources_after_selection(self):
        s = self.study()
        item = s.draft("L-precentral", 3.1, size=1)
        self.meta.write_text('{"SkullStripped":false,"changed":true}')
        with self.assertRaisesRegex(ValueError, "Source files changed"):
            bp.export(s, [item], [], self.root / "stale", False)
        self.assertFalse((self.root / "stale").exists())

    def test_oblique_nonunit_grid_preserves_scanner_world_coordinates(self):
        from scipy.spatial.transform import Rotation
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
        # The GIFTIs already contain scanner coordinates, even for an oblique T1.
        # Place two small closed shells inside each labelled voxel block.
        unit, faces = cortex._icosphere(1)
        expected = {"midthickness": [], "pial": []}
        for h, x in (("L", 12), ("R", 53)):
            for kind, scale in (("midthickness", .8), ("pial", 1.)):
                voxel = [x, 32, 32] + unit * [1., 4., 3.] * scale
                scanner = nib.affines.apply_affine(change @ self.aff, voxel).astype(np.float32)
                expected[kind].append(scanner)
                _save_gifti_surface(self.meta.parent / f"sub-X_ses-01_hemi-{h}_{kind}.surf.gii", scanner, faces)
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
        proj = v20._load_plan(out)
        np.testing.assert_allclose(proj.targets["DRAFT_01_L-precentral"], item["ras"])
        raw = json.loads((out / "plan.json").read_text())
        self.assertTrue(raw["resampled"])
        np.testing.assert_allclose(raw["source_affine"], change @ self.aff, atol=1e-5)

        native = self.root / "oblique_native"
        native.mkdir()
        meshes = bp._write(s, [item], [], native, native=True)
        draft = v20._load_plan(native.resolve())
        self.assertEqual([r["name"] for r in draft.reconstructions], ["FreeSurfer Midthickness", "FreeSurfer Pial"])
        np.testing.assert_array_equal(draft.world, proj.world)
        for mesh, meta, kind in zip(meshes, draft.reconstructions, expected, strict=True):
            archive = v20._mesh_archive(mesh, draft)
            v20._check_embedded_mesh(archive, meta, draft)
            objects = plistlib.loads(archive)["$objects"]
            points = np.frombuffer(objects[objects[1]["points"].data]["NS.data"], "<f8").reshape(-1, 3)
            # Explicitly undo the internal right/anterior origin, independent of the writer.
            ijk = points.copy()
            ijk[:, :2] = np.array(s.ref.shape[:2]) - 1 - points[:, :2]
            decoded = nib.affines.apply_affine(s.ref.affine, ijk)
            self.assertEqual(np.linalg.norm(decoded - np.concatenate(expected[kind]), axis=1).max(), 0.0)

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

    def test_batch_cli_allow_lesion_proximity_gate(self):
        lesion_dir = self.root / "lesion/sub-X/anat"
        lesion_dir.mkdir(parents=True)
        lesion = np.zeros((64, 64, 64), dtype=np.uint8)
        # Overlap the L-precentral peak at voxel (12, 32, 32).
        lesion[11:14, 31:34, 31:34] = 1
        mask_path = lesion_dir / "sub-X_space-T1w_desc-nnunet_mask.nii.gz"
        ref = nib.load(self.root / "fmriprep/sub-X/ses-01/anat/sub-X_ses-01_desc-preproc_T1w.nii.gz")
        bp.save_nii(mask_path, lesion, ref)
        metrics_path = lesion_dir / "sub-X_space-T1w_desc-nnunet_metrics.json"
        metrics_path.write_text(json.dumps({
            "subject": "X", "source": "nnunet", "mask_sha256": bp.sha(mask_path),
        }))
        # --allow-lesion-proximity without --region is rejected by argparse.
        bad = subprocess.run([sys.executable, bp.__file__, "X", "--derivatives", str(self.root),
                              "--allow-lesion-proximity"],
                             capture_output=True, text=True, timeout=30, check=False)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("--allow-lesion-proximity", bad.stderr)
        # Without --allow-lesion-proximity, batch export is blocked cleanly.
        blocked_out = self.root / "lesion_blocked"
        blocked = subprocess.run([sys.executable, bp.__file__, "X", "--derivatives", str(self.root),
                                  "--region", "L-precentral", "--size", "1", "--images-only",
                                  "--out", str(blocked_out)],
                                 capture_output=True, text=True, timeout=30, check=False)
        self.assertNotEqual(blocked.returncode, 0)
        self.assertIn("inside or within 5 mm of the lesion; confirm lesion override before exporting",
                      blocked.stderr)
        self.assertFalse(blocked_out.exists())
        self.assertFalse(blocked_out.with_suffix(".zip").exists())
        # With --allow-lesion-proximity, batch export succeeds and records lesion_overrides.
        ok_out = self.root / "lesion_allowed"
        allowed = subprocess.run([sys.executable, bp.__file__, "X", "--derivatives", str(self.root),
                                  "--region", "L-precentral", "--size", "1", "--images-only",
                                  "--allow-lesion-proximity", "--out", str(ok_out)],
                                 capture_output=True, text=True, timeout=30, check=False)
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        raw = json.loads((ok_out / "plan.json").read_text())
        self.assertEqual(raw["summary"]["lesion_overrides"], ["DRAFT_01_L-precentral"])
        self.assertEqual(raw["summary"]["overrides"], [])
        self.assertTrue(raw["selection"][0]["allow_lesion_proximity"])

    def test_reuse_landmarks_rejects_empty_and_preserves_auto_provenance(self):
        from argparse import Namespace
        from brainsight_demo import cmd_demo
        from brainsight_head import DETECTOR_VERSION

        # 1. Empty landmarks in a matching plan.json must be rejected by restore().
        s = self.study()
        empty_plan = self.root / "empty_landmarks.json"
        empty_plan.write_text(json.dumps({"subject": "X", "t1_sha256": s.refhash, "landmarks": []}))
        with self.assertRaisesRegex(ValueError, "incomplete, unverified or invalid"):
            bp.restore(s, empty_plan)

        # 2. Auto landmarks saved in a prior plan.json keep source="auto" and detector_version.
        demo_dir = self.root / "demo_reuse"
        info = cmd_demo(Namespace(out=str(demo_dir)))
        deriv = Path(info["derivatives_root"])
        demo_study = bp.Study("DEMO", deriv)
        demo_study.select(bp.DEFAULT_MAP)
        verified_auto = [dict(row, verified=True) for row in demo_study.head.proposals["landmarks"]]
        self.assertTrue(all(row["source"] == "auto" for row in verified_auto))
        item = demo_study.draft("L-precentral", 3.1, size=1)
        prior_out = bp.export(demo_study, [item], verified_auto, self.root / "prior_auto", native=False)
        prior_plan = prior_out / "plan.json"

        restored = bp.restore(demo_study, prior_plan)
        self.assertEqual(set(restored.keys()), set(bp.LANDMARKS))
        for row in restored.values():
            self.assertEqual(row["source"], "auto")
            self.assertEqual(row["detector_version"], DETECTOR_VERSION)

        reused_out = self.root / "reused_auto"
        run = subprocess.run(
            [sys.executable, bp.__file__, "DEMO", "--derivatives", str(deriv),
             "--region", "L-precentral", "--size", "1", "--images-only",
             "--reuse-landmarks", str(prior_plan), "--out", str(reused_out)],
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        reused = json.loads((reused_out / "plan.json").read_text())
        self.assertEqual(len(reused["landmarks"]), 4)
        for lm in reused["landmarks"]:
            self.assertEqual(lm["source"], "auto")
            self.assertEqual(lm["detector_version"], DETECTOR_VERSION)
            self.assertTrue(lm["verified"] and lm["confirmed"])

    def test_export_enforces_private_permissions_and_picker_window_guard(self):
        import brainsight_picker as picker

        s = self.study()
        item = s.draft("L-precentral", 3.1, size=1)
        out = bp.export(s, [item], [], self.root / "private_out", native=False)
        self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o700)
        for p in out.iterdir():
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600, p.name)
        zip_path = out.with_suffix(".zip")
        self.assertEqual(stat.S_IMODE(zip_path.stat().st_mode), 0o600)
        with zipfile.ZipFile(zip_path) as zf:
            for info in zf.infolist():
                mode = (info.external_attr >> 16) & 0o777
                self.assertEqual(mode, 0o600, info.filename)

        # Verify finalize_bundle sets 0o700 on Relink.command and 0o600 on data files, without SHA256SUMS.
        native_dir = self.root / "native_perms"
        native_dir.mkdir(mode=0o755)
        (native_dir / "DRAFT.bsproj").write_bytes(b"sqlite")
        (native_dir / "DRAFT.bsproj").chmod(0o644)
        (native_dir / "sub-X_T1w.nii").write_bytes(b"nifti")
        (native_dir / "sub-X_T1w.nii").chmod(0o644)
        bp.finalize_bundle(native_dir)
        self.assertEqual(stat.S_IMODE(native_dir.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE((native_dir / "Relink.command").stat().st_mode), 0o700)
        self.assertFalse((native_dir / "SHA256SUMS").exists())
        for name in ("DRAFT.bsproj", "sub-X_T1w.nii"):
            self.assertEqual(stat.S_IMODE((native_dir / name).stat().st_mode), 0o600, name)

        # Verify picker.render guards study.window <= 0 without division by zero.
        s.window = 0.0
        img, box = picker.render(s, [32, 32, 32], VIEWS[0], 128, 128)
        self.assertEqual(img.size, (128, 128))
        self.assertGreater(s.window, 0.0)
