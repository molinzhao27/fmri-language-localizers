"""Synthetic scanner-space lesion, native viewer and transfer checks."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np
from PIL import Image

import brainsight_audit as audit
import brainsight_cortex as cortex
import brainsight_lesion as lesion_mod
import brainsight_plan as bp
import brainsight_surface as bridge
if __package__:
    from .test_curved_trajectory import sphere
else:
    from test_curved_trajectory import sphere


class LesionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        sphere(self.root)
        self.ref = nib.load(self.root / "fmriprep/sub-X/anat/sub-X_desc-preproc_T1w.nii.gz")
        self.folder = self.root / "lesion/sub-X"
        self.anat = self.folder / "anat"
        self.anat.mkdir(parents=True)
        self.worker = bridge.Worker()
        self.common = dict(subject="X", root=str(self.root))
        self.cache = str(self.root / "cache")
        self.center = [0, 0, 36]
        x, y, z = np.ogrid[-58:59, -58:59, -58:59]
        self.mask = (x*x + y*y + (z-36)**2 <= 9).astype(np.uint8)

    def save(self, data, source="nnunet", ref=None, *, write_metrics=True, metrics=None):
        file = self.anat / f"sub-X_space-T1w_desc-{source}_mask.nii.gz"
        bp.save_nii(file, data, self.ref if ref is None else ref)
        if write_metrics:
            self.write_metrics(file, source=source, extra=metrics)
        return file

    def write_metrics(self, file, *, source="nnunet", extra=None):
        payload = {"subject": "X", "source": source, "mask_sha256": bp.sha(file)}
        if extra:
            payload.update(extra)
        metrics_path = file.with_name(file.name.replace("mask.nii.gz", "metrics.json"))
        metrics_path.write_text(json.dumps(payload))
        return metrics_path

    def run_engine(self, cmd, **args):
        result = self.worker.run(cmd, dict(self.common, **args))
        json.dumps(result, allow_nan=False)
        return result

    def test_reviewed_precedence_and_cache_invalidation(self):
        automated = self.save(self.mask)
        prob = automated.with_name(automated.name.replace("mask", "probseg"))
        bp.save_nii(prob, self.mask.astype(np.float32), self.ref)
        auto = self.run_engine("load", cache=self.cache)
        self.assertTrue(auto["has_lesion"])
        self.assertEqual(auto["lesion"]["source"], "nnunet")
        self.assertEqual(auto["lesion"]["probseg_path"], str(prob))
        pick = self.run_engine("pick", map=bp.DEFAULT_MAP, ras=self.center, size=1)
        reviewed = self.save(np.roll(self.mask, 8, axis=0), "reviewed",
                             metrics=dict(volume_cm3=.123, caution_flags=["periventricular"]))
        load = self.run_engine("load", cache=self.cache)
        self.assertEqual(load["lesion"]["mask_path"], str(reviewed))
        self.assertEqual(load["lesion"]["source"], "reviewed")
        self.assertEqual(load["lesion"]["caution_flags"], ["periventricular"])
        self.assertTrue(load["lesion"]["very_small_lesion_lt10cm3"])
        new = self.run_engine("pick", map=bp.DEFAULT_MAP, ras=self.center, size=1)
        self.assertNotEqual(new["map_hash"], pick["map_hash"])
        self.assertFalse(new["in_lesion"])
        self.assertEqual(new["distance_to_lesion_mm"], 5)
        self.assertTrue(any("within 5 mm" in w for w in new["warnings"]))
        self.save(self.mask, "reviewed", write_metrics=False)
        with self.assertRaisesRegex(ValueError, "Stale lesion metrics"):
            self.run_engine("load", cache=self.cache)

    def test_cached_skin_is_bound_to_the_lesion(self):
        # The lesion takes part in the symmetry frame that shapes the nose.
        def skin():
            return bridge.Worker().run("landmarks", dict(self.common, cache=self.cache))["skin"]["path"]

        without = skin()
        self.assertEqual(skin(), without)
        self.save(self.mask)
        first = skin()
        self.assertNotEqual(first, without)
        self.assertEqual(skin(), first)
        self.save(np.roll(self.mask, 4, 1))
        self.assertNotIn(skin(), (without, first))
        shutil.rmtree(self.folder)
        self.assertEqual(skin(), without)

    def test_nearest_neighbor_flipped_coarse_grid(self):
        a = np.diag([-2., 2., 2., 1.])
        a[:3, 3] = [58, -58, -58]
        coarse = np.zeros((59, 59, 59), np.uint8)
        coarse[27, 29, 47] = 1
        self.save(coarse, ref=nib.Nifti1Image(coarse, a))
        study = bp.Study("X", self.root)
        mask = study.lesion.mask
        self.assertEqual(mask.shape, study.ref.shape)
        self.assertEqual(mask.dtype, np.uint8)
        expected = np.zeros_like(mask)
        expected[62:64, 57:59, 93:95] = 1
        np.testing.assert_array_equal(mask, expected)
        self.assertAlmostEqual(study.lesion.info["volume_cm3"], .008)
        self.assertTrue(any("Lesion mask grid differs from preprocessed T1w" in w for w in study.lesion.warnings))

    def test_raw_t1_transform_and_empty_override(self):
        self.save(self.mask, metrics=dict(input_t1w="rawdata/sub-X/anat/sub-X_T1w.nii.gz"))
        transform = self.root / "fmriprep/sub-X/anat/sub-X_from-orig_to-T1w_mode-image_xfm.txt"
        transform.write_text("#Insight Transform File V1.0\nTransform: AffineTransform_double_3_3\n"
                             "Parameters: 1 0 0 0 1 0 0 0 1 5 0 0\nFixedParameters: 4 5 6\n")
        study = bp.Study("X", self.root)
        np.testing.assert_array_equal(study.lesion.mask, np.roll(self.mask, 5, axis=0))
        self.assertIn(study.source_key(transform), study.inputs_hash)
        # Fail closed when a reviewed mask lacks its own desc-reviewed_metrics.json.
        self.save(self.mask, "reviewed", write_metrics=False)
        with self.assertRaisesRegex(ValueError, "Missing lesion metrics"):
            bp.Study("X", self.root)
        # Once reviewed metrics exist (even without input_t1w), fall back to nnunet metrics for orig->T1w xfm.
        self.save(self.mask, "reviewed")
        reviewed_study = bp.Study("X", self.root)
        np.testing.assert_array_equal(reviewed_study.lesion.mask, np.roll(self.mask, 5, axis=0))
        self.save(np.zeros_like(self.mask), "reviewed")
        pick = self.run_engine("pick", map=bp.DEFAULT_MAP, ras=self.center, size=1)
        self.assertFalse(pick["in_lesion"])
        self.assertIsNone(pick["distance_to_lesion_mm"])

    def test_missing_or_incomplete_lesion_metrics_fails_closed(self):
        mask_file = self.save(self.mask, write_metrics=False)
        with self.assertRaisesRegex(ValueError, "Missing lesion metrics"):
            bp.Study("X", self.root)
        digest = bp.sha(mask_file)
        metrics_path = mask_file.with_name(mask_file.name.replace("mask.nii.gz", "metrics.json"))
        for label, payload in (
            ("empty_dict", {}),
            ("missing_sha256", {"subject": "X", "source": "nnunet"}),
            ("wrong_sha256", {"subject": "X", "source": "nnunet", "mask_sha256": "0" * 64}),
            ("missing_subject", {"source": "nnunet", "mask_sha256": digest}),
            ("wrong_subject", {"subject": "Y", "source": "nnunet", "mask_sha256": digest}),
            ("missing_source", {"subject": "X", "mask_sha256": digest}),
            ("wrong_source", {"subject": "X", "source": "reviewed", "mask_sha256": digest}),
        ):
            with self.subTest(case=label):
                metrics_path.write_text(json.dumps(payload))
                with self.assertRaisesRegex(ValueError, "Stale lesion metrics"):
                    bp.Study("X", self.root)

    def test_orig_to_t1w_xfm_scoped_to_selected_session_and_fallback_when_input_t1w_empty(self):
        # Convert the fixture's anat folder into a two-session study (ses-01 and ses-02).
        src_anat = self.root / "fmriprep/sub-X/anat"
        ses1_anat = self.root / "fmriprep/sub-X/ses-01/anat"
        ses2_anat = self.root / "fmriprep/sub-X/ses-02/anat"
        ses1_anat.mkdir(parents=True)
        ses2_anat.mkdir(parents=True)
        for f in list(src_anat.iterdir()):
            for ses, dest in (("ses-01", ses1_anat), ("ses-02", ses2_anat)):
                shutil.copyfile(f, dest / f.name.replace("sub-X_", f"sub-X_{ses}_", 1))
        shutil.rmtree(src_anat)

        def write_xfm(anat_dir, name, shift_x):
            xfm = anat_dir / name
            xfm.write_text("#Insight Transform File V1.0\nTransform: AffineTransform_double_3_3\n"
                           f"Parameters: 1 0 0 0 1 0 0 0 1 {shift_x} 0 0\nFixedParameters: 0 0 0\n")
            return xfm

        xfm1 = write_xfm(ses1_anat, "sub-X_ses-01_from-orig_to-T1w_mode-image_xfm.txt", 4)
        write_xfm(ses2_anat, "sub-X_ses-02_from-orig_to-T1w_mode-image_xfm.txt", -6)
        self.save(self.mask, metrics=dict(input_t1w="rawdata/sub-X/ses-01/anat/sub-X_ses-01_T1w.nii.gz"))
        # Must use ses-01's transform without ambiguity or bleed from ses-02.
        s1 = bp.Study("X", self.root, anat_session="ses-01")
        np.testing.assert_array_equal(s1.lesion.mask, np.roll(self.mask, 4, axis=0))
        self.assertIn(s1.source_key(xfm1), s1.inputs_hash)
        # Removing ses-01's transform must NOT grab ses-02's transform.
        xfm1.unlink()
        s1_missing = bp.Study("X", self.root, anat_session="ses-01")
        np.testing.assert_array_equal(s1_missing.lesion.mask, self.mask)
        self.assertTrue(any("No orig->T1w ITK transform found" in w for w in s1_missing.lesion.warnings))

        # Empty input_t1w + differing mask affine: check selected anat dir for ITK transform, else warn.
        shifted_aff = self.ref.affine.copy()
        shifted_aff[0, 3] -= 2.0
        self.save(self.mask, ref=nib.Nifti1Image(self.mask, shifted_aff))
        s1_warn = bp.Study("X", self.root, anat_session="ses-01")
        self.assertTrue(any("Lesion mask grid differs from preprocessed T1w" in w
                            for w in s1_warn.lesion.warnings))
        xfm1 = write_xfm(ses1_anat, "sub-X_ses-01_from-orig_to-T1w_mode-image_xfm.txt", 4)
        s1_xfm = bp.Study("X", self.root, anat_session="ses-01")
        self.assertIn(s1_xfm.source_key(xfm1), s1_xfm.inputs_hash)
        self.assertFalse(any("No orig->T1w ITK transform" in w or "Lesion mask grid differs" in w
                             for w in s1_xfm.lesion.warnings))
        # Net shift = -2 mm (shifted_aff) + 4 mm (xfm1) = +2 mm along x.
        np.testing.assert_array_equal(s1_xfm.lesion.mask, np.roll(self.mask, 2, axis=0))

    def test_invalid_masks_never_fall_back(self):
        self.save(self.mask)
        reviewed_path = self.anat / "sub-X_space-T1w_desc-reviewed_mask.nii.gz"
        for invalid in (2., np.nan):
            bad = self.mask.astype(np.float32)
            bad[0, 0, 0] = invalid
            image = nib.Nifti1Image(bad, self.ref.affine, self.ref.header.copy())
            image.set_data_dtype(np.float32)
            nib.save(image, reviewed_path)
            self.write_metrics(reviewed_path, source="reviewed")
            with self.assertRaisesRegex(ValueError, "binary|invalid intensities"):
                bp.Study("X", self.root)
        a = self.ref.affine.copy()
        a[0, 3] += 57
        self.save(self.mask, "reviewed", nib.Nifti1Image(self.mask, a))
        with self.assertRaisesRegex(ValueError, "outside"):
            bp.Study("X", self.root)

    def test_exact_distances_and_curved_nodes(self):
        self.save(self.mask)
        pick = self.run_engine("pick", map=bp.DEFAULT_MAP, ras=self.center, size=3, spacing=6.,
                               curved=True, trajectory=True, angle=21.)
        self.assertTrue(pick["in_lesion"])
        self.assertEqual(pick["distance_to_lesion_mm"], 0)
        self.assertTrue(any("inside lesion" in w for w in pick["warnings"]))
        self.assertTrue(any("Grid node" in w and "within 5 mm" in w for w in pick["warnings"]))
        points = np.argwhere(self.mask) - 58
        study = self.worker.study
        for ras in ([7, 7, 36], [2, 0, 34], [9.2, 1.3, 37.1]):
            sample = study.lesion.sample(ras, study.voxel(ras))
            expected = np.linalg.norm(points - ras, axis=1).min()
            self.assertAlmostEqual(sample["distance_to_lesion_mm"], expected)
            self.assertEqual(sample["in_lesion"], expected == 0)
        for node in pick["grid_points"]:
            expected = np.linalg.norm(points - node["ras"], axis=1).min()
            self.assertAlmostEqual(node["distance_to_lesion_mm"], expected)
            self.assertEqual(node["in_lesion"], expected == 0)
        self.assertIs(study.lesion.distances, study.for_map(bp.DEFAULT_MAP).lesion.distances)

    def test_all_slice_planes_and_absent_mask(self):
        def rendered(**options):
            result = self.run_engine("slices", ras=self.center, out=self.cache, **options)
            images = []
            for plane in ("axial", "coronal", "sagittal"):
                with Image.open(result[plane]["path"]) as png:
                    images.append(np.array(png))
            return images

        original = rendered()
        self.save(self.mask)
        hidden, visible, default = rendered(show_lesion=False), rendered(show_lesion=True), rendered()
        for i in range(3):
            np.testing.assert_array_equal(original[i], hidden[i])
            np.testing.assert_array_equal(visible[i], default[i])
            self.assertTrue(np.any(np.all(visible[i] == [255, 39, 193], axis=-1)))
            self.assertFalse(np.array_equal(visible[i], hidden[i]))
        with self.assertRaisesRegex(ValueError, "boolean"):
            rendered(show_lesion="false")

    def test_native_gifti_and_volume_projection(self):
        anat = self.root / "fmriprep/sub-X/anat"
        faces = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]
        mask = np.zeros_like(self.mask)
        mask[24, 58, 58] = 1
        mask[92, 58, 58] = 1
        saved = self.save(mask)
        digest = bp.sha(saved)
        for h, side in (("L", -1), ("R", 1)):
            for kind, depth in (("white", 32), ("pial", 36)):
                vertices = np.array([[depth, 0, 0], [depth, 5, 0], [depth, 0, 5], [depth-1, 4, 4]])
                vertices[:, 0] *= side
                bridge._save_gifti_surface(anat / f"sub-X_hemi-{h}_{kind}.surf.gii", vertices, faces)
        surf = self.folder / "surf"
        surf.mkdir()
        path = surf / "sub-X_hemi-R_space-fsnative_desc-lesion_mask.func.gii"
        # M1: untagged GIFTI (missing provenance metadata) must fall back to volume projection ([1,0,0,0]).
        untagged = nib.gifti.GiftiDataArray(np.array([0, 1, 1, 0], np.float32))
        nib.save(nib.gifti.GiftiImage(darrays=[untagged]), path)
        load_untagged = self.run_engine("load", cache=self.cache)
        self.assertEqual(Path(load_untagged["meshes"]["R"]["lesion_path"]).read_bytes(), bytes([1, 0, 0, 0]))
        # Matching provenance & agreeing geometry (Dice >= 0.5): GIFTI is used.
        agreeing = nib.gifti.GiftiDataArray(np.array([1, 1, 0, 0], np.float32))
        img = nib.gifti.GiftiImage(darrays=[agreeing])
        img.meta["LesionMaskSHA256"] = digest
        img.meta["LesionSource"] = "nnunet"
        nib.save(img, path)
        load = self.run_engine("load", cache=self.cache)
        for h, expected in (("L", [1, 0, 0, 0]), ("R", [1, 1, 0, 0])):
            desc = load["meshes"][h]
            self.assertTrue(desc["native"])
            self.assertEqual(Path(desc["lesion_path"]).read_bytes(), bytes(expected))
        # M2: severely disagreeing GIFTI (Dice 0) falls back to volume projection even with matching SHA.
        disagree = nib.gifti.GiftiImage(darrays=[untagged])
        disagree.meta["LesionMaskSHA256"] = digest
        disagree.meta["LesionSource"] = "nnunet"
        nib.save(disagree, path)
        self.assertEqual(Path(self.run_engine("load", cache=self.cache)["meshes"]["R"]["lesion_path"]).read_bytes(),
                         bytes([1, 0, 0, 0]))
        # Stale SHA falls back to volume projection.
        stale = nib.gifti.GiftiImage(darrays=[agreeing])
        stale.meta["LesionMaskSHA256"] = "old"
        stale.meta["LesionSource"] = "nnunet"
        nib.save(stale, path)
        updated = self.run_engine("load", cache=self.cache)
        self.assertEqual(Path(updated["meshes"]["R"]["lesion_path"]).read_bytes(), bytes([1, 0, 0, 0]))
        # Invalid NaN values with matching metadata fail closed.
        bad = nib.gifti.GiftiDataArray(np.array([1, 1, np.nan, 0], np.float32))
        bad_img = nib.gifti.GiftiImage(darrays=[bad])
        bad_img.meta["LesionMaskSHA256"] = digest
        bad_img.meta["LesionSource"] = "nnunet"
        nib.save(bad_img, path)
        with self.assertRaisesRegex(ValueError, "vertex mask"):
            self.run_engine("load", cache=self.cache)

    def test_discover_survives_broken_lesion_symlink(self):
        broken = self.anat / "sub-X_space-T1w_desc-reviewed_mask.nii.gz"
        broken.symlink_to(self.anat / "missing_target.nii.gz")
        result = self.worker.run("discover", {"root": str(self.root)})
        self.assertEqual(len(result["subjects"]), 1)
        self.assertTrue(result["subjects"][0]["has_lesion"])
        self.assertIn("Unreadable lesion mask", result["subjects"][0]["lesion_error"])
        with self.assertRaisesRegex(ValueError, "Unreadable lesion mask"):
            self.run_engine("load", cache=self.cache)

    def export(self, lesion, *, allow_lesion_proximity=None, folder=None):
        if lesion:
            self.save(self.mask)
        folder = self.root / "draft" if folder is None else folder
        target = dict(key=bp.DEFAULT_MAP, ras=self.center, size=3, spacing=6.)
        if allow_lesion_proximity is not None:
            target["allow_lesion_proximity"] = allow_lesion_proximity
        request = dict(targets=[target, dict(target, curved=True, trajectory=True)])
        result = self.run_engine("export", request=request, images_only=True, out=str(folder))
        plan = json.loads((folder / "plan.json").read_text())
        with (folder / "grid.tsv").open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        return folder, plan, rows, result

    def test_images_export_hashes_geometry_and_audit(self):
        self.save(self.mask)
        blocked = self.root / "blocked_draft"
        for flag in (None, False):
            with self.subTest(allow_lesion_proximity=flag):
                with self.assertRaisesRegex(
                    ValueError,
                    r"Target 'R-precentral' is inside or within 5 mm of the lesion; "
                    r"confirm lesion override before exporting\.",
                ):
                    self.export(False, allow_lesion_proximity=flag, folder=blocked)
                self.assertFalse(blocked.exists())
                self.assertFalse(blocked.with_suffix(".zip").exists())
        folder, plan, rows, result = self.export(False, allow_lesion_proximity=True)
        expected_overrides = [t["name"] for t in plan["targets"]]
        self.assertEqual(result["summary"]["lesion_overrides"], expected_overrides)
        self.assertEqual(result["summary"]["overrides"], [])
        self.assertEqual(plan["summary"]["lesion_overrides"], expected_overrides)
        self.assertIn("Brainsight 2.5", (folder / "READ-ME.txt").read_text())
        file = folder / "lesion_mask.nii.gz"
        image = nib.load(file)
        self.assertTrue(bp.same_grid(image, nib.load(folder / plan["anatomy"])))
        self.assertEqual(image.get_data_dtype(), np.uint8)
        np.testing.assert_array_equal(np.asarray(image.dataobj), self.mask)
        self.assertFalse((folder / "SHA256SUMS").exists())
        self.assertEqual(plan["images"][file.name], bp.sha(file))
        self.assertEqual(plan["lesion"]["source"], "nnunet")
        self.assertTrue(any("inside lesion" in w for w in plan["lesion"]["warnings"]))
        self.assertTrue(all(t["in_lesion"] for t in plan["targets"]))
        self.assertEqual(len(rows), 18)
        for row, node in zip(rows, (n for g in plan["grids"] for n in g["nodes"]), strict=True):
            self.assertEqual(int(row["in_lesion"]), node["in_lesion"])
            self.assertAlmostEqual(float(row["distance_to_lesion_mm"]), node["distance_to_lesion_mm"], places=4)
        result = subprocess.run([sys.executable, audit.__file__, folder], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["grid_nodes"], 18)
        with file.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "changed master"):
            audit.check_transfer(folder)

    def test_lesion_proximity_gate_curved_grid_nodes_and_direct_export_defense(self):
        # Shift lesion so centre [0, 0, 36] is > 5 mm clear (distance ~7 mm),
        # while a curved 3x3 grid with spacing 8 mm lands a node within 5 mm of the lesion.
        shifted = np.roll(self.mask, 10, axis=0)  # lesion centered at x=+10, radius 3 -> edge at x=+7
        self.save(shifted)
        pick = self.run_engine("pick", map=bp.DEFAULT_MAP, ras=self.center, size=3, spacing=8.,
                               curved=True, trajectory=True)
        self.assertFalse(pick["in_lesion"])
        self.assertGreater(pick["distance_to_lesion_mm"], 5.0)
        self.assertTrue(any(p["distance_to_lesion_mm"] <= 5.0 for p in pick["grid_points"]))

        # Point target at center (size=1) is > 5 mm clear -> exports without lesion override.
        clear_out = self.root / "clear_point"
        clear_res = self.run_engine(
            "export",
            request=dict(targets=[dict(key=bp.DEFAULT_MAP, ras=self.center, size=1, name="ClearSite")]),
            images_only=True, out=str(clear_out),
        )
        self.assertEqual(clear_res["summary"]["lesion_overrides"], [])

        # Non-boolean allow_lesion_proximity is rejected.
        with self.assertRaisesRegex(ValueError, "allow_lesion_proximity must be an explicit boolean"):
            self.run_engine(
                "export",
                request=dict(targets=[dict(key=bp.DEFAULT_MAP, ras=self.center, size=3, spacing=8.,
                                           curved=True, trajectory=True, name="CurvedNear",
                                           allow_lesion_proximity="yes")]),
                images_only=True, out=str(self.root / "bad_bool"),
            )

        # Curved grid whose off-center node enters <= 5 mm must be blocked without override.
        grid_target = dict(key=bp.DEFAULT_MAP, ras=self.center, size=3, spacing=8.,
                           curved=True, trajectory=True, name="CurvedNear")
        blocked_out = self.root / "curved_blocked"
        with self.assertRaisesRegex(
            ValueError,
            r"Target 'CurvedNear' is inside or within 5 mm of the lesion; "
            r"confirm lesion override before exporting\.",
        ):
            self.run_engine("export", request=dict(targets=[grid_target]),
                            images_only=True, out=str(blocked_out))
        self.assertFalse(blocked_out.exists())

        # With allow_lesion_proximity=True, curved grid exports and records lesion_overrides.
        allowed_out = self.root / "curved_allowed"
        allowed_res = self.run_engine(
            "export",
            request=dict(targets=[dict(grid_target, allow_lesion_proximity=True)]),
            images_only=True, out=str(allowed_out),
        )
        self.assertEqual(allowed_res["summary"]["lesion_overrides"], ["DRAFT_01_CurvedNear"])
        self.assertEqual(allowed_res["summary"]["overrides"], [])
        saved_plan = json.loads((allowed_out / "plan.json").read_text())
        self.assertEqual(saved_plan["summary"]["lesion_overrides"], ["DRAFT_01_CurvedNear"])

        # Defense-in-depth in brainsight_plan._write: stripping allow_lesion_proximity from a drafted item fails.
        study = bp.Study("X", self.root)
        study.select(bp.DEFAULT_MAP)
        item = study.draft("R-precentral", 3.1, point=study.voxel(self.center), size=3, spacing=8.,
                           curved=True, trajectory=True, name="DirectCheck", allow_lesion_proximity=True)
        tampered = dict(item)
        tampered.pop("allow_lesion_proximity")
        tampered_out = self.root / "tampered_direct"
        with self.assertRaisesRegex(
            ValueError,
            r"Target 'DirectCheck' is inside or within 5 mm of the lesion; "
            r"confirm lesion override before exporting\.",
        ):
            bp.export(study, [tampered], [], tampered_out, native=False)
        self.assertFalse(tampered_out.exists())

    def test_absent_lesion_export_and_load(self):
        load = self.run_engine("load", cache=self.cache)
        self.assertFalse(load["has_lesion"])
        self.assertIsNone(load["lesion"])
        self.assertTrue(all("lesion_path" not in mesh for mesh in load["meshes"].values()))
        folder, plan, rows, result = self.export(False)
        self.assertEqual(result["summary"]["lesion_overrides"], [])
        self.assertFalse((folder / "lesion_mask.nii.gz").exists())
        self.assertNotIn("lesion", plan)
        self.assertNotIn("nodes", plan["grids"][0])
        self.assertNotIn("in_lesion", rows[0])
        self.assertNotIn("distance_to_lesion_mm", plan["targets"][0])
        self.assertTrue(audit.check_transfer(folder)["images_only"])

    def test_lesion_export_with_review_only_override_passes_audit(self):
        self.save(self.mask)
        folder = self.root / "draft_review_only"
        target = dict(key=bp.DEFAULT_MAP, ras=self.center, size=1, threshold=99.0, allow_below_threshold=True)
        # allow_below_threshold alone must NOT bypass the lesion proximity gate.
        with self.assertRaisesRegex(
            ValueError,
            r"Target 'R-precentral' is inside or within 5 mm of the lesion; "
            r"confirm lesion override before exporting\.",
        ):
            self.run_engine("export", request=dict(targets=[target]), images_only=True, out=str(folder))
        self.assertFalse(folder.exists())
        result = self.run_engine(
            "export",
            request=dict(targets=[dict(target, allow_lesion_proximity=True)]),
            images_only=True, out=str(folder),
        )
        plan = json.loads((folder / "plan.json").read_text())
        self.assertEqual(result["summary"]["overrides"], ["DRAFT_01_R-precentral"])
        self.assertEqual(result["summary"]["lesion_overrides"], ["DRAFT_01_R-precentral"])
        self.assertEqual(plan["summary"]["overrides"], ["DRAFT_01_R-precentral"])
        self.assertEqual(plan["summary"]["lesion_overrides"], ["DRAFT_01_R-precentral"])
        self.assertTrue(any("review_file" in m for m in plan["maps"]))
        self.assertTrue(audit.check_transfer(folder)["images_only"])

    def test_ray_through_lesion_warning_and_clearance_message(self):
        # Superficial lesion cavity directly along the trajectory shaft [0,0,36] -> [0,0,50],
        # while the target itself at [0,0,36] stays >5 mm clear (edge at z=42, distance=6 mm).
        x, y, z = np.ogrid[-58:59, -58:59, -58:59]
        shaft_lesion = (x*x + y*y + (z - 44)**2 <= 4).astype(np.uint8)
        self.save(shaft_lesion)
        study = bp.Study("X", self.root)
        # Tightened voxel-surface clearance warning mentions up to ~0.9 mm (1 mm voxel corner).
        self.assertTrue(any("up to ~0.9 mm (1 mm voxel corner)" in w for w in study.lesion.warnings),
                        study.lesion.warnings)
        self.assertEqual(study.lesion.ray_distance([0., 0., 36.], [0., 0., 50.]), 0.0)
        pick = self.run_engine("pick", map=bp.DEFAULT_MAP, ras=self.center, size=1, trajectory=True)
        self.assertFalse(pick["in_lesion"])
        self.assertGreater(pick["distance_to_lesion_mm"], 5.0)
        self.assertEqual(pick["ray_distance_to_lesion_mm"], 0.0)
        self.assertTrue(any("trajectory ray intersects lesion cavity" in w for w in pick["warnings"]),
                        pick["warnings"])
        # Direct proximity_warnings call with lesion= also detects ray intersection without precomputed key.
        direct = lesion_mod.proximity_warnings(
            {"ras": self.center, "scalp_ras": [0., 0., 50.], "in_lesion": False, "distance_to_lesion_mm": 6.0},
            [], lesion=study.lesion,
        )
        self.assertTrue(any("trajectory ray intersects lesion cavity" in w for w in direct), direct)

        # Grazing lesion 1.0 mm from the trajectory shaft (center at x=3, radius 2 -> edge at x=1).
        grazing = ((x - 3)**2 + y*y + (z - 44)**2 <= 4).astype(np.uint8)
        self.save(grazing, "reviewed")
        study2 = bp.Study("X", self.root)
        self.assertAlmostEqual(study2.lesion.ray_distance([0., 0., 36.], [0., 0., 50.]), 1.0, places=5)
        pick2 = self.run_engine("pick", map=bp.DEFAULT_MAP, ras=self.center, size=1, trajectory=True)
        self.assertFalse(pick2["in_lesion"])
        self.assertGreater(pick2["distance_to_lesion_mm"], 5.0)
        self.assertTrue(any("trajectory ray passes within 2 mm of lesion" in w for w in pick2["warnings"]),
                        pick2["warnings"])

        # Distant lesion (center at x=10, radius 2 -> 8 mm from shaft) emits no ray warning.
        far = ((x - 10)**2 + y*y + (z - 44)**2 <= 4).astype(np.uint8)
        self.save(far, "reviewed")
        pick3 = self.run_engine("pick", map=bp.DEFAULT_MAP, ras=self.center, size=1, trajectory=True)
        self.assertFalse(any("trajectory ray" in w for w in pick3["warnings"]), pick3["warnings"])

    def test_disagreeing_lesion_gifti_emits_warning_and_no_white_inner_projection(self):
        anat = self.root / "fmriprep/sub-X/anat"
        faces = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]
        # Place lesion voxel at x=34 (1 mm inward from mid at x=35, pial at x=36, no white surface).
        # Use a pyramid whose apex at vertex 0 has outward normal along +x (R) / -x (L).
        mask = np.zeros_like(self.mask)
        mask[58 + 34, 58, 58] = 1
        saved = self.save(mask)
        digest = bp.sha(saved)
        for h, side in (("L", -1), ("R", 1)):
            for kind, depth in (("midthickness", 35), ("pial", 36)):
                vertices = np.array([[depth, 0, 0], [depth - 2, 3, 0], [depth - 2, -2, 3], [depth - 2, -2, -3]])
                vertices[:, 0] *= side
                bridge._save_gifti_surface(anat / f"sub-X_hemi-{h}_{kind}.surf.gii", vertices, faces)
        surf = self.folder / "surf"
        surf.mkdir()
        path = surf / "sub-X_hemi-R_space-fsnative_desc-lesion_mask.func.gii"
        disagree = nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(np.array([0, 1, 1, 0], np.float32))])
        disagree.meta["LesionMaskSHA256"] = digest
        disagree.meta["LesionSource"] = "nnunet"
        nib.save(disagree, path)

        study = bp.Study("X", self.root)
        mesh_r = cortex.hemisphere(study, "R")
        self.assertIsNone(mesh_r.white)
        # Without white surface, _project_lesion samples from mid - 1.5*normals to pial and hits vertex 0.
        projected = cortex._project_lesion(study, mesh_r)
        self.assertEqual(projected.tolist(), [1, 0, 0, 0])
        warn_list = []
        with self.assertWarnsRegex(UserWarning, r"Dice=0\.000 < 0\.50"):
            verts = cortex.lesion_vertices(study, "R", mesh_r, warnings=warn_list)
        self.assertEqual(verts.tolist(), [1, 0, 0, 0])
        self.assertEqual(len(warn_list), 1)
        self.assertTrue(any("Dice=0.000 < 0.50" in w for w in study.lesion.warnings))


if __name__ == "__main__":
    unittest.main()
