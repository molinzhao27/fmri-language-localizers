"""Synthetic scanner-space lesion, native viewer and transfer checks."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np
from PIL import Image

import brainsight_audit as audit
import brainsight_plan as bp
import brainsight_surface as bridge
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

    def save(self, data, source="nnunet", ref=None):
        file = self.anat / f"sub-X_space-T1w_desc-{source}_mask.nii.gz"
        bp.save_nii(file, data, self.ref if ref is None else ref)
        return file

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
        reviewed = self.save(np.roll(self.mask, 8, axis=0), "reviewed")
        metrics = reviewed.with_name(reviewed.name.replace("mask.nii.gz", "metrics.json"))
        metrics.write_text(json.dumps(dict(source="reviewed", mask_sha256=bp.sha(reviewed),
                                           volume_cm3=.123, caution_flags=["periventricular"])))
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
        self.save(self.mask, "reviewed")
        with self.assertRaisesRegex(ValueError, "Stale lesion metrics"):
            self.run_engine("load", cache=self.cache)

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

    def test_raw_t1_transform_and_empty_override(self):
        file = self.save(self.mask)
        metrics = file.with_name(file.name.replace("mask.nii.gz", "metrics.json"))
        metrics.write_text(json.dumps(dict(input_t1w="rawdata/sub-X/anat/sub-X_T1w.nii.gz",
                                           mask_sha256=bp.sha(file))))
        transform = self.root / "fmriprep/sub-X/anat/sub-X_from-orig_to-T1w_mode-image_xfm.txt"
        transform.write_text("#Insight Transform File V1.0\nTransform: AffineTransform_double_3_3\n"
                             "Parameters: 1 0 0 0 1 0 0 0 1 5 0 0\nFixedParameters: 4 5 6\n")
        study = bp.Study("X", self.root)
        np.testing.assert_array_equal(study.lesion.mask, np.roll(self.mask, 5, axis=0))
        self.assertIn(study.source_key(transform), study.inputs_hash)
        # H1 regression: a reviewed mask without its own metrics file must still apply the orig->T1w xfm.
        self.save(self.mask, "reviewed")
        reviewed_study = bp.Study("X", self.root)
        np.testing.assert_array_equal(reviewed_study.lesion.mask, np.roll(self.mask, 5, axis=0))
        self.save(np.zeros_like(self.mask), "reviewed")
        pick = self.run_engine("pick", map=bp.DEFAULT_MAP, ras=self.center, size=1)
        self.assertFalse(pick["in_lesion"])
        self.assertIsNone(pick["distance_to_lesion_mm"])

    def test_invalid_masks_never_fall_back(self):
        self.save(self.mask)
        for invalid in (2., np.nan):
            bad = self.mask.astype(np.float32)
            bad[0, 0, 0] = invalid
            image = nib.Nifti1Image(bad, self.ref.affine, self.ref.header.copy())
            image.set_data_dtype(np.float32)
            nib.save(image, self.anat / "sub-X_space-T1w_desc-reviewed_mask.nii.gz")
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

    def export(self, lesion):
        if lesion:
            self.save(self.mask)
        folder = self.root / "draft"
        target = dict(key=bp.DEFAULT_MAP, ras=self.center, size=3, spacing=6.)
        request = dict(targets=[target, dict(target, curved=True, trajectory=True)])
        self.run_engine("export", request=request, images_only=True, out=str(folder))
        plan = json.loads((folder / "plan.json").read_text())
        with (folder / "grid.tsv").open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        return folder, plan, rows

    def test_images_export_hashes_geometry_and_audit(self):
        folder, plan, rows = self.export(True)
        self.assertIn("Brainsight 2.6b", (folder / "READ-ME.txt").read_text())
        file = folder / "lesion_mask.nii.gz"
        image = nib.load(file)
        self.assertTrue(bp.same_grid(image, nib.load(folder / plan["anatomy"])))
        self.assertEqual(image.get_data_dtype(), np.uint8)
        np.testing.assert_array_equal(np.asarray(image.dataobj), self.mask)
        self.assertIn(f"{bp.sha(file)}  {file.name}", (folder / "SHA256SUMS").read_text())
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

    def test_absent_lesion_export_and_load(self):
        load = self.run_engine("load", cache=self.cache)
        self.assertFalse(load["has_lesion"])
        self.assertIsNone(load["lesion"])
        self.assertTrue(all("lesion_path" not in mesh for mesh in load["meshes"].values()))
        folder, plan, rows = self.export(False)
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
        self.run_engine("export", request=dict(targets=[target]), images_only=True, out=str(folder))
        plan = json.loads((folder / "plan.json").read_text())
        self.assertTrue(any("review_file" in m for m in plan["maps"]))
        self.assertTrue(audit.check_transfer(folder)["images_only"])


if __name__ == "__main__":
    unittest.main()
