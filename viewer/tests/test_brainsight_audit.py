"""Regression checks for offline display measurements and the Mac transfer workflow."""

from contextlib import closing
import json
import os
from pathlib import Path
import plistlib
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np
from PIL import Image

import brainsight_audit as audit
from brainsight_phantom import phantom
from brainsight_plan import DEFAULT_DERIV, sha

TEST_ROOT = DEFAULT_DERIV / "brainsight"
CAPTURE = TEST_ROOT / "geometry-opening-v20.png"


class DisplayTests(unittest.TestCase):
    def test_match_is_one_to_one(self):
        sites = np.array([[80., 12.], [70., 22.], [81., 32.]])
        errors = audit.match(sites, sites[::-1] + [0.3, 0.4])
        np.testing.assert_allclose(errors, 0.5)

    def test_rejects_reflected_displaced_duplicate_and_missing_points(self):
        sites = np.array([[80., 12.], [70., 22.], [81., 32.]])
        displaced = sites.copy()
        displaced[1, 0] += 3
        for points in (sites * [-1, 1], displaced, sites[[0, 0, 2]], sites[:-1]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                audit.match(sites, points)

    def check_opening(self, folder, path):
        result = audit.check_capture(folder, path)
        self.assertEqual(result["views"]["transverse"]["locations"], 9)
        self.assertEqual(result["views"]["coronal"]["locations"], 1)
        for view in result["views"].values():
            self.assertLess(view["max_px"], 1.0)
            self.assertLess(view["crosshair_error_px"], 1.0)

    def test_synthetic_opening_measurement(self):
        # A pixel fixture for the detector, independent of any navigator capture.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve() / "geometry"
            phantom(folder, native=False)
            image = nib.load(folder / "test_anatomy.nii")
            data = np.asarray(image.dataobj)
            view = np.zeros((1200, 1800, 3), np.uint8)
            grid = [(-31 + 8*i - 6*j, 17 + 6*i + 8*j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
            for column, (section, axes, sites) in enumerate((
                (data[72, :, :], [1, 2], []), (data[:, 96, :], [0, 2], [(24, -16)]),
                (data[:, :, 72], [0, 1], grid),
            )):
                body = (section[::-1, ::-1].T > 0).repeat(3, 0).repeat(3, 1)
                height, width = body.shape
                left = 600 * column + 5
                panel = view[5:5 + height, left:left + width]
                panel[body] = 25
                panel[height // 2, :] = panel[:, width // 2] = (0, 255, 0)
                y, x = np.ogrid[:height, :width]
                for site in sites:
                    i, j = np.array(site) - image.affine[axes, 3]
                    px, py = width - 2 - 3*i, height - 2 - 3*j
                    panel[(x - px)**2 + (y - py)**2 <= 25] = (255, 0, 0)
            path = folder / "synthetic.png"
            Image.fromarray(view).save(path)
            self.check_opening(folder, path)

            # Display P3 color-managed captures may shift RGB by +/-2.
            shifted = view.copy()
            body_px = np.all(view == 25, axis=2)
            green_px = (view[:, :, 0] == 0) & (view[:, :, 1] == 255) & (view[:, :, 2] == 0)
            shifted[body_px] = (24, 26, 23)
            shifted[green_px] = (2, 253, 1)
            p3_path = folder / "synthetic_p3.png"
            Image.fromarray(shifted).save(p3_path)
            self.check_opening(folder, p3_path)

    @unittest.skipUnless(CAPTURE.is_file(), "requires a fresh Brainsight 2.5 Targets screenshot")
    def test_saved_opening(self):
        self.check_opening(TEST_ROOT / "geometry-test", CAPTURE)


class TransferTests(unittest.TestCase):
    def check_phantom_alignment(self, folder, store):
        # Decode the transferred poles independently using the known phantom origin.
        with closing(sqlite3.connect(store)) as db:
            (blob, box), = db.execute("SELECT ZMESH, ZBOX1 FROM ZRECONSTRUCTION WHERE Z_ENT=47 AND ZTYPE=2")
        self.assertIsNotNone(box)
        archive = plistlib.loads(blob)
        objects = archive["$objects"]
        header = objects[archive["$top"]["root"].data]
        points = np.frombuffer(objects[header["points"].data]["NS.data"], "<f8").reshape(-1, 3)
        ras = [72., 73., -59.] + points * [-1., -1., 1.]
        poles = np.array([[-31., 17., 13.], [24., -23., -16.]])
        for pole in poles:
            self.assertEqual(np.count_nonzero(np.all(ras == pole, axis=1)), 1)
        for name, values in (("test_anatomy", [1000, 1000]), ("TestAtlas", [1, 2]),
                             ("TestZ", [5, 8]), ("LeftSphere", [1, 0])):
            image = nib.load(folder / (name + ".nii"))
            voxels = nib.affines.apply_affine(np.linalg.inv(image.affine), poles)
            np.testing.assert_array_equal(voxels, voxels.astype(int))
            np.testing.assert_array_equal(np.asarray(image.dataobj)[tuple(voxels.astype(int).T)], values)

    def test_only_bookmark_changes_are_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = [Path(tmp).resolve() / name for name in ("orig", "moved")]
            for path in (a, b):
                with closing(sqlite3.connect(path)) as db, db:
                    db.execute("CREATE TABLE ZFILEREFERENCE(Z_PK INTEGER PRIMARY KEY, ZBOOKMARK BLOB, "
                               "ZLASTKNOWNDISPLAYNAME TEXT)")
                    db.execute("INSERT INTO ZFILEREFERENCE VALUES(1, ?, 'image')", (path.name.encode(),))
            self.assertEqual(audit.compare_stores(a, b), 1)
            with closing(sqlite3.connect(b)) as db, db:
                db.execute("UPDATE ZFILEREFERENCE SET ZLASTKNOWNDISPLAYNAME='different'")
            with self.assertRaisesRegex(ValueError, "changed data"):
                audit.compare_stores(a, b)

    def test_same_length_mesh_and_paint_edits_beyond_first_chunk_are_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            original, local = Path(tmp) / "original", Path(tmp) / "local"
            fields = (("ZRECONSTRUCTION", "ZMESH"), ("ZDATASET", "ZSTRUCTUREDGRID"))
            with closing(sqlite3.connect(original)) as db, db:
                for table, field in fields:
                    db.execute(f"CREATE TABLE {table}(Z_PK INTEGER PRIMARY KEY, {field} BLOB)")
                    db.execute(f"INSERT INTO {table} VALUES(1, zeroblob(?))", (1024 * 1024 + 17,))
            for table, field in fields:
                shutil.copyfile(original, local)
                self.assertEqual(audit.compare_stores(original, local), 2)
                with closing(sqlite3.connect(local)) as db, db, db.blobopen(table, field, 1) as blob:
                    blob.seek(-1, 2)
                    blob.write(b"x")
                with self.subTest(table=table), self.assertRaisesRegex(ValueError, f"changed data in {table}"):
                    audit.compare_stores(original, local)

    @unittest.skipUnless(sys.platform == "darwin" and audit.bs.TEMPLATE.is_file() and shutil.which("swift"),
                         "requires the Mac v20 template and Swift")
    def test_transfer_and_relink_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve() / "transfer test"
            expected = phantom(folder, embedded=True)
            report = audit.check_transfer(folder)
            with closing(sqlite3.connect(folder / "DRAFT.bsproj")) as db:
                table_count = db.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
            self.assertGreaterEqual(table_count, 50)
            self.assertEqual(report["resolved_files"], 3)
            self.assertEqual(report["grid_nodes"], 18)
            self.assertEqual(report["reconstructions"], 1)
            self.assertEqual(report["tables_checked"], table_count)
            local = folder / "LOCAL-DRAFT.bsproj"
            self.assertFalse(local.exists())
            master_hash = sha(folder / "DRAFT.bsproj")
            moved = Path(tmp).resolve() / "moved copy"
            folder.rename(moved)
            with self.assertRaisesRegex(RuntimeError, "resolve"):
                audit.bs.validate(moved)
            subprocess.run(["/bin/bash", str(moved / "Relink.command")], capture_output=True, check=True, timeout=120)
            relinked = moved / local.name
            self.assertEqual(audit.bs.validate(moved, relinked.name), expected)
            self.assertEqual(audit.compare_stores(moved / "DRAFT.bsproj", relinked), table_count)
            self.check_phantom_alignment(moved, relinked)
            with closing(sqlite3.connect(relinked)) as db, db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM ZFILEREFERENCE").fetchone()[0], 3)
                db.execute("UPDATE ZRECONSTRUCTION SET ZMESH=zeroblob(length(ZMESH)) WHERE Z_ENT=47")
            with self.assertRaisesRegex(ValueError, "changed data in ZRECONSTRUCTION"):
                audit.compare_stores(moved / "DRAFT.bsproj", relinked)
            relinked.unlink()
            moved.rename(folder)
            command = ["/bin/bash", str(folder / "Relink.command")]
            local.write_bytes(b"existing project")
            refusal = subprocess.run(command, capture_output=True, timeout=20, check=False)
            self.assertNotEqual(refusal.returncode, 0)
            self.assertIn(b"already exists", refusal.stdout)
            self.assertEqual(local.read_bytes(), b"existing project")
            self.assertEqual(sha(folder / "DRAFT.bsproj"), master_hash)

    @unittest.skipUnless(sys.platform == "darwin" and shutil.which("swift"), "requires macOS and Swift")
    def test_relink_checks_every_linked_image_against_the_plan(self):
        # Relink reads only the file references, so a one-table draft needs no vendor template.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve() / "moved copy"
            phantom(folder, native=False)
            plan = json.loads((folder / "plan.json").read_text())
            linked = [plan["anatomy"], *(o["file"] for o in plan["overlays"] if o["kind"] != "roi")]
            self.assertGreaterEqual(len(linked), 2)
            with closing(sqlite3.connect(folder / "DRAFT.bsproj")) as db, db:
                db.execute("CREATE TABLE ZFILEREFERENCE(Z_PK INTEGER PRIMARY KEY, ZLASTKNOWNDISPLAYNAME, ZBOOKMARK)")
                db.executemany("INSERT INTO ZFILEREFERENCE VALUES(?,?,X'00')", enumerate(linked, 1))
            shutil.copy(Path(audit.__file__).with_name("Relink.command"), folder)

            def relink(**env):
                result = subprocess.run(["/bin/bash", str(folder / "Relink.command")], capture_output=True,
                                        text=True, timeout=120, check=False, env={**os.environ, **env})
                self.assertEqual(list(folder.glob(".relink.*")), [])
                return result.returncode, result.stdout + result.stderr

            anatomy, overlay = folder / linked[0], folder / linked[1]
            originals = {f: f.read_bytes() for f in (anatomy, overlay, folder / "plan.json")}

            def restore():
                for f, data in originals.items():
                    f.write_bytes(data)

            def swap():
                overlay.write_bytes(originals[anatomy])

            def flip_last_byte():
                anatomy.write_bytes(originals[anatomy][:-1] + bytes([originals[anatomy][-1] ^ 1]))

            def unlist():
                raw = json.loads(originals[folder / "plan.json"])
                del raw["images"][overlay.name]
                (folder / "plan.json").write_text(json.dumps(raw))

            for change, named, other in ((swap, overlay, anatomy), (flip_last_byte, anatomy, overlay),
                                         (overlay.unlink, overlay, anatomy), (unlist, overlay, anatomy)):
                with self.subTest(change=change.__name__):
                    change()
                    code, text = relink()
                    self.assertNotEqual(code, 0, text)
                    self.assertIn(named.name, text)
                    self.assertNotIn(other.name, text)
                    self.assertFalse((folder / "LOCAL-DRAFT.bsproj").exists())
                    # A Mac without Swift gets the same check before images are located by hand.
                    self.assertIn(named.name, relink(DEVELOPER_DIR="/nonexistent")[1])
                    restore()
            (folder / "plan.json").unlink()
            code, text = relink()
            self.assertNotEqual(code, 0)
            self.assertIn("plan.json", text)
            restore()
            code, text = relink(DEVELOPER_DIR="/nonexistent")
            self.assertNotEqual(code, 0)
            self.assertIn("match plan.json", text)
            self.assertIn("No Swift tools", text)
            code, text = relink()
            self.assertEqual(code, 0, text)
            self.assertTrue((folder / "LOCAL-DRAFT.bsproj").is_file())

    def test_check_transfer_rejects_extra_unmanifested_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve() / "extra_test"
            phantom(folder, native=False)
            self.assertFalse((folder / "SHA256SUMS").exists())
            self.assertTrue(audit.check_transfer(folder)["images_only"])

            stray = folder / "stray.txt"
            stray.write_text("unmanifested")
            with self.assertRaisesRegex(ValueError, "Unexpected transfer archive contents"):
                audit.check_transfer(folder)
            stray.unlink()

            hidden = folder / ".hidden_stray"
            hidden.write_text("hidden")
            with self.assertRaisesRegex(ValueError, "Unexpected extra or missing files"):
                audit.check_transfer(folder)

    def test_check_transfer_rejects_non_binary_lesion_mask(self):
        from brainsight_plan import finalize_bundle, package, save_nii

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve() / "lesion_bad"
            phantom(folder, native=False)
            anat = nib.load(folder / "test_anatomy.nii")
            bad_mask = np.zeros(anat.shape, dtype=np.uint8)
            bad_mask[10, 10, 10] = 2  # non-binary!
            lesion_file = folder / "lesion_mask.nii.gz"
            save_nii(lesion_file, bad_mask, anat)
            digest = sha(lesion_file)
            plan_path = folder / "plan.json"
            raw = json.loads(plan_path.read_text())
            raw["images"]["lesion_mask.nii.gz"] = digest
            raw["overlays"].append({"file": "lesion_mask.nii.gz", "name": "lesion_mask", "kind": "roi", "min": 0, "max": 1})
            raw["sources"] = {"lesion/sub-TESTONLY/mask.nii.gz": digest}
            raw["lesion"] = {
                "file": "lesion_mask.nii.gz",
                "export_sha256": digest,
                "source": "nnunet",
                "mask_path": "lesion/sub-TESTONLY/mask.nii.gz",
                "mask_sha256": digest,
            }
            plan_path.write_text(json.dumps(raw, indent=2) + "\n")
            folder.with_suffix(".zip").unlink()
            finalize_bundle(folder)
            package(folder)
            with self.assertRaisesRegex(ValueError, "not binary"):
                audit.check_transfer(folder)


if __name__ == "__main__":
    unittest.main()
