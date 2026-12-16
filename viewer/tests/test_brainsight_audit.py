"""Regression checks for offline display measurements and the Mac transfer workflow."""

from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import brainsight_audit as audit
from brainsight_phantom import phantom
from brainsight_plan import DEFAULT_DERIV, sha

TEST_ROOT = DEFAULT_DERIV / "brainsight"
CAPTURE = TEST_ROOT / "geometry-opening.png"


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

    @unittest.skipUnless(CAPTURE.exists(), "requires saved 2.3.12 screenshot")
    def test_saved_opening(self):
        result = audit.check_capture(TEST_ROOT / "geometry-test", CAPTURE)
        self.assertEqual(result["views"]["transverse"]["locations"], 9)
        self.assertEqual(result["views"]["coronal"]["locations"], 1)
        for view in result["views"].values():
            self.assertLess(view["max_px"], 1.0)


class TransferTests(unittest.TestCase):
    def test_only_bookmark_changes_are_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = [Path(tmp).resolve() / name for name in ("orig", "moved")]
            for path in (a, b):
                with sqlite3.connect(path) as db:
                    db.execute("CREATE TABLE ZFILEREFERENCE(Z_PK INTEGER PRIMARY KEY, ZBOOKMARK BLOB, ZNAME TEXT)")
                    db.execute("INSERT INTO ZFILEREFERENCE VALUES(1, ?, 'image')", (path.name.encode(),))
                db.close()
            self.assertEqual(audit.compare_stores(a, b), 1)
            with sqlite3.connect(b) as db:
                db.execute("UPDATE ZFILEREFERENCE SET ZNAME='different'")
            db.close()
            with self.assertRaisesRegex(ValueError, "changed data"):
                audit.compare_stores(a, b)

    @unittest.skipUnless(sys.platform == "darwin" and audit.bs.TEMPLATE.is_file(), "requires Mac v17 template")
    def test_transfer_and_relink_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve() / "transfer test"
            phantom(folder)
            report = audit.check_transfer(folder)
            self.assertEqual(report["resolved_files"], 3)
            self.assertEqual(report["grid_nodes"], 18)
            local = folder / "LOCAL-DRAFT.bsproj"
            self.assertFalse(local.exists())
            moved = Path(tmp).resolve() / "moved copy"
            folder.rename(moved)
            with self.assertRaisesRegex(RuntimeError, "resolve"):
                audit.bs.validate(moved)
            subprocess.run(["/bin/bash", str(moved / "Relink.command")], capture_output=True, check=True, timeout=120)
            self.assertEqual(audit.bs.validate(moved, "LOCAL-DRAFT.bsproj")["grid_nodes"], 18)
            (moved / "LOCAL-DRAFT.bsproj").unlink()
            moved.rename(folder)
            command = ["/bin/bash", str(folder / "Relink.command")]
            master_hash = sha(folder / "DRAFT.bsproj")
            with (folder / "TestZ.nii").open("ab") as stream:
                stream.write(b"extra bytes")
            failure = subprocess.run(command, capture_output=True, timeout=20)
            self.assertNotEqual(failure.returncode, 0)
            self.assertIn(b"TestZ.nii: FAILED", failure.stdout)
            self.assertFalse(local.exists())
            local.write_bytes(b"existing project")
            refusal = subprocess.run(command, capture_output=True, timeout=20)
            self.assertNotEqual(refusal.returncode, 0)
            self.assertIn(b"already exists", refusal.stdout)
            self.assertEqual(local.read_bytes(), b"existing project")
            self.assertEqual(sha(folder / "DRAFT.bsproj"), master_hash)


if __name__ == "__main__":
    unittest.main()
