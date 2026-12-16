"""Synthetic checks for the legacy project writer, with no participant data."""

import json
from pathlib import Path
import plistlib
import sqlite3
import struct
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np

import brainsight_v17 as bs


class BrainsightDraft(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()
        self.shape = (34, 36, 38)
        self.affine = np.eye(4)
        self.affine[:3, 3] = -10.25, -15.5, 2.75
        self.mask = np.zeros(self.shape, np.uint8)
        self.mask[25:31, 20:27, 11:17] = 1
        self.plan = {
            'subject': 'synthetic', 'anatomy': 'native T1.nii',
            'overlays': [{'file': 'stats.nii', 'name': 'Contrast', 'kind': 'z', 'min': 3.1, 'max': 8},
                         {'file': 'atlas.nii', 'name': 'Atlas', 'kind': 'atlas', 'min': 0, 'max': 2},
                         {'file': 'mask.nii', 'name': 'Painted ROI', 'kind': 'roi', 'min': 0, 'max': 1}],
            'targets': [{'name': 'DRAFT marker', 'ras': [15., -1., 17.]}],
            'grids': [{'name': 'DRAFT grid', 'ras': [14., 0., 19.], 'spacing': 10.0, 'size': 3,
                       'axes': [[0, 1, 0], [0, 0, 1], [1, 0, 0]]}],
            'landmarks': [{'name': 'Image landmark', 'ras': [-6., 13., 21.]}],
        }
        self.write_plan()
        self.image('native T1.nii', self.mask * 50)
        self.image('stats.nii', self.mask.astype(np.float32) * 7)
        self.image('atlas.nii', self.mask * 2)
        self.image('mask.nii', self.mask)

    def write_plan(self):
        (self.folder / 'plan.json').write_text(json.dumps(self.plan))

    def image(self, name, data, affine=None, qform=None):
        affine = self.affine if affine is None else affine
        image = nib.Nifti1Image(data, affine)
        image.header.set_xyzt_units('mm')
        image.set_sform(affine, code=1)
        image.set_qform(affine if qform is None else qform, code=1)
        nib.save(image, self.folder / name)

    def test_geometry_and_grid(self):
        plan = bs._load_plan(self.folder)
        np.testing.assert_array_equal(plan.world, [[-1, 0, 0, 22.75], [0, -1, 0, 19.5],
                                                    [0, 0, 1, 2.75], [0, 0, 0, 1]])
        points = [plan.grids[0].ras + offset @ plan.grids[0].axes
                  for _, _, offset in plan.grids[0].offsets()]
        np.testing.assert_array_equal(points[0], [14., -10., 9.])
        np.testing.assert_array_equal(points[4], [14., 0., 19.])
        np.testing.assert_array_equal(points[-1], [14., 10., 29.])

    def test_rejects_unsupported_inputs(self):
        shifted = self.affine.copy()
        shifted[0, 3] += 2
        self.image('stats.nii', self.mask, affine=shifted)
        with self.assertRaisesRegex(ValueError, 'does not match the anatomical grid'):
            bs._load_plan(self.folder)
        self.image('stats.nii', self.mask, qform=shifted)
        with self.assertRaisesRegex(ValueError, 'qform and sform disagree'):
            bs._load_plan(self.folder)
        self.image('stats.nii', self.mask)
        self.plan['grids'][0]['axes'][2] = [-1, 0, 0]
        self.write_plan()
        with self.assertRaisesRegex(ValueError, 'right-handed'):
            bs._load_plan(self.folder)
        self.plan['grids'][0]['axes'][2] = [1, 0, 0]
        self.plan['grids'][0]['spacing'] = 1000
        self.write_plan()
        with self.assertRaisesRegex(ValueError, 'outside the anatomical volume'):
            bs._load_plan(self.folder)
        self.assertFalse((self.folder / bs.DRAFT).exists())

    def test_existing_draft_is_preserved(self):
        draft = self.folder / bs.DRAFT
        draft.write_bytes(b'existing file')
        with self.assertRaises(FileExistsError):
            bs.build(self.folder)
        self.assertEqual(draft.read_bytes(), b'existing file')

    @unittest.skipUnless(sys.platform == 'darwin' and bs.TEMPLATE.is_file(), 'requires the local Brainsight v17 template')
    def test_native_sqlite_round_trip_and_tamper_detection(self):
        draft = bs.build(self.folder)
        self.assertEqual(bs.validate(self.folder), dict(overlays=2, rois=1, targets=1,
                                                        grids=1, grid_nodes=9, landmarks=1))
        with sqlite3.connect(draft) as db:
            marker = db.execute("SELECT ZPOSITION FROM ZTARGETNODE WHERE ZNAME='DRAFT marker'").fetchone()[0]
            matrix = struct.unpack('<16d', plistlib.loads(marker)['$objects'][2])
            self.assertEqual((matrix[3], matrix[7], matrix[11]), (7.75, 20.5, 14.25))
            db.execute("UPDATE ZTARGETNODE SET ZANNOTATIONTYPE=1 WHERE ZNAME='DRAFT marker'")
        with self.assertRaisesRegex(ValueError, 'bad marker properties'):
            bs.validate(self.folder)


if __name__ == '__main__':
    unittest.main()
