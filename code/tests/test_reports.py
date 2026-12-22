"""Synthetic tests for the phase-encoding axis, run coverage and exclusion listing, viewer lifecycle and extras."""

import tempfile
import unittest
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial.transform import Rotation

import regional_qc

LPS = np.diag([-1.0, -1.0, 1.0])


class PhaseEncodingAxis(unittest.TestCase):
    """The probe axis must follow the BOLD-to-T1w registration, or the run must fail."""

    stem = "sub-X_ses-01_task-production_run-01"
    names = (
        "from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt",  # fMRIPrep 25
        "from-boldref_to-T1w_mode-image_xfm.txt",
        "from-scanner_to-T1w_mode-image_xfm.txt",
    )

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.bold = self.dir / f"{self.stem}_space-T1w_desc-preproc_bold.nii.gz"
        # Head turned 12 degrees between the scans: T1w = head @ BOLD (scanner RAS directions).
        self.head = Rotation.from_euler("xyz", [12, -5, 3], degrees=True).as_matrix()
        self.boldref = nib.Nifti1Image(np.zeros((6, 7, 8), np.float32), np.diag([2.0, 2.0, 2.0, 1.0]))

    def raw(self, directions=np.eye(3)):
        affine = np.eye(4)
        affine[:3, :3] = directions * 2.0
        nib.save(nib.Nifti1Image(np.zeros((8, 8, 6), np.float32), affine), self.dir / f"{self.stem}_bold.nii.gz")

    def itk(self, name, rotation, params=None):
        # ITK stores the fixed-to-moving (T1w-to-BOLD) point map in LPS, so it holds the inverse rotation.
        matrix = LPS @ rotation.T @ LPS
        values = [*matrix.ravel(), 1.5, -2.0, 3.0] if params is None else params
        (self.dir / f"{self.stem}_{name}").write_text(
            "#Insight Transform File V1.0\n#Transform 0\nTransform: AffineTransform_double_3_3\n"
            f"Parameters: {' '.join(map(str, values))}\nFixedParameters: 0 0 0\n"
        )

    def axis(self, pe="j-"):
        return regional_qc.pe_axis_in_t1w(self.bold, self.dir, self.stem, pe, self.boldref)

    def test_registration_rotates_the_axis_under_every_name(self):
        self.raw()
        for name in self.names:
            with self.subTest(name=name), warnings.catch_warnings():
                warnings.simplefilter("error")
                self.itk(name, self.head)
                np.testing.assert_allclose(self.axis("j-"), -self.head[:, 1], atol=1e-6)
                np.testing.assert_allclose(self.axis("i"), self.head[:, 0], atol=1e-6)
            (self.dir / f"{self.stem}_{name}").unlink()

    def test_current_name_wins_over_a_leftover_old_file(self):
        self.raw()
        self.itk(self.names[0], self.head)
        self.itk(self.names[1], np.eye(3))
        np.testing.assert_allclose(self.axis("j"), self.head[:, 1], atol=1e-6)

    def test_oblique_acquisition_combines_with_the_registration(self):
        oblique = Rotation.from_euler("x", 25, degrees=True).as_matrix()
        self.raw(oblique)
        self.itk(self.names[0], self.head)
        np.testing.assert_allclose(self.axis("j"), self.head @ oblique[:, 1], atol=1e-6)

    def test_missing_transform_fails_when_orientations_differ(self):
        self.raw(Rotation.from_euler("x", 12, degrees=True).as_matrix())
        with self.assertRaisesRegex(FileNotFoundError, "desc-coreg_xfm"):
            self.axis()
        # The same voxel grid does not make the resampled reference's axes the acquisition axes.
        self.boldref = nib.Nifti1Image(np.zeros((8, 8, 6), np.float32), np.diag([2.0, 2.0, 2.0, 1.0]))
        with self.assertRaisesRegex(FileNotFoundError, "desc-coreg_xfm"):
            self.axis()

    def test_missing_transform_warns_when_only_axis_order_or_sign_differ(self):
        self.raw(np.array([[0.0, 0, -1], [-1, 0, 0], [0, 1, 0]]))  # sagittal slices, same scanner axes
        with self.assertWarnsRegex(UserWarning, "without the registration"):
            np.testing.assert_allclose(self.axis("j-"), [0, 0, -1], atol=1e-6)

    def test_damaged_transform_or_missing_raw_bold_fails(self):
        with self.assertRaisesRegex(FileNotFoundError, "raw BOLD"):
            self.axis()
        self.raw()
        self.itk(self.names[0], self.head, params=[0.0] * 12)
        with self.assertRaisesRegex(ValueError, "Singular"):
            self.axis()


if __name__ == "__main__":
    unittest.main()
