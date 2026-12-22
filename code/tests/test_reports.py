"""Synthetic tests for the phase-encoding axis, run coverage and exclusion listing, viewer lifecycle and extras."""

import contextlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import firstlevel as fl
import make_report
import regional_qc
import resting_state
import surface_report as report

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "extras"))
import animate
import brainmovie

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


def shape_gii(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(values, np.float32)
    nib.save(nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(data, intent="NIFTI_INTENT_SHAPE")]), path)


def tiny_hemi(x):
    verts = np.array([[x, 0, 0], [x, 10, 0], [x, 10, 10], [x, 0, 10]], float)
    return {"verts": verts, "faces": np.array([[0, 1, 2], [0, 2, 3]]), "gray": np.full(4, 0.6),
            "normals": np.tile([np.sign(x), 0, 0], (4, 1)), "cortex": np.ones(4, bool)}


def viewer_meta(path):
    return json.loads(re.search(r"^const META = (.*);$", Path(path).read_text(), re.M).group(1))


class RunCoverage(unittest.TestCase):
    """Two runs were preprocessed, one is usable: cortex seen in that one is fully covered."""

    task, contrast = "production", "sprod_gt_wprod"
    dropped = [("run-02", ["missing condition: sprod", "contrast variance <3x & rising"])]
    maps = True

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.first = self.root / "derivatives/firstlevel"
        self.surface = self.root / "derivatives/surface"

    def draw(self, panels=None):
        stem = self.first / f"sub-X/sub-X_task-{self.task}"
        zmap = Path(f"{stem}_contrast-{self.contrast}_hemi-L_zmap.shape.gii")
        for h in "LR":
            shape_gii(Path(str(zmap).replace("_hemi-L", f"_hemi-{h}")), [5, 5, 5, 0])
            # Vertex 3 has no data in the usable run either.
            shape_gii(stem.parent / f"estimates/sub-X_task-{self.task}_hemi-{h}_desc-runs.shape.gii", [1, 1, 1, 0])
        spec = fl.TASKS[self.task]
        found = [("sprod", "wprod", self.contrast, {"surface": zmap})]
        marks = []

        class FakeView:
            def __init__(self, hemis, shown, *_):
                self.shown = shown

            def draw(self, rgb):
                return rgb

        def spy(hemi, z, no_data, table, rest=False):
            marks.append(no_data.copy())
            return np.zeros((4, 3))

        with contextlib.ExitStack() as s:
            for target, name, value in (
                (fl, "ROOT", self.root), (fl, "OUT", self.first), (report, "OUT", self.surface),
                (report, "View", FakeView), (report, "map_colors", spy),
                (fl, "runs_for", lambda sub, task: ["run-01", "run-02"]),
                (fl, "filter_usable_runs", lambda sub, task, cache=None: (["run-01"], self.dropped)),
                (fl, "usable_runs", lambda sub, task: ["run-01"]),
                (report, "maps_for", lambda sub: [(self.task, self.contrast, "t", {"surface": zmap})] if self.maps else []),
                (report, "load_hemi", lambda sub, h: tiny_hemi(-10.0 if h == "L" else 10.0)),
                (report, "cortex_mask", lambda sub, h, n: np.ones(n, bool)),
                (report, "signal_ratios", lambda sub, hemis: None),
                (report, "viewer_tasks", lambda sub: [(self.task, spec["title"], [("sprod", "a"), ("wprod", "b")],
                                                       ("sprod", "wprod"), found)] if self.maps else []),
                (report, "myelin", lambda sub: None), (report, "panel_figure", lambda images, titles, title, path, **k: panels is not None and panels.append(path)),
            ):
                s.enter_context(patch.object(target, name, value))
            s.enter_context(contextlib.redirect_stdout(io.StringIO()))
            report.subject("X")
        return marks

    def test_panels_viewer_and_native_inputs_count_usable_runs(self):
        for mark in self.draw():
            np.testing.assert_array_equal(mark, [False, False, False, True])
        out = self.surface / "sub-X"
        self.assertEqual(viewer_meta(out / "sub-X_desc-3d_viewer.html")["tasks"][0]["runs"], 1)
        with np.load(out / f"sub-X_task-{self.task}_desc-coverage.npz") as archive:
            self.assertEqual(int(archive["runs"]), 1)
            np.testing.assert_array_equal(archive["L"], [1, 1, 1, 0])

    def test_panel_of_a_seed_without_maps_is_removed(self):
        panel = self.surface / "sub-X/sub-X_seed-lang_ifg_surface.png"
        panel.parent.mkdir(parents=True)
        panel.write_bytes(b"png")
        self.draw()
        self.assertTrue(panel.exists())  # no resting results here at all, so nothing says it is outdated
        (self.root / "derivatives/rest/sub-X").mkdir(parents=True)
        self.draw()
        self.assertFalse(panel.exists())
        self.assertNotIn("rest", viewer_meta(panel.parent / "sub-X_desc-3d_viewer.html"))

    def test_rest_only_participant_gets_panels_and_a_viewer(self):
        for h in "LR":
            shape_gii(self.root / f"derivatives/rest/sub-X/sub-X_seed-ifg_L_hemi-{h}_{resting_state.SUFFIX}", [0.5, 0, 0, 0])
        panels = []
        with patch.object(self, "maps", False), patch.object(resting_state, "seeds_for", lambda sub: [("ifg_L", "Left IFG")]):
            self.draw(panels)
        self.assertEqual([p.name for p in panels], ["sub-X_seed-ifg_L_surface.png"])
        page = self.surface / "sub-X/sub-X_desc-3d_viewer.html"
        meta = viewer_meta(page)
        self.assertEqual((meta["tasks"], [s["key"] for s in meta["rest"]["seeds"]]), ([], ["ifg_L"]))
        if shutil.which("node"):
            self.assertTrue(run_viewer(page)["ready"])

    def test_no_maps_at_all_draws_nothing(self):
        with patch.object(self, "maps", False):
            self.draw()
        self.assertFalse((self.surface / "sub-X").exists())
        self.assertNotIn("viewer.html", self.page(f"{self.head}\n{self.ran.format('production', '01')}\n"))

    def test_indeterminate_and_skipped_checks_are_shown_and_explained(self):
        checks = self.root / "derivatives/validation/sub-X"
        checks.mkdir(parents=True)
        (checks / "sub-X_validation.tsv").write_text(
            "check\tresult\tdetail\ntiming: production\tINDETERMINATE\tno clear peak\nnull: production (ar1)\tSKIP\ttoo few\n")
        page = self.page(f"{self.head}\n{self.ran.format('production', '01')}\n")
        self.assertIn("<td>INDETERMINATE</td>", page)
        self.assertIn("INDETERMINATE means", page)
        self.assertNotIn("Quality checks flagged", page)

    def page(self, run_qc):
        first = self.first / "sub-X"
        first.mkdir(parents=True, exist_ok=True)
        (first / "sub-X_run_qc.tsv").write_text(run_qc)
        with patch.object(make_report, "DERIV", self.root / "derivatives"), \
                patch.object(make_report, "ROOT", self.root), contextlib.redirect_stdout(io.StringIO()):
            make_report.main("X")
        return (self.root / "derivatives/reports/sub-X.html").read_text()

    head = "run\tmotor_source\tpresses\tstatus\tspikes\tstart_time_s\taCompCor"
    ran = "sub-X_task-{}_run-{}\ttrial RT\t12\tOK\t3\t0.0\ta_comp_cor_00"
    unused = "sub-X_task-{}_run-{}\tn/a\tn/a\tn/a\tn/a\tn/a\tn/a"

    def test_report_lists_excluded_runs_with_reasons(self):
        page = self.page("\n".join([
            f"{self.head}\tused\texclusion_reason",
            self.ran.format("production", "01") + "\tyes\t",
            self.unused.format("production", "02") + "\tno\tmissing condition: sprod; variance <3x & rising",
            self.unused.format("syllableseq", "01") + "\tno\tmissing condition: unit"]))
        listed = page.split("Runs left out of the task maps", 1)[1].split("</div>", 1)[0]
        self.assertIn("sub-X_task-production_run-02", listed)
        self.assertIn("missing condition: sprod; variance &lt;3x &amp; rising", listed)
        self.assertNotIn("sub-X_task-production_run-01", listed)
        self.assertIn("No usable run, so no maps: syllableseq", listed)
        self.assertIn("<th>used</th>", page)

    def test_report_without_selection_columns_or_exclusions(self):
        old = self.page(f"{self.head}\n{self.ran.format('production', '01')}\n")
        self.assertIn("<td>sub-X_task-production_run-01</td>", old)
        self.assertNotIn("<th>used</th>", old)
        self.assertNotIn("Runs left out", old)
        new = self.page(f"{self.head}\tused\texclusion_reason\n{self.ran.format('production', '01')}\tyes\t\n")
        self.assertNotIn("Runs left out", new)


def run_viewer(page):
    run = subprocess.run([shutil.which("node"), Path(__file__).with_name("viewer_dom.js"), page],
                         capture_output=True, text=True, timeout=60)
    if run.returncode:
        raise AssertionError(run.stderr)
    return json.loads(run.stdout)


@unittest.skipUnless(shutil.which("node"), "needs Node")
class ViewerLifecycle(unittest.TestCase):
    def test_viewer_survives_the_back_forward_cache(self):
        hemis = {h: tiny_hemi(x) for h, x in (("L", -10.0), ("R", 10.0))}
        for d in hemis.values():
            d["weak"] = d["rest_weak"] = None
        zero = {h: np.zeros(4) for h in "LR"}
        never = {h: np.zeros(4, bool) for h in "LR"}
        tasks = [("production", "t", [("a", "A"), ("b", "B")], ("a", "b"), [("a", "b", "a_gt_b", {"surface": None})])]
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "viewer.html"
            report.viewer("X", hemis, tasks, {("production", "a_gt_b", "surface"): zero},
                          {("production", "a_gt_b", "surface"): never}, page, rest=[("s", "Seed", zero, never)])
            seen = run_viewer(page)
        self.assertEqual(seen, {
            "ready": True, "first": True, "afterCancelledLeave": True, "releasedInCache": False,
            "repaintedOnReturn": True, "turnsAfterReturn": True, "releasedWhenLeft": True, "turnsWhenLeft": False})


class SerialPool:
    """Stands in for the process pool: every rendering job leaves its empty frame file."""

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, function, jobs, chunksize=1):
        for job in jobs:
            if isinstance(job[0], Path):
                job[0].touch()
            else:
                (next(a for a in job if isinstance(a, Path)) / f"frame_{job[0]:04d}.png").touch()
        return []


class AnimationFrames(unittest.TestCase):
    """ffmpeg reads whatever frame_*.png is there, so frames of a longer earlier run must go."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def leftovers(self, folder):
        folder.mkdir(parents=True)
        (folder / "frame_9000.png").touch()
        (folder / "notes.txt").touch()  # not ours

    def frames(self, folder):
        return sorted(p.name for p in folder.glob("frame_*.png"))

    def test_spin_and_sweep_start_from_an_empty_folder(self):
        brain = self.root / "brain.nii.gz"
        nib.save(nib.Nifti1Image(np.ones((30, 4, 4), np.uint8), np.eye(4)), brain)
        for name in ("spin", "sweep"):
            self.leftovers(self.root / name)
        with patch.object(animate, "ProcessPoolExecutor", SerialPool), \
                patch.object(animate, "surfaces", lambda *a: dict.fromkeys(("pial", "white", "inflated", "sulc"), "x")), \
                patch("nilearn.surface.vol_to_surf", return_value=None), \
                patch("nilearn.surface.load_surf_mesh", return_value=None), \
                patch("nilearn.surface.load_surf_data", return_value=None), \
                patch.object(fl, "anat_file", lambda sub, name: brain):
            animate.spin("X", "z.nii.gz", self.root / "spin", "t")
            animate.sweep("X", "z.nii.gz", self.root / "sweep", "t")
        self.assertEqual(len(self.frames(self.root / "spin")), animate.SPIN_FRAMES)
        self.assertEqual(self.frames(self.root / "sweep"), [f"frame_{i:04d}.png" for i in range(14)])
        self.assertTrue((self.root / "sweep/notes.txt").exists())

    def test_movie_clears_run_and_cycle(self):
        out = self.root / "derivatives/animations/sub-X/movie-almsemanticvisual"
        for name in ("run", "cycle"):
            self.leftovers(out / name)
        blocks = pd.DataFrame({"trial_type": ["language"], "onset": [0.0], "duration": [8.0]})  # one block: no cycle

        class Masker:
            def __init__(self, **kwargs):
                pass

            fit_transform = inverse_transform = lambda self, x, **kwargs: x

        with contextlib.ExitStack() as s:
            for target, name, value in (
                (fl, "ROOT", self.root), (fl, "usable_runs", lambda *a: [Path("sub-X_space-T1w_bold.nii.gz")]),
                (fl, "timing", lambda bold: (2.0, 0.5)), (fl, "confounds_for", lambda path: (pd.DataFrame({"a": [0.0]}),)),
                (fl, "events_for", lambda bold: blocks), (fl, "blocks", lambda raw, conditions: blocks),
                (fl, "press_events", lambda raw: pd.DataFrame()),
                (brainmovie, "find_anat", lambda *a: "x"), (brainmovie, "ProcessPoolExecutor", SerialPool),
                (sys, "argv", ["brainmovie.py", "X"]),
            ):
                s.enter_context(patch.object(target, name, value))
            s.enter_context(patch("nilearn.maskers.NiftiMasker", Masker))
            s.enter_context(patch("nilearn.surface.vol_to_surf", return_value=np.zeros((3, 5))))
            s.enter_context(patch("nilearn.surface.load_surf_mesh", return_value=None))
            s.enter_context(patch("nilearn.surface.load_surf_data", return_value=np.zeros(3)))
            s.enter_context(contextlib.redirect_stdout(io.StringIO()))
            brainmovie.main()
        self.assertEqual(self.frames(out / "run"), [f"frame_{i:04d}.png" for i in range(10)])
        self.assertEqual(self.frames(out / "cycle"), [])

    def test_modelled_baseline_blocks_are_task_not_nuisance(self):
        columns = ["language", "language_derivative", "control", "control_derivative", "trans_x", "drift_1", "constant"]
        self.assertEqual(animate.task_columns(columns, fl.TASKS["almrhymevisual"]), [0, 1, 2, 3])
        columns = ["intact", "degraded", "press", "trans_x", "constant"]  # the fixation baseline is not modelled
        self.assertEqual(animate.task_columns(columns, fl.TASKS["auditorylocalizer"]), [0, 1])


if __name__ == "__main__":
    unittest.main()
