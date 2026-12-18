"""Native viewer contract and parity with the offline report on synthetic data."""
import base64
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import struct
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np

import brainsight_catalog as catalog
import brainsight_cortex as cortex
import brainsight_plan as plan
import brainsight_sources as sources
import brainsight_surface as bridge
import brainsight_v21 as v21

ROOT = Path(__file__).resolve().parents[2]
# Worktrees may use a separate analysis environment for the two Nilearn checks.
PIPELINE = Path(os.environ.get("FMRI_ANALYSIS_PYTHON", ROOT / ".venv/bin/python"))
KEY = "production/sprod_gt_evsem"
VERSIONS = ["block", "blockVolume", "runT", "smoothed", "surface", "unsmoothed"]
SEED = "rest/55b_L"
SULC = np.array([-2., -1., 0., 1., 2., 1., 0., -1.], np.float32)
BOLD = np.array([.25, .1, .4, .39, .75, .95, 1., 1.2], np.float32)
MYELIN = np.array([1.04, np.nan, .7, 1., .95, 1.1, 1.4, np.nan], np.float32)
STEM = "sub-X_task-production_contrast-sprod_gt_evsem"


def shape(path, values, *, label=False):
    dtype, intent = (np.int32, "NIFTI_INTENT_LABEL") if label else (np.float32, "NIFTI_INTENT_SHAPE")
    path.parent.mkdir(parents=True, exist_ok=True)
    array = nib.gifti.GiftiDataArray(np.asarray(values, dtype=dtype), intent=intent)
    nib.save(nib.gifti.GiftiImage(darrays=[array]), path)


class ViewerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.deriv = self.root / "derivatives"
        self.anat = self.deriv / "fmriprep/sub-X/ses-02/anat"
        self.first = self.deriv / "firstlevel/sub-X"
        self.surface = self.deriv / "surface/sub-X"
        self.rest = self.deriv / "rest/sub-X"
        self.block = self.first / "temporal/surface/production"
        self.volume = self.first / "temporal/volume/production"
        self.coverage = self.surface / "sub-X_task-production_desc-coverage.npz"
        self.cache = str(self.root / "cache")
        self.worker = bridge.Worker()
        self.common = dict(root=str(self.root), subject="X", anat_session="ses-02")
        self.anat.mkdir(parents=True)
        self.volume.mkdir(parents=True)
        self.affine = np.eye(4)
        self.affine[:3, 3] = [-16, -12, -12]
        x, _, z = np.indices((32, 24, 24))
        for suffix, data in (("preproc_T1w", np.ones(x.shape, np.float32) * 100),
                             ("brain_mask", np.ones(x.shape, np.uint8)),
                             ("aparcaseg_dseg", np.where(x < 16, 1024, 2024).astype(np.int16))):
            image = nib.Nifti1Image(data, self.affine)
            image.header.set_xyzt_units("mm")
            image.set_sform(self.affine, 1)
            image.set_qform(self.affine, 1)
            nib.save(image, self.anat / f"sub-X_ses-02_desc-{suffix}.nii.gz")
        (self.anat / "sub-X_ses-02_desc-preproc_T1w.json").write_text('{"SkullStripped":false}')

        # Six integer depths 10..5 have exactly half coverage. Depths 11..6 have only 2/6.
        self.mask = (z >= 5) & (z <= 7)
        data = np.select([z == 5, z == 6, z == 7], [3., 12., 9.]).astype(np.float32)
        gls = np.where(z == 6, 0., data)  # true zero inside the GLS mask
        np.savez(self.volume / "runs.npz", mask=self.mask)
        for path, array in ((self.volume / "sprod_gt_evsem_stat-z.nii.gz", gls),
                            (self.first / f"{STEM}_stat-z.nii.gz", data),
                            (self.first / f"{STEM}_desc-unsmoothed_stat-z.nii.gz", -data)):
            nib.save(nib.Nifti1Image(array, self.affine), path)
        faces = [[0, 1, 2], [2, 1, 3], [4, 6, 5], [6, 7, 5], [0, 4, 1], [1, 4, 5],
                 [2, 3, 6], [6, 3, 7], [0, 2, 4], [2, 6, 4], [1, 5, 3], [3, 5, 7]]
        for h, dx in (("L", 0), ("R", 15)):
            prefix = f"sub-X_ses-02_hemi-{h}"
            vertices = np.array([[i + dx, j, k] for k in (10, 11) for j in (6, 9) for i in (6, 9)])
            pial = vertices + self.affine[:3, 3]
            for kind, depth in (("pial", 0), ("midthickness", 2.5), ("white", 5)):
                bridge._save_gifti_surface(self.anat / f"{prefix}_{kind}.surf.gii", pial - [0, 0, depth], faces)
            shape(self.anat / f"{prefix}_sulc.shape.gii", SULC)
            shape(self.anat / f"{prefix}_desc-cortex_mask.label.gii", [1, 0, 1, 1, 1, 1, 1, 1], label=True)
            shape(self.surface / f"sub-X_hemi-{h}_desc-boldSignal.shape.gii", BOLD)
            shape(self.surface / f"sub-X_hemi-{h}_desc-myelin.shape.gii", MYELIN)
            shape(self.rest / f"sub-X_hemi-{h}_desc-restSignal.shape.gii", [1, .1, .2, .3, .4, 1, 1, 1])
            shape(self.rest / f"sub-X_seed-55b_L_hemi-{h}_space-fsnative_desc-fc_stat-r.shape.gii",
                  [.25, np.nan, -.6, .3, np.nan, .1, .2, .3])
            for path, value in (
                (self.block / f"sprod_gt_evsem_stat-z_hemi-{h}.shape.gii", 5.42),
                (self.block / f"sprod_gt_evsem_run-t_stat-z_hemi-{h}.shape.gii", -2.5),
                (self.first / f"{STEM}_hemi-{h}_space-fsnative_desc-surfsmooth_stat-z.shape.gii", 6.5),
            ):
                shape(path, [value, np.nan, value, 0., np.nan, 1., 2., 3.])

    def load(self):
        # Head reconstruction is tested on a full-sized phantom in test_head.
        with patch.object(bridge, "_skin_info", return_value=None):
            return self.worker.run("load", dict(self.common, cache=self.cache))

    def overlay(self, key=KEY, version=None):
        return self.worker.run("overlay", dict(self.common, map=key, version=version, cache=self.cache))

    def inspect(self, vertex, key=KEY, h="L", sign=1):
        return self.worker.run("inspect", dict(self.common, hemisphere=h, vertex=vertex, map=key, sign=sign))

    def test_native_surfaces_exclude_display_fallbacks(self):
        for kind in ("midthickness", "white"):
            (self.anat / f"sub-X_ses-02_hemi-R_{kind}.surf.gii").unlink()
        study = plan.Study("X", self.deriv)
        right = cortex.hemisphere(study, "R")
        self.assertTrue(right.native)
        self.assertFalse(right.measured_mid)
        meshes, _, warnings = cortex.export_reconstructions(study)
        self.assertEqual([m.name for m in meshes], ["FreeSurfer Pial"])
        self.assertRegex(" ".join(warnings), "Midthickness omitted.*Missing measured.*for R")
        self.assertTrue(any("Skin reconstruction unavailable" in w for w in warnings))
        (self.anat / "sub-X_ses-02_hemi-R_pial.surf.gii").unlink()
        study = plan.Study("X", self.deriv)
        # Exercise a warm viewer that has already generated its surrogate.
        self.assertFalse(cortex.hemisphere(study, "R").native)
        meshes, files, warnings = cortex.export_reconstructions(study)
        self.assertEqual(meshes, [])
        self.assertFalse(any("_hemi-R_" in f.name for f in files))
        self.assertRegex(" ".join(warnings), "Midthickness and FreeSurfer Pial omitted.*native pial surface for R")

    def test_native_midthickness_uses_measured_or_pial_white_average(self):
        # Move the supplied left mid away from the midpoint to distinguish the two paths.
        path = self.anat / "sub-X_ses-02_hemi-L_midthickness.surf.gii"
        gii = nib.load(path)
        gii.darrays[0].data[:, 2] += .25
        nib.save(gii, path)
        (self.anat / "sub-X_ses-02_hemi-R_midthickness.surf.gii").unlink()
        study = plan.Study("X", self.deriv)
        meshes, files, warnings = cortex.export_reconstructions(study)
        self.assertEqual([m.name for m in meshes], ["FreeSurfer Midthickness", "FreeSurfer Pial"])
        self.assertFalse(any("FreeSurfer" in warning for warning in warnings))
        mid, pial = meshes
        for side, method, start in (("L", "midthickness", 0), ("R", "pial_white_average", 8)):
            self.assertEqual(mid.hemispheres[side]["method"], method)
            self.assertEqual(pial.hemispheres[side]["method"], "pial")
            self.assertEqual(mid.hemispheres[side]["vertex_range"], [start, start + 8])
            source = self.anat / f"sub-X_ses-02_hemi-{side}_white.surf.gii"
            self.assertIn(source, files)
            self.assertEqual(mid.sources[study.source_key(source)], plan.sha(source))
            white = nib.load(source).darrays[0].data
            average = (pial.verts[start:start + 8] + white) / 2
            expected = gii.darrays[0].data if side == "L" else average
            np.testing.assert_array_equal(mid.verts[start:start + 8], expected)
        metadata = v21.reconstruction_metadata(meshes, study.ref)
        manifest = {"subject": "X", "sources": mid.sources, "t1_sha256": study.refhash, "reconstructions": metadata}
        self.assertEqual(v21._reconstructions(manifest), metadata)
        metadata[0]["hemispheres"]["R"]["method"] = "midthickness"
        with self.assertRaisesRegex(ValueError, "inconsistent R measurement method"):
            v21._reconstructions(manifest)

    def test_catalog_and_defaults(self):
        for h in "LR":
            shape(self.first / f"sub-X_task-demo_contrast-red_item_gt_blue_hemi-{h}_space-fsnative_stat-z.shape.gii",
                  np.ones(8))
            shape(self.first / f"surface/syllableseq/sequence_gt_unit_stat-z_hemi-{h}.shape.gii", np.ones(8))
        shape(self.block / "wprod_gt_fix_stat-z_hemi-L.shape.gii", np.ones(8))
        (self.volume / "sprod_gt_evsem_run-t_stat-z.nii.gz").touch()
        (self.first / f"{STEM}_ses-02_run-01_stat-z.nii.gz").touch()
        result = self.load()
        self.assertEqual(result["default_map"], KEY)
        viewer = result["viewer"]
        self.assertEqual([viewer[k] for k in ("threshold", "vmax", "rest_threshold", "rest_vmax", "hatch_mm")],
                         [3.1, 10., .25, .8, 4.])
        prod, syllable, demo = viewer["tasks"]
        self.assertEqual(prod, dict(id="production", title="ProdLoc (production localizer)",
                                    levels=[["sprod", "sentence production"], ["evsem", "event judgment (indoor/outdoor)"]],
                                    first=["sprod", "evsem"], pairs=[dict(a="sprod", b="evsem",
                                    contrast="sprod_gt_evsem", map_key=KEY, versions=VERSIONS)]))
        self.assertEqual(syllable["first"], ["repeat_sequence", "repeat_unit"])
        self.assertEqual(demo["first"], ["red_item", "blue"])
        self.assertEqual(demo["pairs"][0]["versions"], ["surface"])
        self.assertEqual(viewer["rest"], dict(threshold=.25, vmax=.8, seeds=[
            dict(key="55b_L", name="Projected HCP 55b (L)", map_key=SEED)]))
        self.assertEqual(viewer["myelin"], dict(available=True, range=[.7, 1.4], map_key="myelin"))
        self.assertEqual(self.overlay()["version"], "block")
        with self.assertRaisesRegex(ValueError, "unavailable version"):
            self.overlay("demo/red_item_gt_blue", "block")
        for p in self.block.glob("*evsem_stat-z_hemi-*.shape.gii"):
            p.unlink()
        self.assertEqual(self.overlay()["version"], "blockVolume")
        (self.volume / "sprod_gt_evsem_stat-z.nii.gz").unlink()
        self.assertEqual(self.overlay()["version"], "surface")

    def test_shading_flags_and_hot_reload(self):
        fs = self.deriv / "freesurfer/sub-X/surf"
        fs.mkdir(parents=True)
        nib.freesurfer.write_morph_data(fs / "lh.sulc", -SULC)
        meshes = self.load()["meshes"]
        gray = .70 - .13 * np.tanh(SULC.astype(float) / (.5 * SULC.astype(float).std()))
        for h, desc in meshes.items():
            blob = Path(desc["path"]).read_bytes()
            n, f = struct.unpack_from("<II", blob)
            self.assertEqual(len(blob), 8 + n * 32 + f * 12)
            np.testing.assert_array_equal(np.frombuffer(blob, "<f4", n, 8 + n * 24 + f * 12), gray.astype("f4"))
            np.testing.assert_array_equal(np.fromfile(desc["flags_path"], "u1"), [1, 2, 4, 5, 0, 0, 0, 0])
        (self.anat / "sub-X_ses-02_hemi-L_sulc.shape.gii").unlink()
        new = self.load()["meshes"]["L"]
        np.testing.assert_allclose(np.fromfile(new["path"], "<f4")[-16:-8], 1.4 - gray, atol=1e-7)
        self.assertTrue(self.inspect(2, SEED)["weak_signal"])
        shape(self.rest / "sub-X_hemi-L_desc-restSignal.shape.gii", np.ones(8))
        self.assertFalse(self.inspect(2, SEED)["weak_signal"])
        shape(self.surface / "sub-X_hemi-L_desc-boldSignal.shape.gii", np.ones(8))
        self.assertFalse(self.inspect(0)["weak_signal"])
        self.assertTrue(self.inspect(1)["medial_wall"])
        shape(self.anat / "sub-X_ses-02_hemi-L_desc-cortex_mask.label.gii", np.ones(8), label=True)
        self.assertFalse(self.inspect(1)["medial_wall"])

    def test_versions_depth_coverage_missing_and_cache(self):
        for v, expected in zip(VERSIONS, (5.42, 4., -2.5, 8., 6.5, -8.)):
            with self.subTest(version=v):
                result = self.overlay(version=v)
                self.assertEqual((result["kind"], result["unit"], result["version"]), ("task", "z", v))
                self.assertEqual((result["default_threshold"], result["default_vmax"]), (3.1, 10.))
                for h in "LR":
                    values = np.fromfile(result["overlay_" + h], "<f4")
                    missing = np.fromfile(result["nodata_" + h], "u1")
                    self.assertTrue(np.isfinite(values).all())
                    self.assertAlmostEqual(values[0], expected, places=5)
                    self.assertEqual(values[4], 0.)
                    self.assertEqual(missing[4], 1)
                    self.assertEqual(missing[1], 0)  # medial wall has its own bit
                    self.assertEqual(missing[3], 0)  # valid zero in the surface map
        result = self.overlay(version="block")
        shape(self.block / "sprod_gt_evsem_stat-z_hemi-L.shape.gii", [5.42, np.nan, 5.42, 0., 0., 1., 2., 3.])
        updated = self.overlay(version="block")
        self.assertNotEqual(updated["nodata_L"], result["nodata_L"])
        self.assertEqual(np.fromfile(updated["nodata_L"], "u1")[4], 0)
        self.assertEqual(np.fromfile(result["nodata_L"], "u1")[4], 1)
        # Both surfaces are present. Modifying white alone must change the volume projection.
        for p in self.anat.glob("*_white.surf.gii"):
            p.unlink()
        self.assertAlmostEqual(self.inspect(0)["values"][3]["value"], 9.)

    def test_myelin_rest_inspection_and_missing_inputs(self):
        output = self.overlay("myelin")
        self.assertEqual([output[k] for k in ("kind", "unit", "default_threshold", "default_vmax", "vmin", "max")],
                         ["myelin", "ratio", 0., 1.4, .7, 1.4])
        np.testing.assert_allclose(np.fromfile(output["overlay_R"], "<f4"), np.nan_to_num(MYELIN))
        self.assertEqual(np.fromfile(output["nodata_R"], "u1")[7], 1)
        self.assertIsNone(self.inspect(7, "myelin")["myelin"])
        self.assertFalse(self.inspect(0, "myelin")["weak_signal"])
        self.assertEqual(self.inspect(0, None)["values"], [])
        rest = self.inspect(2, SEED, "R", sign=-1)
        self.assertAlmostEqual(rest["rest_r"], -.6)
        self.assertTrue(rest["weak_signal"])
        self.assertFalse(self.inspect(2)["weak_signal"])
        self.assertTrue(self.inspect(4, SEED)["rest_no_data"])
        self.assertIsNone(self.inspect(4, SEED)["rest_r"])
        self.assertEqual(np.fromfile(self.overlay(SEED)["nodata_L"], "u1")[4], 1)
        shape(self.surface / "sub-X_hemi-R_desc-myelin.shape.gii", [1.])
        shutil.rmtree(self.rest)
        viewer = self.load()["viewer"]
        self.assertIsNone(viewer["myelin"])
        self.assertIsNone(viewer["rest"])
        self.assertIsNone(self.inspect(0)["myelin"])
        with self.assertRaisesRegex(ValueError, "myelin"):
            self.overlay("myelin")

    def test_inspect_sign_location_and_latency(self):
        normal = self.inspect(0)
        swapped = self.inspect(0, sign=-1)
        self.assertEqual(normal["ras"], [-10., -6., -2.])
        self.assertEqual(normal["region"], "L-precentral")
        self.assertTrue(normal["weak_signal"])
        self.assertAlmostEqual(normal["myelin"], 1.04)
        self.assertEqual([v["version"] for v in normal["values"]], VERSIONS)
        self.assertEqual([v["label"] for v in normal["values"]], list(sources.VERSIONS.values()))
        for raw, flip in zip(normal["values"], swapped["values"]):
            self.assertAlmostEqual(flip["value"], -raw["value"])
        self.assertTrue(all(v["no_data"] and v["value"] is None for v in self.inspect(4)["values"]))
        json.dumps(self.inspect(4), allow_nan=False)
        for index in (-1, 8):
            with self.assertRaisesRegex(ValueError, "vertex"):
                self.inspect(index)
        with self.assertRaisesRegex(ValueError, "sign"):
            self.inspect(0, sign=0)
        with patch.object(nib, "load", side_effect=AssertionError("warm inspect re-read a map")):
            for indexes, limit in (([0, 2, 3, 4] * 8, 5.), ([2] * 32, 1.)):
                times = []
                for i in indexes:
                    start = time.perf_counter()
                    self.inspect(i)
                    times.append((time.perf_counter() - start) * 1000)
                self.assertLess(statistics.median(times), limit, times)
        shape(self.block / "sprod_gt_evsem_run-t_stat-z_hemi-L.shape.gii", np.full(8, -17.))
        self.assertEqual(self.inspect(2)["values"][2]["value"], -17.)

    @unittest.skipUnless(PIPELINE.is_file(), "the offline engine environment does not include the analysis stack")
    def test_native_web_palettes_and_hatching(self):
        script = """
import json, numpy as np, surface_report as report
print(json.dumps([report.WEAK_SIGNAL, report.HATCH_MM,
                  *[np.round(table * 255).astype(int).tolist()
                    for table in (report.lut(), report.myelin_lut())]]))
"""
        weak, period, cold, inferno = json.loads(subprocess.check_output(
            [PIPELINE, "-c", script], env=dict(os.environ, PYTHONPATH=str(ROOT / "code"))))
        self.assertEqual((weak, period), (.4, 4.))
        self.assertEqual(self.load()["viewer"]["hatch_mm"], period)
        self.assertTrue(self.inspect(3)["weak_signal"])   # 0.39
        self.assertFalse(self.inspect(2)["weak_signal"])  # 0.40
        swift = (ROOT / "viewer/app/Sources/fMRIViewer/Views/SurfacePalette.swift").read_text()
        for name, table in (("coldHot", cold), ("inferno", inferno)):
            body = swift.split(f"static let {name}: [UInt32] = [", 1)[1].split("]", 1)[0]
            native = [int(value, 16) for value in re.findall(r"0x[0-9a-fA-F]+", body)]
            self.assertEqual(len(native), 256)
            self.assertEqual(native, [(r << 16) | (g << 8) | b for r, g, b in table])

    @unittest.skipUnless(PIPELINE.is_file(), "requires the analysis stack")
    def test_pipeline_export_matches_the_offline_viewer(self):
        for h in "LR":
            (self.surface / f"sub-X_hemi-{h}_desc-boldSignal.shape.gii").unlink()
            shape(self.first / f"estimates/sub-X_task-production_hemi-{h}_desc-runs.shape.gii",
                  [1, 0, 2, 2, 0, 2, 2, 1])
        # Execute the real exporter and Nilearn sampling. Omit PNG rendering and
        # substitute synthetic ratios for acquisitions that never leave the PC.
        script = """
import json
from unittest.mock import patch
import numpy as np
import surface_report as report
import firstlevel as fl
import resting_state

report.VIEWS = []
ratios = {h: np.array([.25,.1,.4,.39,.75,.95,1.,1.2]) for h in 'LR'}
with patch.object(report, 'signal_ratios', return_value=ratios), patch.object(report, 'panel_figure'), \\
     patch.object(fl, 'runs_for', return_value=['run1', 'run2']):
    report.subject('X')

atlas = fl.ROOT / 'atlases/HCP-MMP1'
atlas.mkdir(parents=True)
for h in 'lr':
    (atlas / f'{h}h.HCP-MMP1.annot').touch()
with patch.object(report, 'zmap_paths', return_value={'block': 'test'}):
    tasks = report.viewer_tasks('X')
seeds = [(k, name) for k, name, *_ in resting_state.seeds_for('X')]
(fl.ROOT / 'menu.json').write_text(json.dumps([tasks, seeds]))
"""
        run = subprocess.run([PIPELINE, "-c", script], env=dict(os.environ, PROJECT=str(self.root),
                             PYTHONPATH=str(ROOT / "code"), MPLCONFIGDIR=str(self.root / "mpl")),
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stderr)
        tasks, seeds = json.loads((self.root / "menu.json").read_text())
        self.assertEqual([list(item) for item in catalog.SEEDS.items()], seeds)
        versions = {f"{t}/{name}": paths for t, *_, pairs in tasks for a, b, name, paths in pairs}
        expected = [dict(id=t, title=title, levels=levels, first=first,
                         pairs=[dict(a=a, b=b, contrast=name, map_key=f"{t}/{name}", versions=list(paths))
                                for a, b, name, paths in pairs])
                    for t, title, levels, first, pairs in tasks]
        self.assertEqual(catalog.task_menu(versions), expected)
        page = (self.surface / "sub-X_desc-3d_viewer.html").read_text()
        meta = json.loads(re.search(r"const META = (.*);", page)[1])
        data = gzip.decompress(base64.b64decode(re.search(r'<script id="payload"[^>]*>(.*?)</script>', page)[1]))

        def chunk(c):
            return np.frombuffer(data, c["dtype"], c["length"], c["offset"])

        (self.volume / "runs.npz").unlink()  # excluded on the review Mac
        shutil.rmtree(self.first / "estimates")
        result = self.load()
        for h in "LR":
            ratio = nib.load(self.surface / f"sub-X_hemi-{h}_desc-boldSignal.shape.gii").darrays[0].data
            self.assertEqual(ratio.dtype, np.float32)
            np.testing.assert_array_equal(ratio, BOLD)
            flags = np.fromfile(result["meshes"][h]["flags_path"], "u1")
            np.testing.assert_array_equal(flags, chunk(meta["hemis"][h]["weak"]))
        pair = meta["tasks"][0]["pairs"][0]
        for version in VERSIONS:
            ov = self.overlay(version=version)
            for h in "LR":
                z = np.fromfile(ov["overlay_" + h], "<f4")
                missing = np.fromfile(ov["nodata_" + h], "u1")
                web_values = chunk(pair["versions"][version][h])
                np.testing.assert_array_equal(np.where(missing, meta["noData"], np.round(z * 100)), web_values)
                if version == "surface":
                    np.testing.assert_array_equal(np.fromfile(ov["partial_" + h], "u1"), [1,0,0,0,1,0,0,1])
        pick = self.inspect(0)
        self.assertEqual((pick["surface_runs"], pick["runs"]), (1, 2))

    @unittest.skipUnless(shutil.which("rsync"), "needs local rsync")
    def test_local_sync_filters(self):
        script = (ROOT / "code/sync_from_pc.sh").read_text()
        for section, name, source in (("4a", "fmriprep", self.deriv / "fmriprep/sub-X"),
                                      ("4c", "firstlevel", self.first), ("4d", "rest", self.rest),
                                      ("4e", "surface", self.surface)):
            block = script.split(f"# {section}.", 1)[1].split("# 4", 1)[0]
            filters = ["--" + kind + "=" + glob for kind, glob in re.findall(r"--(include|exclude)='([^']+)'", block)]
            out = self.root / "sync" / name
            out.mkdir(parents=True)
            subprocess.run(["rsync", "-a", *filters, str(source) + "/", str(out) + "/"], check=True)
            expected = {p.relative_to(source) for p in source.rglob("*") if p.is_file() and p.name != "runs.npz"}
            self.assertEqual({p.relative_to(out) for p in out.rglob("*") if p.is_file()}, expected)

    @unittest.skipUnless(shutil.which("rsync"), "needs local rsync")
    def test_subject_mirror_deletes_only_included_files(self):
        # Local transport, real filters and deletion. No FreeSurfer or final MRIQC folder.
        local = self.root / "review"
        remote = self.root / "remote"
        for tree, protected in (("firstlevel", "runs.npz"), ("rest", "private.npy"),
                                ("surface", ".DS_Store"), ("validation", "private.nii.gz")):
            src = remote / tree / "sub-X"
            src.mkdir(parents=True)
            (src / "new.tsv").touch()
            dst = local / "derivatives" / tree / "sub-X"
            dst.mkdir(parents=True)
            (dst / "stale.tsv").touch()
            (dst / protected).touch()
            sibling = dst.parent / "sub-X2"
            sibling.mkdir()
            (sibling / "stale.tsv").touch()
        ssh = self.root / "ssh"
        ssh.write_text("""#!/bin/bash
while [[ $1 == -o ]]; do shift 2; done
[[ $1 == mock ]] || exit 1
shift
exec /bin/bash -c "$*"
""")
        ssh.chmod(0o700)
        env = dict(os.environ, PATH=f"{self.root}:{os.environ['PATH']}", PC_HOST="mock",
                   LOCAL_PROJECT=str(local), PC_DERIV=str(remote))
        cmd = ["/bin/bash", ROOT / "code/sync_from_pc.sh", "X"]
        for options in (["--dry-run"], []):
            result = subprocess.run(cmd + options, env=env, text=True, capture_output=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            for tree in (local / "derivatives").iterdir():
                self.assertTrue((tree / "sub-X2/stale.tsv").exists())
                files = {f.name for f in (tree / "sub-X").iterdir()}
                self.assertEqual(len(files), 2)
                self.assertIn("stale.tsv" if options else "new.tsv", files)
                self.assertNotIn("new.tsv" if options else "stale.tsv", files)
