"""Map, coordinate, source and publication regressions on generated data only."""
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
import csv
import errno
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import nibabel as nib
import numpy as np
from PIL import Image

import brainsight_cortex as cortex
import brainsight_pack as pack
import brainsight_phantom as phantom
import brainsight_plan as plan
import brainsight_sources as sources
import brainsight_surface as bridge
import brainsight_v21 as v21

FC = "rest/55b_L"
TASK = plan.DEFAULT_MAP


def save_shape(path, values):
    da = nib.gifti.GiftiDataArray(np.asarray(values, dtype=np.float32), intent="NIFTI_INTENT_SHAPE")
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.gifti.GiftiImage(darrays=[da]), path)


def args(root, **kwargs):
    return Namespace(root=str(root), subject="DEMO", anat_session="ses-01", **kwargs)


def target(pick, **kwargs):
    return {**{k: pick[k] for k in ("key", "ras", "region", "threshold", "map_hash", "hemisphere", "vertex")},
            "size": 1, "angle": 0., "spacing": 10., **kwargs}


class EngineRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.tmp = Path(tmp.name).resolve()
        cls.info = bridge.cmd_demo(Namespace(out=cls.tmp / "demo"))
        cls.root = Path(cls.info["derivatives_root"])
        cls.study = plan.Study("DEMO", cls.root, "ses-01")
        cls.worker = bridge.Worker()
        cls.common = dict(root=str(cls.root), subject="DEMO", anat_session="ses-01")

    def copy_data(self):
        return shutil.copytree(self.root, self.tmp / self._testMethodName)

    def pick(self, key=TASK, **kw):
        return self.worker.run("pick", {**self.common, "map": key, "size": 1, **kw})

    def export(self, targets, *, root=None, marks=None, path=None):
        request = {"targets": targets, "landmarks": [] if marks is None else marks}
        result = bridge.cmd_export(args(root or self.root, request=request,
                                        out=path or self.tmp / (self._testMethodName + "_out"), images_only=True))
        folder = Path(result["folder"])
        return folder, json.loads((folder / "plan.json").read_text()), result

    def test_fc_peak_clicked_vertex_grid_projection_and_v21(self):
        peak = self.pick(FC, peak_in_region="L-precentral", size=5, spacing=6., angle=37.)
        self.assertEqual(peak["unit"], "r")
        self.assertEqual(peak["map_kind"], "rest")
        self.assertIsNone(peak["volume_map"])
        self.assertEqual(peak["run_z"], {})
        self.assertTrue(peak["in_seed"])
        self.assertIn("seed mask", " ".join(peak["warnings"]))
        self.assertEqual(peak["threshold"], .3)
        self.assertTrue(peak["grid_in_volume"])
        left = cortex.hemisphere(self.study, "L")
        values = nib.load(self.study.rest_seeds["55b_L"][0]).darrays[0].data
        best = int(np.argmax(np.where(left.labels == 1024, values, -np.inf)))
        self.assertEqual(peak["vertex"], best)
        self.assertEqual(peak["value"], float(values[best]))
        clicked = self.pick(FC, hemisphere="L", vertex=best, ras=left.verts[best].tolist())
        self.assertEqual(clicked["ras"], peak["ras"])
        self.assertEqual(clicked["z"], float(values[best]))
        self.assertLessEqual(clicked["snap_mm"], 3.)
        self.assertEqual(clicked["surface_label"], clicked["volume_label"])
        self.assertEqual(len(peak["grid_points"]), 25)
        for entry in peak["grid_points"]:
            d, idx = left.tree.query(entry["ras"])
            self.assertAlmostEqual(entry["surface_distance_mm"], d)
            self.assertEqual(entry["surface_vertex"], idx)
            expected = float(values[idx])
            self.assertAlmostEqual(entry["value"], expected)
            self.assertEqual(entry["in_roi"], entry["region"] == peak["region"] and expected >= .3)
        folder, raw, report = self.export([target(peak, name="Corrélation", size=5, spacing=6., angle=37.)],
                                         marks={})
        self.assertEqual(report["summary"]["grids"], 1)
        self.assertTrue(any("seed mask" in w for w in report["warnings"]))
        self.assertEqual(raw["selection"][0]["key"], FC)
        self.assertEqual(raw["selection"][0]["name"], "Correlation")
        self.assertIsNone(raw["selection"][0]["z"])
        self.assertEqual(raw["selection"][0]["r"], peak["value"])
        self.assertIn("midthickness", raw["maps"][0]["method"])
        for p in self.study.rest_seeds["55b_L"]:
            self.assertEqual(raw["sources"][self.study.source_key(p)], plan.sha(p))
            self.assertEqual(raw["selection"][0]["map_hash"][self.study.source_key(p)], plan.sha(p))
        self.assertFalse(any("firstlevel" in f for f in raw["sources"]))
        r = next(o for o in raw["overlays"] if o["kind"] == "r")
        self.assertEqual(r["name"], "01_rest_55b_L")
        data = np.asarray(nib.load(folder / r["file"]).dataobj)
        self.assertTrue(np.all(data[~self.study.cortex] == 0))
        self.assertEqual(float(data[tuple(peak["ijk"])]), peak["volume_value"])
        for h, path in zip("LR", self.study.rest_seeds["55b_L"]):
            mesh = cortex.hemisphere(self.study, h)
            vals = nib.load(path).darrays[0].data
            mask = self.study.cortex & ((self.study.labels < 2000) if h == "L" else (self.study.labels >= 2000))
            vox = np.argwhere(mask)[::83]
            distances, indices = mesh.tree.query(nib.affines.apply_affine(self.study.ref.affine, vox))
            np.testing.assert_array_equal(data[tuple(vox.T)], np.where(distances < 3., vals[indices], 0.))
        roi = next(o for o in raw["overlays"] if o["kind"] == "roi")
        np.testing.assert_array_equal(np.asarray(nib.load(folder / roi["file"]).dataobj),
                                      (self.study.labels == 1024) & (data >= .3))
        proj = v21._load_plan(folder)
        grid = proj.grids[0]
        np.testing.assert_allclose(grid.axes, peak["axes"])
        self.assertEqual(grid.size, 5)
        with (folder / "grid.tsv").open() as tsv:
            rows = list(csv.DictReader(tsv, delimiter="\t"))
        self.assertEqual(len(rows), 25)
        for (x, y, offset), row, sample in zip(grid.offsets(), rows, peak["grid_points"]):
            self.assertEqual(row["brainsight_node"], f"{grid.name} ({x+1},{y+1})")
            self.assertEqual(row["unit"], "r")
            self.assertEqual(row["z"], "")
            self.assertAlmostEqual(float(row["value"]), sample["value"], places=6)
            self.assertEqual(int(row["in_functional_ROI"]), int(sample["in_roi"]))
            np.testing.assert_allclose([float(row[k]) for k in ("R_mm", "A_mm", "S_mm")],
                                       grid.ras + offset @ grid.axes, atol=.000051, rtol=0)
        with zipfile.ZipFile(report["zip"]) as archive:
            self.assertIsNone(archive.testzip())

    def test_rest_only_nan_vertices_and_surface_refusal(self):
        root = self.copy_data()
        shutil.rmtree(root / "firstlevel")
        pair = sources.find_rest_seeds(root, "DEMO")["55b_L"]
        mesh = cortex.hemisphere(self.study, "L")
        values = np.full(len(mesh.mid), -.5)
        vertices = np.flatnonzero(mesh.labels == 1024)
        values[vertices[0]] = np.nan
        values[vertices[1]] = -.2
        save_shape(pair[0], values)
        w = bridge.Worker()
        common = {**self.common, "root": str(root)}
        load = w.run("load", dict(common, cache=str(self.tmp / "restonly")))
        self.assertEqual(load["default_map"], FC)
        p = w.run("pick", dict(common, map=FC, peak_in_region="L-precentral", size=1))
        self.assertEqual(p["vertex"], int(vertices[1]))
        self.assertAlmostEqual(p["value"], -.2)
        self.assertTrue(p["requires_override"])
        self.assertTrue(np.isfinite(w.study.volume(FC).data).all())
        with self.assertRaisesRegex(ValueError, "finite r"):
            w.run("pick", dict(common, map=FC, hemisphere="L", vertex=int(vertices[0]), size=1))
        with self.assertRaisesRegex(ValueError, "highlighted"):
            self.export([target(p)], root=root)
        mid = sources.find_surface_file(root, "DEMO", "R", "midthickness", "ses-01")
        mid.unlink()
        with self.assertRaisesRegex(ValueError, "Target 1.*missing native R"):
            self.export([target(p, allow_below_threshold=True)], root=root)
        save_shape(pair[0], [0., .5])
        with self.assertRaisesRegex(ValueError, "vertex count"):
            bridge.cmd_overlay(args(root, cache=self.tmp / "mismatch", map=FC))

    def test_missing_seed_mask_warns_at_pick_and_export(self):
        root = self.copy_data()
        (root / "rest/sub-DEMO/sub-DEMO_seed_masks.npz").unlink()
        pick = bridge.Worker().run("pick", dict(self.common, root=str(root), map=FC,
                                                peak_in_region="L-precentral", size=1))
        warning = ("Seed membership is unknown because the seed mask file is missing; "
                   "the peak may lie inside the seed.")
        self.assertIsNone(pick["in_seed"])
        self.assertIn(warning, pick["warnings"])
        folder, raw, report = self.export([target(pick)], root=root)
        self.assertIn(warning, raw["selection"][0]["warnings"])
        self.assertIn(warning, " ".join(report["warnings"]))
        self.assertIn(warning, (folder / "READ-ME.txt").read_text())

    def test_narrow_and_empty_rest_windows_preserve_signed_map_and_threshold(self):
        peak = self.pick(FC, peak_in_region="L-precentral")
        volume = self.study.volume(FC)
        narrow = volume.maximum - .0001
        folder, raw, report = self.export([
            target(peak, threshold=narrow, allow_below_threshold=True),
            target(peak, threshold=1., allow_below_threshold=True),
        ])
        checked = v21._load_plan(folder)
        live, = [o for o in checked.overlays if o.kind == "r"]
        self.assertEqual((live.low, live.high), (narrow, volume.maximum))
        self.assertEqual([m["threshold"] for m in raw["maps"]], [narrow, 1.])
        review = folder / raw["maps"][1]["review_file"]
        self.assertEqual(plan.sha(live.path), plan.sha(review))
        self.assertLess(np.min(nib.load(review).dataobj), 0.)
        self.assertTrue(any("without a live overlay" in w for w in report["warnings"]))

    def test_volume_task_pick_with_unilateral_pial_and_bilateral_metrics(self):
        root = self.copy_data()
        # Both statistics still exist, but the right geometry is missing.
        for h in "LR":
            save_shape(root / f"firstlevel/sub-DEMO/surface/production/sprod_gt_evsem_stat-z_hemi-{h}.shape.gii",
                       np.full(len(cortex.hemisphere(self.study, h).mid), 2.))
        sources.find_surface_file(root, "DEMO", "R", "pial", "ses-01").unlink()
        w = bridge.Worker()
        kw = dict(self.common, root=str(root), map=TASK, size=1)
        peak = w.run("pick", dict(kw, peak_in_region="L-precentral"))
        self.assertIn(TASK, w.study.surface_maps)
        self.assertTrue(peak["volume_in_roi"])
        self.assertIsNone(peak["surface_value"])
        self.assertEqual(peak["value"], peak["z_volume"])
        self.assertNotIn("R", w.study.hemispheres)
        clicked = w.run("pick", dict(kw, ras=peak["ras"]))
        self.assertEqual(clicked["value"], peak["value"])
        self.assertEqual(clicked["map_hash"], peak["map_hash"])
        _, raw, _ = self.export([target(peak)], root=root)
        self.assertEqual(raw["selection"][0]["source_digest"], peak["map_hash"])
        self.assertIsNone(raw["selection"][0]["surface_value"])
        # An explicit vertex comparison and a rest projection both need the native pair.
        with self.assertRaisesRegex(ValueError, "missing native R pial"):
            w.run("pick", dict(kw, hemisphere="L", vertex=peak["surface_vertex"]))
        with self.assertRaisesRegex(ValueError, "missing native R pial"):
            w.run("pick", dict(kw, map=FC, peak_in_region="L-precentral"))

    def test_cortex_mask_is_bound_to_cold_selection_meshes_and_final_rehash(self):
        root = self.copy_data()
        pial = sources.find_surface_file(root, "DEMO", "L", "pial", "ses-01")
        mask = pial.with_name(pial.name.replace("pial.surf.gii", "desc-cortex_mask.label.gii"))
        data = np.ones(len(cortex.hemisphere(self.study, "L").mid), dtype=np.int32)
        gii = nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(data, intent="NIFTI_INTENT_LABEL")])
        nib.save(gii, mask)
        kw = dict(self.common, root=str(root), map=TASK, size=1, peak_in_region="L-precentral")
        worker = bridge.Worker()
        picked = worker.run("pick", kw)
        study = worker.study
        self.assertIn(mask, study.hemispheres["L"].files)
        key, original = study.source_key(mask), plan.sha(mask)
        entry = target(picked)
        item = bridge._draft_target(study, entry)
        self.assertEqual(item["display_hash"][key], original)
        folder = self.tmp / "mask-provenance"
        folder.mkdir()
        plan._write(study, [item], [], folder, native=True)
        raw = json.loads((folder / "plan.json").read_text())
        self.assertEqual(raw["sources"][key], original)
        self.assertEqual(raw["selection"][0]["display_hash"][key], original)
        checked = v21._load_plan(folder)
        cortical = [m for m in checked.reconstructions if m["kind"].startswith("cortex_")]
        self.assertEqual([m["sources"][key] for m in cortical], [original, original])
        raw["reconstructions"][0]["sources"].pop(key)
        with self.assertRaisesRegex(ValueError, "missing or ambiguous L cortex mask"):
            v21._reconstructions(raw)

        gii.darrays[0].data[0] = 0
        nib.save(gii, mask)
        fresh = bridge.Worker().run("pick", kw)
        self.assertNotEqual(picked["map_hash"], fresh["map_hash"])
        with self.assertRaisesRegex(ValueError, "Source files changed"):
            self.export([entry], root=root)
        # A warm Study has cached the original digest. The final disk read must
        # independently detect the change even without the worker's file stamps.
        out = self.tmp / "stale-mask"
        with self.assertRaisesRegex(ValueError, "Source files changed"):
            plan.export(study, [item], [], out, native=False)
        self.assertFalse(out.exists())
        self.assertFalse(out.with_suffix(".zip").exists())

    def test_native_batch_rehashes_surface_inputs_before_publication(self):
        root = self.copy_data()
        study = plan.Study("DEMO", root, "ses-01")
        study.select(TASK)
        item = study.draft("L-precentral", 3.1, size=1)
        self.assertNotIn("display_hash", item)
        cortex.hemisphere(study, "R")
        path = sources.find_surface_file(root, "DEMO", "R", "midthickness", "ses-01")
        gii = nib.load(path)
        gii.darrays[0].data[0, 0] += .125
        nib.save(gii, path)
        folder = self.tmp / "stale cortex"
        with patch.object(v21, "build") as writer, self.assertRaisesRegex(ValueError, "Source files changed"):
            plan.export(study, [item], [], folder, native=True)
        writer.assert_not_called()
        self.assertFalse(folder.exists())
        self.assertFalse(folder.with_suffix(".zip").exists())

    def test_extra_inputs_are_rehashed_even_without_target_or_native_surface_dependencies(self):
        root = self.copy_data()
        study = plan.Study("DEMO", root, "ses-01")
        study.select(TASK)
        item = study.draft("L-precentral", 3.1, size=1)
        self.assertNotIn("display_hash", item)
        task = "almsemanticvisual/language_gt_control"
        folder = plan.export(study, [item], [], self.tmp / "extra-inputs", native=False,
                             extra_overlays=[{"key": task, "threshold": 4.}], include_all_overlays=True)
        raw = json.loads((folder / "plan.json").read_text())
        self.assertEqual([(m["key"], m["threshold"]) for m in raw["maps"]], [(TASK, 3.1), (task, 4.), (FC, .3)])
        expected = set(study.inputs)
        for path in study.maps.values():
            expected.update([path, *sources.run_files(path)])
        pair = study.rest_seeds["55b_L"]
        expected.update([*pair, cortex.seed_mask_path(study)])
        expected.update(sources.find_surface_file(root, "DEMO", h, kind, "ses-01")
                        for h in "LR" for kind in ("pial", "midthickness"))
        self.assertEqual(raw["sources"], {study.source_key(p): plan.sha(p) for p in expected})
        # All three volumes are warm. A changed source must still invalidate the
        # export, including a surface consumed only by the extra FC projection.
        mid = sources.find_surface_file(root, "DEMO", "R", "midthickness", "ses-01")
        for path in (mid, pair[0], study.maps[task], sources.run_files(study.maps[task])[0]):
            with self.subTest(file=path.name):
                out = self.tmp / "stale-extra"
                original = path.read_bytes()
                try:
                    path.write_bytes(original + b" ")
                    with self.assertRaisesRegex(ValueError, "Source files changed"):
                        plan.export(study, [item], [], out, native=False, extra_overlays=[task, FC])
                finally:
                    path.write_bytes(original)
                self.assertFalse(out.exists())
                self.assertFalse(out.with_suffix(".zip").exists())

    def test_unprojectable_fc_is_reported_in_all_mode_and_rejected_if_selected(self):
        root = self.copy_data()
        sources.find_surface_file(root, "DEMO", "R", "midthickness", "ses-01").unlink()
        study = plan.Study("DEMO", root, "ses-01")
        item = study.for_map(TASK).draft("L-precentral", 3.1, size=1)
        out = self.tmp / "missing-mid"
        with self.assertRaisesRegex(ValueError, "Extra overlay rest/55b_L.*missing native R"):
            plan.export(study, [item], [], out, native=False, extra_overlays=[FC])
        self.assertFalse(out.exists())
        self.assertFalse(out.with_suffix(".zip").exists())
        plan.export(study, [item], [], out, native=False, include_all_overlays=True)
        raw = json.loads((out / "plan.json").read_text())
        self.assertEqual({m["key"] for m in raw["maps"]}, set(study.maps))
        self.assertTrue(any(FC in w and "missing native R midthickness" in w for w in raw["warnings"]))
        self.assertEqual([o.kind for o in v21._load_plan(out).overlays], ["atlas", "z", "roi", "z"])

    @unittest.skipUnless(sys.platform == "darwin" and v21.TEMPLATE.is_file() and shutil.which("swift"),
                         "requires the Mac v21 template and Swift")
    def test_partial_native_exports_report_omissions_and_keep_skin(self):
        root = self.copy_data()
        request = {"targets": [{"key": TASK, "region": "L-precentral", "size": 1}]}
        for missing, expected, warning in (
            ("midthickness", ["FreeSurfer Pial", "Skin"], "Missing measured midthickness or white surface for R"),
            ("pial", ["Skin"], "Missing native pial surface for R"),
        ):
            with self.subTest(missing=missing):
                sources.find_surface_file(root, "DEMO", "R", missing, "ses-01").unlink()
                folder = self.tmp / ("without-" + missing)
                report = bridge.cmd_export(args(root, request=request, out=folder, images_only=False))
                raw = json.loads((folder / "plan.json").read_text())
                self.assertEqual(report["reconstructions"], expected)
                self.assertEqual([r["name"] for r in raw["reconstructions"]], expected)
                self.assertEqual(report["warnings"], raw["warnings"])
                self.assertIn(warning, " ".join(report["warnings"]))
                self.assertIn(warning, (folder / "READ-ME.txt").read_text())
                counts = v21.validate(folder)
                self.assertEqual((counts["reconstructions"], counts["overlays"], counts["rois"]),
                                 (len(expected), 2, 1))

    def test_no_silent_substitution_or_override(self):
        for key in ("rest/missing", "unknown/map", None):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, r"Target 1 \(Bad\)"):
                self.export([{"name": "Bad", "key": key, "region": "L-precentral"}])
        ctrl = self.pick(peak_in_region="R-superiortemporal")
        self.assertTrue(ctrl["requires_override"])
        for allow in (False, "false", 1):
            with self.subTest(allow=allow), self.assertRaisesRegex(ValueError, r"Target 1 \(Control\)"):
                self.export([target(ctrl, name="Control", allow_below_threshold=allow)])
        for key, threshold in [(TASK, 0), (FC, 1.1), (FC, -.1)]:
            with self.subTest(key=key, t=threshold), self.assertRaisesRegex(ValueError, "threshold"):
                self.pick(key, peak_in_region="L-precentral", threshold=threshold)
        with self.assertRaisesRegex(ValueError, "Unknown cortical parcel"):
            self.pick(FC, peak_in_region="custom")

    def test_single_marker_and_failed_plane_agree(self):
        ras = [-2, 0, 5]
        with self.assertRaisesRegex(ValueError, "single marker"):
            self.pick(ras=ras, angle=45.)
        with self.assertRaisesRegex(ValueError, "boundary"):
            self.pick(ras=ras, size=3)
        marker = self.pick(ras=ras)
        self.assertIsNone(marker["depth_mm"])
        self.assertEqual(marker["axes_method"], "unoriented_marker")
        for kw, msg in (({"angle": 45.}, "single marker"), ({"size": 3}, "boundary")):
            with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, f"Target 1 .*Boundary.*{msg}"):
                self.export([target(marker, name="Boundary", allow_below_threshold=True, **kw)])

    def test_outside_node_is_flagged_before_named_refusal(self):
        pick = self.pick(ras=[-46., 2., -29.], size=5, angle=35., spacing=30.)
        self.assertFalse(pick["grid_in_volume"])
        self.assertTrue(pick["nodes_outside"])
        self.assertEqual(pick["nodes_outside"], [[g["i"], g["j"]] for g in pick["grid_points"]
                                                   if not g["in_volume"]])
        with self.assertRaisesRegex(ValueError, r"Target 1 \(Too wide\).*node \(.*\) RAS .*outside"):
            self.export([target(pick, name="Too wide", angle=35., size=5, spacing=30.,
                                allow_below_threshold=True)])

    def test_lateral_reference_and_continuity(self):
        for side in (-1, 1):
            for sign in (-1, 1):
                axes = []
                for nz in (.89999, .90001):
                    normal = [side * np.sqrt(1 - nz**2), 0., sign * nz]
                    zero = plan.axes_from_normal(normal)
                    np.testing.assert_allclose(zero[0], [0, -1, 0])
                    rot = plan.axes_from_normal(normal, 30.)
                    self.assertGreater(rot[0, 2], 0.)
                    self.assertAlmostEqual(np.linalg.det(rot), 1.)
                    axes.append(rot)
                np.testing.assert_allclose(*axes, atol=1e-4)
        for n in ([0., 1., 0.], [0., -1., 0.], [0., 0., 1.]):
            a = plan.axes_from_normal(n, 42.)
            np.testing.assert_allclose(a @ a.T, np.eye(3), atol=1e-7)

    def test_ipsilateral_and_same_parcel_snap(self):
        w = self.worker
        p = self.pick(FC, peak_in_region="L-precentral")
        h = cortex.hemisphere(w.study, "L")
        v = p["vertex"]
        # Replace a label right at the surface and verify the search stays in parcel.
        ijk = tuple(p["ijk"])
        old = w.study.labels[ijk]
        try:
            for other in (2024, 1022):
                w.study.labels[ijk] = other
                locked = self.pick(FC, vertex=v, hemisphere="L")
                self.assertEqual(locked["region"], "L-precentral")
                self.assertNotEqual(locked["ijk"], p["ijk"])
                self.assertEqual(locked["value"], p["value"])
                self.assertLessEqual(locked["snap_mm"], 3.)
        finally:
            w.study.labels[ijk] = old
        with self.assertRaisesRegex(ValueError, "do not agree"):
            self.pick(FC, vertex=v, hemisphere="R", ras=h.verts[v].tolist())
        with self.assertRaisesRegex(ValueError, "Invalid L vertex"):
            self.pick(FC, hemisphere="L", vertex=len(h.mid))
        with self.assertRaisesRegex(ValueError, "requires --hemisphere"):
            self.pick(vertex=1)
        # A disconnected fold can be physically closer than the adjacent vertex on a bank.
        from types import SimpleNamespace
        from scipy.spatial import cKDTree
        pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, .5], [1, 0, .5], [0, 1, .5]])
        mesh = SimpleNamespace(mid=pts, tree=cKDTree(pts), faces=np.array([[0, 1, 2], [3, 4, 5]]))
        np.testing.assert_array_equal(cortex._same_bank(mesh, 0, pts[[0, 3, 4, 1]]),
                                      [True, False, False, True])

    def test_anatomical_depth_first_exit(self):
        p = (60, 80, 100)
        head = np.zeros(self.study.ref.shape, bool)
        head[50:70, 80, 100] = True
        head[75:100, 80, 100] = True
        depth = bridge._compute_depth_mm(self.study, p, np.array([1., 0., 0.]), head)
        self.assertAlmostEqual(depth, 9.5)

    def test_precise_subject_session_and_freesurfer_resolution(self):
        root = self.copy_data()
        fs = root / "fmriprep/sourcedata/freesurfer"
        rel = "surf/lh.sulc"
        for sub in ("sub-DEMO2", "sub-DEMO.long.ses-01", "sub-DEMO_ses-01.long"):
            p = fs / sub / rel
            p.parent.mkdir(parents=True)
            p.write_bytes(b"other")
        self.assertIsNone(sources.find_freesurfer_file(root, "DEMO", rel))
        pial = cortex.hemisphere(self.study, "L")
        for session, n in [("ses-01", len(pial.verts)), ("ses-02", 3)]:
            p = fs / f"sub-DEMO_{session}" / rel
            p.parent.mkdir(parents=True)
            nib.freesurfer.write_morph_data(p, np.arange(n, dtype=np.float32))
            nib.freesurfer.write_geometry(p.with_suffix(".white"), pial.verts[:n], np.array([[0, 1, 2]]))
        good = fs / "sub-DEMO_ses-01" / rel
        self.assertEqual(sources.find_freesurfer_file(root, "DEMO", rel), good)
        self.assertEqual(sources.find_freesurfer_file(root, "DEMO", rel, "ses-01"), good)
        self.assertIsNone(sources.find_freesurfer_file(root, "DEMO", rel, "ses-03"))
        nib.freesurfer.write_geometry(fs / "sub-DEMO_ses-02/surf/lh.white", pial.verts, pial.faces)
        with self.assertRaisesRegex(ValueError, "Ambiguous FreeSurfer"):
            sources.find_freesurfer_file(root, "DEMO", rel)
        shared = fs / "sub-DEMO" / rel
        shared.parent.mkdir(parents=True)
        shutil.copyfile(good, shared)
        self.assertEqual(sources.find_freesurfer_file(root, "DEMO", rel, "ses-03"), shared)
        self.assertEqual(sources.find_freesurfer_file(root, "DEMO", rel, "ses-01"), good)
        sub = root / "fmriprep/sub-DEMO"
        second = shutil.copytree(sub / "ses-01", sub / "ses-02")
        for p in (second / "anat").glob("*"):
            p.rename(p.with_name(p.name.replace("ses-01", "ses-02")))
        disc = bridge.cmd_discover(Namespace(root=root))["subjects"][0]
        self.assertEqual(disc["anat_sessions"], ["ses-01", "ses-02"])
        self.assertIsNone(disc["anat_session"])
        with self.assertRaisesRegex(ValueError, "Found 2"):
            plan.Study("DEMO", root)
        s2 = plan.Study("DEMO", root, "ses-02")
        self.assertEqual(s2.anat_session, "ses-02")
        self.assertTrue(all("ses-02" in str(p) for p in s2.inputs))
        p = sources.find_surface_file(root, "DEMO", "L", "pial", "ses-02")
        p.rename(p.with_name(p.name.replace("_hemi-", "_space-fsLR_hemi-")))
        self.assertIsNone(sources.find_surface_file(root, "DEMO", "L", "pial", "ses-02"))

    def test_rejects_tkras_offset_even_inside_fov(self):
        root = self.copy_data()
        for kind in ("pial", "midthickness"):
            p = sources.find_surface_file(root, "DEMO", "L", kind, "ses-01")
            gii = nib.load(p)
            gii.darrays[0].data[:] += np.array([0., 20., 0.])
            nib.save(gii, p)
        with self.assertRaisesRegex(ValueError, "surface alignment"):
            cortex.hemisphere(plan.Study("DEMO", root), "L")

    def test_gls_over_legacy_in_both_spaces_and_atomic_symlink_pack(self):
        root = self.copy_data()
        first = root / "firstlevel/sub-DEMO"
        vol = first / "temporal/volume/production/sprod_gt_evsem_stat-z.nii.gz"
        vol.parent.mkdir(parents=True)
        old = nib.load(self.study.maps[TASK])
        external = self.tmp / "external.nii.gz"
        nib.save(nib.Nifti1Image(np.asarray(old.dataobj) * .6, old.affine), external)
        vol.symlink_to(external)
        fs = root / "fmriprep/sourcedata/freesurfer/sub-DEMO_ses-01"
        (fs / "surf").mkdir(parents=True)
        (fs / "label").mkdir()
        for h in "LR":
            mesh = cortex.hemisphere(self.study, h)
            for folder, value in (("temporal/surface", 1.5), ("surface", 9.5)):
                path = first / folder / "production" / f"sprod_gt_evsem_stat-z_hemi-{h}.shape.gii"
                save_shape(path, np.full(len(mesh.mid), value))
            hemi = h.lower() + "h"
            nib.freesurfer.write_morph_data(fs / "surf" / f"{hemi}.sulc", np.linspace(-1, 1, len(mesh.mid)))
            nib.freesurfer.write_annot(fs / "label" / f"{hemi}.aparc.annot",
                                       np.zeros(len(mesh.mid), dtype=np.int32),
                                       np.array([[1, 2, 3, 0]], dtype=np.int32), ["precentral"])
        packed = self.tmp / "GLS.tmsdata"
        report = pack.pack_subject("DEMO", root, packed, "ses-01")
        self.assertEqual(packed.stat().st_mode & 0o777, 0o700)
        manifest = json.loads(Path(report["manifest"]).read_text())
        names = {e["path"] for e in manifest["files"]}
        self.assertEqual(manifest["models"][TASK], "temporal_gls")
        self.assertFalse(any("sub-DEMO_task-production" in n for n in names))
        self.assertTrue(any("lh.aparc.annot" in n for n in names))
        self.assertTrue(any("rh.sulc" in n for n in names))
        self.assertTrue(any("_seed_masks.npz" in n for n in names))
        self.assertFalse(any((packed / n).is_symlink() for n in names))
        s = plan.Study("DEMO", packed, "ses-01")
        self.assertEqual(plan.sha(s.maps[TASK]), plan.sha(external))
        self.assertEqual(s.volume(TASK).info["model"], "temporal_gls")
        self.assertIn("temporal/volume", s.volume(TASK).info["source"])
        self.assertTrue(np.all(cortex.overlay(s, TASK)[0] == 1.5))
        self.assertTrue(np.all(cortex.hemisphere(s, "L").labels == 1024))
        view = s.for_map(TASK)
        pick = cortex.locate(view, TASK, 3.1, peak="L-precentral")
        self.assertAlmostEqual(pick["z_volume"], self.study.volume(TASK).maximum * .6, places=5)
        self.assertTrue(pick["threshold_disagreement"])
        self.assertEqual(pick["z_surface"], 1.5)
        self.assertEqual(pick["run_z"], {})
        self.assertEqual(len(s.rest_seeds), 1)
        # A GLS surface with only a legacy volume must stay view-only.
        vol.unlink()
        partial = plan.Study("DEMO", root)
        self.assertNotIn(TASK, partial.maps)
        self.assertIn(TASK, partial.surface_maps)
        self.assertNotIn(TASK, plan.overlay_keys(partial))
        item = partial.for_map("almsemanticvisual/language_gt_control").draft("L-parstriangularis", 3.1, size=1)
        with self.assertRaisesRegex(ValueError, "unavailable map key"):
            plan.export(partial, [item], [], self.tmp / "surface-only", native=False, extra_overlays=[TASK])
        with self.assertRaisesRegex(ValueError, "matching native volume"):
            partial.select(TASK)
        # A GLS volume with only a legacy surface must sample the GLS volume.
        vol.symlink_to(external)
        shutil.rmtree(first / "temporal/surface")
        s = plan.Study("DEMO", root)
        self.assertNotIn(TASK, s.surface_maps)
        self.assertLess(float(cortex.overlay(s, TASK)[0].max()), 6.)

    def test_git_refusal_and_pack_rollback(self):
        unsafe = self.tmp / "checkout"
        (unsafe / ".git").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "outside a Git"):
            pack.pack_subject("DEMO", self.root, unsafe / "out.tmsdata")
        safe = self.tmp / "failed_pack"
        with patch.object(pack.shutil, "copyfile", side_effect=OSError("copy interrupted")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                pack.pack_subject("DEMO", self.root, safe)
        self.assertFalse(safe.exists())
        self.assertEqual(list(self.tmp.glob(".tmsdata-*")), [])

    def test_missing_run_values_are_null_in_preview_and_export(self):
        root = self.copy_data()
        run = next((root / "firstlevel/sub-DEMO").glob("*task-production*run-01*nii.gz"))
        image = nib.load(run)
        aff = image.affine.copy()
        aff[0, 3] += 500
        nib.save(nib.Nifti1Image(np.ones(image.shape, np.float32), aff), run)
        p = bridge.Worker().run("pick", dict(self.common, root=str(root), map=TASK,
                                             peak_in_region="L-precentral", size=1))
        self.assertIsNone(p["run_z"][run.name])
        json.dumps(p, allow_nan=False)
        _, raw, _ = self.export([target(p)], root=root)
        self.assertIsNone(raw["selection"][0]["run_z"][run.name])

    def test_atomic_cache_files_and_rest_slices(self):
        cache = self.tmp / "parallel_cache"
        s = self.study
        # Prime shared, read-only input buffers before parallel publication.
        for key in (TASK, FC):
            cortex.overlay(s, key)
        def publish(key):
            return bridge.cmd_overlay(args(self.root, map=key, cache=cache, _study=s))
        with ThreadPoolExecutor(max_workers=4) as workers:
            a, b, a2, b2 = workers.map(publish, [TASK, FC, TASK, FC])
        self.assertEqual(a["overlay_L"], a2["overlay_L"])
        self.assertEqual(b["overlay_R"], b2["overlay_R"])
        self.assertNotEqual(a["overlay_L"], b["overlay_L"])
        for reply in (a, b):
            values = np.fromfile(reply["overlay_L"], dtype="<f4")
            np.testing.assert_array_equal(values, cortex.overlay(s, reply["key"])[0])
        with self.assertRaisesRegex(RuntimeError, "failed"):
            bridge._atomic(Path(a["overlay_L"]), lambda fp: (_ for _ in ()).throw(RuntimeError("failed")))
        np.testing.assert_array_equal(np.fromfile(a["overlay_L"], dtype="<f4"), cortex.overlay(s, TASK)[0])
        p = self.pick(FC, peak_in_region="L-precentral")
        kw = dict(self.common, out=str(cache), ras=p["ras"])
        first = self.worker.run("slices", dict(kw, map=FC))
        second = self.worker.run("slices", kw)
        self.assertTrue(first["has_overlay"])
        self.assertEqual(first["unit"], "r")
        self.assertFalse(second["has_overlay"])
        for name in ("axial", "coronal", "sagittal"):
            self.assertNotEqual(first[name]["path"], second[name]["path"])
            with Image.open(first[name]["path"]) as img, Image.open(second[name]["path"]) as gray:
                self.assertTrue(np.any(np.asarray(img) != np.asarray(gray)))

    def test_hash_and_raw_selection_are_independent_of_worker_history(self):
        # A deep custom point need not read any surface to be located. It must
        # nevertheless carry the same source digest as a point picked after load.
        fresh = bridge.Worker()
        args = dict(self.common, map=TASK, ras=[-25., 0., 5.], size=1)
        p = fresh.run("pick", args)
        self.assertEqual(p["region"], "custom")
        fresh.run("load", dict(self.common, cache=str(self.tmp / "order")))
        self.assertEqual(fresh.run("pick", args), p)
        other = self.pick(FC, peak_in_region="L-precentral")
        _, raw, _ = self.export([target(p, allow_below_threshold=True), target(other)])
        self.assertEqual(raw["selection"][0]["source_digest"], p["map_hash"])
        self.assertEqual(raw["selection"][1]["source_digest"], other["map_hash"])
        with self.assertRaisesRegex(ValueError, "Expected L-postcentral, found L-precentral"):
            self.export([target(other, vertex=None, region="L-postcentral")])

    def test_exact_threshold_and_invalid_numbers(self):
        p = self.pick(FC, peak_in_region="L-precentral")
        value = p["volume_value"]
        threshold = float(np.nextafter(value, 1.))
        check = self.pick(FC, hemisphere="L", vertex=p["vertex"], threshold=threshold)
        self.assertFalse(check["volume_in_roi"])
        self.assertTrue(check["requires_override"])
        folder, raw, _ = self.export([target(check, allow_below_threshold=True)])
        roi = next(o for o in raw["overlays"] if o["kind"] == "roi")
        self.assertFalse(nib.load(folder / roi["file"]).dataobj[tuple(p["ijk"])])
        for ras in ([True, 0., 5.], ["-12", 4., 5.], [None, 0., 1.]):
            with self.subTest(ras=ras), self.assertRaisesRegex(ValueError, "scanner RAS"):
                self.export([target(p, ras=ras)])
        for field in ("size", "threshold", "spacing", "angle"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Target 1"):
                self.export([target(p, **{field: True})])

    def test_names_custom_roi_and_explicit_review(self):
        p = self.pick(peak_in_region="L-precentral")
        entries = [target(p, name=raw, region="custom", allow_below_threshold=True, threshold=1e3)
                   for raw in ("", "   ", "左額", "Móteur")]
        _, raw, result = self.export(entries)
        self.assertEqual([t["name"] for t in raw["targets"]],
                         ["DRAFT_01_custom", "DRAFT_02_custom", "DRAFT_03_custom", "DRAFT_04_Moteur"])
        rois = [o for o in raw["overlays"] if o["kind"] == "roi"]
        self.assertEqual(len(rois), 1)
        self.assertIn("all_cortex", rois[0]["name"])
        self.assertEqual(len(result["summary"]["overrides"]), 4)
        self.assertTrue(any("empty ROI" in w for w in result["warnings"]))
        for item in raw["selection"]:
            self.assertNotIn("axes", item)
            self.assertNotIn("coil_angle", item)

    def test_synthetic_asymmetric_lateral_grid(self):
        folder = self.tmp / "asymmetric"
        result = phantom.phantom(folder, native=False)
        self.assertEqual(result["grid_nodes"], 18)
        proj = v21._load_plan(folder)
        stats = next(o for o in proj.overlays if o.kind == "z")
        self.assertEqual((stats.low, stats.high), (3., 7.))
        self.assertEqual(np.max(nib.load(stats.path).dataobj), 8.)
        self.assertEqual(next(o.low for o in proj.overlays if o.kind == "atlas"), .5)
        grid = proj.grids[1]
        np.testing.assert_allclose(grid.axes, plan.axes_from_normal([-.8, 0, .6]))
        anatomy = nib.load(proj.anatomy)
        for coord, intensity in [([-40, 0, -20], 800), ([-34, 10, -12], 700), ([-40, 10, -20], 900)]:
            vox = np.rint(nib.affines.apply_affine(np.linalg.inv(anatomy.affine), coord)).astype(int)
            self.assertEqual(anatomy.dataobj[tuple(vox)], intensity)

    def test_publish_exclusive_falls_back_when_hard_links_unsupported(self):
        p = self.pick(peak_in_region="L-precentral")
        out = self.tmp / "exfat_fallback"
        with patch.object(os, "link", side_effect=OSError(errno.ENOTSUP, "Operation not supported")):
            folder, _, result = self.export([target(p)], path=out)
            zip_path = Path(result["zip"])
            self.assertTrue(zip_path.is_file())
            with zipfile.ZipFile(zip_path) as archive:
                self.assertIsNone(archive.testzip())
            # Exclusive fallback must still refuse to overwrite an existing file.
            with self.assertRaises(FileExistsError):
                plan._publish_exclusive(folder / "plan.json", zip_path)

    def test_custom_target_continuous_ras_idempotent_on_export(self):
        # Find a non-cortex brain voxel at distance ~3.0 mm from cortex so a continuous
        # click slightly farther than 3.0 mm previously drifted on re-submission.
        from scipy import ndimage as ndi
        dist = ndi.distance_transform_edt(~self.study.cortex)
        candidates = np.argwhere(self.study.brain & (~self.study.cortex) & (dist >= 2.8) & (dist <= 3.05))
        self.assertGreater(len(candidates), 0)
        vox = tuple(int(c) for c in candidates[0])
        ras_center = self.study.ras(vox)
        # Re-submitting an explicit custom target must keep the exact voxel without drifting.
        picked = self.pick(ras=ras_center)
        picked_again = self.pick(ras=picked["ras"])
        self.assertEqual(picked_again["ijk"], picked["ijk"])
        self.assertEqual(picked_again["ras"], picked["ras"])
        # Continuous click offset within voxel bounds must snap idempotently.
        continuous = [c + 0.42 for c in ras_center]
        first = self.pick(ras=continuous)
        second = self.pick(ras=first["ras"])
        self.assertEqual(second["ijk"], first["ijk"])
        self.assertEqual(second["ras"], first["ras"])
        # Explicit custom region at a non-cortex voxel stays locked during export.
        _, raw, _ = self.export([{
            "key": TASK, "ras": ras_center, "region": "custom",
            "threshold": 3.1, "size": 1, "spacing": 10., "angle": 0.,
            "allow_below_threshold": True,
        }])
        self.assertEqual(raw["targets"][0]["ras"], ras_center)
