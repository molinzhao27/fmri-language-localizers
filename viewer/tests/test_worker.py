"""Real line protocol, cache invalidation, latency and the Swift decoding boundary."""
from argparse import Namespace
from contextlib import closing, redirect_stderr
import csv
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import plistlib
import select
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np

import brainsight_audit as audit
import brainsight_plan as plan
import brainsight_surface as bridge
import brainsight_sources as sources
import brainsight_v20 as v20

if __package__:
    from .test_brainsight_v20 import decode_rrmesh
else:
    from test_brainsight_v20 import decode_rrmesh

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "app/Sources/fMRIViewer/Models"
SCRIPT = ROOT / "engine/brainsight_surface.py"
FC = "rest/55b_L"


class Pipe:
    def __init__(self):
        self.child = subprocess.Popen([sys.executable, str(SCRIPT), "serve"], text=True,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.seq = 0

    def send(self, line):
        print(line, file=self.child.stdin, flush=True)
        if not select.select([self.child.stdout], [], [], 30)[0]:
            raise AssertionError("Worker timed out")
        data = self.child.stdout.readline()
        if not data:
            raise AssertionError(self.child.stderr.read())
        return json.loads(data)

    def run(self, cmd, args=None, *, error=False):
        self.seq += 1
        msg = self.send(json.dumps({"id": self.seq, "cmd": cmd, "args": args or {}}))
        if msg["id"] != self.seq or msg["ok"] != (not error):
            raise AssertionError(msg)
        return msg["error"] if error else msg["result"]

    def close(self):
        try:
            if self.child.poll() is None:
                self.child.stdin.close()
                self.child.wait(timeout=10)
        finally:
            if self.child.poll() is None:
                self.child.kill()
                self.child.wait()
            for pipe in (self.child.stdin, self.child.stdout, self.child.stderr):
                pipe.close()


class WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.tmp = Path(tmp.name).resolve()
        cls.worker = Pipe()
        cls.addClassCleanup(cls.worker.close)
        cls.demo = cls.worker.run("demo", {"out": str(cls.tmp / "demo")})
        cls.root = Path(cls.demo["derivatives_root"])
        cls.args = {"root": str(cls.root), "subject": "DEMO", "anat_session": "ses-01"}
        cls.cache = str(cls.tmp / "cache")
        cls.load = cls.worker.run("load", dict(cls.args, cache=cls.cache))
        cls.landmarks = cls.worker.run("landmarks", cls.args)
        cls.check = cls.worker.run("check_landmarks", dict(cls.args, landmarks=cls.landmarks["landmarks"]))
        cls.overlay = cls.worker.run("overlay", dict(cls.args, map=FC, cache=cls.cache))
        cls.base = cls.worker.run("pick", dict(cls.args, map=FC, size=5, spacing=6., peak_in_region="R-precentral"))
        cls.pick_args = dict(cls.args, map=FC, ras=cls.base["ras"], hemisphere=cls.base["hemisphere"],
                             vertex=cls.base["vertex"], threshold=.3, size=5, spacing=6., angle=37.)
        cls.pick = cls.worker.run("pick", cls.pick_args)
        cls.slice_args = dict(cls.args, map=FC, threshold=.3, ras=cls.base["ras"], out=str(cls.tmp / "slices"))
        cls.slices = cls.worker.run("slices", cls.slice_args)

    def test_handshake_bad_lines_shutdown_and_eof(self):
        child = Pipe()
        self.addCleanup(child.close)
        self.assertTrue(child.run("ping")["ready"])
        for line in ("not json", "[]", '{"id":9,"cmd":"pick","args":{"ras":NaN}}'):
            self.assertFalse(child.send(line)["ok"])
        self.assertTrue(child.run("unknown", error=True))
        self.assertTrue(child.run("pick", {"root": "no"}, error=True))
        self.assertTrue(child.run("pick", dict(self.args, map=FC, size=2), error=True))
        self.assertTrue(child.send('{"id":"abc","cmd":"ping"}')["ok"])
        self.assertTrue(child.run("shutdown")["shutdown"])
        self.assertEqual(child.child.wait(timeout=5), 0)
        self.assertEqual(child.child.stdout.read(), "")
        eof = subprocess.run([sys.executable, str(SCRIPT), "serve"], input="", text=True,
                             capture_output=True, timeout=15)
        self.assertEqual((eof.returncode, eof.stdout), (0, ""))

    def test_handler_stdout_cannot_corrupt_protocol(self):
        def chatty(_):
            print("unrelated diagnostic output")
            return {"test": 1}
        request = StringIO('{"id":"test","cmd":"ping","args":{}}\n')
        stream, stderr = StringIO(), StringIO()
        with patch.object(bridge, "cmd_ping", chatty), redirect_stderr(stderr):
            bridge.serve(request, stream)
        self.assertEqual(json.loads(stream.getvalue()), {"id": "test", "ok": True, "result": {"test": 1}})
        self.assertIn("diagnostic", stderr.getvalue())

    def test_non_utf8_oversized_system_exit_and_traceback_survival(self):
        child = subprocess.Popen(
            [sys.executable, str(SCRIPT), "serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        try:
            def exchange(raw: bytes) -> dict:
                child.stdin.write(raw)
                child.stdin.flush()
                if not select.select([child.stdout], [], [], 30)[0]:
                    raise AssertionError("Worker timed out")
                line = child.stdout.readline()
                if not line:
                    raise AssertionError(child.stderr.read().decode("utf-8", errors="replace"))
                return json.loads(line.decode("utf-8"))

            bad_utf8 = exchange(b"\xff\xfe\x80\n")
            self.assertFalse(bad_utf8["ok"])
            self.assertIsNone(bad_utf8["id"])
            ping1 = exchange(b'{"id":1,"cmd":"ping"}\n')
            self.assertTrue(ping1["ok"] and ping1["id"] == 1 and ping1["result"]["ready"])

            oversized = b'{"id":2,"cmd":"ping","pad":"' + (b"x" * (bridge.MAX_LINE_BYTES + 1024)) + b'"}\n'
            too_big = exchange(oversized)
            self.assertFalse(too_big["ok"])
            self.assertIsNone(too_big["id"])
            self.assertIn("maximum line size", too_big["error"])

            ping2 = exchange(b'{"id":3,"cmd":"ping"}\n')
            self.assertTrue(ping2["ok"] and ping2["id"] == 3 and ping2["result"]["ready"])
            done = exchange(b'{"id":4,"cmd":"shutdown"}\n')
            self.assertTrue(done["ok"] and done["result"]["shutdown"])
            self.assertEqual(child.wait(timeout=10), 0)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
            for pipe in (child.stdin, child.stdout, child.stderr):
                pipe.close()

        # Verify SystemExit formatting and traceback logging for unexpected non-ValueError errors.
        req = b'{"id":"s1","cmd":"ping","args":{}}\n'
        stream, stderr = StringIO(), StringIO()
        with patch.object(bridge, "cmd_ping", side_effect=SystemExit(2)), redirect_stderr(stderr):
            bridge.serve(BytesIO(req), stream)
        reply = json.loads(stream.getvalue())
        self.assertEqual(reply, {"id": "s1", "ok": False, "error": "Exited with status 2"})

        stream, stderr = StringIO(), StringIO()
        with patch.object(bridge, "cmd_ping", side_effect=RuntimeError("unexpected boom")), redirect_stderr(stderr):
            bridge.serve(BytesIO(req), stream)
        reply = json.loads(stream.getvalue())
        self.assertEqual(reply, {"id": "s1", "ok": False, "error": "unexpected boom"})
        self.assertIn("Traceback (most recent call last):", stderr.getvalue())
        self.assertIn("RuntimeError: unexpected boom", stderr.getvalue())

        stream, stderr = StringIO(), StringIO()
        with patch.object(bridge, "cmd_ping", side_effect=ValueError("expected input error")), redirect_stderr(stderr):
            bridge.serve(BytesIO(req), stream)
        reply = json.loads(stream.getvalue())
        self.assertEqual(reply, {"id": "s1", "ok": False, "error": "expected input error"})
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_mid_request_mutation_is_not_masked_by_input_stamps(self):
        root = shutil.copytree(self.root, self.tmp / "mid_mutation")
        common = dict(self.args, root=str(root))
        w = bridge.Worker()
        w.run("load", dict(common, cache=str(self.tmp / "mid_cache")))
        target_key = "almsemanticvisual/language_gt_control"
        target_map = w.study.maps[target_key]
        self.assertIn(target_map, w.stamp)
        self.assertNotIn(target_map, w.study._input_stamps)

        orig_hashes = w.study.hashes
        mutated = False

        def mutating_hashes(paths):
            nonlocal mutated
            if not mutated and target_map in paths:
                mutated = True
                # Replace file on disk mid-request before hashes() records its stamp.
                alt = target_map.with_name("replaced.nii.gz")
                shutil.copyfile(target_map, alt)
                os.replace(alt, target_map)
            return orig_hashes(paths)

        with patch.object(w.study, "hashes", side_effect=mutating_hashes):
            with self.assertRaisesRegex(ValueError, "Source files changed during request"):
                w.run("pick", dict(common, map=target_key, peak_in_region="L-precentral"))
        self.assertTrue(mutated)
        self.assertIsNone(w.study)
        self.assertTrue(w.changed)

    def test_worker_discovery_and_load_agree_on_native_export(self):
        discovery = self.worker.run("discover", {"root": str(self.root)})
        template = v20.TEMPLATE.is_file()
        for reply in (discovery, self.load):
            self.assertIs(reply["has_v20_template"], template)
            self.assertIs(reply["can_build_native"], template and sys.platform == "darwin" and bool(shutil.which("swift")))

    def test_gyrus_cold_warm_manual_flip_and_native_readback(self):
        self.assertIs(self.load["supports_gyrus_alignment"], True)
        worker = Pipe()
        self.addCleanup(worker.close)
        grid = {"trajectory": True, "curved": True, "size": 3, "spacing": 6.}
        args = dict(self.args, map=plan.DEFAULT_MAP, peak_in_region="L-precentral", **grid)
        auto = worker.run("pick", dict(args, angle_mode="gyrus"))
        self.assertEqual(auto, worker.run("pick", dict(args, angle_mode="gyrus", angle=0.)))
        self.assertEqual(auto, self.worker.run("pick", dict(args, angle_mode="gyrus")))
        self.assertEqual((auto["alignment_status"], auto["contact_status"]), ("ok", "ok"))
        self.assertEqual(auto["coil_angle"], auto["gyrus_angle"])
        self.assertGreater(auto["gyrus_coherence"], .30)
        self.assertGreater(auto["gyrus_sign_score"], .10)
        self.assertNotEqual(round(auto["coil_angle"], 5), auto["coil_angle"])
        flip = (auto["coil_angle"] + 180.) % 360.
        manual = worker.run("pick", dict(args, angle_mode="manual", angle=flip))
        self.assertEqual(manual["input_coil_angle"], flip)
        self.assertEqual(manual["coil_angle"], flip)
        self.assertEqual(manual["gyrus_angle"], auto["gyrus_angle"])
        for a, b in zip(auto["grid_points"], reversed(manual["grid_points"]), strict=True):
            self.assertEqual((a["i"], a["j"]), (-b["i"], -b["j"]))
            np.testing.assert_allclose(a["ras"], b["ras"], atol=1e-10, rtol=0)
            np.testing.assert_allclose(a["axes"], np.diag([-1., -1., 1.]) @ b["axes"], atol=1e-10, rtol=0)
            self.assertAlmostEqual(a["value"], b["value"])
            self.assertEqual(a["in_roi"], b["in_roi"])

        selected = {k: auto[k] for k in ("key", "ras", "threshold", "region", "map_hash", "hemisphere",
                                         "vertex", "surface_vertex")}
        automatic = dict(selected, **grid, name="Gyrus", angle_mode="gyrus", expected_coil_angle=auto["coil_angle"])
        flipped = dict(selected, **grid, name="Flipped", angle_mode="manual", angle=flip)
        folder = self.tmp / "gyrus"
        native = self.load["can_build_native"]
        export = dict(self.args, out=str(folder), images_only=not native)
        stale = dict(automatic, expected_coil_angle=flip)
        error = worker.run("export", dict(export, request={"targets": [stale]}), error=True)
        self.assertIn("Stale expected_coil_angle", error)
        self.assertFalse(folder.exists())
        self.assertFalse(folder.with_suffix(".zip").exists())
        report = worker.run("export", dict(export, request={"targets": [automatic, flipped]}))
        self.assertEqual(report["has_bsproj"], native)
        raw = json.loads((folder / "plan.json").read_text())
        self.assertEqual(len(raw["warnings"]), len(set(raw["warnings"])))
        self.check_gyrus_tsv(folder, raw, (auto, manual))
        if native:
            self.assertEqual(v20.validate(folder)["grid_nodes"], 18)
            project = v20._load_plan(folder)
            with closing(v20._open_readonly(folder / v20.DRAFT)) as db:
                parents = db.execute("SELECT * FROM ZTARGETNODE WHERE ZTYPE=2 ORDER BY Z_PK")
                for parent, preview in zip(parents, (auto, manual), strict=True):
                    self.assertEqual((parent["ZNODETWIST"], parent["ZCURVATURE"]), (0., 0.))
                    center = project.world @ v20._read_transform(parent["ZPOSITION"])
                    rows = db.execute("SELECT * FROM ZTARGETNODE WHERE ZPARENT=? ORDER BY ZINDEXY,ZINDEXX",
                                      (parent["Z_PK"],))
                    for row, node in zip(rows, preview["grid_points"], strict=True):
                        m = center @ v20._read_transform(row["ZTRANSFORM"]) @ v20._read_transform(row["ZPOSITION"])
                        np.testing.assert_allclose(m[:3, 3], node["ras"], atol=1e-10, rtol=0)
                        np.testing.assert_allclose(m[:3, :3], np.asarray(node["axes"]).T, atol=1e-10, rtol=0)

    def check_gyrus_tsv(self, folder, raw, previews):
        legacy = ["grid", "column", "row", "R_mm", "A_mm", "S_mm", "aparc", "z", "in_functional_ROI",
                  "brainsight_node", "unit", "value", "volume_value", "volume_in_ROI", "scalp_R_mm",
                  "scalp_A_mm", "scalp_S_mm", "depth_mm", "traj_Zx", "traj_Zy", "traj_Zz", "envelope_residual_mm"]
        angles = ["angle_mode", "coil_angle", "input_coil_angle", "gyrus_angle", "gyrus_coherence", "gyrus_trace",
                  "gyrus_sign_score", "alignment_method", "alignment_status", "alignment_vertex",
                  "alignment_hemisphere", "alignment_source"]
        contact = ["trajectory_version", "contact_status", "angle_from_brain_deg", "tilt_deg",
                   "min_skin_distance_mm", "disk_rise_mm"]
        with (folder / "grid.tsv").open() as stream:
            table = csv.DictReader(stream, delimiter="\t")
            self.assertEqual(table.fieldnames, legacy + angles + ["local_coil_angle"] + contact +
                             ["traj_Yx", "traj_Yy", "traj_Yz"])
            rows = list(table)
        self.assertEqual(len(rows), 18)
        for k, preview in enumerate(previews):
            grid = raw["grids"][k]
            for record in (raw["selection"][k], raw["targets"][k], grid, grid["nodes"][4], preview["grid_points"][4]):
                for field in angles + contact + ["axes", "scalp_ras", "depth_mm",
                                                 "alignment_warnings", "contact_warnings"]:
                    self.assertEqual(record[field], preview[field], field)
            self.assertEqual(raw["selection"][k]["source_digest"], preview["map_hash"])
            for row, node, sample in zip(rows[9*k:9*k + 9], grid["nodes"], preview["grid_points"], strict=True):
                self.assertEqual(node, {key: sample[key] for key in node})
                self.assertEqual(row["brainsight_node"], f"{grid['name']} ({node['i']+2},{node['j']+2})")
                self.assertEqual(int(row["in_functional_ROI"]), int(sample["in_roi"]))
                self.assertAlmostEqual(float(row["value"]), sample["value"])
                for field in angles:
                    self.assertEqual(row[field], str(preview[field]), field)
                for field in contact:
                    self.assertEqual(row[field], str(sample[field]), field)
                np.testing.assert_array_equal([float(row[f"traj_Y{axis}"]) for axis in "xyz"], node["axes"][1])
                angle = float(row["local_coil_angle"])
                self.assertEqual(angle, sample["local_coil_angle"])
                np.testing.assert_allclose(plan.trajectory_axes(node["axes"][2], angle), node["axes"], atol=1e-12)

    def test_worker_rejects_bad_overlay_options_before_retrying_same_output(self):
        folder = self.tmp / "overlay-retry"
        request = {"targets": [{"key": plan.DEFAULT_MAP, "region": "L-precentral", "size": 1}]}
        args = dict(self.args, out=str(folder), images_only=True)
        for options, reason in (
            ({"include_all_overlays": "false"}, "include_all_overlays must be boolean"),
            ({"include_all_overlays": 1}, "include_all_overlays must be boolean"),
            ({"extra_overlays": None}, "extra_overlays must be a list"),
            ({"extra_overlays": ["rest/missing"], "include_all_overlays": True}, "rest/missing"),
            ({"extra_overlays": ["missing/map"]}, "missing/map"),
            ({"extra_overlays": [{"key": FC, "threshold": 1.01}]}, "Rest FC threshold"),
        ):
            with self.subTest(options=options):
                error = self.worker.run("export", dict(args, request={**request, **options}), error=True)
                self.assertIn(reason, error)
                self.assertFalse(folder.exists())
                self.assertFalse(folder.with_suffix(".zip").exists())
        request["extra_overlays"] = [plan.DEFAULT_MAP, FC, FC]
        report = self.worker.run("export", dict(args, request=request))
        self.assertEqual(report["summary"]["functional_overlays"], 2)
        raw = json.loads((folder / "plan.json").read_text())
        self.assertEqual([m["key"] for m in raw["maps"]], [plan.DEFAULT_MAP, FC])

    @unittest.skipUnless(sys.platform == "darwin" and v20.TEMPLATE.is_file() and shutil.which("swift"),
                         "requires the Mac v20 template and Swift")
    def test_native_worker_export_matches_gifti_skin_and_functional_overlays(self):
        request = {"t1_sha256": self.load["t1_sha256"], "include_all_overlays": True, "targets": [
            {"name": "Task", "key": plan.DEFAULT_MAP, "region": "L-precentral", "size": 3, "spacing": 6.,
             "curved": True, "trajectory": True, "angle": 35.},
            {"name": "FC", "key": FC, "region": "L-precentral", "size": 1},
        ]}
        folder = self.tmp / "native worker export"
        report = self.worker.run("export", dict(self.args, request=request, out=str(folder), images_only=False))
        names = ["FreeSurfer Midthickness", "FreeSurfer Pial", "Skin"]
        self.assertIs(report["has_bsproj"], True)
        self.assertEqual(report["reconstructions"], names)
        raw = json.loads((folder / "plan.json").read_text())
        self.assertEqual([m["name"] for m in raw["reconstructions"]], names)
        self.assertEqual([m["kind"] for m in raw["reconstructions"]], ["cortex_midthickness", "cortex_pial", "skin"])
        self.assertEqual(report["warnings"], raw["warnings"])
        self.assertTrue(any("seed mask" in warning for warning in report["warnings"]))
        self.assertEqual([o["kind"] for o in raw["overlays"]], ["atlas", "z", "roi", "r", "roi", "z"])
        self.assertEqual([m["key"] for m in raw["maps"]],
                         [plan.DEFAULT_MAP, FC, "almsemanticvisual/language_gt_control"])
        self.assertEqual([m.get("extra", False) for m in raw["maps"]], [False, False, True])
        self.assertEqual((report["summary"]["functional_overlays"], report["summary"]["overlays"]), (3, 6))
        self.assertEqual(v20.validate(folder)["overlays"], 4)  # three functional maps plus aparc
        instructions = (folder / "READ-ME.txt").read_text()
        for phrase in ("Relink.command", "Blend in overlays",
                       "FreeSurfer Midthickness", "FreeSurfer Pial", "Skin"):
            self.assertIn(phrase, instructions)
        self.assertFalse((folder / "SHA256SUMS").exists())
        app = Path("/Applications/Brainsight.app")
        if (app / "Contents/Resources/BSProjectDocument.momd/BSProjectDocument20.mom").is_file():
            check = subprocess.run(["swift", ROOT / "tests/check_brainsight_model.swift", app, folder],
                                   capture_output=True, text=True, timeout=60, check=False)
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertIn("v20 schema, 73 entity hashes and all entity counts match", check.stdout)
        self.assertEqual({p.suffix for p in folder.iterdir()} & {".gii", ".bin", ".vtk", ".stl"}, set())
        images = self.worker.run("export", dict(self.args, request=request, out=str(self.tmp / "same images"),
                                                images_only=True))
        self.assertEqual(images["reconstructions"], [])
        image_plan = json.loads((Path(images["folder"]) / "plan.json").read_text())
        for key in ("images", "overlays", "targets", "grids", "selection"):
            self.assertEqual(raw[key], image_plan[key], key)
        project = v20._load_plan(folder)
        with closing(v20._open_readonly(folder / v20.DRAFT)) as db:
            rows = db.execute("SELECT * FROM ZRECONSTRUCTION ORDER BY Z_PK")
            for row, meta in zip(rows, project.reconstructions, strict=True):
                self.assertEqual((row["ZNAME"], row["Z_ENT"], row["ZTYPE"]), (meta["name"], 47, 2))
                self.assertIsNotNone(row["ZBOX1"])
                self.assertEqual((row["ZTHRESHOLDMIN1"], row["ZTHRESHOLDMAX1"]), (0.0, 0.0))
                self.assertIsNotNone(row["ZMESH"])
                self.assertTrue(meta["sources"].items() <= raw["sources"].items())
                self.assertIn(self.load["t1_sha256"], meta["sources"].values())
                verts, faces, normals = decode_rrmesh(self, row["ZMESH"], meta, project.world)
                if meta["kind"] == "skin":
                    self.assertEqual(meta["hemispheres"], {})
                    desc = self.load["skin"]
                    n, f = desc["n_verts"], desc["n_faces"]
                    blob = Path(desc["path"]).read_bytes()
                    expected = np.frombuffer(blob, "<f4", 3*n, 8).reshape(n, 3)
                    self.assertEqual(np.linalg.norm(verts - expected, axis=1).max(), 0.0)
                    np.testing.assert_array_equal(faces, np.frombuffer(blob, "<u4", 3*f, 8 + 24*n).reshape(f, 3))
                    np.testing.assert_allclose(normals, np.frombuffer(blob, "<f4", 3*n, 8 + 12*n).reshape(n, 3),
                                               rtol=0, atol=1e-7)
                    continue
                kind = meta["kind"].removeprefix("cortex_")
                for h in "LR":
                    part = meta["hemispheres"][h]
                    self.assertEqual(part["method"], kind)
                    path = sources.find_surface_file(self.root, "DEMO", h, kind, "ses-01")
                    self.assertEqual(meta["sources"][path.relative_to(self.root).as_posix()], plan.sha(path))
                    coords, triangles = nib.load(path).darrays
                    first, end = part["vertex_range"]
                    self.assertEqual(np.linalg.norm(verts[first:end] - coords.data, axis=1).max(), 0.0)
                    np.testing.assert_array_equal(faces[slice(*part["face_range"])] - first, triangles.data)

            users = db.execute("SELECT d.*, p.ZVISIBILITY, p.ZTHRESHOLDMIN AS low, p.ZTHRESHOLDMAX AS high, "
                               "p.ZLOOKUPTABLE, f.ZLASTKNOWNDISPLAYNAME FROM ZDATASET d "
                               "JOIN ZACTORPROPERTY p ON p.Z_PK=d.ZDEFAULTPROPERTY "
                               "JOIN ZFILEREFERENCE f ON f.ZDATASET=d.Z_PK WHERE d.ZTYPE=1 ORDER BY d.ZLAYER")
            for row, overlay in zip(users, (o for o in raw["overlays"] if o["kind"] != "roi"), strict=True):
                self.assertEqual((row["ZNAME"], row["ZLASTKNOWNDISPLAYNAME"]), (overlay["name"], overlay["file"]))
                self.assertEqual((row["Z_ENT"], row["ZREGISTRATIONTYPE"]), (28, 1))
                self.assertEqual((row["low"], row["high"]), (overlay["min"], overlay["max"]))
                self.assertEqual(row["ZVISIBILITY"], int(overlay["name"] == raw["overlays"][1]["name"]))
                lut = plistlib.loads(row["ZLOOKUPTABLE"])["$objects"]
                expected = "atlas" if overlay["kind"] == "atlas" else "hot"
                self.assertEqual(lut[lut[1]["com.rogue-research.uuid"].data], f"com.rogue-research.{expected}Lut")
                np.testing.assert_array_equal(v20._read_transform(row["ZCACHEDWORLDTRANSFORM"]), project.world)
                np.testing.assert_array_equal(v20._read_transform(row["ZREGISTRATIONTRANSFORM"]), np.eye(4))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM ZSCENE").fetchone()[0], 38)
            table_count = db.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
        transfer = audit.check_transfer(folder)
        self.assertEqual((transfer["tables_checked"], transfer["resolved_files"], transfer["reconstructions"]),
                         (table_count, 5, 3))
        self.assertEqual((transfer["overlays"], transfer["rois"], transfer["grid_nodes"]), (4, 2, 9))
        self.assertEqual(transfer["archive_sha256"], plan.sha(Path(report["zip"])))
        self.assertFalse((folder / "LOCAL-DRAFT.bsproj").exists())

    def test_repeat_end_to_end_latency(self):
        def measure(cmd, args, limit):
            self.worker.run(cmd, args)
            samples = []
            for _ in range(10):
                start = time.perf_counter()
                self.worker.run(cmd, args)
                samples.append((time.perf_counter() - start) * 1000)
            self.assertLess(statistics.median(samples), limit, f"Warm {cmd} ms: {samples}")
        measure("pick", self.pick_args, 50)
        measure("slices", self.slice_args, 100)
        measure("landmarks", self.args, 50)
        measure("head", dict(self.args, cache=self.cache), 50)
        measure("check_landmarks", dict(self.args, landmarks=self.landmarks["landmarks"][:2]), 50)
        task = dict(self.args, map=plan.DEFAULT_MAP, size=5, angle=37., ras=[-48., -2., 26.])
        measure("pick", task, 50)
        measure("slices", dict(self.slice_args, map=plan.DEFAULT_MAP, threshold=3.1), 100)

    def test_fingerprint_changed_map_reload_and_stale_export(self):
        w = Pipe()
        self.addCleanup(w.close)
        root = shutil.copytree(self.root, self.tmp / "changed")
        common = dict(self.args, root=str(root))
        kw = dict(self.pick_args, root=str(root))
        old = w.run("pick", kw)
        side = int(old["hemisphere"] == "R")
        file = sources.find_rest_seeds(root, "DEMO")["55b_L"][side]
        gii = nib.load(file)
        gii.darrays[0].data[old["vertex"]] = .912
        alt = file.with_name("new.shape.gii")
        nib.save(gii, alt)
        before = file.stat()
        os.utime(alt, ns=(before.st_atime_ns, before.st_mtime_ns))
        os.replace(alt, file)
        updated = w.run("pick", kw)
        self.assertAlmostEqual(updated["value"], .912, places=5)
        self.assertNotEqual(updated["map_hash"], old["map_hash"])
        req = {"targets": [{k: old[k] for k in ("ras", "key", "region", "hemisphere", "vertex", "map_hash")}]}
        payload = dict(common, request=req, out=str(self.tmp / "stale"), images_only=True)
        self.assertIn("Reload", w.run("export", payload, error=True))
        w.run("load", dict(common, cache=self.cache))
        self.assertIn("Reload", w.run("export", payload, error=True))
        self.assertFalse(Path(payload["out"]).exists())
        # Verify the one-shot boundary uses a fresh SHA-256 comparison as well.
        with self.assertRaisesRegex(ValueError, "Source files changed"):
            bridge.cmd_export(Namespace(**payload))
        with self.assertRaisesRegex(ValueError, "Source T1 changed"):
            bridge.cmd_export(Namespace(**dict(payload, request=dict(req, t1_sha256="wrong"))))

    def test_subject_session_switch_and_lru(self):
        root = shutil.copytree(self.root, self.tmp / "switch")
        for directory in ["fmriprep", "firstlevel", "rest"]:
            other = shutil.copytree(root / directory / "sub-DEMO", root / directory / "sub-OTHER")
            for p in list(other.rglob("sub-DEMO*")):
                p.rename(p.with_name(p.name.replace("sub-DEMO", "sub-OTHER")))
        second = shutil.copytree(root / "fmriprep/sub-OTHER/ses-01", root / "fmriprep/sub-OTHER/ses-02")
        for p in list(second.rglob("*ses-01*")):
            p.rename(p.with_name(p.name.replace("ses-01", "ses-02")))
        w = bridge.Worker()
        a = dict(self.args, root=str(root), cache=self.cache)
        self.assertEqual(len(w.run("discover", {"root": str(root)})["subjects"]), 2)
        w.run("load", a)
        first = w.study
        b = dict(a, subject="OTHER")
        loaded = w.run("load", b)
        self.assertEqual(loaded["subject"], "OTHER")
        self.assertIsNot(w.study, first)
        loaded2 = w.run("load", dict(b, anat_session="ses-02"))
        self.assertEqual(loaded2["anat_session"], "ses-02")
        self.assertNotEqual(loaded2["skin"]["path"], loaded["skin"]["path"])
        # An added map changes only the parent directory's fingerprint.
        source = root / "firstlevel/sub-DEMO"
        pooled = next(source.glob("*task-production*evsem_stat-z.nii.gz"))
        for i in range(9):
            (source / f"sub-DEMO_task-new_contrast-s{i}_stat-z.nii.gz").symlink_to(pooled)
        w.run("load", a)
        current = w.study
        for i in range(9):
            w.run("overlay", dict(a, map=f"new/s{i}"))
        self.assertIs(w.study, current)
        self.assertEqual(list(current.volumes), ["new/s6", "new/s7", "new/s8"])
        self.assertEqual(list(current.overlays), [f"new/s{i}" for i in range(1, 9)])
        self.assertIsNone(current.key)
        # Finder dotfiles in watched directories must not trigger a study reload.
        (source / ".DS_Store").write_bytes(b"finder")
        w.run("overlay", dict(a, map="new/s8"))
        self.assertIs(w.study, current)
        (source / "sub-DEMO_task-new_contrast-s9_stat-z.nii.gz").symlink_to(pooled)
        w.run("overlay", dict(a, map="new/s9"))
        self.assertIsNot(w.study, current)
        self.assertIn("new/s9", w.study.maps)

    @unittest.skipUnless(sys.platform == "darwin" and shutil.which("swiftc"), "needs macOS Swift compiler")
    def test_swift_round_trip_real_models_and_verified_landmarks(self):
        fixture = {key: getattr(self, key) for key in
                   ("load", "overlay", "base", "pick", "landmarks", "check", "slices")}
        binary = self.tmp / "check-engine"
        files = [MODELS / f"{file}.swift" for file in
                 ("AppModels", "EngineModels", "ViewerMetadata", "BinaryMesh", "MeshBVH")]
        subprocess.run(["swiftc", "-swift-version", "6", *files,
                        ROOT / "tests/check_engine_contract.swift", "-o", binary], check=True, timeout=60)
        result = subprocess.run([binary], input=json.dumps(fixture), text=True,
                                stdout=subprocess.PIPE, timeout=20, check=True)
        req = json.loads(result.stdout)
        self.assertEqual(req["targets"][0]["vertex"], self.pick["vertex"])
        self.assertEqual(req["targets"][0]["map_hash"], self.pick["map_hash"])
        self.assertFalse(self.check["can_export"])
        report = self.worker.run("export", dict(self.args, request=req, images_only=True,
                                                out=str(self.tmp / "swift_export")))
        self.assertEqual(report["reconstructions"], [])
        self.assertFalse(report["has_bsproj"])
        folder = Path(report["folder"])
        raw = json.loads((folder / "plan.json").read_text())
        self.assertEqual(report["summary"]["landmarks"], 4)
        self.assertEqual(len(list(folder.glob("landmark_*.png"))), 4)
        self.assertEqual(raw["selection"][0]["value"], self.pick["value"])
        self.assertTrue(all(row["confirmed"] and row["verified"] and row["source"] == "auto"
                            and row["detector_version"] and row["qc"] for row in raw["landmarks"]))
        self.assertTrue(Path(report["zip"]).is_file())
