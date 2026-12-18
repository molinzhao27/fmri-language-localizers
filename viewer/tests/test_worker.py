"""Real line protocol, cache invalidation, latency and the Swift decoding boundary."""
from argparse import Namespace
from contextlib import closing, redirect_stderr
from io import StringIO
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
import brainsight_v21 as v21

if __package__:
    from .test_brainsight_v21 import decode_rrmesh
else:
    from test_brainsight_v21 import decode_rrmesh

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

    def test_worker_discovery_and_load_agree_on_native_export(self):
        discovery = self.worker.run("discover", {"root": str(self.root)})
        template = v21.TEMPLATE.is_file()
        for reply in (discovery, self.load):
            self.assertIs(reply["has_v21_template"], template)
            self.assertIs(reply["can_build_native"], template and sys.platform == "darwin" and bool(shutil.which("swift")))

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

    @unittest.skipUnless(sys.platform == "darwin" and v21.TEMPLATE.is_file() and shutil.which("swift"),
                         "requires the Mac v21 template and Swift")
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
        self.assertEqual(v21.validate(folder)["overlays"], 4)  # three functional maps plus aparc
        instructions = (folder / "READ-ME.txt").read_text()
        for phrase in ("Extra overlays start unchecked", "Overlays Inspector", "2D MRI slices",
                       "FreeSurfer Midthickness", "FreeSurfer Pial"):
            self.assertIn(phrase, instructions)
        app = Path("/Applications/Brainsight.app")
        if (app / "Contents/Resources/BSProjectDocument.momd/BSProjectDocument21.mom").is_file():
            check = subprocess.run(["swift", ROOT / "tests/check_brainsight_model.swift", app, folder],
                                   capture_output=True, text=True, timeout=60, check=False)
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertIn("v21 schema, 74 entity hashes and all entity counts match", check.stdout)
        self.assertEqual({p.suffix for p in folder.iterdir()} & {".gii", ".bin", ".vtk", ".stl"}, set())
        images = self.worker.run("export", dict(self.args, request=request, out=str(self.tmp / "same images"),
                                                images_only=True))
        self.assertEqual(images["reconstructions"], [])
        image_plan = json.loads((Path(images["folder"]) / "plan.json").read_text())
        for key in ("images", "overlays", "targets", "grids", "selection"):
            self.assertEqual(raw[key], image_plan[key], key)
        project = v21._load_plan(folder)
        with closing(v21._open_readonly(folder / v21.DRAFT)) as db:
            rows = db.execute("SELECT * FROM ZRECONSTRUCTION ORDER BY Z_PK")
            for row, meta in zip(rows, project.reconstructions, strict=True):
                self.assertEqual((row["ZNAME"], row["Z_ENT"], row["ZTYPE"]), (meta["name"], 48, 2))
                self.assertEqual(row["ZSHOULDBLEND"], int(meta["kind"] != "skin"))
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
                np.testing.assert_array_equal(v21._read_transform(row["ZCACHEDWORLDTRANSFORM"]), project.world)
                np.testing.assert_array_equal(v21._read_transform(row["ZREGISTRATIONTRANSFORM"]), np.eye(4))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM ZSCENE").fetchone()[0], 38)
        transfer = audit.check_transfer(folder)
        self.assertEqual((transfer["tables_checked"], transfer["resolved_files"], transfer["reconstructions"]),
                         (64, 5, 3))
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
