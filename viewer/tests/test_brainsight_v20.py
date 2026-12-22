"""Core Data v20 checks. Only live bookmark/model tests require Brainsight."""

import hashlib
import json
import os
import plistlib
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import brainsight_v20 as bs
import nibabel as nib
import numpy as np
from brainsight_plan import axes_from_normal


def write_fixture(path, plan, meshes=()):
    """Exercise the SQLite writer with the relevant v20 columns and inheritance trees."""
    entities = [
        (2, "ActorProperty", 0), (5, "DataSetProperty", 2), (7, "LandmarkProperty", 2),
        (9, "SurfaceProperty", 2), (10, "TargetProperty", 2), (22, "DataSet", 0),
        (24, "Segmentation", 22), (25, "PaintSegmentation", 24), (26, "TransientDataSet", 22),
        (27, "Anatomical", 26), (28, "Overlay", 26), (31, "FileReference", 0),
        (32, "Landmark", 0), (33, "LandmarkActor", 32), (43, "Project", 0),
        (44, "Reconstruction", 0), (46, "Surface", 44), (47, "Isosurface", 46),
        (48, "TransientSurface", 46), (50, "Scene", 0), (57, "TargetNode", 0), (58, "Target", 57),
        (59, "GridNode", 58), (61, "RectangularGridNode", 59), (62, "TargetActor", 58),
        (63, "Grid", 62), (65, "RectangularGrid", 63), (66, "Trajectory", 62), (73, "WorldTransform", 0),
    ]
    columns = {
        "PROJECT": "UUID HEADTYPE ANATOMICAL",
        "DATASET": """UUID TYPE LAYER PROJECT DEFAULTPROPERTY NAME ACTUALORIENTATION SCANNERORIENTATION
            CACHEDSIZEX CACHEDSIZEY CACHEDSIZEZ CACHEDSIZET CACHEDSPACINGX CACHEDSPACINGY CACHEDSPACINGZ
            CACHEDSPACINGT CACHEDSCALARTYPE CACHEDWORLDTRANSFORM ANATOMICAL1 ANATOMICALWORLDTRANSFORM
            REGISTRATIONTYPE REGISTRATIONTRANSFORM REGISTRATIONWORLDTRANSFORM DATASET 22_DATASET MASKOVERLAY
            PAINTCOLOUR THRESHOLDMIN THRESHOLDMAX BOX STRUCTUREDGRID SEGMENTATION 24_SEGMENTATION""",
        "ACTORPROPERTY": """VISIBILITY OPACITY DEFAULTDATASET 22_DEFAULTDATASET USEMODIFIEDSTRUCTUREDGRID
            THRESHOLDMIN THRESHOLDMAX LOOKUPTABLE TRANSPARENTBELOWMIN TRANSPARENTABOVEMAX
            SHOWVECTORS VECTORKERNELSTRIDE VECTORSCALEFACTOR VECTORSHAPE DEFAULTTARGETACTOR
            62_DEFAULTTARGETACTOR DEFAULTSURFACE 46_DEFAULTSURFACE COLOUR DEFAULTLANDMARKACTOR STAGEGROUP""",
        "FILEREFERENCE": "DATASET 26_DATASET LASTKNOWNDISPLAYNAME BOOKMARK SURFACE",
        "WORLDTRANSFORM": "UUID TYPE DATASET 22_DATASET TRANSFORM REGISTRATIONOVERLAY",
        "SCENE": """UUID NAME HASANATOMICAL HASALLSAMPLES DIMENSION SESSION CREATIONDATE HASALLTARGETS
            SLICES ZOOMGROUP WASUSERCREATED INTERFACEGROUP HASALLUSEROVERLAYS
            HASSOMEMASKOVERLAYS HASALLSUBJECTLANDMARKS HASALLATLASSPACELANDMARKS
            HASALLELECTRODES HASALLONSETS HASALLPLACEDCHAMBERS HASALLREFINEMENTLANDMARKS HASALLSCALINGLANDMARKS
            RECTANGLESOPERATION RECTANGLESUSEAUTORANGE RECTANGLESMIN RECTANGLESMAX RECTANGLESLOOKUPTABLE""",
        "TARGETNODE": """UUID NAME TYPE ISLEAF ANNOTATIONTYPE POSITION DEFAULTPROPERTY CREATIONDATE MARKERSHAPE
            TRAJECTORYSHAPE CHAMBERSHAPE SIZE2D SIZE3D COLOUR CHAMBERHEIGHT CHAMBERLENGTH CHAMBEROFFSET
            CHAMBEROUTERDIAMETER CHAMBERWIDTH SIZEX SIZEY SPACINGX SPACINGY CURVATURE NODETWIST NAMINGSCHEME
            ENABLED INDEXX INDEXY PARENT 57_PARENT TRANSFORM""",
        "LANDMARK": "UUID NAME TYPE SHAPE DEFAULTPROPERTY CREATIONDATE SIZE2D SIZE3D COLOUR LOCATION",
        "RECONSTRUCTION": """UUID NAME TYPE CREATIONDATE DATASET 22_DATASET DEFAULTPROPERTY DEFAULTPROPERTY1
            ALGORITHMVERSION KEEPONLYLARGEST SMOOTHNESS1 BOX1 THRESHOLDMIN1 THRESHOLDMAX1 MESH FILE""",
    }
    paths = [plan.anatomy, *(o.path for o in plan.overlays if o.kind != "roi")]
    bookmarks = {p: b"book-" + p.name.encode() for p in paths}
    with closing(sqlite3.connect(":memory:")) as template, closing(sqlite3.connect(path)) as db, db:
        template.row_factory = sqlite3.Row
        template.executescript("""
            CREATE TABLE Z_METADATA(Z_VERSION,Z_UUID,Z_PLIST);
            CREATE TABLE Z_PRIMARYKEY(Z_ENT,Z_NAME,Z_SUPER,Z_MAX);
            CREATE TABLE Z_MODELCACHE(Z_CONTENT);
            CREATE TABLE Z_22SCENESWEAK(Z_22DATASETSWEAK,Z_50SCENESWEAK1);
            CREATE TABLE Z_22SCENESSTRONG(Z_22DATASETSSTRONG,Z_50SCENESSTRONG);
            CREATE TABLE Z_33SCENESWEAK(Z_33LANDMARKSWEAK,Z_50SCENESWEAK6);
            CREATE TABLE Z_44SCENESSTRONG(Z_44RECONSTRUCTIONSSTRONG,Z_50SCENESSTRONG1);
            CREATE TABLE Z_62SCENESWEAK(Z_62TARGETSWEAK,Z_50SCENESWEAK3);
        """)
        metadata = {"com.rogue-research.xcdatamodel-version": 20,
                    "NSStoreModelVersionIdentifiers": ["BSProjectDocument20"]}
        template.execute("INSERT INTO Z_METADATA VALUES (1,'fixture',?)", (plistlib.dumps(metadata),))
        template.executemany("INSERT INTO Z_PRIMARYKEY VALUES (?,?,?,0)", entities)
        for table, fields in columns.items():
            extra = "".join(",Z" + field for field in fields.split())
            template.execute(f"CREATE TABLE Z{table}(Z_PK INTEGER PRIMARY KEY,Z_ENT,Z_OPT{extra})")
        bs._write_store(db, template, plan, bookmarks, meshes)
    return bookmarks


def check_fixture(path, plan, bookmarks):
    # Only the partial synthetic schema lacks a vendor fingerprint. Run the
    # actual metadata, object, archive, geometry and relationship checks.
    with patch.object(bs, "_verify_model", bs._metadata):
        return bs._check_store(path, plan, bookmarks)


def decode_rrmesh(test, blob, meta, world):
    """Decode independently of the writer, including RRMesh v5 archive references and NSMutableData buffers."""
    archive = plistlib.loads(blob)
    test.assertEqual((archive["$archiver"], archive["$version"]), ("NSKeyedArchiver", 100000))
    objects = archive["$objects"]
    header = objects[archive["$top"]["root"].data]
    test.assertEqual(objects[header["$class"].data]["$classname"], "RRMesh")
    test.assertEqual(header["com.rogue-research.version"], 5)
    test.assertIs(header["com.rogue-research.byteOrderIsLittleEndian"], True)
    test.assertIs(header["is64Bit"], False)
    test.assertNotIn("isCopyProtected", header)
    # The v20 template omits the boolean when vertex values are disabled.
    test.assertIs(header.get("useVertexValues", False), False)
    for key in ("vertexValues", "parametricUVs", "cartesianUVs"):
        test.assertEqual(header[key], plistlib.UID(0))
    n, f = meta["vertex_count"], meta["face_count"]
    buffers = []
    for key in ("points", "connectivity", "offsets", "normals"):
        obj = objects[header[key].data]
        test.assertIsInstance(obj, dict)
        test.assertEqual(objects[obj["$class"].data]["$classname"], "NSMutableData")
        buffers.append(obj["NS.data"])
    test.assertEqual([len(buf) for buf in buffers], [24 * n, 12 * f, 4 * (f + 1), 24 * n])
    test.assertEqual(hashlib.sha256(b"".join(buffers)).hexdigest(), meta["rrmesh_sha256"])
    points = np.frombuffer(buffers[0], "<f8").reshape(n, 3)
    faces = np.frombuffer(buffers[1], "<i4").reshape(f, 3)
    offsets = np.frombuffer(buffers[2], "<i4")
    normals = np.frombuffer(buffers[3], "<f8").reshape(n, 3)
    np.testing.assert_array_equal(offsets, np.arange(f + 1) * 3)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1., rtol=0., atol=1e-12)
    ras = points @ world[:3, :3].T + world[:3, 3]
    outward = normals @ world[:3, :3].T
    ranges = meta["hemispheres"].values() or [{"vertex_range": (0, n), "face_range": (0, f)}]
    for section in ranges:
        first, last = section["vertex_range"]
        tri = faces[slice(*section["face_range"])]
        test.assertGreaterEqual(tri.min(), first)
        test.assertLess(tri.max(), last)
        a, b, c = (ras[index] for index in tri.T)
        cross = np.cross(b - a, c - a)
        test.assertGreater(np.sum(a * cross) / 6., 0.)
        agreement = np.einsum("ij,ij->i", cross, outward[tri].sum(axis=1))
        test.assertGreater(np.mean(agreement > 0), .90)
    return ras, faces, outward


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
            "subject": "synthetic", "anatomy": "native T1.nii",
            "images": {},
            "overlays": [{"file": "stats.nii", "name": "Contrast", "kind": "z", "min": 3.1, "max": 7},
                         {"file": "atlas.nii", "name": "Atlas", "kind": "atlas", "min": .5, "max": 2},
                         {"file": "mask.nii", "name": "Painted ROI", "kind": "roi", "min": 0, "max": 1}],
            "targets": [{"name": "DRAFT marker", "ras": [15., -1., 17.]}],
            "grids": [{"name": "DRAFT grid", "ras": [14., 0., 19.], "spacing": 10.0, "size": 3,
                       "axes": [[0, 1, 0], [0, 0, 1], [1, 0, 0]]}],
            "landmarks": [{"name": "Image landmark", "ras": [-6., 13., 21.]}],
        }
        self.image("native T1.nii", self.mask * 50)
        self.image("stats.nii", self.mask.astype(np.float32) * 7)
        self.image("atlas.nii", self.mask * 2)
        self.image("mask.nii", self.mask)

    def write_plan(self):
        (self.folder / "plan.json").write_text(json.dumps(self.plan))

    def image(self, name, data, affine=None, qform=None, sform_code=1):
        affine = self.affine if affine is None else affine
        image = nib.Nifti1Image(data, affine)
        image.header.set_xyzt_units("mm")
        image.set_sform(affine, code=sform_code)
        image.set_qform(affine if qform is None else qform, code=1)
        nib.save(image, self.folder / name)
        self.plan["images"][name] = hashlib.sha256((self.folder / name).read_bytes()).hexdigest()
        self.write_plan()

    def add_meshes(self):
        # Closed octahedra with known winding, normals and disjoint L/R indices.
        unit = np.array([[1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.],
                         [0., 0., 1.], [0., 0., -1.]])
        faces = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
                          [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], dtype=np.int64)
        paths = [f"sub-X_hemi-{h}_{kind}.surf.gii" for kind in ("pial", "midthickness") for h in "LR"]
        head = ["sub-X_desc-preproc_T1w.nii.gz", "sub-X_desc-preproc_T1w.json", "sub-X_desc-brain_mask.nii.gz"]
        sources = {p: hashlib.sha256(p.encode()).hexdigest() for p in paths + head + ["sub-X_desc-aparcaseg_dseg.nii.gz"]}
        self.plan.update(sources=sources.copy(), t1_sha256=sources[head[0]])
        meshes = []
        for kind, label, radius in (("midthickness", "Midthickness", 2.25), ("pial", "Pial", 3.5)):
            halves = {h: {"vertex_range": [6*i, 6*i + 6], "face_range": [8*i, 8*i + 8], "method": kind}
                      for i, h in enumerate("LR")}
            verts = np.vstack([unit * radius + [x, 1.875, 19.25] for x in (-3.75, 10.125)])
            meshes.append(bs.Mesh("FreeSurfer " + label, "cortex_" + kind, verts,
                                  np.vstack((faces, faces + 6)), np.tile(unit, (2, 1)), halves, sources.copy()))
        meshes.append(bs.Mesh("Skin", "skin", unit * 14 + [5., 2., 21.], faces, unit,
                              sources={p: sources[p] for p in head}))
        self.plan["reconstructions"] = bs.reconstruction_metadata(meshes, nib.load(self.folder / self.plan["anatomy"]))
        self.write_plan()
        return meshes

    def write_store(self, meshes=()):
        self.project = bs._load_plan(self.folder)
        self.path = self.folder / bs.DRAFT
        self.bookmarks = write_fixture(self.path, self.project, meshes)
        return check_fixture(self.path, self.project, self.bookmarks)

    def test_geometry_and_grid(self):
        plan = bs._load_plan(self.folder)
        np.testing.assert_array_equal(plan.world, [[-1, 0, 0, 22.75], [0, -1, 0, 19.5],
                                                    [0, 0, 1, 2.75], [0, 0, 0, 1]])
        points = [plan.grids[0].ras + offset @ plan.grids[0].axes
                  for _, _, offset in plan.grids[0].offsets()]
        np.testing.assert_array_equal(points[0], [14., -10., 9.])
        np.testing.assert_array_equal(points[4], [14., 0., 19.])
        np.testing.assert_array_equal(points[-1], [14., 10., 29.])

    def test_versioned_contact_tampering_on_target_grid_and_node(self):
        target, grid = self.plan["targets"][0], self.plan["grids"][0]
        axes = np.asarray(grid["axes"])  # Outward Z is scanner R, not scanner S.
        grid["nodes"] = [
            {"i": i, "j": j, "ras": (grid["ras"] + grid["spacing"] * (i * axes[0] + j * axes[1])).tolist()}
            for j in range(-1, 2) for i in range(-1, 2)
        ]
        for entry in (target, grid, *grid["nodes"]):
            entry.update(annotation_type="trajectory", axes=axes.tolist(), trajectory_method="scalp_normal",
                         trajectory_version="skin_ray_v2", depth_mm=5.,
                         scalp_ras=(entry["ras"] + 5. * axes[2]).tolist())
        self.write_plan()
        bs._load_plan(self.folder)
        for entry in (target, grid, grid["nodes"][0]):
            original = entry.copy()
            for depth, delta, reason in (
                (4.99, [5., 0., 0.], "Inconsistent scalp contact"),  # collinear, stale depth
                (5., [4., 3., 0.], "Inconsistent scalp contact"),  # same length and positive dot
                (5., [5., 8e-5, 8e-5], "Inconsistent scalp contact"),  # norm exceeds 1e-4
                (0., [0., 0., 0.], "Invalid depth"),
                (-5., [-5., 0., 0.], "Invalid depth"),
                (None, [5., 0., 0.], "Invalid depth"),
            ):
                with self.subTest(name=entry.get("name", "node"), depth=depth, delta=delta):
                    entry.update(depth_mm=depth, scalp_ras=(np.asarray(entry["ras"]) + delta).tolist())
                    self.write_plan()
                    with self.assertRaisesRegex(ValueError, reason):
                        bs._load_plan(self.folder)
                    entry.update(original)

    def test_ray_tolerance_legacy_blend_and_estimated_depth(self):
        ras, axes = np.zeros(3), np.eye(3)
        exact = {"trajectory_method": "scalp_normal", "trajectory_version": "skin_ray_v2",
                 "depth_mm": 5., "scalp_ras": [1e-4, 0., 5.]}
        bs._check_contact(exact, "ray", ras, axes, "trajectory")
        legacy = {"trajectory_method": "scalp_normal", "depth_mm": 5., "scalp_ras": [3., 0., 4.]}
        bs._check_contact(legacy, "legacy", ras, axes, "trajectory")
        with self.assertRaisesRegex(ValueError, "Inconsistent scalp contact"):
            bs._check_contact(dict(legacy, depth_mm=4.), "legacy", ras, axes, "trajectory")
        fallback = dict(exact, trajectory_method="brain_normal", scalp_ras=None)
        bs._check_contact(fallback, "estimate", ras, axes, "trajectory")
        with self.assertRaisesRegex(ValueError, "Missing scalp contact"):
            bs._check_contact(dict(exact, scalp_ras=None), "ray", ras, axes, "trajectory")

    def test_rejects_unsupported_inputs(self):
        shifted = self.affine.copy()
        shifted[0, 3] += 2
        self.image("stats.nii", self.mask, affine=shifted)
        with self.assertRaisesRegex(ValueError, "does not match the anatomical grid"):
            bs._load_plan(self.folder)
        self.image("stats.nii", self.mask, qform=shifted)
        with self.assertRaisesRegex(ValueError, "qform and sform disagree"):
            bs._load_plan(self.folder)
        self.image("stats.nii", self.mask)
        with self.assertRaisesRegex(ValueError, "ceiling exceeds image maximum"):
            bs._load_plan(self.folder)
        self.image("stats.nii", self.mask.astype(np.float32) * 7)
        self.plan["grids"][0]["axes"][2] = [-1, 0, 0]
        self.write_plan()
        with self.assertRaisesRegex(ValueError, "right-handed"):
            bs._load_plan(self.folder)
        self.plan["grids"][0]["axes"][2] = [1, 0, 0]
        self.plan["grids"][0]["spacing"] = 1000
        self.write_plan()
        with self.assertRaisesRegex(ValueError, "outside the anatomical volume"):
            bs._load_plan(self.folder)
        self.assertFalse((self.folder / bs.DRAFT).exists())

    def test_writer_encodes_rest_roi_and_rotated_grid_without_vendor_template(self):
        self.plan["overlays"][0].update(kind="r", min=.3, max=.8)
        self.plan["grids"][0].update(size=5, spacing=3., ras=[5., 0., 19.],
                                     axes=axes_from_normal([-.8, 0., .6], 37.).tolist())
        self.write_plan()
        with self.assertRaisesRegex(ValueError, "Correlation outside"):
            bs._load_plan(self.folder)
        self.image("stats.nii", np.where(self.mask, .9, -.4).astype(np.float32))
        self.assertEqual(self.write_store()["grid_nodes"], 25)
        with closing(bs._open_readonly(self.path)) as db:
            prop = db.execute("SELECT p.* FROM ZDATASET d JOIN ZACTORPROPERTY p "
                              "ON p.Z_PK=d.ZDEFAULTPROPERTY WHERE d.ZNAME='Contrast'").fetchone()
            self.assertEqual((prop["ZTHRESHOLDMIN"], prop["ZTHRESHOLDMAX"]), (.3, .8))
            self.assertEqual((prop["ZVISIBILITY"], prop["ZOPACITY"]), (1, .65))
            self.assertEqual((prop["ZTRANSPARENTBELOWMIN"], prop["ZTRANSPARENTABOVEMAX"]), (1, 0))
            self.assertEqual(prop["ZLOOKUPTABLE"], bs._builtin_lut("hot"))
            self.assertEqual((prop["ZSHOWVECTORS"], prop["ZVECTORKERNELSTRIDE"],
                              prop["ZVECTORSCALEFACTOR"], prop["ZVECTORSHAPE"]), (0, 8, 1.0, 2))
            roi, = db.execute("SELECT * FROM ZDATASET WHERE Z_ENT=25")
            objects = plistlib.loads(roi["ZSTRUCTUREDGRID"])["$objects"]
            self.assertEqual(objects[1]["com.rogue-research.version"], 4)
            self.assertIs(objects[1]["com.rogue-research.byteOrderIsLittleEndian"], True)
            self.assertEqual(objects[1]["revisionCount"], 1)
            wt = objects[objects[1]["worldTransform"].data]
            self.assertEqual(wt["com.rogue-research.version"], 2)
            self.assertIs(wt["com.rogue-research.byteOrderIsLittleEndian"], True)
            self.assertIs(wt["needsEstimation"], True)
            self.assertEqual((wt["angleX"], wt["angleY"], wt["angleZ"]), (0.0, 0.0, 0.0))
            self.assertNotIn("hasExplicitAngles", wt)
            raw = objects[objects[1]["mutableVoxelData"].data]["NS.data"]
            np.testing.assert_array_equal(np.frombuffer(raw, np.uint8).reshape(self.shape, order="F")[::-1, ::-1],
                                          self.mask)
            marker, = db.execute("SELECT * FROM ZTARGETNODE WHERE Z_ENT=66")
            pos_objects = plistlib.loads(marker["ZPOSITION"])["$objects"]
            self.assertEqual(pos_objects[1]["com.rogue-research.version"], 2)
            self.assertIs(pos_objects[1]["com.rogue-research.byteOrderIsLittleEndian"], True)
            self.assertIs(pos_objects[1]["needsEstimation"], True)
            self.assertEqual((pos_objects[1]["angleX"], pos_objects[1]["angleY"], pos_objects[1]["angleZ"]),
                             (0.0, 0.0, 0.0))
            self.assertNotIn("hasExplicitAngles", pos_objects[1])
            np.testing.assert_allclose(bs._read_transform(marker["ZPOSITION"])[:3, :3], np.eye(3))
            grid, = db.execute("SELECT * FROM ZTARGETNODE WHERE Z_ENT=65")
            self.assertEqual(grid["ZNAMINGSCHEME"], 0)
            pose = self.project.world @ bs._read_transform(grid["ZPOSITION"])
            np.testing.assert_allclose(pose[:3, :3], self.project.grids[0].axes.T, atol=1e-8)
            rows = db.execute("SELECT * FROM ZTARGETNODE WHERE Z_ENT=61 ORDER BY Z_PK")
            for node, (x, y, offset) in zip(rows, self.project.grids[0].offsets(native=True), strict=True):
                self.assertEqual(node["ZNAME"], f"DRAFT grid ({x+1},{y+1})")
                actual = pose @ bs._read_transform(node["ZTRANSFORM"]) @ bs._read_transform(node["ZPOSITION"])
                expected = self.project.grids[0].ras + offset @ self.project.grids[0].axes
                np.testing.assert_allclose(actual[:3, 3], expected, atol=1e-8)

    def test_one_five_and_many_functional_layers_link_every_ordinary_scene(self):
        meshes = self.add_meshes()
        previous = 1
        for count in (1, 5, 37):
            with self.subTest(functional_overlays=count):
                for i in range(previous, count):
                    name = f"extra_{i:02d}_map"
                    kind, lo, hi = ("r", .3, .75) if i % 2 else ("z", 3.1, 6.)
                    self.plan["overlays"].append({"name": name, "file": name + ".nii", "kind": kind,
                                                  "min": lo, "max": hi})
                    self.image(name + ".nii", np.where(self.mask, hi, -.25).astype(np.float32))
                previous = count
                plan = bs._load_plan(self.folder)
                path = self.folder / f"draft-{count}.bsproj"
                bookmarks = write_fixture(path, plan, meshes)
                self.assertEqual(check_fixture(path, plan, bookmarks)["overlays"], count + 1)
                with closing(bs._open_readonly(path)) as db:
                    scenes = list(db.execute("SELECT * FROM ZSCENE WHERE ZHASALLUSEROVERLAYS=1"))
                    self.assertEqual(len(scenes), 30)
                    self.assertEqual(sum(s["ZINTERFACEGROUP"] == "scene.interfacegroup.2DMPR" for s in scenes), 9)
                    for mesh in ("FreeSurfer Midthickness", "FreeSurfer Pial"):
                        self.assertEqual(sum(s["ZNAME"] == mesh and s["ZDIMENSION"] == 3 for s in scenes), 3)
                    links = {}
                    for pk, scene in db.execute("SELECT * FROM Z_22SCENESWEAK"):
                        links.setdefault(pk, set()).add(scene)
                    rows = list(db.execute(
                        "SELECT d.Z_PK, d.ZNAME, d.ZLAYER, p.ZVISIBILITY, p.ZOPACITY, p.ZLOOKUPTABLE, "
                        "p.ZTRANSPARENTBELOWMIN, p.ZTRANSPARENTABOVEMAX FROM ZDATASET d "
                        "JOIN ZACTORPROPERTY p ON p.Z_PK=d.ZDEFAULTPROPERTY "
                        "WHERE d.ZTYPE=1 AND d.ZNAME!='Atlas' ORDER BY d.ZLAYER"))
                    self.assertEqual(len(rows), count)
                    self.assertEqual([r["ZVISIBILITY"] for r in rows], [1] + [0] * (count - 1))
                    self.assertEqual([(r["ZLAYER"], r["ZNAME"]) for r in rows],
                                     [(i, o.name) for i, o in enumerate(plan.overlays, 1) if o.kind in ("z", "r")])
                    for row in rows:
                        self.assertEqual(links[row["Z_PK"]], {s["Z_PK"] for s in scenes})
                        self.assertEqual((row["ZOPACITY"], row["ZTRANSPARENTBELOWMIN"],
                                          row["ZTRANSPARENTABOVEMAX"]), (.65, 1, 0))
                        self.assertEqual(row["ZLOOKUPTABLE"], bs._builtin_lut("hot"))

    def test_validate_requires_complete_images_and_real_mesh_provenance(self):
        self.write_store(self.add_meshes())
        for change, reason in (
            (lambda p: p.pop("images"), "image manifest"),
            (lambda p: p.update(images={}), "image manifest"),
            (lambda p: p["images"].pop("native T1.nii"), "Image hash mismatch: native T1"),
            (lambda p: p["images"].pop("stats.nii"), "Image hash mismatch: stats"),
            (lambda p: p["images"].pop("atlas.nii"), "Image hash mismatch: atlas"),
            (lambda p: p.pop("sources"), "invalid mesh source hashes"),
            (lambda p: p["reconstructions"][0].update(sources={}), "invalid mesh source hashes"),
            (lambda p: p["reconstructions"][-1].pop("sources"), "invalid mesh source hashes"),
        ):
            raw = deepcopy(self.plan)
            change(raw)
            (self.folder / "plan.json").write_text(json.dumps(raw))
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                bs.validate(self.folder)

    def test_scanner_world_metadata_and_blended_anatomical_base(self):
        self.write_store(self.add_meshes())
        with closing(bs._open_readonly(self.path)) as db:
            fields = db.execute("SELECT ZTYPE FROM ZWORLDTRANSFORM")
            self.assertEqual([row[0] for row in fields], [1] * 3)
            anatomical, = db.execute("SELECT p.* FROM ZDATASET d JOIN ZACTORPROPERTY p "
                                     "ON p.Z_PK=d.ZDEFAULTPROPERTY WHERE d.ZTYPE=0")
            self.assertEqual((anatomical["ZTHRESHOLDMIN"], anatomical["ZTHRESHOLDMAX"]), (0., 50.))
            self.assertEqual((anatomical["ZTRANSPARENTBELOWMIN"], anatomical["ZTRANSPARENTABOVEMAX"]), (1, 1))
            self.assertEqual((anatomical["ZSHOWVECTORS"], anatomical["ZVECTORKERNELSTRIDE"],
                              anatomical["ZVECTORSCALEFACTOR"], anatomical["ZVECTORSHAPE"]), (0, 8, 1.0, 2))
            atlas, = db.execute("SELECT p.* FROM ZDATASET d JOIN ZACTORPROPERTY p "
                                "ON p.Z_PK=d.ZDEFAULTPROPERTY WHERE d.ZNAME='Atlas'")
            self.assertEqual((atlas["ZTHRESHOLDMIN"], atlas["ZVISIBILITY"]), (.5, 0))

    def test_aligned_sform_does_not_claim_scanner_metadata(self):
        self.image("stats.nii", self.mask.astype(np.float32) * 7, sform_code=2)
        self.write_store()
        with closing(bs._open_readonly(self.path)) as db:
            rows = db.execute("SELECT f.ZLASTKNOWNDISPLAYNAME,w.ZTYPE FROM ZWORLDTRANSFORM w "
                              "JOIN ZFILEREFERENCE f ON f.ZDATASET=w.ZDATASET")
            self.assertEqual({name: kind for name, kind in rows},
                             {"native T1.nii": 1, "stats.nii": 0, "atlas.nii": 1})

    def test_rrmesh_round_trip_in_scanner_ras_per_hemisphere(self):
        meshes = self.add_meshes()
        counts = self.write_store(meshes)
        self.assertEqual(counts, {"overlays": 2, "rois": 1, "targets": 1, "grids": 1, "grid_nodes": 9,
                                  "landmarks": 1, "reconstructions": 3})
        with closing(bs._open_readonly(self.path)) as db:
            rows = db.execute("SELECT * FROM ZRECONSTRUCTION ORDER BY Z_PK")
            for row, mesh, meta in zip(rows, meshes, self.project.reconstructions, strict=True):
                with self.subTest(surface=mesh.name):
                    self.assertEqual(row["ZNAME"], mesh.name)
                    self.assertEqual(meta["frame"], "scanner_ras")
                    self.assertIs(meta["should_blend"], mesh.kind != "skin")
                    verts, faces, normals = decode_rrmesh(self, row["ZMESH"], meta, self.project.world)
                    self.assertEqual(np.linalg.norm(verts - mesh.verts, axis=1).max(), 0.0)
                    np.testing.assert_array_equal(faces, mesh.faces)
                    np.testing.assert_array_equal(normals, mesh.normals)
                    digest = hashlib.sha256(struct.pack("<QQ", len(verts), len(faces)))
                    for buf in (verts.astype("<f4"), normals.astype("<f4"), faces.astype("<i8")):
                        digest.update(buf.tobytes())
                    self.assertEqual(meta["geometry_sha256"], digest.hexdigest())

    def test_imported_isosurfaces_properties_and_scene_families(self):
        self.write_store(self.add_meshes())
        with closing(bs._open_readonly(self.path)) as db:
            scenes = {row["ZUUID"]: row for row in db.execute("SELECT * FROM ZSCENE")}
            self.assertEqual(len(scenes), 21 + 3 * 3 + 4)
            reconstructions = list(db.execute("SELECT * FROM ZRECONSTRUCTION"))
            self.assertEqual(len(reconstructions), 3)
            strong = set()
            datasets = {pk for pk, in db.execute("SELECT Z_PK FROM ZDATASET WHERE ZTYPE IN (0,1,3)")}
            targets = {pk for pk, in db.execute("SELECT Z_PK FROM ZTARGETNODE WHERE ZTYPE IN (1,2)")}
            landmarks = {pk for pk, in db.execute("SELECT Z_PK FROM ZLANDMARK")}
            self.assertEqual((len(datasets), len(targets), len(landmarks)), (4, 2, 1))

            def links(table, scene):
                return {pk for pk, s in db.execute(f"SELECT * FROM {table}") if s == scene}

            jet_lut = bs._builtin_lut("jet")
            for row in reconstructions:
                self.assertEqual((row["Z_ENT"], row["ZTYPE"], row["ZDATASET"], row["Z22_DATASET"]),
                                 (47, 2, None, None))
                self.assertIsNone(row["ZFILE"])
                self.assertIsNone(row["ZDEFAULTPROPERTY"])
                self.assertEqual(row["ZBOX1"], bs._surface_box(self.shape))
                self.assertEqual((row["ZTHRESHOLDMIN1"], row["ZTHRESHOLDMAX1"]), (0.0, 0.0))
                prop, = db.execute("SELECT * FROM ZACTORPROPERTY WHERE Z_PK=?", (row["ZDEFAULTPROPERTY1"],))
                self.assertEqual((prop["Z_ENT"], prop["ZDEFAULTSURFACE"], prop["Z46_DEFAULTSURFACE"]),
                                 (9, row["Z_PK"], 47))
                self.assertEqual((prop["ZSTAGEGROUP"], prop["ZVISIBILITY"], prop["ZOPACITY"]), (None, 1, 1.))
                for suffix in ("", "&AllSubjectLandmarks", "&AllTargets"):
                    scene = scenes[row["ZUUID"] + suffix]
                    key = scene["Z_PK"]
                    strong.add((row["Z_PK"], key))
                    self.assertEqual(scene["ZNAME"], row["ZNAME"])
                    self.assertEqual(scene["ZINTERFACEGROUP"], "scene.interfacegroup.Reconstructions")
                    self.assertEqual((scene["ZDIMENSION"], scene["ZHASALLUSEROVERLAYS"]), (3, 1))
                    self.assertEqual((scene["ZRECTANGLESOPERATION"], scene["ZRECTANGLESUSEAUTORANGE"]), (0, 1))
                    self.assertEqual(scene["ZRECTANGLESLOOKUPTABLE"], jet_lut)
                    self.assertEqual(scene["ZHASALLSUBJECTLANDMARKS"], int(suffix == "&AllSubjectLandmarks"))
                    self.assertEqual(scene["ZHASALLTARGETS"], int(suffix == "&AllTargets"))
                    self.assertEqual(links("Z_22SCENESWEAK", key), datasets)
                    self.assertEqual(links("Z_22SCENESSTRONG", key), set())
                    self.assertEqual(links("Z_33SCENESWEAK", key), landmarks if suffix == "&AllSubjectLandmarks" else set())
                    self.assertEqual(links("Z_62SCENESWEAK", key), targets if suffix == "&AllTargets" else set())
            self.assertEqual({tuple(r) for r in db.execute("SELECT * FROM Z_44SCENESSTRONG")}, strong)
            self.assertEqual({r[0] for r in db.execute("SELECT ZLASTKNOWNDISPLAYNAME FROM ZFILEREFERENCE")},
                             {"native T1.nii", "stats.nii", "atlas.nii"})

    def test_paint_companion_and_four_isolation_scenes(self):
        self.write_store(self.add_meshes())
        with closing(bs._open_readonly(self.path)) as db:
            anatomical, = db.execute("SELECT * FROM ZDATASET WHERE Z_ENT=27")
            roi, = db.execute("SELECT * FROM ZDATASET WHERE Z_ENT=25")
            mask, = db.execute("SELECT * FROM ZDATASET WHERE Z_ENT=28 AND ZTYPE=4")
            self.assertEqual((roi["ZTYPE"], roi["ZDATASET"], roi["Z22_DATASET"]), (3, anatomical["Z_PK"], 27))
            self.assertEqual(roi["ZMASKOVERLAY"], mask["Z_PK"])
            self.assertEqual((mask["ZSEGMENTATION"], mask["Z24_SEGMENTATION"]), (roi["Z_PK"], 25))
            self.assertEqual((mask["ZREGISTRATIONTYPE"], mask["ZANATOMICAL1"]), (0, anatomical["Z_PK"]))
            self.assertIsNone(mask["ZSTRUCTUREDGRID"])
            paint_prop, = db.execute("SELECT * FROM ZACTORPROPERTY WHERE Z_PK=?", (roi["ZDEFAULTPROPERTY"],))
            mask_prop, = db.execute("SELECT * FROM ZACTORPROPERTY WHERE Z_PK=?", (mask["ZDEFAULTPROPERTY"],))
            self.assertEqual((paint_prop["ZVISIBILITY"], paint_prop["ZOPACITY"]), (0, 1.))
            self.assertEqual((mask_prop["ZVISIBILITY"], mask_prop["ZOPACITY"]), (1, .5))
            self.assertEqual((paint_prop["ZSHOWVECTORS"], paint_prop["ZVECTORKERNELSTRIDE"],
                              paint_prop["ZVECTORSCALEFACTOR"], paint_prop["ZVECTORSHAPE"]), (0, 8, 1.0, 2))
            self.assertEqual((mask_prop["ZSHOWVECTORS"], mask_prop["ZVECTORKERNELSTRIDE"],
                              mask_prop["ZVECTORSCALEFACTOR"], mask_prop["ZVECTORSHAPE"]), (0, 8, 1.0, 2))
            self.assertFalse(db.execute("SELECT 1 FROM Z_22SCENESWEAK WHERE Z_22DATASETSWEAK=?",
                                        (mask["Z_PK"],)).fetchone())
            scenes = {r["ZUUID"]: r for r in db.execute("SELECT * FROM ZSCENE WHERE ZHASSOMEMASKOVERLAYS=1")}
            self.assertEqual(len(scenes), 4)
            jet_lut = bs._builtin_lut("jet")
            strong = set()
            for view in ("Sagittal", "Coronal", "Transverse", "3DMPR"):
                scene = scenes[roi["ZUUID"] + "&IsolationOverlay-" + view]
                self.assertEqual(scene["ZNAME"], "scene." + view)
                self.assertEqual(scene["ZHASALLUSEROVERLAYS"], 0)
                self.assertEqual((scene["ZRECTANGLESOPERATION"], scene["ZRECTANGLESUSEAUTORANGE"]), (0, 1))
                self.assertEqual(scene["ZRECTANGLESLOOKUPTABLE"], jet_lut)
                weak = db.execute("SELECT Z_22DATASETSWEAK FROM Z_22SCENESWEAK WHERE Z_50SCENESWEAK1=?",
                                  (scene["Z_PK"],))
                self.assertEqual([r[0] for r in weak], [anatomical["Z_PK"]])
                strong.update((item["Z_PK"], scene["Z_PK"]) for item in (roi, mask))
            self.assertEqual({tuple(r) for r in db.execute("SELECT * FROM Z_22SCENESSTRONG")}, strong)

    def test_invalid_mesh_inputs_fail_before_publication(self):
        mid, pial, skin = self.add_meshes()
        for invalid, reason in (
            (replace(mid, normals=mid.normals * 2), "unit mesh normals"),
            (replace(mid, normals=np.full_like(mid.normals, np.nan)), "unit mesh normals"),
            (replace(mid, normals=-mid.normals), "normals disagree"),
            (replace(mid, faces=mid.faces - 1), "index range"),
            (replace(mid, faces=mid.faces + 1), "index range"),
            (replace(mid, faces=mid.faces.astype(float)), "invalid mesh faces"),
            (replace(mid, verts=np.full_like(mid.verts, np.inf)), "invalid mesh vertices"),
            (replace(skin, faces=skin.faces[:-1]), "open, non-manifold"),
            (replace(skin, faces=skin.faces[:, [0, 0, 2]]), "repeated triangle index"),
        ):
            with self.subTest(error=reason), self.assertRaisesRegex(ValueError, reason):
                invalid.metadata(np.eye(4))
        # Both indices stay in range globally. Each hemisphere must still be closed and outward.
        bad = mid.faces.copy()
        bad[0, 0] = 6
        with self.assertRaisesRegex(ValueError, r"\(L\).*index out of range"):
            replace(mid, faces=bad).metadata(np.eye(4))
        bad = mid.faces.copy()
        bad[8:] = bad[8:, [0, 2, 1]]
        with self.assertRaisesRegex(ValueError, r"\(R\).*non-positive signed mesh volume"):
            replace(mid, faces=bad).metadata(np.eye(4))
        with self.assertRaisesRegex(ValueError, "outside the anatomical grid"):
            bs._mesh_archive(replace(pial, verts=pial.verts + 200.), bs._load_plan(self.folder))

    def test_inverted_disconnected_shell_cannot_hide_in_positive_total_volume(self):
        _, _, skin = self.add_meshes()
        # Give both shells matching face and vertex normals. The first is eight
        # times larger by volume, so a global signed-volume test would pass.
        small = (skin.verts - skin.verts.mean(axis=0)) * .5 + [40., 2., 21.]
        second_faces = skin.faces + len(skin.verts)
        pair = replace(skin, verts=np.vstack((skin.verts, small)),
                       faces=np.vstack((skin.faces, second_faces)),
                       normals=np.vstack((skin.normals, skin.normals)))
        pair.metadata(np.eye(4))
        inverted = replace(pair, faces=np.vstack((skin.faces, second_faces[:, [0, 2, 1]])),
                           normals=np.vstack((skin.normals, -skin.normals)))
        with self.assertRaisesRegex(ValueError, "non-positive signed mesh volume.*component"):
            inverted.metadata(np.eye(4))

    def test_declared_payload_must_match_manifest_before_bookmark_creation(self):
        mid, pial, skin = self.add_meshes()
        with patch.object(bs, "_bookmarks") as bookmarks:
            for meshes, error in (
                ((), "matching mesh payload"),
                ((mid, skin), "matching mesh payload"),
                ((mid, mid, skin), "Duplicate, missing or unexpected"),
                ((mid, pial, replace(skin, name="Other")), "Duplicate, missing or unexpected"),
                ((mid, pial, replace(skin, verts=skin.verts + .125)), "geometry_sha256 mismatch"),
            ):
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    bs.build(self.folder, meshes=meshes)
            self.plan["reconstructions"][0]["geometry_sha256"] = "0" * 64
            self.write_plan()
            with self.assertRaisesRegex(ValueError, "geometry_sha256 mismatch"):
                bs.build(self.folder, meshes=(mid, pial, skin))
            bookmarks.assert_not_called()
        self.assertFalse((self.folder / bs.DRAFT).exists())

    def test_rejects_unbound_or_mislabelled_surface_metadata(self):
        self.add_meshes()
        for change, reason in (
            (lambda m: m.update(should_blend=False), "invalid reconstruction"),
            (lambda m: m.update(frame="tkras"), "invalid reconstruction"),
            (lambda m: m.update(geometry_sha256="bad"), "geometry_sha256"),
            (lambda m: m.update(name="Skin"), "Unexpected or duplicate"),
            (lambda m: m["hemispheres"].pop("R"), "expected bilateral"),
            (lambda m: m["hemispheres"]["R"].update(vertex_range=[5, 12]), "invalid R vertex_range"),
            (lambda m: m["sources"].pop("sub-X_desc-aparcaseg_dseg.nii.gz"), "incomplete anatomical source hashes"),
            (lambda m: m["sources"].pop("sub-X_hemi-R_pial.surf.gii"), "missing or ambiguous R pial"),
            (lambda m: m["sources"].update({"sub-X_hemi-R_pial.surf.gii": "f" * 64}), "invalid mesh source hashes"),
        ):
            raw = deepcopy(self.plan)
            change(raw["reconstructions"][0])
            with self.subTest(error=reason), self.assertRaisesRegex(ValueError, reason):
                bs._reconstructions(raw)
        with self.assertRaisesRegex(ValueError, "mismatched T1 source"):
            bs._reconstructions({**self.plan, "t1_sha256": "0" * 64})
        self.plan["reconstructions"][-1]["sources"].pop("sub-X_desc-brain_mask.nii.gz")
        with self.assertRaisesRegex(ValueError, "Skin: incomplete anatomical source hashes"):
            bs._reconstructions(self.plan)

    def test_tampered_archives_are_rejected_by_the_store_reader(self):
        self.write_store(self.add_meshes())
        with closing(bs._open_readonly(self.path)) as db:
            original, = db.execute("SELECT ZMESH FROM ZRECONSTRUCTION WHERE ZNAME='FreeSurfer Pial'").fetchone()

        def altered(field, value, index=None):
            archive = plistlib.loads(original)
            objects = archive["$objects"]
            if index is None:
                objects[1][field] = value
            else:
                uid = objects[1][field].data
                dtype = "<f8" if field in ("points", "normals") else "<i4"
                buffer = np.frombuffer(objects[uid]["NS.data"], dtype=dtype).copy()
                buffer[index] = value
                objects[uid]["NS.data"] = buffer.tobytes()
            return plistlib.dumps(archive, fmt=plistlib.FMT_BINARY)

        # Move a non-extreme coordinate without changing the bounding box. A
        # second, sub-float32 mutation must also be detected by the buffer hash.
        point = 19.25 - 2.75
        for value, reason in (
            (None, "missing embedded Isosurface mesh"),
            (b"broken", "Invalid RRMesh archive"),
            (altered("points", point + .125, 2), "geometry_sha256 mismatch"),
            (altered("points", np.nextafter(point, np.inf), 2), "RRMesh buffer hash mismatch"),
            (altered("normals", 0., 0), "unit mesh normals"),
            (altered("connectivity", -1, 0), "index range"),
            (altered("offsets", 4, 1), "triangle strip offsets"),
            (altered("is64Bit", True), "invalid RRMesh v5"),
            (altered("com.rogue-research.byteOrderIsLittleEndian", False), "invalid RRMesh v5"),
            (altered("useVertexValues", True), "invalid RRMesh v5"),
            (altered("vertexValues", plistlib.UID(5)), "invalid RRMesh v5"),
            (altered("com.rogue-research.version", 6), "invalid RRMesh v5"),
            (altered("isCopyProtected", False), "invalid RRMesh v5"),
        ):
            with self.subTest(reason=reason):
                with closing(sqlite3.connect(self.path)) as db, db:
                    db.execute("UPDATE ZRECONSTRUCTION SET ZMESH=? WHERE ZNAME='FreeSurfer Pial'", (value,))
                with self.assertRaisesRegex(ValueError, reason):
                    check_fixture(self.path, self.project, self.bookmarks)

    def test_tampered_properties_and_scene_links_are_rejected(self):
        self.write_store(self.add_meshes())
        for command, reason in (
            ("UPDATE ZRECONSTRUCTION SET ZTYPE=1 WHERE ZNAME='Skin'", "bad Isosurface.*ZTYPE"),
            ("UPDATE ZRECONSTRUCTION SET ZTHRESHOLDMAX1=1.0 WHERE ZNAME='Skin'", "bad Isosurface.*ZTHRESHOLDMAX1"),
            ("UPDATE ZRECONSTRUCTION SET ZBOX1=NULL WHERE ZNAME='Skin'", "bad Isosurface.*ZBOX1"),
            ("UPDATE ZRECONSTRUCTION SET Z22_DATASET=27", "unexpected Z22_DATASET"),
            ("UPDATE ZRECONSTRUCTION SET ZDATASET=1", "unexpected ZDATASET"),
            ("UPDATE ZRECONSTRUCTION SET ZDEFAULTPROPERTY1=NULL", "missing SurfaceProperty"),
            ("UPDATE ZRECONSTRUCTION SET Z_ENT=48", "unexpected TransientSurface"),
            ("UPDATE ZACTORPROPERTY SET ZDEFAULTSURFACE=NULL WHERE Z_ENT=9", "bad SurfaceProperty"),
            ("UPDATE ZACTORPROPERTY SET ZSHOWVECTORS=1 WHERE Z22_DEFAULTDATASET=27",
             "bad display properties.*ZSHOWVECTORS"),
            ("UPDATE ZWORLDTRANSFORM SET ZTYPE=0 WHERE ZREGISTRATIONOVERLAY IS NULL", "bad world transform.*ZTYPE"),
            ("UPDATE ZWORLDTRANSFORM SET ZTYPE=0 WHERE ZREGISTRATIONOVERLAY IS NOT NULL", "bad world transform.*ZTYPE"),
            ("UPDATE ZACTORPROPERTY SET ZTRANSPARENTBELOWMIN=0 WHERE Z22_DEFAULTDATASET=27",
             "bad display properties.*ZTRANSPARENTBELOWMIN"),
            ("UPDATE ZACTORPROPERTY SET ZTRANSPARENTABOVEMAX=0 WHERE Z22_DEFAULTDATASET=27",
             "bad display properties.*ZTRANSPARENTABOVEMAX"),
            ("UPDATE ZACTORPROPERTY SET ZVISIBILITY=1 WHERE Z22_DEFAULTDATASET=25", "bad display properties.*ZVISIBILITY"),
            ("UPDATE ZDATASET SET ZMASKOVERLAY=NULL WHERE ZTYPE=3", "bad paint segmentation"),
            ("UPDATE ZDATASET SET ZREGISTRATIONTYPE=1 WHERE ZTYPE=4", "bad companion mask"),
            ("DELETE FROM Z_44SCENESSTRONG", "bad scene joins"),
            ("DELETE FROM Z_22SCENESSTRONG", "bad scene joins"),
            ("UPDATE ZSCENE SET ZHASALLUSEROVERLAYS=0 WHERE ZNAME='Skin'", "bad scene flags"),
            ("UPDATE ZSCENE SET ZRECTANGLESOPERATION=1 WHERE ZNAME='Skin'", "bad scene flags"),
            ("UPDATE ZSCENE SET ZUUID='wrong' WHERE ZUUID LIKE '%&AllTargets' AND ZNAME='Skin'", "missing scene"),
        ):
            with self.subTest(command=command):
                path = self.folder / "tampered.sqlite"
                shutil.copyfile(self.path, path)
                with closing(sqlite3.connect(path)) as db, db:
                    self.assertGreater(db.execute(command).rowcount, 0)
                with self.assertRaisesRegex(ValueError, reason):
                    check_fixture(path, self.project, self.bookmarks)

    def test_existing_draft_is_preserved(self):
        draft = self.folder / bs.DRAFT
        draft.write_bytes(b"existing file")
        with self.assertRaises(FileExistsError):
            bs.build(self.folder)
        self.assertEqual(draft.read_bytes(), b"existing file")

    @unittest.skipUnless(sys.platform == "darwin" and bs.TEMPLATE.is_file() and shutil.which("swift"),
                         "requires the local Brainsight 2.5 template and Swift")
    def test_native_sqlite_round_trip_and_tamper_detection(self):
        meshes = self.add_meshes()
        draft = bs.build(self.folder, meshes=reversed(meshes))
        self.assertEqual(bs.validate(self.folder), {"overlays": 2, "rois": 1, "targets": 1, "grids": 1,
                                                    "grid_nodes": 9, "landmarks": 1, "reconstructions": 3})
        app = Path("/Applications/Brainsight.app")
        if (app / "Contents/Resources/BSProjectDocument.momd/BSProjectDocument20.mom").is_file():
            check = subprocess.run(
                ["swift", Path(__file__).with_name("check_brainsight_model.swift"), app, self.folder],
                capture_output=True, text=True, timeout=60, check=False,
            )
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertIn("v20 schema, 73 entity hashes and all entity counts match", check.stdout)
        with closing(sqlite3.connect(draft)) as db, db:
            metadata = plistlib.loads(db.execute("SELECT Z_PLIST FROM Z_METADATA").fetchone()[0])
            self.assertEqual(metadata["com.rogue-research.xcdatamodel-version"], 20)
            self.assertEqual(metadata["NSStoreModelVersionIdentifiers"], ["BSProjectDocument20"])
            self.assertEqual(len(metadata["NSStoreModelVersionHashes"]), 73)
            self.assertEqual(
                bs._digest(sorted((k, v.hex()) for k, v in metadata["NSStoreModelVersionHashes"].items())),
                bs.ENTITY_HASHES,
            )
            self.assertEqual([r[0] for r in db.execute("SELECT ZNAME FROM ZRECONSTRUCTION ORDER BY Z_PK")],
                             [mesh.name for mesh in meshes])
            marker = db.execute("SELECT ZPOSITION FROM ZTARGETNODE WHERE ZNAME='DRAFT marker'").fetchone()[0]
            objects = plistlib.loads(marker)["$objects"]
            self.assertEqual(objects[1]["com.rogue-research.version"], 2)
            self.assertIs(objects[1]["com.rogue-research.byteOrderIsLittleEndian"], True)
            self.assertIs(objects[1]["needsEstimation"], True)
            self.assertEqual((objects[1]["angleX"], objects[1]["angleY"], objects[1]["angleZ"]), (0.0, 0.0, 0.0))
            self.assertNotIn("hasExplicitAngles", objects[1])
            matrix = struct.unpack("<16d", objects[objects[1]["transformData"].data])
            self.assertEqual((matrix[3], matrix[7], matrix[11]), (7.75, 20.5, 14.25))
            db.execute("UPDATE ZTARGETNODE SET ZANNOTATIONTYPE=1 WHERE ZNAME='DRAFT marker'")
        with self.assertRaisesRegex(ValueError, "bad marker properties"):
            bs.validate(self.folder)
        with closing(sqlite3.connect(draft)) as db, db:
            db.execute("UPDATE ZTARGETNODE SET ZANNOTATIONTYPE=0 WHERE ZNAME='DRAFT marker'")
            hashes = metadata["NSStoreModelVersionHashes"]
            hashes["Isosurface"] = bytes(len(hashes["Isosurface"]))
            db.execute("UPDATE Z_METADATA SET Z_PLIST=?", (plistlib.dumps(metadata, fmt=plistlib.FMT_BINARY),))
        with self.assertRaisesRegex(ValueError, "model checksum or entity hashes"):
            bs.validate(self.folder)

    def test_largest_mesh_component_drops_internal_skin_pockets(self):
        import brainsight_cortex as bc

        skin = self.add_meshes()[-1]
        outer_v, outer_f, outer_n = skin.verts, skin.faces, skin.normals
        # Reversed small internal tetrahedron (negative signed volume, like a Surface Nets air pocket).
        pocket_v = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.], [0., 0., 2.]], dtype=np.float64)
        pocket_f = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]], dtype=np.int64)
        pocket_n = np.tile(np.array([[0., 0., -1.]], dtype=np.float64), (4, 1))
        verts = np.vstack([outer_v, pocket_v])
        faces = np.vstack([outer_f, pocket_f + len(outer_v)])
        normals = np.vstack([outer_n, pocket_n])
        kept_v, kept_f, kept_n = bc._largest_mesh_component(verts, faces, normals)
        self.assertEqual(len(kept_v), len(outer_v))
        self.assertEqual(len(kept_f), len(outer_f))
        self.assertTrue(np.allclose(kept_v, outer_v))
        self.assertTrue(np.allclose(kept_n, outer_n))
        bs._mesh_buffers(bs.Mesh("Skin", "skin", kept_v, kept_f, kept_n), np.eye(4))

    def test_monotonic_creation_dates_and_stripped_store_uuid(self):
        self.plan["targets"].append({"name": "DRAFT marker 2", "ras": [16., -2., 18.]})
        meshes = self.add_meshes()
        self.write_store(meshes)
        with closing(bs._open_readonly(self.path)) as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0].lower(), "delete")
            iso_dates = [r[0] for r in db.execute("SELECT ZCREATIONDATE FROM ZRECONSTRUCTION ORDER BY Z_PK")]
            self.assertEqual(len(iso_dates), 3)
            self.assertTrue(all(a < b for a, b in zip(iso_dates, iso_dates[1:])))
            target_dates = [r[0] for r in db.execute("SELECT ZCREATIONDATE FROM ZTARGETNODE ORDER BY Z_PK")]
            self.assertEqual(len(target_dates), 2 + 1 + 9)
            self.assertTrue(all(a < b for a, b in zip(target_dates, target_dates[1:])))
            meta_row = db.execute("SELECT Z_UUID, Z_PLIST FROM Z_METADATA").fetchone()
            plist = plistlib.loads(meta_row["Z_PLIST"])
            self.assertNotIn("NSStoreUUID", plist)

        # Injecting a mismatched NSStoreUUID is rejected with store UUID mismatch.
        mismatch = dict(plist, NSStoreUUID="00000000-0000-0000-0000-000000000000")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE Z_METADATA SET Z_PLIST=?", (plistlib.dumps(mismatch, fmt=plistlib.FMT_BINARY),))
        with self.assertRaisesRegex(ValueError, "store UUID mismatch"):
            check_fixture(self.path, self.project, self.bookmarks)

        # Even a matching NSStoreUUID is rejected as stale template metadata.
        matching = dict(plist, NSStoreUUID=meta_row["Z_UUID"])
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE Z_METADATA SET Z_PLIST=?", (plistlib.dumps(matching, fmt=plistlib.FMT_BINARY),))
        with self.assertRaisesRegex(ValueError, "stale template metadata"):
            check_fixture(self.path, self.project, self.bookmarks)

    def test_unknown_trajectory_version_rejected(self):
        ras, axes = np.zeros(3), np.eye(3)
        base = {"trajectory_method": "scalp_normal", "depth_mm": 5., "scalp_ras": [0., 0., 5.]}
        for bad in ("skin_ray_v3", "skin_ray_v1", "", 2):
            with self.subTest(version=bad), self.assertRaisesRegex(ValueError, "Invalid trajectory version"):
                bs._check_contact({**base, "trajectory_version": bad}, "ray", ras, axes, "trajectory")
        with self.assertRaisesRegex(ValueError, "Unexpected trajectory on marker"):
            bs._check_contact({"trajectory_version": "skin_ray_v2"}, "m", ras, axes, "marker")

        # Also rejected end-to-end through _load_plan.
        target = self.plan["targets"][0]
        target.update(annotation_type="trajectory", axes=np.eye(3).tolist(), trajectory_method="scalp_normal",
                      trajectory_version="skin_ray_v99", depth_mm=5.,
                      scalp_ras=(np.asarray(target["ras"]) + [0., 0., 5.]).tolist())
        self.write_plan()
        with self.assertRaisesRegex(ValueError, "Invalid trajectory version"):
            bs._load_plan(self.folder)

    def test_open_readonly_immutable_fallback_and_wal_guard(self):
        ro_dir = self.folder / "ro_sqlite"
        ro_dir.mkdir()
        self.addCleanup(lambda: ro_dir.chmod(0o700) if ro_dir.exists() else None)
        db_path = ro_dir / "store.sqlite"
        with closing(sqlite3.connect(db_path)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE t(x INTEGER)")
            db.execute("INSERT INTO t VALUES (42)")
            db.commit()
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.assertFalse(db_path.with_name(db_path.name + "-wal").exists())
        ro_dir.chmod(0o500)
        with closing(bs._open_readonly(db_path)) as db:
            self.assertEqual(db.execute("SELECT x FROM t").fetchone()[0], 42)
        # If a -wal sidecar exists and ?mode=ro fails, never fall back to immutable=1.
        ro_dir.chmod(0o700)
        db_path.with_name(db_path.name + "-wal").write_bytes(b"pending wal")
        ro_dir.chmod(0o500)
        with self.assertRaises(sqlite3.OperationalError):
            bs._open_readonly(db_path)

    def test_rejects_scaled_nifti_and_bookmarks_stderr_in_error(self):
        path = self.folder / "stats.nii"
        raw = bytearray(path.read_bytes())
        # NIfTI-1 scl_slope / scl_inter sit at offsets 112 and 116.
        struct.pack_into("<ff", raw, 112, 2.0, 0.0)
        path.write_bytes(raw)
        self.plan["images"]["stats.nii"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.write_plan()
        with self.assertRaisesRegex(ValueError, "Expected unscaled NIfTI intensities"):
            bs._load_plan(self.folder)

        long_err = "Foundation error: " + ("x" * 400)
        exc = subprocess.CalledProcessError(1, ["swift"], stderr=long_err)
        with patch.object(sys, "platform", "darwin"), patch.object(subprocess, "run", side_effect=exc):
            with self.assertRaises(RuntimeError) as ctx:
                bs._bookmarks([path])
        msg = str(ctx.exception)
        self.assertIn("Foundation error:", msg)
        self.assertTrue(msg.endswith("..."))
        self.assertLess(len(msg), 420)


class LocalSkinTests(unittest.TestCase):
    """Opt in with a derivatives root and comma-separated subject labels. No participant files are written."""

    @unittest.skipUnless(os.environ.get("BRAINSIGHT_TEST_SUBJECTS") and os.environ.get("BRAINSIGHT_DERIVATIVES"),
                         "set BRAINSIGHT_TEST_SUBJECTS and BRAINSIGHT_DERIVATIVES for local Skin checks")
    def test_skin_is_one_positive_shell_and_survives_rrmesh_exactly(self):
        import brainsight_cortex as cortex
        import brainsight_skin as skin
        from brainsight_plan import Study
        from scipy.sparse.csgraph import connected_components

        for subject in os.environ["BRAINSIGHT_TEST_SUBJECTS"].split(","):
            with self.subTest(subject=subject):
                study = Study(subject.strip(), os.environ["BRAINSIGHT_DERIVATIVES"])
                display = study.head.mesh
                graph = skin.adjacency(display.faces, len(display.verts))
                self.assertEqual(connected_components(graph, directed=False, return_labels=False), 1)
                meshes, _, _ = cortex.export_reconstructions(study)
                exported, = [m for m in meshes if m.name == "Skin"]
                world = bs._image_world(study.ref)
                meta = exported.metadata(world)  # Checks winding and positive volume for every shell.
                blob = bs._mesh_archive(exported, SimpleNamespace(shape=study.ref.shape, world=world))
                verts, faces, normals = decode_rrmesh(self, blob, meta, world)
                np.testing.assert_array_equal(verts, display.verts)
                np.testing.assert_array_equal(faces, display.faces)
                np.testing.assert_allclose(normals, display.normals, rtol=0., atol=1e-7)


if __name__ == "__main__":
    unittest.main()
