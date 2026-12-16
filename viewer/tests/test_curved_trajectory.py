"""Synthetic measurements and native store round trips. No participant inputs."""

from contextlib import closing
from copy import copy, deepcopy
import csv
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np

import brainsight_plan as bp
import brainsight_surface as bridge
import brainsight_trajectory as geom
import brainsight_v17 as bs


def sphere(root):
    """A 38 mm brain, a narrow 16 mm deep sulcus and a concentric 50 mm scalp."""
    anat = root / "fmriprep/sub-X/anat"
    task = root / "firstlevel/sub-X"
    anat.mkdir(parents=True)
    task.mkdir(parents=True)
    affine = np.eye(4)
    affine[:3, 3] = -58.
    x, y, z = np.ogrid[-58:59, -58:59, -58:59]
    r2 = x*x + y*y + z*z
    brain = (r2 <= 38**2) & ~((abs(x - 12) <= 1) & (z > 20))
    skin = r2 <= 50**2
    labels = np.where(brain & (r2 >= 30**2), np.where(x < 0, 1024, 2024), 0)
    for name, data in (("preproc_T1w", 70 * skin + 120 * brain), ("brain_mask", brain),
                       ("aparcaseg_dseg", labels)):
        file = anat / f"sub-X_desc-{name}.nii.gz"
        bp.save_nii(file, data.astype(np.int16), nib.Nifti1Image(data.astype(np.int16), affine))
    (anat / "sub-X_desc-preproc_T1w.json").write_text('{"SkullStripped":false}')
    values = (brain * 5).astype(np.float32)
    bp.save_nii(task / "sub-X_task-production_contrast-sprod_gt_evsem_stat-z.nii.gz",
                values, nib.Nifti1Image(values, affine))


def minimal_template():
    """Only the SQLite columns needed by an anatomy and targets. No vendor files."""
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE Z_METADATA(Z_VERSION,Z_UUID,Z_PLIST);
        CREATE TABLE Z_PRIMARYKEY(Z_ENT,Z_NAME,Z_SUPER,Z_MAX);
        CREATE TABLE Z_MODELCACHE(Z_CONTENT);
        CREATE TABLE Z_20SCENESWEAK(dataset,scene);
        CREATE TABLE Z_56SCENESWEAK(target,scene);
    """)
    db.execute("INSERT INTO Z_METADATA VALUES (1,'test',?)", (bs._plist({
        "com.rogue-research.xcdatamodel-version": 17,
        "NSStoreModelVersionIdentifiers": ["BSProjectDocument17"]}),))
    columns = {
        "PROJECT": "HEADTYPE ANATOMICAL",
        "DATASET": """TYPE LAYER PROJECT DEFAULTPROPERTY NAME ACTUALORIENTATION SCANNERORIENTATION
            CACHEDSIZEX CACHEDSIZEY CACHEDSIZEZ CACHEDSPACINGX CACHEDSPACINGY CACHEDSPACINGZ CACHEDWORLDTRANSFORM""",
        "ACTORPROPERTY": """VISIBILITY OPACITY DEFAULTDATASET 20_DEFAULTDATASET USEMODIFIEDSTRUCTUREDGRID
            THRESHOLDMIN THRESHOLDMAX LOOKUPTABLE DEFAULTTARGETACTOR 56_DEFAULTTARGETACTOR""",
        "FILEREFERENCE": "DATASET 24_DATASET LASTKNOWNDISPLAYNAME BOOKMARK",
        "WORLDTRANSFORM": "TYPE DATASET 20_DATASET TRANSFORM",
        "SCENE": """UUID NAME HASANATOMICAL HASALLSAMPLES DIMENSION SESSION CREATIONDATE HASALLTARGETS""",
        "TARGETNODE": """NAME TYPE ISLEAF ANNOTATIONTYPE POSITION DEFAULTPROPERTY CREATIONDATE MARKERSHAPE
            TRAJECTORYSHAPE CHAMBERSHAPE SIZE2D SIZE3D COLOUR CHAMBERHEIGHT CHAMBERLENGTH CHAMBEROFFSET
            CHAMBEROUTERDIAMETER CHAMBERWIDTH SIZEX SIZEY SPACINGX SPACINGY CURVATURE NODETWIST NAMINGSCHEME
            ENABLED INDEXX INDEXY PARENT 51_PARENT TRANSFORM""",
        "LANDMARK": "", "SESSION": "", "SAMPLE": "", "ATLASSPACE": "", "RECONSTRUCTION": "",
    }
    for table, fields in columns.items():
        extra = "".join(",Z" + field for field in fields.split())
        db.execute(f"CREATE TABLE Z{table}(Z_PK,Z_ENT,Z_OPT{extra})")
    entities = [*bs.TABLES, "Project", "FileReference", "WorldTransform", "Scene",
                "Session", "Sample", "AtlasSpace", "Reconstruction"]
    db.executemany("INSERT INTO Z_PRIMARYKEY VALUES (?,?,0,0)", enumerate(entities, 1))
    for view in ("Sagittal", "Coronal", "Transverse"):
        db.execute("INSERT INTO ZSCENE (ZUUID,ZHASANATOMICAL,ZHASALLSAMPLES,ZDIMENSION,ZHASALLTARGETS) "
                   "VALUES (?,1,0,2,1)", ("scene." + view,))
    return db


class CurvedTrajectories(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        sphere(cls.root)
        cls.worker = bridge.Worker()
        cls.common = dict(root=str(cls.root), subject="X")
        cls.target = dict(ras=[0., 0., 36.], key=bp.DEFAULT_MAP, size=5, spacing=6., angle=21.,
                          curved=True, trajectory=True)
        cls.args = dict(cls.common, map=bp.DEFAULT_MAP,
                        **{k: v for k, v in cls.target.items() if k != "key"})
        cls.pick = cls.worker.run("pick", cls.args)
        cls.study = cls.worker.study
        cls.folder = cls.root / "export"
        cls.worker.run("export", dict(cls.common, out=str(cls.folder), images_only=True,
                                      request={"targets": [cls.target]}))
        cls.raw = json.loads((cls.folder / "plan.json").read_text())

    def test_cortex_spacing_depth_and_sulcus(self):
        p = self.pick
        self.assertTrue(p["grid_in_volume"] and p["trajectory"] and p["curved"])
        self.assertEqual(len(p["grid_points"]), 25)
        axes = np.array(p["axes"])
        center = np.array(p["ras"])
        env = self.study.cortical_envelope
        self.assertIs(env, self.study.for_map(bp.DEFAULT_MAP).cortical_envelope)
        env_n = env.normals(center[None])[0]
        surf_axes = bp.transport_frame(axes, env_n / np.linalg.norm(env_n))
        for node in p["grid_points"]:
            i, j = node["i"], node["j"]
            if i == j == 0:
                for key in ("ras", "axes", "scalp_ras", "depth_mm", "trajectory_method"):
                    self.assertEqual(node[key], p[key])
                continue
            point = np.array(node["ras"])
            flat = center + 6. * (i * surf_axes[0] + j * surf_axes[1])
            h0, bent_h, flat_h = env.distance([center, point, flat])
            self.assertLess(abs(bent_h - h0), abs(flat_h - h0))
            self.assertLess(abs(bent_h - h0), .13)
            self.assertLess(abs(np.linalg.norm(point) - 36.), .65)
            # A circular arc's tangent-to-chord angle is half the subtended angle.
            chord = point - center
            half_angle = np.arcsin(-(chord @ surf_axes[2]) / np.linalg.norm(chord))
            arc = np.linalg.norm(chord) / np.sinc(half_angle / np.pi)
            self.assertAlmostEqual(arc, 6. * np.hypot(i, j), places=10)

    def test_contact_twist_and_parallel_transport(self):
        axes = np.array(self.pick["axes"])
        for node in self.pick["grid_points"]:
            self.assertTrue(node["in_volume"])
            self.assertEqual(node["trajectory_method"], "scalp_normal")
            p, contact = np.array(node["ras"]), np.array(node["scalp_ras"])
            frame = np.array(node["axes"])
            self.assertAlmostEqual(self.study.head.mesh.tree.query(contact)[0], 0.)
            self.assertAlmostEqual(node["depth_mm"], np.linalg.norm(contact - p), places=12)
            self.assertAlmostEqual(np.linalg.norm(contact), 50., delta=.6)
            self.assertGreater(frame[2] @ (contact / np.linalg.norm(contact)), .95)
            self.assertAlmostEqual(np.linalg.det(frame), 1., places=12)
            np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-12)
            np.testing.assert_allclose(frame, bp.transport_frame(axes, frame[2]), atol=1e-12)
            np.testing.assert_allclose(np.cross(frame[1], frame[2]), frame[0], atol=1e-12)
        frames = np.array([node["axes"] for node in self.pick["grid_points"]]).reshape(5, 5, 3, 3)
        for axis in (0, 1):
            self.assertLess(np.linalg.norm(np.diff(frames, axis=axis), axis=-1).max(), .3)
        for normal in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, -1]):
            x, y, z = geom.axes_from_normal(normal)
            np.testing.assert_allclose(geom.axes_from_normal(normal, 90.), [y, -x, z], atol=1e-12)
        rotated = bp.optimize_trajectory(self.study, self.pick["ras"], 111.)
        np.testing.assert_allclose(rotated["axes"], [axes[1], -axes[0], axes[2]], atol=1e-12)
        self.assertEqual(rotated["scalp_ras"], self.pick["scalp_ras"])

    def test_excessive_arc_length_cannot_leave_nodes_in_air(self):
        # The outer corners require an arc longer than 1.4 radians on this head.
        with self.assertRaisesRegex(ValueError, "cannot reach the cortical envelope"):
            self.worker.run("pick", dict(self.args, spacing=30.))
        with self.assertRaisesRegex(ValueError, "cannot reach the cortical envelope"):
            bridge._draft_target(self.study, dict(self.target, spacing=30.))

    def test_brain_only_and_clipped_fallback(self):
        for clipped in (False, True):
            s = copy(self.study)
            s._head = None
            s.t1 = s.t1.copy()
            if clipped:
                s.t1[:, :, 58 + 44:] = 0
            else:
                s.t1[~s.brain] = 0
            pose = bp.optimize_trajectory(s, self.pick["ras"])
            self.assertEqual(pose["trajectory_method"], "brain_normal")
            self.assertIsNone(pose["scalp_ras"])
            self.assertGreater(pose["axes"][2][2], .99)
            self.assertIsNone(pose["depth_mm"])

    def test_blend_and_near_pole_transport(self):
        p = np.array(self.pick["ras"])
        ray, normal = np.array([0., 0., 1.]), np.array([.6, 0., .8])
        for d in (10., 20., 30.):
            with patch.object(geom, "_contact", return_value=(p + d * ray, normal)):
                result = bp.optimize_trajectory(self.study, p)
            expected = .0025 * d**2 * ray + normal
            np.testing.assert_allclose(result["axes"][2], expected / np.linalg.norm(expected), atol=1e-12)
        for pole in (-1., 1.):
            a = geom.axes_from_normal([1e-8, pole, 0.], 55.)
            b = geom.axes_from_normal([-1e-8, pole, 0.], 55.)
            np.testing.assert_allclose(a, b, atol=1e-7)
        base = geom.axes_from_normal([0., 0., 1.])
        opposite = geom.transport_frame(base, -base[2])
        np.testing.assert_allclose(opposite, [base[0], -base[1], -base[2]], atol=1e-12)

    def test_modes_flags_and_single_trajectory(self):
        for curved in (True, False):
            for trajectory in (True, False):
                args = dict(self.args, curved=curved, trajectory=trajectory)
                p = self.worker.run("pick", args)
                self.assertEqual((p["curved"], p["trajectory"]), (curved, trajectory))
                self.assertEqual(p["scalp_ras"] is not None, trajectory)
                if not curved:
                    for n in p["grid_points"]:
                        xy = np.array([n["i"], n["j"]])
                        np.testing.assert_allclose(n["ras"], p["ras"] + 6. * xy @ np.array(p["axes"][:2]))
                if trajectory:
                    self.assertNotEqual(p["axes"], p["grid_points"][0]["axes"])
                else:
                    self.assertEqual(p["trajectory_method"], "unoriented_marker")
        single = self.worker.run("pick", dict(self.args, size=1))
        self.assertFalse(single["curved"])
        self.assertEqual(single["axes"], single["grid_points"][0]["axes"])
        for field in ("curved", "trajectory"):
            for invalid in (1, "false", None):
                with self.assertRaisesRegex(ValueError, "boolean"):
                    self.worker.run("pick", {**self.args, field: invalid})
                with self.assertRaisesRegex(ValueError, "boolean"):
                    bridge._draft_target(self.study, {**self.target, field: invalid})
        for flags, enabled in ((["--curved", "--trajectory"], True), (["--flat", "--marker-only"], False)):
            a = bridge.build_parser().parse_args(["pick", "--root", ".", "--subject", "X", "--map", "key", *flags])
            self.assertEqual((a.curved, a.trajectory), (enabled, enabled))

    def test_export_matches_pick_and_tsv(self):
        target, grid = self.raw["targets"][0], self.raw["grids"][0]
        self.assertEqual(target["annotation_type"], "trajectory")
        self.assertEqual(grid["annotation_type"], "trajectory")
        self.assertTrue(grid["curved"])
        self.assertEqual(target["axes"], self.pick["axes"])
        with (self.folder / "grid.tsv").open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        for n, p, row in zip(grid["nodes"], self.pick["grid_points"], rows, strict=True):
            self.assertEqual(n, {k: p[k] for k in n})
            np.testing.assert_allclose([float(row[k]) for k in ("R_mm", "A_mm", "S_mm")], n["ras"], atol=.000051)
            np.testing.assert_allclose([float(row[f"scalp_{k}_mm"]) for k in "RAS"], n["scalp_ras"])
            np.testing.assert_allclose([float(row[f"traj_Z{k}"]) for k in "xyz"], n["axes"][2])
            self.assertAlmostEqual(float(row["depth_mm"]), n["depth_mm"])
        self.assertIn("twist and accessibility", (self.folder / "READ-ME.txt").read_text())

    def test_plan_rejects_bad_poses_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            (folder / self.raw["anatomy"]).hardlink_to(self.folder / self.raw["anatomy"])
            for change in (lambda t, g: t.pop("axes"), lambda t, g: t.update(annotation_type="unknown"),
                           lambda t, g: t.update(depth_mm=1.), lambda t, g: g.update(curved=False),
                           lambda t, g: g["nodes"].pop(), lambda t, g: g["nodes"][0].update(i=0),
                           lambda t, g: g["nodes"][0].update(ras=[500, 0, 0], scalp_ras=None, trajectory_method=None),
                           lambda t, g: g["nodes"][0]["axes"].reverse(),
                           lambda t, g: g["nodes"][12].update(axes=np.eye(3).tolist())):
                raw = deepcopy(self.raw)
                raw["overlays"] = []
                change(raw["targets"][0], raw["grids"][0])
                (folder / "plan.json").write_text(json.dumps(raw))
                with self.assertRaises(ValueError):
                    bs._load_plan(folder)

    def check_geometry(self, path, plan):
        with closing(bs._open_readonly(path)) as db:
            point, parent = db.execute("SELECT * FROM ZTARGETNODE WHERE ZTYPE IN (1,2) ORDER BY ZTYPE")
            for row in (point, parent):
                self.assertEqual((row["ZANNOTATIONTYPE"], row["ZTRAJECTORYSHAPE"]), (1, 2))
                matrix = plan.world @ bs._read_transform(row["ZPOSITION"])
                np.testing.assert_allclose(matrix[:3, :3], np.array(self.pick["axes"]).T, atol=1e-12, rtol=0)
                np.testing.assert_allclose(matrix[:3, 3], self.pick["ras"], atol=1e-12, rtol=0)
            self.assertEqual((parent["ZNODETWIST"], parent["ZCURVATURE"]), (0., 0.))
            centre = bs._read_transform(parent["ZPOSITION"])
            rows = db.execute("SELECT * FROM ZTARGETNODE WHERE ZTYPE=4 ORDER BY ZINDEXY,ZINDEXX")
            for row, node in zip(rows, self.pick["grid_points"], strict=True):
                flat = bs._read_transform(row["ZPOSITION"])
                np.testing.assert_array_equal(flat, bs._translation([6*node["i"], 6*node["j"], 0.]))
                real = centre @ bs._read_transform(row["ZTRANSFORM"]) @ flat
                expected = bs._translation(node["ras"])
                expected[:3, :3] = np.array(node["axes"]).T
                np.testing.assert_allclose(real, np.linalg.inv(plan.world) @ expected, atol=1e-12, rtol=0)
                np.testing.assert_allclose(plan.world @ real, expected, atol=1e-12, rtol=0)

    def test_template_free_sqlite_round_trip_and_tampering(self):
        plan = bs._load_plan(self.folder)
        plan.overlays.clear()
        bookmarks = {plan.anatomy: b"book-test"}
        path = self.root / "fixture.sqlite"
        with closing(minimal_template()) as template, closing(sqlite3.connect(path)) as db, db:
            bs._write_store(db, template, plan, bookmarks)
        self.assertEqual(bs._check_store(path, plan, bookmarks)["grid_nodes"], 25)
        self.check_geometry(path, plan)
        for kind, field, value, expected in ((1, "ZANNOTATIONTYPE", 0, "trajectory properties"),
                                              (2, "ZTRAJECTORYSHAPE", 0, "trajectory properties"),
                                              (1, "ZPOSITION", bs._transform(np.eye(4)), "trajectory axes"),
                                              (4, "ZTRANSFORM", bs._transform(np.eye(4)), "node pose"),
                                              (4, "ZPOSITION", bs._transform(np.eye(4)), "flat node")):
            with closing(sqlite3.connect(path)) as db, db:
                pk, old = db.execute(f"SELECT Z_PK,{field} FROM ZTARGETNODE WHERE ZTYPE=? ORDER BY Z_PK", (kind,)).fetchone()
                db.execute(f"UPDATE ZTARGETNODE SET {field}=? WHERE Z_PK=?", (value, pk))
                db.commit()
                with self.assertRaisesRegex(ValueError, expected):
                    bs._check_store(path, plan, bookmarks)
                db.execute(f"UPDATE ZTARGETNODE SET {field}=? WHERE Z_PK=?", (old, pk))

    def test_mixed_modes_share_one_store(self):
        targets = [dict(self.target, size=3, curved=curved, trajectory=trajectory)
                   for curved, trajectory in ((False, False), (True, False), (False, True))]
        targets.append(dict(self.target, size=1))
        folder = self.root / "mixed"
        self.worker.run("export", dict(self.common, out=str(folder), images_only=True,
                                       request={"targets": targets}))
        plan = bs._load_plan(folder)
        plan.overlays.clear()
        bookmarks = {plan.anatomy: b"book-test"}
        path = folder / "mixed.sqlite"
        with closing(minimal_template()) as template, closing(sqlite3.connect(path)) as db, db:
            bs._write_store(db, template, plan, bookmarks)
        self.assertEqual(bs._check_store(path, plan, bookmarks)["grid_nodes"], 27)
        with closing(bs._open_readonly(path)) as db:
            for kind, expected in ((1, [0, 0, 1, 1]), (2, [0, 0, 1])):
                rows = db.execute("SELECT ZANNOTATIONTYPE,ZTRAJECTORYSHAPE FROM ZTARGETNODE "
                                  "WHERE ZTYPE=? ORDER BY Z_PK", (kind,))
                self.assertEqual([tuple(r) for r in rows], [(v, 2*v) for v in expected])
            for row in db.execute("SELECT * FROM ZTARGETNODE WHERE ZTYPE=4"):
                self.assertIsNone(row["ZANNOTATIONTYPE"])
                if row["ZNAME"].startswith("GRID_01_"):
                    np.testing.assert_array_equal(bs._read_transform(row["ZTRANSFORM"]), np.eye(4))

    @unittest.skipUnless(sys.platform == "darwin" and bs.TEMPLATE.is_file(), "requires the local Brainsight v17 template")
    def test_live_template(self):
        path = bs.build(self.folder)
        self.assertEqual(bs.validate(self.folder)["grid_nodes"], 25)
        self.check_geometry(path, bs._load_plan(self.folder))

    def test_off_centre_scalp_and_medial_fallback_and_ear_smoothing(self):
        # P1-2: deep medial single-point pick with trajectory=True falls back cleanly to unoriented_marker.
        medial = self.worker.run("pick", {**self.common, "map": bp.DEFAULT_MAP,
                                          "ras": [0., 0., 0.], "size": 1, "trajectory": True})
        self.assertEqual(medial["axes_method"], "unoriented_marker")
        self.assertFalse(medial["trajectory"])
        self.assertTrue(any("point marker" in w for w in medial["warnings"]))

        # P1-1 & P1-4 on full-head demo anatomy (non-concentric scalp + realistic ear creases).
        from argparse import Namespace
        import brainsight_demo as demo
        demo_dir = self.root / "demo_head"
        demo.cmd_demo(Namespace(out=demo_dir))
        w = bridge.Worker()
        common = dict(root=str(demo_dir), subject="DEMO", anat_session="ses-01")

        # P1-1: curved grid stays symmetric on cortical envelope even when scalp trajectory tilts ~18 deg.
        lateral = w.run("pick", {**common, "map": bp.DEFAULT_MAP,
                                 "peak_in_region": "L-middletemporal", "size": 5, "spacing": 6.,
                                 "curved": True, "trajectory": True})
        residuals = [abs(n["envelope_residual_mm"]) for n in lateral["grid_points"]]
        self.assertLess(max(residuals), 1.0, f"Lopsided cortical conformance: max residual {max(residuals):.2f} mm")

        # P1-4: coil-scale (18 mm) normal smoothing keeps L-superiortemporal trajectories smooth near the ear.
        stg = w.run("pick", {**common, "map": bp.DEFAULT_MAP,
                             "peak_in_region": "L-superiortemporal", "size": 5, "spacing": 6.,
                             "curved": True, "trajectory": True})
        by_ij = {(n["i"], n["j"]): np.asarray(n["axes"][2]) for n in stg["grid_points"]}
        max_step_deg = 0.0
        for (i, j), z in by_ij.items():
            for di, dj in ((1, 0), (0, 1)):
                if (i + di, j + dj) in by_ij:
                    ang = float(np.rad2deg(np.arccos(np.clip(z @ by_ij[i + di, j + dj], -1., 1.))))
                    max_step_deg = max(max_step_deg, ang)
        self.assertLess(max_step_deg, 25., f"Unstable ear-crease trajectory jump: {max_step_deg:.1f} deg")


if __name__ == "__main__":
    unittest.main()
