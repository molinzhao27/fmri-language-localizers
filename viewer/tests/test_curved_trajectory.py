"""Synthetic measurements and native store round trips. No participant inputs."""

from contextlib import closing
from copy import copy, deepcopy
import csv
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np

import brainsight_cortex as cortex
import brainsight_head as head
import brainsight_plan as bp
from brainsight_skin import Skin
import brainsight_surface as bridge
import brainsight_trajectory as geom
import brainsight_v20 as bs

if __package__:
    from .test_brainsight_v20 import check_fixture, write_fixture
else:
    from test_brainsight_v20 import check_fixture, write_fixture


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


def skin_strip(*profile):
    """Extrude an (R, S) cross section along A. A fold can cross a ray three times."""
    verts = np.array([[r, a, s] for r, s in profile for a in (-1., 1.)])
    faces = np.array([tri for i in range(0, len(verts) - 2, 2)
                      for tri in ((i, i + 2, i + 3), (i, i + 3, i + 1))])
    dr, ds = np.gradient(np.asarray(profile, float), axis=0).T
    normals = np.column_stack((-ds, np.zeros(len(dr)), dr)) / np.hypot(dr, ds)[:, None]
    return Skin(verts, np.repeat(normals, 2, axis=0), faces)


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

    def with_skin(self, mesh):
        study = copy(self.study)
        study._head = head.Head(study)
        study.head.envelope = copy(self.study.head.envelope)
        study.head.mesh = mesh
        return study

    def assert_contact(self, mesh, p, pose, n0):
        self.assertEqual((pose["trajectory_version"], pose["trajectory_method"], pose["contact_status"]),
                         ("skin_ray_v2", "scalp_normal", "ok"))
        frame = np.asarray(pose["axes"])
        x, y, z = frame
        contact = np.asarray(pose["scalp_ras"])
        depth = pose["depth_mm"]
        self.assertGreater(depth, 0.)
        self.assertLessEqual(np.linalg.norm(contact - p - depth * z), 1e-4)
        self.assertAlmostEqual(depth, np.linalg.norm(contact - p), places=12)
        self.assertGreater(pose["min_skin_distance_mm"], 0.)
        self.assertLessEqual(pose["min_skin_distance_mm"], depth + 1e-9)
        self.assertLessEqual(depth - pose["min_skin_distance_mm"], 1.)
        self.assertAlmostEqual(np.linalg.det(frame), 1., places=12)
        np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.cross(y, z), x, atol=1e-12, rtol=0)

        # Independent barycentric reconstruction on the exported triangles. A
        # point on the infinite supporting plane alone is insufficient.
        ids = mesh.tri_tree.query_ball_point(contact, mesh.max_tri_radius + 1e-7)
        for a, b, c in mesh.verts[mesh.faces[ids]].astype(float):
            basis = np.column_stack((b - a, c - a))
            uv = np.linalg.lstsq(basis, contact - a, rcond=None)[0]
            if min(uv) >= -1e-8 and uv.sum() <= 1. + 1e-8 and np.linalg.norm(a + basis @ uv - contact) < 1e-7:
                face = np.cross(b - a, c - a)
                self.assertGreaterEqual(face @ z / np.linalg.norm(face), .5)
                break
        else:
            self.fail(f"Contact {contact} is off the Skin triangles")

        # Recompute the coil-scale normal from the actual contact, independently
        # of the solver's stopping criterion and recorded residual.
        distances = np.linalg.norm(mesh.verts - contact, axis=1)
        keep = (distances <= 28.) & (mesh.normals @ n0 > .25)
        r = distances[keep]
        t = np.clip((r - 18.) / 10., 0., 1.)
        u = 1. - t
        weights = np.exp(-.5 * (r / 18.)**2) * (u**3) * (1. + 3. * t + 6. * t * t)
        normal = np.average(mesh.normals[keep], axis=0, weights=weights)
        tilt = np.degrees(np.arctan2(np.linalg.norm(np.cross(normal, z)), normal @ z))
        self.assertAlmostEqual(pose["tilt_deg"], tilt, delta=2e-6)
        self.assertLessEqual(pose["tilt_deg"], .05)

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
        mesh = self.study.head.mesh
        for node in self.pick["grid_points"]:
            self.assertTrue(node["in_volume"])
            p, contact = np.array(node["ras"]), np.array(node["scalp_ras"])
            frame = np.array(node["axes"])
            if node["i"] == node["j"] == 0:
                n0 = geom.brain_normal(self.study.brain, np.array(self.pick["ijk"]))
            else:
                n0 = self.study.cortical_envelope.normals(p[None])[0]
                n0 /= np.linalg.norm(n0)
            self.assert_contact(mesh, p, node, n0)
            self.assertAlmostEqual(np.linalg.norm(contact), 50., delta=.6)
            self.assertGreater(frame[2] @ (contact / np.linalg.norm(contact)), .95)
            np.testing.assert_allclose(frame, bp.transport_frame(axes, frame[2]), atol=1e-12)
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

    def test_flat_marker_nodes_outside_the_head_are_named(self):
        # Rows 40 mm from the centre leave the 50 mm scalp but stay inside the T1.
        flat = dict(self.args, size=5, spacing=20., curved=False, trajectory=False)
        pick = self.worker.run("pick", flat)
        inside = {(p["i"], p["j"]): np.linalg.norm(p["ras"]) < 50. for p in pick["grid_points"]}
        self.assertTrue(pick["grid_in_volume"])
        self.assertGreater(sum(inside.values()), 0)
        warning, = [w for w in pick["warnings"] if "outside the head" in w]
        for node, ok in inside.items():
            self.assertEqual(str(node) in warning, not ok, node)
        draft = bridge._draft_target(self.study, dict(self.target, size=5, spacing=20., curved=False, trajectory=False))
        self.assertIn(warning, draft["warnings"])
        for spacing in (6., 10.):
            near = self.worker.run("pick", dict(flat, spacing=spacing))
            self.assertNotIn("outside the head", " ".join(near["warnings"]))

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
            self.assertEqual(pose["contact_status"], "fallback")
            self.assertTrue(pose["contact_warnings"])
            self.assertIsNone(pose["scalp_ras"])
            self.assertGreater(pose["axes"][2][2], .99)
            self.assertIsNone(pose["depth_mm"])

    def test_oblique_ellipsoid_converges_off_axis(self):
        unit, faces = cortex._icosphere(4)
        rotation = np.array([[.8, 0., .6], [0., 1., 0.], [-.6, 0., .8]])
        radii = np.array([43., 54., 49.])
        verts = (unit * radii) @ rotation.T + [-3., 4., 0.]
        normals = (unit / radii) @ rotation.T
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        mesh = Skin(verts.astype(np.float32), normals.astype(np.float32), faces)
        study = self.with_skin(mesh)
        p = np.array([15., -7., 30.])
        n0 = geom.brain_normal(study.brain, np.array(study.voxel(p)))
        with patch.object(geom, "_ray_hits", wraps=geom._ray_hits) as rays:
            pose = bp.optimize_trajectory(study, p)
        self.assertGreaterEqual(rays.call_count, 3)
        self.assertLessEqual(rays.call_count, 24)
        self.assertGreater(np.linalg.norm(rays.call_args_list[0].args[2] - pose["axes"][2]), .01)
        self.assertGreater(mesh.tree.query(pose["scalp_ras"])[0], .01)
        self.assert_contact(mesh, p, pose, n0)
        self.assertEqual(bp.optimize_trajectory(study, p), pose)

    def test_near_pole_and_antipodal_transport(self):
        for pole in (-1., 1.):
            a = geom.axes_from_normal([1e-8, pole, 0.], 55.)
            b = geom.axes_from_normal([-1e-8, pole, 0.], 55.)
            np.testing.assert_allclose(a, b, atol=1e-7)
            np.testing.assert_allclose(geom.transport_frame(a, b[2]), b, atol=1e-7)
        base = geom.axes_from_normal([.3, -.4, .7], 53.)
        opposite = geom.transport_frame(base, -base[2])
        np.testing.assert_allclose(opposite, [base[0], -base[1], -base[2]], atol=1e-12)
        np.testing.assert_allclose(geom.transport_frame(opposite, base[2]), base, atol=1e-12)

    def test_shared_edges_and_pinna_reentry(self):
        p, z = np.array(self.pick["ras"]), np.array([0., 0., 1.])
        # The ray crosses the diagonals of two quads. Count each shared edge
        # once, keeping the inward crossing of the overhanging pinna.
        mesh = skin_strip((-8, 45), (8, 45), (8, 47), (-6, 47), (-6, 49), (6, 49))
        hits = geom._ray_hits(mesh, p, z)
        self.assertEqual([(t, cosine) for t, cosine, _ in hits], [(9., 1.), (11., -1.), (13., 1.)])
        pose = bp.optimize_trajectory(self.with_skin(mesh), p, normal=z)
        self.assertEqual((pose["trajectory_method"], pose["contact_status"]), ("brain_normal", "fallback"))
        self.assertIn("multiple Skin crossings", " ".join(pose["contact_warnings"]))
        np.testing.assert_array_equal(pose["axes"][2], z)
        self.assertIsNone(pose["scalp_ras"])
        self.assertNotIn(pose["depth_mm"], (9., 11., 13.))

    def test_nearest_triangle_uses_interior_finite_edges_and_corners(self):
        mesh = skin_strip((-8, 45), (8, 45))
        for ras, expected in (([2., 0., 42.], 3.), ([2., 5., 42.], 5.), ([12., 5., 42.], np.sqrt(41.))):
            with self.subTest(ras=ras):
                self.assertAlmostEqual(geom._distance_to_skin(mesh, np.array(ras)), expected, places=12)

    def test_missing_skin_and_oblique_source_cut_preserve_only_valid_estimates(self):
        p, z = np.array(self.pick["ras"]), np.array([0., 0., 1.])
        estimate = geom._compute_depth_mm(self.study, self.study.voxel(p), z)
        self.assertGreater(estimate, 0.)
        for offset, reason, depth in ((None, "No usable Skin", estimate), (.5, "scan edge", None),
                                      (8., "5% of the scalp patch", estimate)):
            with self.subTest(offset=offset):
                study = self.with_skin(None if offset is None else self.study.head.mesh)
                if offset is not None:
                    # Only the original, oblique acquisition is clipped. The
                    # enclosing working grid and the Skin triangles are intact.
                    study.resampled = True
                    study.source_inverse = study.source_inverse.copy()
                    study.source_inverse[:3, :3] = [[.8, 0, -.6], [0, 1, 0], [.6, 0, .8]]
                    contact = self.pick["scalp_ras"]
                    plane = nib.affines.apply_affine(study.source_inverse, contact)[2] + offset
                    study.source_cuts = ((2, 1, plane),)
                    self.assertGreater(study.source_margin_mm(contact), 1.)
                    self.assertAlmostEqual(study.source_margin_mm(contact, padding=True), offset)
                pose = bp.optimize_trajectory(study, p, normal=z)
                self.assertEqual((pose["trajectory_method"], pose["contact_status"]), ("brain_normal", "fallback"))
                self.assertEqual(pose["depth_mm"], depth)
                for key in ("scalp_ras", "tilt_deg", "min_skin_distance_mm", "disk_rise_mm"):
                    self.assertIsNone(pose[key])
                warning = " ".join(pose["contact_warnings"])
                self.assertIn(reason, warning)
                self.assertEqual("estimated" in warning, depth is not None)

    def test_tangent_disk_includes_high_rim_outside_normal_ball(self):
        for rise in (2., 2.01, 3.):
            with self.subTest(rise=rise):
                # The lip at (27.95, ±1) is inside the 28 mm cylinder but
                # outside the spherical patch. The taller ridge lies beyond both.
                mesh = skin_strip((-8, 45), (8, 45), (28, 45), (27.95, 45 + rise), (28.2, 51))
                study = self.with_skin(mesh)
                pose = bp.optimize_trajectory(study, self.pick["ras"], normal=[0., 0., 1.])
                self.assertEqual(pose["contact_status"], "ok")
                self.assertEqual(pose["scalp_ras"], [0., 0., 45.])
                self.assertAlmostEqual(pose["disk_rise_mm"], rise)
                warnings = bp.geometry_warnings(dict(pose, trajectory=True))
                self.assertEqual(any("28 mm tangent disk" in message for message in warnings), rise > 2.)
        # Off-centre disk-rise warnings condense into one exact summary sentence while
        # keeping each node's own contact_warnings list intact.
        one = bp.geometry_warnings({
            "trajectory": True, "angle_mode": "manual",
            "nodes": [
                {"i": 0, "j": 0, "scalp_ras": [0., 0., 45.], "disk_rise_mm": 1.0, "contact_warnings": []},
                {"i": 1, "j": -1, "scalp_ras": [6., -6., 45.], "disk_rise_mm": 3.45,
                 "contact_warnings": [geom.DISK_WARNING.format(3.45)]},
            ],
        })
        self.assertEqual(one, ["Grid node (1, -1). Skin rises 3.45 mm above the 28 mm tangent disk. Review coil access."])
        many = bp.geometry_warnings({
            "trajectory": True, "angle_mode": "manual",
            "nodes": [
                {"i": 0, "j": 0, "scalp_ras": [0., 0., 45.], "disk_rise_mm": 1.0, "contact_warnings": []},
                {"i": -1, "j": 0, "scalp_ras": [-6., 0., 45.], "disk_rise_mm": 2.4,
                 "contact_warnings": [geom.DISK_WARNING.format(2.4)]},
                {"i": 1, "j": 1, "scalp_ras": [6., 6., 45.], "disk_rise_mm": 4.25,
                 "contact_warnings": [geom.DISK_WARNING.format(4.25)]},
            ],
        })
        self.assertEqual(
            many,
            ["Skin rises more than 2 mm above the 28 mm tangent disk at 2 off-centre grid nodes. "
             "Maximum rise 4.25 mm at node (1, 1). Review coil access."],
        )
        # Suggested-handle alignment warnings only enter top-level warnings in gyrus mode.
        manual_pose = {"trajectory": True, "angle_mode": "manual", "scalp_ras": [0., 0., 45.],
                       "alignment_warnings": ["The suggested handle points anteriorly. Review face and coil access."]}
        self.assertEqual(bp.geometry_warnings(manual_pose), [])
        self.assertEqual(bp.geometry_warnings(dict(manual_pose, angle_mode="gyrus")),
                         manual_pose["alignment_warnings"])

    def test_unusable_ray_solutions_fall_back(self):
        inward = skin_strip((-8, 45), (8, 45))
        inward.faces = inward.faces[:, ::-1]
        grazing = skin_strip((-12, 45), (-1, 43), (1, 47), (12, 45))
        ridge = skin_strip((-6, 40), (-3, 41), (-2, 45), (2, 45), (3, 41), (6, 40))
        for mesh, reason in ((inward, "No outward Skin intersection"),
                             (grazing, "grazes"), (ridge, "nearest Skin distance")):
            with self.subTest(reason=reason):
                pose = bp.optimize_trajectory(self.with_skin(mesh), self.pick["ras"], normal=[0., 0., 1.])
                self.assertEqual(pose["contact_status"], "fallback")
                self.assertIsNone(pose["scalp_ras"])
                self.assertIsNone(pose["tilt_deg"])
                self.assertIn(reason, " ".join(pose["contact_warnings"]))
        # A genuinely discontinuous normal jump exceeding 0.05° still falls back cleanly.
        flat = skin_strip((-8, 45), (8, 45))
        p = np.array(self.pick["ras"])

        def oscillating_normal(mesh, contact, n0):
            if abs(contact[0]) > 1.:
                return np.array([0., 0., 1.])
            theta = np.deg2rad(.2 if contact[0] <= 0. else -.2)
            return np.array([np.sin(theta), 0., np.cos(theta)])

        with patch.object(geom, "_skin_normal", side_effect=oscillating_normal):
            pose = bp.optimize_trajectory(self.with_skin(flat), p, normal=[0., 0., 1.])
        self.assertEqual(pose["contact_status"], "fallback")
        self.assertIn("did not converge", " ".join(pose["contact_warnings"]))
        self.assertIsNone(pose["scalp_ras"])
        self.assertIsNone(pose["tilt_deg"])

    def test_best_evaluated_ray_keeps_its_own_hit_when_iteration_cycles(self):
        study = self.with_skin(skin_strip((-8, 45), (8, 45)))
        p = np.array(self.pick["ras"])

        def direction(angle):
            theta = np.deg2rad(angle)
            return np.array([np.sin(theta), 0., np.cos(theta)])

        # Model a hard patch cutoff. The 0.03° ray has a 0.01° residual
        # before updates alternate between 0.02° and 0.6° indefinitely.
        def patch_normal(mesh, contact, n0):
            if abs(contact[0]) > 1.:  # initial vertex
                return direction(0.)
            angle = np.degrees(np.arctan2(contact[0], contact[2] - p[2]))
            if angle < .01:
                return direction(.03)
            return direction(.6 if angle < .025 else .02)

        with patch.object(geom, "_skin_normal", side_effect=patch_normal):
            pose = bp.optimize_trajectory(study, p, normal=direction(0.))
        self.assertEqual(pose["contact_status"], "ok")
        self.assertAlmostEqual(pose["tilt_deg"], .01, places=7)
        z = direction(.03)
        np.testing.assert_allclose(pose["axes"][2], z, atol=1e-12)
        self.assertAlmostEqual(pose["depth_mm"], 9. / z[2])
        np.testing.assert_allclose(pose["scalp_ras"], p + 9. * z / z[2], atol=1e-12)

    def test_patch_cutoff_cycles_straddle_tilt_limit(self):
        p, z = np.array(self.pick["ras"]), np.array([0., 0., 1.])
        flat = skin_strip((-8, 45), (8, 45))

        def direction(angle):
            theta = np.deg2rad(angle)
            return np.array([np.sin(theta), 0., np.cos(theta)])

        for tilt in (.049999, .050001):
            with self.subTest(tilt=tilt):
                # Alternating step with minimum achievable residual equal to `tilt`.
                def step_normal(mesh, contact, n0):
                    if abs(contact[0]) > 1.:
                        return direction(0.)
                    return direction(tilt if contact[0] <= 0. else -tilt)

                with patch.object(geom, "_skin_normal", side_effect=step_normal):
                    pose = bp.optimize_trajectory(self.with_skin(flat), p, normal=z)
                if tilt <= .05:
                    self.assertEqual(pose["contact_status"], "ok")
                    self.assertAlmostEqual(pose["tilt_deg"], tilt, places=8)
                else:
                    self.assertEqual(pose["contact_status"], "fallback")
                    self.assertIn("did not converge", " ".join(pose["contact_warnings"]))
                    self.assertIsNone(pose["scalp_ras"])

    def test_steep_angle_warning_and_rejection(self):
        study = self.with_skin(skin_strip((-8, 45), (8, 45)))
        for degrees in (29.999, 30.001, 39.999, 40.001):
            theta = np.deg2rad(degrees)
            pose = bp.optimize_trajectory(study, self.pick["ras"], normal=[np.sin(theta), 0., np.cos(theta)])
            self.assertEqual(pose["contact_status"], "fallback" if degrees > 40. else "ok")
            warnings = " ".join(pose["contact_warnings"])
            self.assertEqual("Steep scalp angle" in warnings, 30. < degrees <= 40.)
            self.assertEqual("40°" in warnings, degrees > 40.)

    def test_neighbor_warning_checks_both_signed_handle_and_z(self):
        axes = geom.axes_from_normal([0., 0., 1.])
        center = {"axes": axes.tolist(), "contact_warnings": [], "contact_status": "ok"}
        # A pure handle reversal keeps Z fixed. A swing about the handle
        # keeps -Y fixed. Each must trigger independently, even next to (0,0).
        for spacing, twist, tilt, warn in ((6., 180., 0., True), (10., 0., 25.1, True),
                                           (6., 25.1, 0., True), (10., 0., 24.9, False),
                                           (6., 24.9, 0., False), (12., 180., 0., True),
                                           (15., 0., 26.0, True), (20., 30.0, 0., True),
                                           (15., 0., 24.0, False)):
            with self.subTest(spacing=spacing, twist=twist, tilt=tilt):
                theta = np.deg2rad(tilt)
                frame = geom.axes_from_normal([0., np.sin(theta), np.cos(theta)], twist)

                neighbors = [{"axes": frame.tolist(), "contact_warnings": [], "contact_status": "ok"} for _ in range(8)]
                with patch.object(geom, "optimize_trajectory", side_effect=neighbors):
                    nodes = geom.curved_grid_nodes(self.study, self.pick["ras"], axes, 3, spacing,
                                                   curved=False, center=center)
                self.assertEqual(center["contact_warnings"], [])
                warnings = [w for n in nodes for w in n["contact_warnings"]]
                self.assertEqual(len(warnings), 4 if warn else 0)
                for w in warnings:
                    self.assertIn("25°", w)
                    self.assertIn("(0, 0)", w)
                    self.assertIn(f"Z {tilt:.1f}°, handle {twist:.1f}°", w)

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
            self.assertEqual((row["angle_mode"], row["alignment_status"]), ("manual", "unavailable"))
            for key in ("gyrus_angle", "gyrus_coherence", "gyrus_trace", "gyrus_sign_score", "alignment_vertex"):
                self.assertEqual(row[key], "")
        self.assertIn("Brainsight 2.5", (self.folder / "READ-ME.txt").read_text())
        self.assertIn("plan.json", (self.folder / "READ-ME.txt").read_text())

    def test_plan_rejects_bad_poses_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            (folder / self.raw["anatomy"]).hardlink_to(self.folder / self.raw["anatomy"])
            anatomy = self.raw["anatomy"]
            baseline = {**self.raw, "overlays": [], "images": {anatomy: self.raw["images"][anatomy]}}
            (folder / "plan.json").write_text(json.dumps(baseline))
            bs._load_plan(folder)
            for reason, change in (
                ("Invalid axes", lambda t, g: t.pop("axes")),
                ("Invalid annotation type", lambda t, g: t.update(annotation_type="unknown")),
                ("Inconsistent scalp contact", lambda t, g: t.update(depth_mm=1.)),
                ("Non-planar position", lambda t, g: g.update(curved=False)),
                ("complete odd grid", lambda t, g: g["nodes"].pop()),
                ("duplicate grid node index", lambda t, g: g["nodes"][0].update(i=0)),
                ("outside the anatomical volume",
                 lambda t, g: g["nodes"][0].update(ras=[500, 0, 0], scalp_ras=None, trajectory_method=None)),
                ("right-handed", lambda t, g: g["nodes"][0]["axes"].reverse()),
                ("Grid centre node mismatch",
                 lambda t, g: g["nodes"][12].update(axes=np.eye(3).tolist(), scalp_ras=None, trajectory_method=None)),
            ):
                raw = deepcopy(baseline)
                change(raw["targets"][0], raw["grids"][0])
                (folder / "plan.json").write_text(json.dumps(raw))
                with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                    bs._load_plan(folder)

    def check_geometry(self, path, plan):
        with closing(bs._open_readonly(path)) as db:
            anatomical, = db.execute("SELECT p.* FROM ZDATASET d JOIN ZACTORPROPERTY p "
                                     "ON d.ZDEFAULTPROPERTY=p.Z_PK WHERE d.ZTYPE=0")
            self.assertEqual((anatomical["ZTRANSPARENTBELOWMIN"], anatomical["ZTRANSPARENTABOVEMAX"]), (1, 1))
            worlds = db.execute("SELECT ZTYPE FROM ZWORLDTRANSFORM")
            self.assertEqual([row[0] for row in worlds], [1] * 3)
            point, parent = db.execute("SELECT * FROM ZTARGETNODE WHERE ZTYPE IN (1,2) ORDER BY ZTYPE")
            for row in (point, parent):
                self.assertEqual((row["ZANNOTATIONTYPE"], row["ZTRAJECTORYSHAPE"]), (1, 2))
                matrix = plan.world @ bs._read_transform(row["ZPOSITION"])
                np.testing.assert_allclose(matrix[:3, :3], np.array(self.pick["axes"]).T, atol=1e-12, rtol=0)
                np.testing.assert_allclose(matrix[:3, 3], self.pick["ras"], atol=1e-12, rtol=0)
            self.assertEqual((parent["ZNODETWIST"], parent["ZCURVATURE"]), (0., 0.))
            self.assertEqual(parent["ZNAMINGSCHEME"], 0)
            centre = bs._read_transform(parent["ZPOSITION"])
            rows = db.execute("SELECT * FROM ZTARGETNODE WHERE ZTYPE=4 ORDER BY ZINDEXY,ZINDEXX")
            for row, node in zip(rows, self.pick["grid_points"], strict=True):
                self.assertEqual(row["ZNAME"], f"{parent['ZNAME']} ({node['i'] + 3},{node['j'] + 3})")
                flat = bs._read_transform(row["ZPOSITION"])
                np.testing.assert_array_equal(flat, bs._translation([6*node["i"], 6*node["j"], 0.]))
                real = centre @ bs._read_transform(row["ZTRANSFORM"]) @ flat
                expected = bs._translation(node["ras"])
                expected[:3, :3] = np.array(node["axes"]).T
                np.testing.assert_allclose(real, np.linalg.inv(plan.world) @ expected, atol=1e-12, rtol=0)
                np.testing.assert_allclose(plan.world @ real, expected, atol=1e-12, rtol=0)

    def test_template_free_sqlite_round_trip_and_tampering(self):
        plan = bs._load_plan(self.folder)
        path = self.root / "fixture.sqlite"
        bookmarks = write_fixture(path, plan)
        self.assertEqual(check_fixture(path, plan, bookmarks)["grid_nodes"], 25)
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
                    check_fixture(path, plan, bookmarks)
                db.execute(f"UPDATE ZTARGETNODE SET {field}=? WHERE Z_PK=?", (old, pk))

    def test_mixed_modes_share_one_store(self):
        targets = [dict(self.target, size=3, curved=curved, trajectory=trajectory)
                   for curved, trajectory in ((False, False), (True, False), (False, True))]
        targets.append(dict(self.target, size=1))
        folder = self.root / "mixed"
        self.worker.run("export", dict(self.common, out=str(folder), images_only=True,
                                       request={"targets": targets}))
        plan = bs._load_plan(folder)
        path = folder / "mixed.sqlite"
        bookmarks = write_fixture(path, plan)
        self.assertEqual(check_fixture(path, plan, bookmarks)["grid_nodes"], 27)
        with closing(bs._open_readonly(path)) as db:
            for kind, expected in ((1, [0, 0, 1, 1]), (2, [0, 0, 1])):
                rows = db.execute("SELECT ZANNOTATIONTYPE,ZTRAJECTORYSHAPE FROM ZTARGETNODE "
                                  "WHERE ZTYPE=? ORDER BY Z_PK", (kind,))
                self.assertEqual([tuple(r) for r in rows], [(v, 2*v) for v in expected])
            for row in db.execute("SELECT * FROM ZTARGETNODE WHERE ZTYPE=4"):
                self.assertIsNone(row["ZANNOTATIONTYPE"])
                if row["ZNAME"].startswith("GRID_01_"):
                    np.testing.assert_array_equal(bs._read_transform(row["ZTRANSFORM"]), np.eye(4))

    @unittest.skipUnless(sys.platform == "darwin" and bs.TEMPLATE.is_file() and shutil.which("swift"),
                         "requires the local Brainsight v20 template and Swift")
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

    def test_c2_patch_continuity_damped_fallback_and_shared_edge_cosine(self):
        # 1) Smooth C^2 compactly supported weight vanishes at r=28 mm with zero jump.
        r = np.array([0., 18., 24., 27.99, 28., 29.])
        w = geom._patch_weights(r**2)
        self.assertAlmostEqual(float(w[0]), 1.0, places=12)
        self.assertAlmostEqual(float(w[1]), float(np.exp(-0.5)), places=12)
        self.assertLess(float(w[3]), 1e-8)
        self.assertEqual(float(w[4]), 0.0)
        self.assertEqual(float(w[5]), 0.0)
        # Former boundary-cycling lip at r=27.978 mm now converges cleanly without jumping.
        lip_mesh = skin_strip((-8, 45), (8, 45), (27.96, 45), (27.97, 48), (28.2, 51))
        p, z = np.array(self.pick["ras"]), np.array([0., 0., 1.])
        n_in = geom._skin_normal(lip_mesh, np.array([0., 0., 45.]), z)
        n_out = geom._skin_normal(lip_mesh, np.array([-0.05, 0., 45.]), z)
        self.assertLess(geom._angle_deg(n_in, n_out), 1e-4)
        pose = bp.optimize_trajectory(self.with_skin(lip_mesh), p, normal=z)
        self.assertEqual(pose["contact_status"], "ok")
        self.assertLessEqual(pose["tilt_deg"], .05)

        # 2) Damped Picard fallback converges when undamped Picard diverges/oscillates (|f'| = 1.2 > 1).
        flat = skin_strip((-8, 45), (8, 45))

        def steep_curvature_normal(mesh, contact, n0):
            if abs(contact[0]) > 4.:
                theta = np.deg2rad(1.0)
                return np.array([np.sin(theta), 0., np.cos(theta)])
            angle = np.degrees(np.arctan2(contact[0], contact[2] - p[2]))
            # Fixed point at 0 deg; undamped z_{k+1} = -1.2 * z_k diverges, damped = -0.1 * z_k converges.
            target_angle = np.clip(-1.2 * angle, -25., 25.)
            theta = np.deg2rad(target_angle)
            return np.array([np.sin(theta), 0., np.cos(theta)])

        with patch.object(geom, "_skin_normal", side_effect=steep_curvature_normal):
            damped_pose = bp.optimize_trajectory(self.with_skin(flat), p, normal=z)
        self.assertEqual(damped_pose["contact_status"], "ok")
        self.assertLessEqual(damped_pose["tilt_deg"], .005)
        np.testing.assert_allclose(damped_pose["axes"][2], z, atol=1e-4)

        # 3) _ray_hits keeps the maximum outward cosine among shared-edge tie hits.
        verts = np.array([
            [0., -1., 45.], [0., 1., 45.],     # shared edge right on ray x=0, y=0
            [1., 0., 48.],                     # steep face (cosine ~ 0.316)
            [-2., 0., 45.],                    # flat face (cosine = 1.0)
        ], dtype=float)
        faces = np.array([[0, 2, 1], [0, 1, 3]], dtype=np.int32)
        normals = np.tile([0., 0., 1.], (4, 1))
        tie_mesh = Skin(verts, normals, faces)
        hits = geom._ray_hits(tie_mesh, p, z)
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0][0], 9.0, places=6)
        self.assertAlmostEqual(hits[0][1], 1.0, places=6)

        # 4) CorticalEnvelope SDF is continuous (unit slope, no 1 mm jump) across the 38 mm sphere boundary.
        env = self.study.cortical_envelope
        radii = np.arange(34.0, 42.5, 0.5)
        pts = np.column_stack([np.zeros_like(radii), np.zeros_like(radii), radii])
        sdf = env.distance(pts)
        diffs = np.diff(sdf)
        # Every 0.5 mm radial step changes SDF by ~0.5 mm (never jumping by ~1.5-2.0 mm).
        self.assertTrue(np.all((diffs > 0.42) & (diffs < 0.58)), f"Discontinuous SDF steps: {diffs}")
        self.assertLess(abs(float(env.distance([[0., 0., 38.]])[0])), 0.5)


if __name__ == "__main__":
    unittest.main()
