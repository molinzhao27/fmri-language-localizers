"""Map, coordinate, source and publication regressions on generated data only."""
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
import csv
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import nibabel as nib
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

import brainsight_cortex as cortex
import brainsight_pack as pack
import brainsight_phantom as phantom
import brainsight_plan as plan
import brainsight_sources as sources
import brainsight_surface as bridge
import brainsight_trajectory as trajectory
import brainsight_v20 as v20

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


def ribbon(profile, width=11):
    """Triangulate a folded (A, S) profile along scanner R, at 1 mm intervals."""
    verts = np.array([(i - width // 2, a, s) for a, s in profile for i in range(width)], float)
    faces = np.array([tri for k in range(len(verts) - width) if k % width < width - 1
                      for tri in ((k, k + 1, k + 1 + width), (k, k + 1 + width, k + width))])
    return verts, faces


class GyrusAlignment(unittest.TestCase):
    """Exercise measured normals and metric graph distances on small analytic meshes."""

    def mesh(self, points, faces, *, pial=None, measured=True):
        pial = points if pial is None else pial
        normals, _ = cortex._compute_vertex_normals(pial, faces)
        return cortex.Hemisphere(pial, normals, faces, points, np.full(len(points), 1024),
                                 cKDTree(points), (), True, measured, 1.,
                                 mid_method="midthickness" if measured else None)

    def fit(self, mesh, vertex=0, *, p=None, h="L", z=(0., 0., 1.), right=(1., 0., 0.)):
        # Supply a known Z via the brain-normal fallback to isolate the handle
        # fit, including the actual conversion from a rejected fit to 0°.
        frame = None if right is None else SimpleNamespace(x=np.array(right))
        head = SimpleNamespace(frame=frame, envelope=SimpleNamespace(full=False))
        study = SimpleNamespace(head=head, hemispheres={h: mesh}, voxel=lambda _: (0, 0, 0))
        if p is None:
            p = mesh.mid[vertex]
        site = {"hemisphere": h, "surface_vertex": vertex, "vertex": vertex}
        return trajectory.optimize_trajectory(study, p, normal=z, angle_mode="gyrus", site=site)

    def assert_fallback(self, pose, reason, status="low_coherence"):
        self.assertEqual(pose["alignment_status"], status)
        self.assertIsNone(pose["gyrus_angle"])
        self.assertIsNone(pose["gyrus_sign_score"])
        self.assertEqual(pose["coil_angle"], 0.)
        np.testing.assert_allclose(pose["axes"], trajectory.axes_from_normal(pose["axes"][2]), atol=1e-12)
        warnings = " ".join(pose["alignment_warnings"])
        self.assertIn(reason, warnings)
        self.assertIn("0° fallback", warnings)

    def test_opposed_walls_reinforce_at_crown_and_wall_without_sulc(self):
        profile = [(-1., s) for s in range(-5, 1)] + [(0., 0.)] + [(1., s) for s in range(0, -6, -1)]
        points, faces = ribbon(profile)
        # Deliberately rotate the pial fold 90°. Its normals and shading must
        # not override the measured midthickness wall direction.
        pial = points[:, [1, 0, 2]] * [-1., 1., 1.]
        mesh = self.mesh(points, faces, pial=pial)
        self.assertIsNone(mesh.sulc)
        crown, wall, opposite = 6 * 11 + 5, 2 * 11 + 5, 10 * 11 + 5
        for vertex in (crown, wall, opposite):
            pose = self.fit(mesh, vertex)
            self.assertEqual((pose["alignment_status"], pose["alignment_method"], pose["alignment_source"]),
                             ("ok", "mid_normal_tensor_v1", "midthickness"))
            self.assertAlmostEqual(pose["gyrus_coherence"], 1.)
            self.assertGreater(pose["gyrus_trace"], .5)
            self.assertAlmostEqual(pose["coil_angle"], 90.)
            np.testing.assert_allclose(-np.asarray(pose["axes"][1]), [0., -1., 0.], atol=1e-12)
            self.assertAlmostEqual(pose["gyrus_sign_score"], 1. / np.hypot(1., .25))
        tree, normals, area, graph = cortex._alignment_geometry(mesh)
        self.assertIs(tree, mesh.tree)
        np.testing.assert_array_equal(normals[wall], -normals[opposite])
        np.testing.assert_array_equal(normals[crown], [0., 0., 1.])
        self.assertAlmostEqual(area.sum(), 120.)  # 10 mm across and 12 mm along the fold
        self.assertAlmostEqual(graph[wall, wall + 12], np.sqrt(2.))
        self.assertAlmostEqual(graph[wall + 12, wall], np.sqrt(2.))
        mesh.sulc = np.linspace(0., 1., len(points))
        self.assertEqual(self.fit(mesh, opposite), pose)

    def test_isotropic_and_weakly_anisotropic_patches(self):
        # Vertex 0 is a fivefold symmetry axis. Stretching one tangent
        # gradually separates the eigenvalues through the 0.30 threshold.
        unit, faces = cortex._icosphere(2)
        x, _, z = trajectory.axes_from_normal(unit[0])
        for stretch in (1., 1.4, 1.5):
            with self.subTest(stretch=stretch):
                points = 2. * (unit + (stretch - 1.) * np.outer(unit @ x, x))
                pose = self.fit(self.mesh(points, faces), z=z)
                self.assertGreater(pose["gyrus_trace"], .5)
                if stretch == 1.5:
                    self.assertGreater(pose["gyrus_coherence"], .30)
                    self.assertEqual(pose["alignment_status"], "ok")
                else:
                    self.assertLess(pose["gyrus_coherence"], .30)
                    if stretch == 1.:
                        self.assertAlmostEqual(pose["gyrus_coherence"], 0., places=7)
                    else:
                        self.assertGreater(pose["gyrus_coherence"], .25)
                    self.assert_fallback(pose, "coherence")

    def test_weak_projected_normals_and_too_few_samples(self):
        for energy in (0., .049, .051):
            slope = np.sqrt(energy / (1. - energy))
            mesh = self.mesh(*ribbon([(y, slope * y) for y in range(7)]))
            pose = self.fit(mesh)
            # Normalizing tangent projections would turn this tiny signal
            # into a spurious high-energy, perfectly coherent result.
            self.assertAlmostEqual(pose["gyrus_trace"], energy)
            self.assertAlmostEqual(pose["gyrus_coherence"], 1. if slope else 0.)
            if energy < .05:
                self.assert_fallback(pose, "energy")
            else:
                self.assertEqual(pose["alignment_status"], "ok")
        # Twelve vertices, but the unequal incident areas reduce the effective
        # count below ten. Merely counting the vertices would accept the fit.
        tiny = self.mesh(*ribbon([(0., s) for s in range(3)], width=4))
        pose = self.fit(tiny)
        self.assertAlmostEqual(pose["gyrus_trace"], 1.)
        self.assert_fallback(pose, "10 effective")

    def test_disconnected_bank_and_geodesically_distant_fold_are_excluded(self):
        # Turn back after 6 mm. The end of this strip comes within 3 mm
        # of the anchor, but reaching it along the strip takes 13 mm.
        profile = [(0, s) for s in range(7)] + [(1, 6)] + [(2, s) for s in range(6, 0, -1)]
        points, faces = ribbon(profile)
        reference = self.fit(self.mesh(points, faces), 5)
        self.assertEqual(reference["alignment_status"], "ok")
        extended, triangles = ribbon(profile + [(y, 1) for y in range(3, 9)])
        self.assertEqual(self.fit(self.mesh(extended, triangles), 5), reference)
        bank, other = ribbon([(0, s) for s in range(-5, 6)])
        bank = bank[:, [1, 0, 2]] + [.25, .25, .25]
        joined = self.mesh(np.vstack((points, bank)), np.vstack((faces, other + len(points))))
        self.assertEqual(self.fit(joined, 5), reference)
        # A medial-wall cut must also break an otherwise connected path.
        joined.cortex_mask = np.ones(len(joined.mid), bool)
        joined.cortex_mask[4 * 11:5 * 11] = False
        restricted = self.fit(joined, 5)
        self.assertAlmostEqual(restricted["gyrus_trace"], 1.)
        self.assertLess(reference["gyrus_trace"], restricted["gyrus_trace"])

    def test_tensor_uses_incident_area_and_gaussian_geodesic_weights(self):
        # Unfold a right-angled 1 mm strip. From its first corner the exact
        # shortest path uses as many diagonals as possible, then unit edges.
        profile = [(0, s) for s in range(7)] + [(y, 6) for y in range(1, 9)]
        width = 7
        points, faces = ribbon(profile, width)
        pose = self.fit(self.mesh(points, faces))
        row, col = np.divmod(np.arange(len(points)), width)
        distance = np.sqrt(2.) * np.minimum(row, col) + np.abs(row - col)
        # All triangles have area 1/2. Count vertical and horizontal faces
        # independently to obtain the exact normal at the 90° bend.
        vertical = row[faces].max(axis=1) <= 6
        wall = np.bincount(faces[vertical].ravel(), minlength=len(points)).astype(float)
        roof = np.bincount(faces[~vertical].ravel(), minlength=len(points)).astype(float)
        energy = wall**2 / (wall**2 + roof**2)
        area = (wall + roof) / 6.
        weights = area * np.exp(-.5 * (distance / 5.)**2) * (distance <= 10.)
        self.assertAlmostEqual(pose["gyrus_trace"], np.average(energy, weights=weights), places=7)
        self.assertAlmostEqual(pose["gyrus_coherence"], 1.)

    def test_explicit_zero_beats_nearest_vertex_and_respects_mask_and_distance(self):
        mesh = self.mesh(*ribbon([(0, s) for s in range(7)]))
        # Vertex 1 is exactly at the snapped target but vertex 0 was clicked.
        pose = self.fit(mesh, 0, p=mesh.mid[1])
        self.assertEqual((pose["alignment_vertex"], pose["alignment_status"]), (0, "ok"))
        self.assertEqual(self.fit(mesh, 0, p=mesh.mid[3])["alignment_status"], "ok")
        self.assert_fallback(self.fit(mesh, 0, p=mesh.mid[4]), "3 mm", "unavailable")
        mesh.cortex_mask = np.arange(len(mesh.mid)) != 0
        self.assert_fallback(self.fit(mesh, 0), "cortical vertex", "unavailable")
        with self.assertRaisesRegex(ValueError, "Invalid L surface vertex"):
            self.fit(mesh, len(mesh.mid), p=mesh.mid[0])

    def test_pial_only_never_uses_synthetic_mid(self):
        pial, faces = ribbon([(0, s) for s in range(7)])
        mesh = self.mesh(pial + [0., 0., 20.], faces, pial=pial, measured=False)
        pose = self.fit(mesh, None, p=pial[0])
        self.assertEqual((pose["alignment_source"], pose["alignment_method"], pose["alignment_vertex"]),
                         ("pial", "pial_normal_tensor_v1", 0))
        self.assertEqual(pose["alignment_status"], "ok")
        self.assertAlmostEqual(pose["coil_angle"], 90.)
        mesh.native = False
        self.assert_fallback(self.fit(mesh, None, p=pial[0]), "No native L", "unavailable")

    def test_handle_preference_sign_ambiguity_and_anterior_access(self):
        points, faces = ribbon([(0, s) for s in range(7)])
        for slope, status in ((0., "ok"), (.145, "ok"), (.147, "ambiguous_sign"), (.24, "ambiguous_sign")):
            # Normal line H = ±(1, slope, 0). For a right-sided target,
            # H·pref is proportional to .25 - slope even when H is anterior.
            wall = np.column_stack((-slope * points[:, 0], points[:, 0], points[:, 2]))
            mesh = self.mesh(wall, faces)
            pose = self.fit(mesh, h="R")
            handle = -np.asarray(pose["axes"][1])
            expected = np.array([1., slope, 0.]) / np.hypot(1., slope)
            np.testing.assert_allclose(handle, expected, atol=1e-7)
            self.assertAlmostEqual(pose["gyrus_sign_score"], (.25 - slope) / np.hypot(1., .25)
                                   / np.hypot(1., slope), places=6)
            self.assertEqual(pose["alignment_status"], status)
            self.assertEqual(pose["coil_angle"], pose["gyrus_angle"])
            warnings = " ".join(pose["alignment_warnings"])
            self.assertEqual("ambiguous" in warnings, status == "ambiguous_sign")
            self.assertIn("anterior", warnings)
            left = self.fit(mesh, h="L")
            np.testing.assert_allclose(left["axes"][1], handle, atol=1e-7)
        # A fitted, yawed symmetry frame changes the preferred sign for L.
        rotated = self.fit(mesh, right=(.8, .6, 0.))
        np.testing.assert_allclose(-np.asarray(rotated["axes"][1]), handle, atol=1e-7)
        scanner = self.fit(mesh, right=None)
        self.assertIn("scanner RAS", " ".join(scanner["alignment_warnings"]))
        self.assertEqual(scanner["axes"], left["axes"])

    def test_zero_projected_preference_breaks_polarity_ties_deterministically(self):
        z = np.array([.25, -1., -.25])
        z /= np.linalg.norm(z)
        line = np.array([1., .25, 0.]) / np.hypot(1., .25)
        study = SimpleNamespace(head=SimpleNamespace(frame=SimpleNamespace(x=np.array([1., 0., 0.]))))
        for direction in (line, -line):
            warnings = []
            handle, score = cortex._handle_polarity(study, "R", z, direction, warnings)
            np.testing.assert_array_equal(handle, line)
            self.assertEqual(score, 0.)
            self.assertIn("ambiguous", " ".join(warnings))

    def test_handle_polarity_posterior_temporo_occipital_stability(self):
        # Sweep z smoothly across the posterior temporo-occipital singularity pref || z
        # on both hemispheres. Handle direction must never flip 180° inside the cone.
        study = SimpleNamespace(head=SimpleNamespace(frame=SimpleNamespace(x=np.array([1., 0., 0.]))))
        for h, side in (("L", -1.), ("R", 1.)):
            z0 = np.array([.25 * side, -1., -.25])
            z0 /= np.linalg.norm(z0)
            handles = []
            for dr in (-0.06, -0.02, 0.0, 0.02, 0.06):
                for ds in (-0.06, 0.0, 0.06):
                    z = z0 + np.array([dr, 0., ds])
                    z /= np.linalg.norm(z)
                    # Tangent handle with an inferior component (orthogonal to z).
                    raw = np.array([0., 0., -1.]) - ((-1. * z[2]) * z)
                    raw /= np.linalg.norm(raw)
                    warnings = []
                    # Supply alternating initial signs to confirm determinism too.
                    seed = raw if (len(handles) % 2 == 0) else -raw
                    resolved, score = cortex._handle_polarity(study, h, z, seed, warnings)
                    self.assertLess(score, .10)
                    self.assertIn("ambiguous", " ".join(warnings))
                    handles.append(resolved)
            for other in handles[1:]:
                self.assertGreater(float(handles[0] @ other), 0.95, "180° flip across singularity")

    def test_exact_signed_volume_normals_on_nonconvex_shell(self):
        # Build a closed thick C-shaped bowl whose vertex centroid lies OUTSIDE the shell
        # so the centroid-dot heuristic gives a negative mean even for outward normals.
        # Parametric thick spherical cap: polar angle phi in [0, 0.65*pi], outer R=20, inner R=17.
        n_phi, n_th = 16, 24
        phis = np.linspace(0., 0.72 * np.pi, n_phi)
        ths = np.linspace(0., 2. * np.pi, n_th, endpoint=False)
        verts, faces = [], []

        def add_ring(r, phi):
            start = len(verts)
            for th in ths:
                verts.append([r * np.sin(phi) * np.cos(th), r * np.sin(phi) * np.sin(th), r * np.cos(phi)])
            return start

        # North pole outer (0) and inner (1)
        verts.append([0., 0., 20.])
        verts.append([0., 0., 17.])
        outer_rings = [add_ring(20., p) for p in phis[1:]]
        inner_rings = [add_ring(17., p) for p in phis[1:]]
        # Outer cap from north pole
        for j in range(n_th):
            jn = (j + 1) % n_th
            faces.append([0, outer_rings[0] + j, outer_rings[0] + jn])
        for r0, r1 in zip(outer_rings[:-1], outer_rings[1:]):
            for j in range(n_th):
                jn = (j + 1) % n_th
                faces.append([r0 + j, r1 + j, r1 + jn])
                faces.append([r0 + j, r1 + jn, r0 + jn])
        # Rim connecting outer bottom ring to inner bottom ring
        ob, ib = outer_rings[-1], inner_rings[-1]
        for j in range(n_th):
            jn = (j + 1) % n_th
            faces.append([ob + j, ib + j, ib + jn])
            faces.append([ob + j, ib + jn, ob + jn])
        # Inner surface (reversed winding relative to outer)
        for r0, r1 in zip(inner_rings[:-1], inner_rings[1:]):
            for j in range(n_th):
                jn = (j + 1) % n_th
                faces.append([r0 + j, r1 + jn, r1 + j])
                faces.append([r0 + j, r0 + jn, r1 + jn])
        for j in range(n_th):
            jn = (j + 1) % n_th
            faces.append([1, inner_rings[0] + jn, inner_rings[0] + j])

        verts = np.asarray(verts, dtype=np.float64)
        # Shift inner-wall density / elongate rim lip inward so centroid dot is negative on outward normals.
        outward_faces = np.asarray(faces, dtype=np.int32)
        fn = np.cross(verts[outward_faces[:, 1]] - verts[outward_faces[:, 0]],
                      verts[outward_faces[:, 2]] - verts[outward_faces[:, 0]])
        center = verts.mean(axis=0)
        if np.einsum("ij,ij->i", verts[outward_faces[:, 0]] - center, fn).sum() < 0.:
            outward_faces = outward_faces[:, [0, 2, 1]]
        # Verify exact signed volume is positive for outward_faces.
        normals_out, faces_out = cortex._compute_vertex_normals(verts, outward_faces)
        np.testing.assert_array_equal(faces_out, outward_faces)
        # Reversing winding must flip back to positive signed volume.
        inward_faces = outward_faces[:, [0, 2, 1]]
        normals_fixed, faces_fixed = cortex._compute_vertex_normals(verts, inward_faces)
        np.testing.assert_array_equal(faces_fixed, outward_faces)
        np.testing.assert_allclose(normals_fixed, normals_out, atol=1e-6)
        # Also verify a heavily indented non-convex box where centroid dot heuristic fails.
        # Construct a closed flat-bottomed concave U-prism where >55% of vertices face inward toward centroid.
        u_outer = np.array([[0, 0], [10, 0], [10, 10], [8, 10], [8, 2], [2, 2], [2, 10], [0, 10]], float)
        # Subdivide the concave inner well heavily so most vertices sit inside the concave pocket.
        inner_wall = np.vstack([
            np.column_stack([np.full(20, 8.), np.linspace(10., 2., 20, endpoint=False)]),
            np.column_stack([np.linspace(8., 2., 20, endpoint=False), np.full(20, 2.)]),
            np.column_stack([np.full(20, 2.), np.linspace(2., 10., 20, endpoint=False)]),
        ])
        poly = np.vstack([[[0., 10.], [0., 0.], [10., 0.], [10., 10.]], inner_wall])
        m = len(poly)
        pv = np.vstack([np.column_stack([poly, np.zeros(m)]), np.column_stack([poly, np.full(m, 4.)])])
        pf = []
        # Side walls
        for k in range(m):
            kn = (k + 1) % m
            pf.append([k, kn, m + kn])
            pf.append([k, m + kn, m + k])
        # Ear-clipping triangulation of the non-convex U polygon via fan from interior point? No, decompose U into 3 rectangles!
        # Better: triangulate using explicit non-overlapping triangles on the U boundary:
        # Bottom strip y in [0,2], left arm x in [0,2], right arm x in [8,10].
        # Indices: 0=(0,10), 1=(0,0), 2=(10,0), 3=(10,10), 4..23=right inner (8,10..2), 24..43=bottom inner (8..2,2), 44..63=left inner (2,2..10).
        for top, flip in ((0, True), (m, False)):
            # Right arm: vertices 3=(10,10), 2=(10,0), 4..24 (24 is (8,2))
            for k in range(4, 24):
                tri = [top + 3, top + k + 1, top + k] if flip else [top + 3, top + k, top + k + 1]
                pf.append(tri)
            tri = [top + 3, top + 2, top + 24] if flip else [top + 3, top + 24, top + 2]
            pf.append(tri)
            # Bottom bar: 2=(10,0), 1=(0,0), 24..44 (44 is (2,2))
            for k in range(24, 44):
                tri = [top + 2, top + k + 1, top + k] if flip else [top + 2, top + k, top + k + 1]
                pf.append(tri)
            tri = [top + 2, top + 1, top + 44] if flip else [top + 2, top + 44, top + 1]
            pf.append(tri)
            # Left arm: 1=(0,0), 0=(0,10), 44..63 -> 0
            for k in range(44, 63):
                tri = [top + 1, top + k + 1, top + k] if flip else [top + 1, top + k, top + k + 1]
                pf.append(tri)
            tri = [top + 1, top + 0, top + 63] if flip else [top + 1, top + 63, top + 0]
            pf.append(tri)
        pf = np.asarray(pf, dtype=np.int32)
        pfn = np.cross(pv[pf[:, 1]] - pv[pf[:, 0]], pv[pf[:, 2]] - pv[pf[:, 0]])
        pc = pv.mean(axis=0)
        if np.einsum("ij,ij->i", pv[pf[:, 0]] - pc, pfn).sum() < 0.:
            pf = pf[:, [0, 2, 1]]
        vn_true, _ = cortex._area_weighted_normals(pv, pf)
        # Confirm centroid-dot heuristic WOULD FAIL here (negative mean despite outward winding!).
        self.assertLess(float(np.mean(np.sum((pv - pc) * vn_true, axis=1))), 0.0)
        # Exact signed-volume check MUST preserve outward winding and fix inward winding.
        vn_out, f_out = cortex._compute_vertex_normals(pv, pf)
        np.testing.assert_array_equal(f_out, pf)
        vn_fix, f_fix = cortex._compute_vertex_normals(pv, pf[:, [0, 2, 1]])
        np.testing.assert_array_equal(f_fix, pf)
        np.testing.assert_allclose(vn_fix, vn_out, atol=1e-6)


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

    def test_fc_peak_clicked_vertex_grid_projection_and_v20(self):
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
        proj = v20._load_plan(folder)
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
        checked = v20._load_plan(folder)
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

    def test_gyrus_clicked_vertex_zero_survives_fresh_export(self):
        p = self.pick(hemisphere="R", vertex=0, trajectory=True, angle_mode="gyrus")
        self.assertEqual(p["alignment_status"], "ok")
        entry = target(p, trajectory=True, angle_mode="gyrus", surface_vertex=0,
                       expected_coil_angle=p["coil_angle"], allow_below_threshold=True)
        _, raw, _ = self.export([entry])
        for record in (p, raw["selection"][0], raw["targets"][0]):
            self.assertEqual((record["vertex"], record["surface_vertex"], record["alignment_vertex"]), (0, 0, 0))
            self.assertEqual(record["alignment_hemisphere"], "R")
            self.assertEqual(record["axes"], p["axes"])
            self.assertEqual(record["ras"], p["ras"])
        self.assertEqual(p["contact_status"], "fallback")
        self.assertTrue(p["contact_warnings"])
        for warning in p["contact_warnings"]:
            self.assertIn(warning, p["warnings"])
            self.assertEqual(sum(w.endswith(warning) for w in raw["warnings"]), 1)
        for stale in (False, None, 1):
            with self.subTest(stale=stale), self.assertRaisesRegex(ValueError, "Surface vertex changed"):
                bridge._draft_target(self.worker.study, dict(entry, surface_vertex=stale))

    def test_gyrus_task_pick_hash_changes_even_for_a_remote_surface_edit(self):
        root = self.copy_data()
        args = dict(self.common, root=str(root), map=TASK, size=1, peak_in_region="L-precentral",
                    trajectory=True, angle_mode="gyrus")
        worker = bridge.Worker()
        pick = worker.run("pick", args)
        self.assertIsNone(pick["vertex"])
        self.assertEqual(pick["alignment_status"], "ok")
        entry = target(pick, trajectory=True, angle_mode="gyrus", surface_vertex=pick["surface_vertex"],
                       expected_coil_angle=pick["coil_angle"])
        item = bridge._draft_target(worker.study, entry)
        self.assertEqual(item["source_digest"], pick["map_hash"])
        for kind in ("pial", "midthickness"):
            path = sources.find_surface_file(root, "DEMO", "L", kind, "ses-01")
            key = worker.study.source_key(path)
            self.assertEqual(item["display_hash"][key], plan.sha(path))
            self.assertNotIn(key, item["map_hash"])  # Task volume hash alone would miss the edit.
        mid = sources.find_surface_file(root, "DEMO", "L", "midthickness", "ses-01")
        gii = nib.load(mid)
        self.assertGreater(np.linalg.norm(gii.darrays[0].data[0] - pick["ras"]), 30.)
        gii.darrays[0].data[0, 0] += .125
        nib.save(gii, mid)
        fresh = bridge.Worker()
        updated = fresh.run("pick", args)
        self.assertEqual(updated["axes"], pick["axes"])
        self.assertNotEqual(updated["map_hash"], pick["map_hash"])
        for study in (worker.study, fresh.study):
            with self.assertRaisesRegex(ValueError, "Source files changed"):
                bridge._draft_target(study, entry)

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
        checked = v20._load_plan(folder)
        cortical = [m for m in checked.reconstructions if m["kind"].startswith("cortex_")]
        self.assertEqual([m["sources"][key] for m in cortical], [original, original])
        raw["reconstructions"][0]["sources"].pop(key)
        with self.assertRaisesRegex(ValueError, "missing or ambiguous L cortex mask"):
            v20._reconstructions(raw)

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
        with patch.object(v20, "build") as writer, self.assertRaisesRegex(ValueError, "Source files changed"):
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
        self.assertEqual([o.kind for o in v20._load_plan(out).overlays], ["atlas", "z", "roi", "z"])

    @unittest.skipUnless(sys.platform == "darwin" and v20.TEMPLATE.is_file() and shutil.which("swift"),
                         "requires the Mac v20 template and Swift")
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
                counts = v20.validate(folder)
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
        self.assertTrue(any("temporal/volume/production/sprod_gt_evsem_stat-z.nii.gz" in n for n in names))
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

    def test_slices_use_the_two_sided_scale_of_the_surface_map(self):
        root = self.copy_data()
        path = root / Path(self.study.maps[TASK]).relative_to(self.root)
        source = nib.load(path)
        data = np.asarray(source.dataobj).astype(np.float32)
        anterior = nib.affines.apply_affine(source.affine, np.argwhere(np.ones(data.shape, bool)))[:, 1] > 0
        inside = np.asarray(source.dataobj) != 0
        data = np.where(inside, np.where(anterior.reshape(data.shape), 6., -6.), 0.).astype(np.float32)
        nib.save(nib.Nifti1Image(data, source.affine, source.header), path)
        # nilearn's cold_hot, as checked against the Metal table in RenderChecks.swift.
        self.assertEqual(hashlib.sha256(bridge.COLD_HOT.tobytes()).hexdigest(),
                         "cc264071a1355f4c1e7553b94b7a35fc8d5474cc404cee1dbb04e5216c351436")
        common = dict(self.common, root=str(root), ras=[-35., 0., 30.], out=str(self.tmp / "two_sided"))

        def pixels(**kw):
            reply = self.worker.run("slices", dict(common, **kw))
            found = []
            with Image.open(reply["axial"]["path"]) as image:
                for a in (25., -25.):
                    voxel = np.linalg.solve(np.asarray(reply["affine"]), [-35., a, 30., 1.])[:3]
                    u, v = bridge._voxel_to_slice_pixel(reply["shape"], voxel, 0, 1, True, reply["axial"]["box"])
                    found.append(image.getpixel((round(u), round(v))))
            return reply, np.array(found, float)

        _, gray = pixels()
        self.assertLess(np.ptp(gray, axis=1).max(), 1.)
        for options, vmax, codes in (({}, 10., (204, 51)), ({"vmax": 20.}, 20., (166, 89)), ({"vmax": 5}, 5., (255, 0))):
            with self.subTest(options):
                reply, colour = pixels(map=TASK, threshold=3.1, **options)
                self.assertEqual(reply["vmax"], vmax)
                self.assertEqual([int(np.floor(np.clip((z + vmax) / (2 * vmax), 0, 1) * 255 + .5)) for z in (6, -6)],
                                 list(codes))
                np.testing.assert_allclose(colour, .28 * gray + .72 * bridge.COLD_HOT[list(codes)], atol=2.)
        # The surface shader hides |z| at the threshold as well as below it.
        for threshold in (6., 6.5):
            np.testing.assert_array_equal(pixels(map=TASK, threshold=threshold)[1], gray)
        self.assertEqual(self.worker.run("slices", dict(common, root=str(self.root), map=FC))["vmax"], .8)
        self.assertIsNone(pixels()[0]["vmax"])
        for bad in (0, -1., float("nan"), float("inf")):
            with self.subTest(vmax=bad), self.assertRaisesRegex(ValueError, "colour-scale maximum"):
                pixels(map=TASK, vmax=bad)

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
        proj = v20._load_plan(folder)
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

    def test_sub_mm_cras_gifti_transform_applied_and_template_xform_ignored(self):
        root = self.copy_data()
        orig_mesh = cortex.hemisphere(self.study, "L")
        shift = np.array([0.6, -0.4, 0.3], dtype=np.float32)
        cras = np.eye(4)
        cras[:3, 3] = shift
        # Shift vertices by -shift and store +shift in coordsys.xform with NIFTI_XFORM_SCANNER_ANAT (1).
        for kind in ("pial", "midthickness"):
            p = sources.find_surface_file(root, "DEMO", "L", kind, "ses-01")
            gii = nib.load(p)
            gii.darrays[0].data[:] -= shift
            gii.darrays[0].coordsys.dataspace = 0
            gii.darrays[0].coordsys.xformspace = 1
            gii.darrays[0].coordsys.xform = cras
            nib.save(gii, p)
        loaded = cortex.hemisphere(plan.Study("DEMO", root, "ses-01"), "L")
        np.testing.assert_allclose(loaded.verts, orig_mesh.verts, atol=1e-4)
        np.testing.assert_allclose(loaded.mid, orig_mesh.mid, atol=1e-4)

        # A template-space xform (xformspace=4, MNI152) on already-aligned vertices must not be applied.
        root2 = shutil.copytree(self.root, self.tmp / (self._testMethodName + "_template"))
        for kind in ("pial", "midthickness"):
            p = sources.find_surface_file(root2, "DEMO", "L", kind, "ses-01")
            gii = nib.load(p)
            gii.darrays[0].coordsys.dataspace = 1
            gii.darrays[0].coordsys.xformspace = 4
            gii.darrays[0].coordsys.xform = cras
            nib.save(gii, p)
        loaded2 = cortex.hemisphere(plan.Study("DEMO", root2, "ses-01"), "L")
        np.testing.assert_allclose(loaded2.verts, orig_mesh.verts, atol=1e-4)


    def reframe(self, name, offset=(0., 0., 0.), *, c_ras=None, spaces=(0, 0), xform=None):
        """Store the left surfaces displaced by offset, with the headers a converter would leave."""
        root = shutil.copytree(self.root, self.tmp / f"{self._testMethodName}_{name}")
        for kind in ("pial", "midthickness"):
            path = sources.find_surface_file(root, "DEMO", "L", kind, "ses-01")
            gii = nib.load(path)
            points = gii.darrays[0]
            points.data[:] += np.float32(offset)
            points.coordsys.dataspace, points.coordsys.xformspace = spaces
            points.coordsys.xform = np.eye(4) if xform is None else nib.affines.from_matvec(np.eye(3), xform)
            if c_ras is not None:
                points.meta.update({f"VolGeomC_{axis}": f"{x:.6f}" for axis, x in zip("RAS", c_ras)})
            nib.save(gii, path)
        return root

    def left(self, root):
        return cortex.hemisphere(plan.Study("DEMO", root, "ses-01"), "L")

    def test_header_settles_which_frame_a_surface_is_in(self):
        truth, c_ras = cortex.hemisphere(self.study, "L"), np.array([.5, -4.5, .5])
        self.assertEqual(truth.warnings, ())
        # tkRAS coordinates are scanner RAS minus c_ras. mris_convert --to-scanner adds it and
        # keeps the header, old fMRIPrep adds and zeroes it, and new fMRIPrep adds and drops it.
        for name, offset, header in (
            ("tkras", -c_ras, dict(c_ras=c_ras)),
            ("tkras_with_transform", -c_ras, dict(c_ras=c_ras, spaces=(0, 1), xform=c_ras)),
            ("tkras_transform_only", -c_ras, dict(spaces=(0, 1), xform=c_ras)),
            ("tkras_template_transform", -c_ras, dict(c_ras=c_ras, spaces=(0, 3), xform=(1., 20., 5.))),
            ("to_scanner", 0., dict(c_ras=c_ras)),
            ("to_scanner_declared", 0., dict(c_ras=c_ras, spaces=(1, 1))),
            ("fmriprep_zeroed", 0., dict(c_ras=np.zeros(3), spaces=(0, 1), xform=c_ras)),
            ("fmriprep_dropped", 0., {}),
            ("tkras_far", (40., 20., -10.), dict(c_ras=(-40., -20., 10.))),
        ):
            with self.subTest(name=name):
                mesh = self.left(self.reframe(name, offset, **header))
                np.testing.assert_allclose(mesh.verts, truth.verts, atol=1e-4)
                np.testing.assert_allclose(mesh.mid, truth.mid, atol=1e-4)
                self.assertEqual(mesh.warnings, ())

    def test_unsettled_frames_are_refused_or_reported(self):
        c_ras = np.array([.5, -4.5, .5])
        truth = cortex.hemisphere(self.study, "L")
        # The ribbon asks for a move that the header does not, or cannot confirm the one that it does.
        for name, offset, header in (("silent", -c_ras, dict(spaces=(0, 0), xform=c_ras)),
                                     ("stale", -c_ras, dict(spaces=(0, 1), xform=c_ras, c_ras=(0., 0., 0.))),
                                     ("inconclusive", 0., dict(spaces=(0, 1), xform=(0., 1.5, 0.)))):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Ambiguous scanner RAS transform"):
                self.left(self.reframe(name, offset, **header))
        # The header asks for a move, or says nothing, but the stored coordinates clearly fit.
        for name, spaces in (("left_over", (0, 1)), ("undeclared", (0, 0))):
            with self.subTest(name=name):
                mesh = self.left(self.reframe(name, spaces=spaces, xform=c_ras))
                np.testing.assert_allclose(mesh.verts, truth.verts, atol=1e-4)
                self.assertRegex(" ".join(mesh.warnings), r"transform would move it 4\.6 mm and was not applied")
        # Too small for the ribbon to be conclusive, too large to ignore.
        mesh = self.left(self.reframe("small", c_ras=(0., 1.5, 0.)))
        np.testing.assert_allclose(mesh.verts, truth.verts, atol=1e-4)
        self.assertRegex(" ".join(mesh.warnings), r"uncertain by 1\.5 mm.*was not added")
        small = self.left(self.reframe("sub_mm", (0., -.8, 0.), c_ras=(0., .8, 0.)))
        np.testing.assert_allclose(small.verts, truth.verts - np.float32([0., .8, 0.]), atol=1e-4)
        root = self.reframe("mixed", c_ras=(0., 0., 0.))
        path = sources.find_surface_file(root, "DEMO", "L", "pial", "ses-01")
        gii = nib.load(path)
        gii.darrays[0].meta["VolGeomC_A"] = "4.0"
        nib.save(gii, path)
        with self.assertRaisesRegex(ValueError, "different c_ras"):
            self.left(root)

    def test_displaced_surface_is_reported_at_load_pick_and_export(self):
        root = self.reframe("shifted", (0., 4.5, 0.))
        expected = r"L surface may be displaced by about 4 mm\. Moving it \+0, -4, \+0 mm"
        loaded = bridge.cmd_load(args(root, cache=str(self.tmp / "displaced_cache")))
        self.assertRegex(" ".join(loaded["warnings"]), expected)
        self.assertNotIn("R surface", " ".join(loaded["warnings"]))
        pick = bridge.Worker().run("pick", {"subject": "DEMO", "root": str(root), "anat_session": "ses-01", "map": TASK,
                                            "threshold": 3.1, "peak_in_region": "L-precentral", "size": 1})
        self.assertRegex(" ".join(pick["warnings"]), expected)
        folder, raw, result = self.export([target(pick, trajectory=True)], root=root)
        self.assertEqual(sum(w.startswith("L surface may be displaced") for w in raw["warnings"]), 1)
        self.assertRegex((folder / "READ-ME.txt").read_text(), expected)

    def test_displacement_check_accepts_folded_cortex_with_missing_labels(self):
        points, _ = cortex._icosphere(6)
        azimuth, height = np.arctan2(points[:, 1], points[:, 0]), points[:, 2]
        points = points * (50. + 5. * np.cos(14 * azimuth) * np.sqrt(1 - height**2) + 4. * np.cos(18 * height))[:, None]
        grid = np.moveaxis(np.indices((140, 140, 140)), 0, -1) - 70.
        ribbon = (cKDTree(points).query(grid.reshape(-1, 3), distance_upper_bound=1.5)[0] <= 1.5).reshape(grid.shape[:3])
        inverse = np.linalg.inv(nib.affines.from_matvec(np.eye(3), [-70., -70., -70.]))
        partial = ribbon & ~((grid[..., 1] > 25.) | (np.linalg.norm(grid - [-50., 0., 10.], axis=-1) < 20.))
        for name, labels in (("complete", ribbon), ("lobe and lesion missing", partial)):
            with self.subTest(name=name):
                self.assertIsNone(cortex._displacement(points, labels, inverse))
                self.assertIsNone(cortex._displacement(points + [0., 1., 0.], labels, inverse))
                shift, now, best = cortex._displacement(points + [0., 4., 0.], labels, inverse)
                np.testing.assert_array_equal(shift, [0., -4., 0.])
                self.assertGreater(best, now + .2)


class VolumeSamplingRegressions(unittest.TestCase):
    def _mesh(self, pial, white=None):
        pial = np.asarray(pial, dtype=float)
        white = None if white is None else np.asarray(white, dtype=float)
        return SimpleNamespace(verts=pial, mid=pial, white=white)

    def test_nans_outside_mask_do_not_inflate_z_scores(self):
        shape = (8, 8, 12)
        affine = np.eye(4)
        mask = np.zeros(shape, dtype=bool)
        mask[:, :, 2:5] = True  # z in {2, 3, 4}
        # Constant Z=6.0 inside mask, NaN outside mask (previously inflated 2x to 12.0!).
        data = np.where(mask, 6.0, np.nan).astype(np.float32)
        image = nib.Nifti1Image(data, affine)
        # Vertex 0: 6 integer depths z=2..7 -> 3 in mask (50% coverage), 3 NaN outside.
        # Vertex 1: fractional depths z=1.5..6.5 straddling mask/NaN boundaries.
        # Vertex 2: 2/6 depths inside mask (z=3..8) -> coverage 2/6 < 0.5 -> NaN.
        mesh = self._mesh(
            pial=[[3., 3., 7.], [3., 3., 6.5], [3., 3., 8.]],
            white=[[3., 3., 2.], [3., 3., 1.5], [3., 3., 3.]],
        )
        sampled = cortex._sample_volume(mesh, image, data, mask)
        self.assertEqual(sampled.dtype, np.float32)
        self.assertFalse(sampled.flags.writeable)
        self.assertAlmostEqual(float(sampled[0]), 6.0, places=5)
        self.assertAlmostEqual(float(sampled[1]), 6.0, places=5)
        self.assertTrue(np.isnan(sampled[2]))

        # All-NaN data must return all-NaN cleanly without raising or inflating.
        all_nan = np.full(shape, np.nan, dtype=np.float32)
        empty = cortex._sample_volume(mesh, nib.Nifti1Image(all_nan, affine), all_nan, mask)
        self.assertEqual(empty.dtype, np.float32)
        self.assertFalse(empty.flags.writeable)
        self.assertTrue(np.isnan(empty).all())

    def test_points_beyond_last_voxel_index_are_not_extrapolated(self):
        shape = (6, 6, 6)
        affine = np.eye(4)
        # Linear ramp along z so linear extrapolation at z=5.8 would yield 58.0.
        _, _, z = np.indices(shape, dtype=np.float32)
        data = (10.0 * z).astype(np.float32)
        mask = np.ones(shape, dtype=bool)
        image = nib.Nifti1Image(data, affine)
        mesh = self._mesh(pial=[
            [2., 2., 5.0],   # exact upper grid boundary (shape - 1): valid -> 50.0
            [2., 2., 5.8],   # shape - 0.2 (outside [0, shape - 1]): must NOT extrapolate
            [5.8, 2., 2.0],  # x at shape - 0.2: must NOT extrapolate
        ])
        sampled = cortex._sample_volume(mesh, image, data, mask)
        self.assertAlmostEqual(float(sampled[0]), 50.0, places=5)
        self.assertTrue(np.isnan(sampled[1]))
        self.assertTrue(np.isnan(sampled[2]))
