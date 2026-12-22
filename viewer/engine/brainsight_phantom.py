#!/usr/bin/env python3
"""Build a deliberately asymmetric, non-human Brainsight file-transfer test."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from brainsight_plan import finalize_bundle, grid_points, package, save_nii, sha
from brainsight_v20 import Mesh, _load_plan, build, reconstruction_metadata, validate


def phantom_mesh(targets):
    """A tapered ellipsoid whose two poles land exactly on the z=5 and z=8 markers."""
    from brainsight_cortex import _compute_vertex_normals, _icosphere
    left, right = (np.asarray(t["ras"], dtype=float) for t in targets)
    axis = (right - left) / 2.
    tangent = np.cross([0., 0., 1.], axis)
    tangent /= np.linalg.norm(tangent)
    normal = np.cross(axis / np.linalg.norm(axis), tangent)
    sphere, faces = _icosphere(3)
    sphere[:, 1:] *= 1. + .25 * sphere[:, :1]
    verts = ((left + right) / 2. + sphere @ np.array([axis, 17. * tangent, 12. * normal])).astype(np.float32)
    normals, faces = _compute_vertex_normals(verts, faces)
    return Mesh("TEST Asymmetric surface", "phantom", verts, faces, normals)


# Build an asymmetric ellipsoid phantom with known spheres, cubes, grids, and landmarks in RAS+ mm.
def phantom(folder, native=True, *, embedded=False):
    folder.mkdir(mode=0o700, parents=True)
    # Centre the initial slices on the grid plane and cube, even before using Go To.
    origin = np.array([-72.0, -119.0, -59.0])
    shape = (145, 193, 145)
    affine = np.eye(4)
    affine[:3, 3] = origin
    anatomy = np.zeros(shape, dtype=np.int16)
    atlas = np.zeros(shape, dtype=np.uint8)
    activation = np.zeros(shape, dtype=np.float32)
    x, y, z = (a + offset for a, offset in zip(np.ogrid[tuple(slice(n) for n in shape)], origin))
    anatomy[(x / 61) ** 2 + (y / 71) ** 2 + (z / 53) ** 2 <= 1] = 100
    # The known locations are in NIfTI scanner coordinates, independent of the project writer.
    targets = [
        {"name": "TEST Left sphere", "ras": [-31, 17, 13]},
        {"name": "TEST Right cube", "ras": [24, -23, -16]},
    ]
    grid = {
        "name": "TEST Tilted grid",
        "ras": targets[0]["ras"],
        "spacing": 10.0,
        "size": 3,
        "axes": [[0.8, 0.6, 0], [-0.6, 0.8, 0], [0, 0, 1]],
    }
    # Off both opening slices, with distinguishable positive x and y directions.
    lateral = {
        "name": "TEST Left lateral",
        "ras": [-40, 10, -20],
        "spacing": 10.0,
        "size": 3,
        "axes": [[0., -1., 0.], [.6, 0., .8], [-.8, 0., .6]],
    }
    marks = [
        {"name": "TEST " + name, "ras": ras}
        for name, ras in [
            ("top", [0, 0, 53]),
            ("front", [0, 71, 0]),
            ("left", [-61, 0, 0]),
            ("right", [61, 0, 0]),
        ]
    ]
    # Stamp bright beads at landmarks, atlas shapes, and grid satellites for visual checks.
    for item in marks:
        a, b, c = item["ras"]
        anatomy[(x - a) ** 2 + (y - b) ** 2 + (z - c) ** 2 <= 9] = 400
    atlas[(x + 31) ** 2 + (y - 17) ** 2 + (z - 13) ** 2 <= 25] = 1
    atlas[(abs(x - 24) <= 4) & (abs(y + 23) <= 4) & (abs(z + 16) <= 4)] = 2
    anatomy[atlas > 0] = 600
    activation[atlas == 1] = 5
    activation[atlas == 2] = 8
    nodes = []
    for i, j, p in grid_points(grid):
        nodes.append(f"  ({i:+d}, {j:+d})    " + ", ".join(f"{v:.0f}" for v in p))
        if i or j:
            a, b, c = p
            anatomy[(x - a) ** 2 + (y - b) ** 2 + (z - c) ** 2 <= 4] = 450
    nodes.append("\nLeft lateral grid, outward normal (-0.8, 0, 0.6)")
    for i, j, p in grid_points(lateral):
        nodes.append(f"  ({i:+d}, {j:+d})    " + ", ".join(f"{v:.0f}" for v in p))
        a, b, c = p
        radius, value = {(1, 0): (3, 800), (0, 1): (2, 700), (0, 0): (2, 900)}.get((i, j), (1, 450))
        anatomy[(x - a)**2 + (y - b)**2 + (z - c)**2 <= radius**2] = value
    for target in targets:
        anatomy[tuple((target["ras"] - origin).astype(int))] = 1000
    ref = nib.Nifti1Image(anatomy, affine)
    save_nii(folder / "test_anatomy.nii", anatomy, ref)
    overlays = []
    for name, data, kind, lo, hi in [
        ("TestAtlas", atlas, "atlas", .5, 2),
        ("TestZ", activation, "z", 3, 7.0),
        ("LeftSphere", (atlas == 1).astype(np.uint8), "roi", 0, 1),
    ]:
        save_nii(folder / (name + ".nii"), data, ref)
        overlays.append({"name": name, "file": name + ".nii", "kind": kind, "min": lo, "max": hi})
    meshes = [phantom_mesh(targets)] if native and embedded else []
    plan = {
        "subject": "TESTONLY",
        "anatomy": "test_anatomy.nii",
        "overlays": overlays,
        "targets": targets,
        "grids": [grid, lateral],
        "landmarks": marks,
        "reconstructions": reconstruction_metadata(meshes, ref),
        "images": {p.name: sha(p) for p in sorted(folder.glob("*.nii"))},
    }
    (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    opening = """Copy the entire folder. Run Relink.command on the destination Mac. It checks
the linked images against plan.json. If Swift is installed, open LOCAL-DRAFT.bsproj
in Brainsight 2.5. Otherwise open a copy of DRAFT.bsproj with Brainsight 2.5 and
locate images manually.
Relink the exact files by name if prompted.""" if native else """Image-only test.
Import test_anatomy.nii and the matching TestAtlas, TestZ and LeftSphere NIfTIs.
Use plan.json for the reference target, landmark and grid positions."""
    surface_check = """
In Targets, select TEST Asymmetric surface and enable Blend in overlays (Brainsight 2.5
v20 embeds surfaces without persisting shouldBlend in SQLite, so verify surface/overlay
blending directly on the navigator). Its narrow end meets the left sphere (z=5), the
wider end the right cube (z=8). The cube should remain visible at the hottest colour
above the TestZ ceiling of 7. LeftSphere paint starts hidden. Toggle it and TestZ
independently. Only the narrow end should show paint. Check the same surface in a new
Session's Perform window.
""" if meshes else ""
    (folder / "CHECK-FIRST.txt").write_text(
        f"""SYNTHETIC TEST ONLY   /   NO PARTICIPANT DATA   /   NO STIMULATION
{opening}
Select the NIfTI scanner world coordinates
in mm. The starting slices should show the grid on transverse and cube on coronal.
Check the anatomical orientation labels. Brainsight may show the right side on the left.

Left sphere     -31, +17, +13    z overlay 5    atlas 1    ROI covers sphere only (515 mm³)
Right cube      +24, -23, -16    z overlay 8    atlas 2    no ROI
Each marker should hit the brightest single voxel of its shape. The 3 x 3 grid should
hit the sphere centre and eight satellite dots at S=+13 mm. Check all intersections.
The lateral grid centre is (-40, 10, -20). Its largest satellite is +x at
(-40, 0, -20) and its next largest is +y at (-34, 10, -12). Check the signs
and node names of all nine lateral points. These axes specify a grid only.
The other four bright beads mark the top, front, left and right of the ellipsoid.
Verify the landmarks against plan.json. Save a copy, reopen and repeat the checks.
Any mismatch, blank view, conversion prompt or missing item is a failed test.
This test does not establish physical registration or field accuracy.
""" + surface_check + """

Grid offsets and scanner coordinates in mm
"""
        + "\n".join(nodes)
        + "\n"
    )
    if native:
        build(folder, meshes=meshes)
        result = validate(folder)
    else:
        checked = _load_plan(folder.resolve())
        result = {"grids": len(checked.grids), "grid_nodes": sum(g.size**2 for g in checked.grids)}
    finalize_bundle(folder)
    package(folder)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--images-only", action="store_true")
    mode.add_argument("--embedded", action="store_true", help="Embed a surface through both functional targets")
    args = parser.parse_args()
    print(json.dumps(phantom(args.folder, not args.images_only, embedded=args.embedded)))
