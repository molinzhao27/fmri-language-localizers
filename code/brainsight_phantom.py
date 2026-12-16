#!/usr/bin/env python3
"""Build a deliberately asymmetric, non-human Brainsight file-transfer test."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from brainsight_plan import grid_points, package, save_nii, sha, write_checksums
from brainsight_v17 import build, validate


def phantom(folder):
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
    marks = [
        {"name": "TEST " + name, "ras": ras}
        for name, ras in [
            ("top", [0, 0, 53]),
            ("front", [0, 71, 0]),
            ("left", [-61, 0, 0]),
            ("right", [61, 0, 0]),
        ]
    ]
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
    for target in targets:
        anatomy[tuple((target["ras"] - origin).astype(int))] = 1000
    ref = nib.Nifti1Image(anatomy, affine)
    save_nii(folder / "test_anatomy.nii", anatomy, ref)
    overlays = []
    for name, data, kind, lo, hi in [
        ("TestAtlas", atlas, "atlas", 0, 2),
        ("TestZ", activation, "z", 3, 9),
        ("LeftSphere", (atlas == 1).astype(np.uint8), "roi", 0, 1),
    ]:
        save_nii(folder / (name + ".nii"), data, ref)
        overlays.append({"name": name, "file": name + ".nii", "kind": kind, "min": lo, "max": hi})
    plan = {
        "subject": "TESTONLY",
        "anatomy": "test_anatomy.nii",
        "overlays": overlays,
        "targets": targets,
        "grids": [grid],
        "landmarks": marks,
        "images": {p.name: sha(p) for p in sorted(folder.glob("*.nii"))},
    }
    (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (folder / "CHECK-FIRST.txt").write_text(
        """SYNTHETIC TEST ONLY   /   NO PARTICIPANT DATA   /   NO STIMULATION
Copy the entire folder. Check SHA256SUMS. Run Relink.command on the destination Mac
if Swift is installed, then open LOCAL-DRAFT.bsproj in Brainsight 2.3.12. Otherwise
open a copy of DRAFT.bsproj with Brainsight 2.3.12 and locate images manually.
Relink the exact files by name if prompted. Select the NIfTI scanner world coordinates
in mm. The starting slices should show the grid on transverse and cube on coronal.
Check the anatomical orientation labels. Brainsight may show the right side on the left.

Left sphere     -31, +17, +13    z overlay 5    atlas 1    ROI covers sphere only (515 mm³)
Right cube      +24, -23, -16    z overlay 8    atlas 2    no ROI
Each marker should hit the brightest single voxel of its shape. The 3 x 3 grid should
hit the sphere centre and eight satellite dots at S=+13 mm. Check all intersections.
The other four bright beads mark the top, front, left and right of the ellipsoid.
Verify the landmarks against plan.json. Save a copy, reopen and repeat the checks.
Any mismatch, blank view, conversion prompt or missing item is a failed test.
Passing tests image geometry only. Physical registration and field accuracy are separate.

Grid offsets and scanner coordinates in mm
"""
        + "\n".join(nodes)
        + "\n"
    )
    build(folder)
    result = validate(folder)
    write_checksums(folder)
    package(folder)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(phantom(parser.parse_args().folder))
