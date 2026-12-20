#!/usr/bin/env python3
"""Offline checks for a synthetic Brainsight 2.6b capture and trusted local exports."""

import argparse
from contextlib import closing
from itertools import zip_longest
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from brainsight_plan import require, sha
import brainsight_v21 as bs


# Display regression tolerance in pixels at the capture's native resolution.
LIMIT = 2.0


def match(expected, observed):
    """Require one distinct rendered dot per site, regardless of drawing order."""
    require(len(expected) == len(observed) > 0, "Wrong number of rendered sites")
    distances = cdist(expected, observed)
    i, j = linear_sum_assignment(distances)
    errors = distances[i, j]
    require(errors.max() <= LIMIT, f"Rendered site displaced by {errors.max():.2f} pixels")
    return errors


# Compare rendered marker dots and opening crosshair in one screenshot panel against the phantom volume.
def measure(view, bounds, body, section, expected_count):
    # Fit the view from the body alone. Filling the interior removes dependence
    # on marker colours, labels and crosshairs. Both display axes are reversed.
    y, x = bounds
    offset = np.array([x.start, y.start])
    centre = np.array(ndi.center_of_mass(body))[::-1] + offset
    source = section > 0
    scale = np.sqrt(body.sum() / source.sum())
    require(np.allclose(np.array(body.shape[::-1]), np.ptp(np.argwhere(source), axis=0) * scale,
                        atol=2 * scale), "Unexpected phantom outline or aspect ratio")
    labels, count = ndi.label(section > 200)
    require(count == expected_count, "Wrong synthetic anatomy or slice")
    sites = np.array(ndi.center_of_mass(section > 200, labels, range(1, count + 1)))
    origin = np.array(ndi.center_of_mass(source))
    expected = centre - (sites - origin) * scale

    r, g, b = view[y, x].transpose(2, 0, 1)
    # Allow +/-2 RGB tolerance for Display P3 color-managed captures.
    green = (r <= 2) & (g >= 253) & (b <= 2)
    cross = []
    for axis in (0, 1):
        votes = green.sum(axis=axis)
        require(votes.max() > green.shape[axis] / 2, "Missing opening crosshair")
        cross.append(votes.argmax())
    cross_error = np.linalg.norm(offset + cross - (centre - (np.array(section.shape) // 2 - origin) * scale))
    require(cross_error <= LIMIT, "Unexpected opening slice position")

    # Distance peaks separate the filled dots from thin text in the same colour.
    colour = ((g > 155) & (b >= 55) & (r <= 100)) | ((r > 220) & (g < 90) & (b < 90))
    distance = ndi.distance_transform_edt(colour)
    maxima = (distance > 3.8) & (ndi.maximum_filter(distance, size=13) == distance)
    peaks, n = ndi.label(maxima, np.ones((3, 3)))
    require(n == count, f"Expected {count} rendered dots, found {n}")
    observed = np.array(ndi.center_of_mass(distance, peaks, range(1, n + 1)))[:, ::-1] + offset
    errors = match(expected, observed)
    return dict(locations=n, errors_px=errors.round(3).tolist(), max_px=round(float(errors.max()), 3),
                crosshair_error_px=round(float(cross_error), 3))


def check_capture(folder, capture):
    """Use only synthetic MRI intensities and screenshot pixels for location estimates."""
    plan = json.loads((folder / "plan.json").read_text())
    anatomy = folder / "test_anatomy.nii"
    require(plan["subject"] == "TESTONLY" and sha(anatomy) == plan["images"][anatomy.name],
            "Requires the matching synthetic geometry test")
    image = nib.load(anatomy)
    require(image.shape == (145, 193, 145) and np.array_equal(image.affine[:3, 3], [-72, -119, -59])
            and np.array_equal(image.affine[:3, :3], np.eye(3)), "Unexpected phantom geometry")
    data = np.asarray(image.dataobj)
    with Image.open(capture) as png:
        view = np.array(png.convert("RGB"))
    body = np.all((view >= 23) & (view <= 27), axis=2)
    labels, _ = ndi.label(ndi.binary_closing(body, np.ones((5, 5))))
    sizes = np.bincount(labels.ravel())[1:]
    objects = ndi.find_objects(labels)
    panels = sorted((objects[k][1].start, k) for k in sizes.argsort()[-6:]
                    if sizes[k] > 10000 and objects[k][0].stop <= view.shape[0] // 2)
    require(len(panels) == 3, "Expected the upper three panels of a 3 × 2 Targets screenshot")
    results = {}
    for (_, k), name, section, count in zip(panels[1:], ["coronal", "transverse"],
                                             [data[:, 96, :], data[:, :, 72]], [1, 9]):
        bounds = objects[k]
        silhouette = ndi.binary_fill_holes(labels[bounds] == k + 1)
        results[name] = measure(view, bounds, silhouette, section, count)
    return dict(capture_sha256=sha(capture), anatomy_sha256=sha(anatomy), views=results,
                tolerance_px=LIMIT, scope="Two synthetic opening slices only. No physical accuracy inferred.")


def compare_stores(master, local):
    """Compare every row except replacement bookmarks, streaming large v21 archives."""
    with closing(bs._open_readonly(master)) as a, closing(bs._open_readonly(local)) as b:
        schema = "SELECT type,name,sql FROM sqlite_master ORDER BY type,name"
        require(list(a.execute(schema)) == list(b.execute(schema)), "Relink changed schema")
        tables = [row[1] for row in a.execute(schema) if row[0] == "table"]
        for name in tables:
            quoted = '"' + name.replace('"', '""') + '"'
            columns = [c[1] for c in a.execute(f"PRAGMA table_info({quoted})")
                       if (name, c[1]) != ("ZFILEREFERENCE", "ZBOOKMARK")]
            blobs = [c for c in columns if c in ("ZMESH", "ZSTRUCTUREDGRID1")]
            fields = ["rowid"]
            for col in columns:
                ident = '"' + col.replace('"', '""') + '"'
                fields.append(f"length({ident}) AS {ident}" if col in blobs else ident)
            sql = f"SELECT {','.join(fields)} FROM {quoted} ORDER BY rowid"
            reason = f"Relink changed data in {name}"
            for before, after in zip_longest(a.execute(sql), b.execute(sql)):
                require(before == after, reason)
                for col in blobs:
                    if before[col] is None:
                        continue
                    with a.blobopen(name, col, before[0], readonly=True) as left, \
                            b.blobopen(name, col, after[0], readonly=True) as right:
                        while chunk := left.read(1024 * 1024):
                            require(chunk == right.read(len(chunk)), reason)
                        require(not right.read(1), reason)
        return len(tables)


def check_transfer(folder):
    """Rehearse moving a trusted export into a new directory without opening Brainsight."""
    folder = folder.resolve(strict=True)
    archive = folder.with_name(folder.name + ".zip")
    manifest = folder / "SHA256SUMS"
    files = {"SHA256SUMS": sha(manifest)}
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(Path(name).name == name and name not in files and not (folder / name).is_symlink()
                and sha(folder / name) == digest, "Invalid or changed master file")
        files[name] = digest
    require({p.name for p in folder.iterdir()} == set(files),
            "Unexpected extra or missing files in export folder")
    require("plan.json" in files, "Missing plan manifest entry")
    raw = json.loads((folder / "plan.json").read_text())
    images = {raw["anatomy"], *(overlay["file"] for overlay in raw["overlays"]),
              *(m["review_file"] for m in raw.get("maps", []) if "review_file" in m)}
    require(set(raw["images"]) == images and all(files.get(k) == raw["images"][k] for k in images),
            "Image manifest mismatch")
    lesion = raw.get("lesion")
    filename = "lesion_mask.nii.gz"
    require((filename in images) == (lesion is not None) == ((folder / filename).exists()),
            "Incomplete lesion bundle")
    if lesion:
        require(lesion["file"] == filename and lesion["export_sha256"] == files[filename]
                and lesion["source"] in ("reviewed", "nnunet")
                and raw["sources"].get(lesion["mask_path"]) == lesion["mask_sha256"],
                "Lesion provenance mismatch")
        anat_img = nib.load(folder / raw["anatomy"])
        lesion_img = nib.load(folder / filename)
        lesion_data = np.asarray(lesion_img.dataobj)
        require(lesion_img.shape == anat_img.shape
                and np.allclose(lesion_img.affine, anat_img.affine, rtol=0, atol=1e-4)
                and np.all((lesion_data == 0) | (lesion_data == 1)),
                "Exported lesion mask is not binary {0, 1} on the exported anatomy grid")
    native = (folder / bs.DRAFT).exists()
    if native:
        require(bs.DRAFT in files and files.get("Relink.command") == sha(Path(__file__).with_name("Relink.command")),
                "Bundle helper differs from the local version")
        original = bs.validate(folder)
    else:
        require("Relink.command" not in files, "Missing draft project")
    with tempfile.TemporaryDirectory(prefix="Moved project ") as temp:
        moved = Path(temp).resolve()
        # Unpack the transfer ZIP into a fresh path, run Relink.command, and verify LOCAL-DRAFT.bsproj.
        with zipfile.ZipFile(archive) as z:
            require(sorted(z.namelist()) == sorted(folder.name + "/" + k for k in files),
                    "Unexpected transfer archive contents")
            for name, digest in files.items():
                with z.open(folder.name + "/" + name) as src, (moved / name).open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                require(sha(moved / name) == digest, f"Transfer mismatch for {name}")
        if not native:
            # Same image, ROI, grid, contact and bounds checks as native creation.
            plan = bs._load_plan(moved)
            return dict(archive_sha256=sha(archive), images_only=True, resolved_files=len(images),
                        targets=len(plan.targets), grids=len(plan.grids),
                        grid_nodes=sum(g.size ** 2 for g in plan.grids), landmarks=len(plan.landmarks))
        subprocess.run(["/bin/bash", str(moved / "Relink.command")], stdout=subprocess.PIPE,
                       check=True, timeout=120)
        local = moved / "LOCAL-DRAFT.bsproj"
        require(all(sha(moved / k) == v for k, v in files.items()), "Relink modified original files")
        tables = compare_stores(folder / bs.DRAFT, local)
        # Foundation must resolve the bookmarks to the new paths with the old paths still available.
        counts = bs.validate(moved, local.name)
        require(counts == original, "Object counts changed")
        return dict(archive_sha256=sha(archive), tables_checked=tables,
                    resolved_files=1 + counts["overlays"], **counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Original export folder beside its ZIP")
    parser.add_argument("--capture", type=Path, help="Check a synthetic Targets screenshot only")
    args = parser.parse_args()
    result = check_capture(args.folder, args.capture) if args.capture else check_transfer(args.folder)
    print(json.dumps(result, indent=2))
