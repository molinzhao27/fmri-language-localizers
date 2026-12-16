#!/usr/bin/env python3
"""Prepare research drafts from native-space fMRIPrep and firstlevel outputs.

The input grid convention and the legacy writer are deliberately narrow. No MNI,
FreeSurfer surface RAS, raw scanner data, coil poses or device commands here.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAP = "production/sprod_gt_evsem"
LANDMARKS = ("Nasion", "Nose tip", "Left notch above tragus", "Right notch above tragus")
# FreeSurferColorLUT, aparc cortical labels. 1004/2004 are corpus callosum.
PARCELS = [
    "bankssts",
    "caudalanteriorcingulate",
    "caudalmiddlefrontal",
    "corpuscallosum",
    "cuneus",
    "entorhinal",
    "fusiform",
    "inferiorparietal",
    "inferiortemporal",
    "isthmuscingulate",
    "lateraloccipital",
    "lateralorbitofrontal",
    "lingual",
    "medialorbitofrontal",
    "middletemporal",
    "parahippocampal",
    "paracentral",
    "parsopercularis",
    "parsorbitalis",
    "parstriangularis",
    "pericalcarine",
    "postcentral",
    "posteriorcingulate",
    "precentral",
    "precuneus",
    "rostralanteriorcingulate",
    "rostralmiddlefrontal",
    "superiorfrontal",
    "superiorparietal",
    "superiortemporal",
    "supramarginal",
    "frontalpole",
    "temporalpole",
    "transversetemporal",
    "insula",
]
LABELS = {
    f"{h}-{name}": base + i
    for h, base in (("L", 1000), ("R", 2000))
    for i, name in enumerate(PARCELS, 1)
    if i != 4
}
NAMES = {v: k for k, v in LABELS.items()}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_image(path, functional=False):
    img = nib.load(path)
    require(
        len(img.shape) == 3
        and np.isfinite(img.affine).all()
        and abs(np.linalg.det(img.affine[:3, :3])) > 1e-6,
        f"{path.name}: invalid volume or affine",
    )
    q, s = img.get_qform(coded=True), img.get_sform(coded=True)
    require(
        any(code for _, code in (q, s)) and all(code in (0, 1, 2) for _, code in (q, s)),
        f"{path.name}: missing native transform or template space",
    )
    if q[1] and s[1]:
        require(np.allclose(q[0], s[0], atol=1e-4, rtol=0), f"{path.name}: qform/sform conflict")
    # firstlevel's Nilearn maps inherit T1w mm but may lack a NIfTI units flag.
    units = img.header.get_xyzt_units()[0]
    require(units == "mm" or (functional and units == "unknown"), f"{path.name}: units {units}")
    a = img.get_fdata(dtype=np.float32)
    require(np.isfinite(a).all(), f"{path.name}: invalid intensities")
    return img, a


def same_grid(a, b):
    return a.shape == b.shape and np.allclose(a.affine, b.affine, atol=1e-4, rtol=0)


def save_nii(path, data, ref):
    out = nib.Nifti1Image(data, ref.affine)
    out.header.set_xyzt_units("mm")
    for kind in ("sform", "qform"):
        getattr(out, "set_" + kind)(ref.affine, code=1)
    nib.save(out, path)
    check = nib.load(path)
    require(
        same_grid(ref, check)
        and np.allclose(check.get_sform(), check.get_qform(), rtol=0, atol=1e-4)
        and np.array_equal(np.asarray(check.dataobj), data),
        f"Write check failed for {path}",
    )


def plane(mask, point):
    """Local tangent of a blurred brain mask, for a flat review grid only."""
    p = np.array(point)
    w = 27
    start = np.maximum(p - w, 0)
    block = mask[tuple(slice(a, b + w + 1) for a, b in zip(start, p))]
    xyz = np.argwhere(block) + start - p
    weight = np.exp(-np.sum(xyz**2, axis=1) / (2 * 9**2))
    normal = -(weight @ xyz) / weight.sum()
    require(np.linalg.norm(normal) > 0.5, "No clear boundary for a draft grid here")
    normal /= np.linalg.norm(normal)
    up = np.array([0.0, 0.0, 1.0]) if abs(normal[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(up, normal)
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(normal, x), normal])


def grid_points(grid):
    r = grid["size"] // 2
    x, y, _ = np.array(grid["axes"])
    for j in range(-r, r + 1):
        for i in range(-r, r + 1):
            yield i, j, np.array(grid["ras"]) + grid["spacing"] * (i * x + j * y)


class Study:
    def __init__(self, subject, deriv=ROOT / "derivatives", anat_session=None):
        self.subject = subject.removeprefix("sub-")
        require(re.fullmatch("[A-Za-z0-9]+", self.subject), "Invalid participant label")
        sub = "sub-" + self.subject
        anat = Path(deriv) / "fmriprep" / sub
        if anat_session:
            require(re.fullmatch(r"ses-[A-Za-z0-9]+", anat_session), "Use ses-XX")
            anat = anat / anat_session
        options = [
            p
            for p in anat.glob("**/anat/*_desc-preproc_T1w.nii.gz")
            if re.fullmatch(sub + r"(?:_ses-[A-Za-z0-9]+)?_desc-preproc_T1w.nii.gz", p.name)
        ]
        require(
            len(options) == 1,
            f"Found {len(options)} native T1s under {anat}. Supply matching fMRIPrep anatomy or select --anat-session.",
        )
        t1 = options[0]
        meta = t1.with_name(t1.name[:-7] + ".json")
        require(
            meta.exists() and json.loads(meta.read_text()).get("SkullStripped") is False,
            "Need a full-head fMRIPrep T1 with SkullStripped=false",
        )
        self.inputs = [t1, meta]
        self.ref, self.t1 = read_image(t1)
        require(
            np.allclose(self.ref.affine[:3, :3], np.eye(3), atol=1e-5, rtol=0)
            and self.ref.header["sform_code"] == 1,
            "Legacy export requires a 1 mm RAS+ scanner T1",
        )
        for suffix in ("aparcaseg_dseg", "brain_mask"):
            path = t1.with_name(t1.name.replace("preproc_T1w", suffix))
            image, a = read_image(path)
            require(same_grid(image, self.ref), f"{path.name}: T1 grid mismatch")
            if suffix == "brain_mask":
                self.brain = a > 0
            else:
                require(np.array_equal(a, a.round()), "Interpolated atlas")
                self.labels = a.astype(np.int32)
            self.inputs.append(path)
        lh = (self.labels >= 1001) & (self.labels <= 1035)
        rh = (self.labels >= 2001) & (self.labels <= 2035)
        require(
            lh.any() and rh.any() and np.argwhere(lh)[:, 0].mean() < np.argwhere(rh)[:, 0].mean(),
            "Missing or reversed cortical labels",
        )
        require(self.brain[lh | rh].mean() > 0.95, "Cortex and brain mask disagree")
        self.cortex = lh | rh
        present = set(np.unique(self.labels[self.cortex]))
        self.parcels = [k for k, v in LABELS.items() if v in present]
        self.maps = {}
        for p in sorted((Path(deriv) / "firstlevel" / sub).glob("*_stat-z.nii.gz")):
            m = re.fullmatch(sub + r"_task-([a-zA-Z0-9]+)_contrast-([a-zA-Z0-9_]+)_stat-z.nii.gz", p.name)
            if m:
                self.maps["/".join(m.groups())] = p
        require(self.maps, "No native pooled z maps")
        self.refhash = sha(t1)
        self.inputs_hash = {p.name: sha(p) for p in self.inputs}
        self.key = None

    def select(self, key):
        if key == self.key:
            return
        require(key in self.maps, f"Unknown pooled map {key}")
        p = self.maps[key]
        source, data = read_image(p, True)
        # Verify the nonzero functional footprint before interpolating the overlay.
        to_t1 = np.linalg.inv(self.ref.affine) @ source.affine
        vox = np.argwhere(data != 0)
        require(len(vox) > 100, "Empty map")
        overlap = ndi.map_coordinates(
            self.brain.astype(np.uint8), apply_affine(to_t1, vox).T, order=0
        ).mean()
        require(overlap > 0.80, f"Only {overlap:.1%} of nonzero map voxels inside T1 brain mask")
        z = ndi.affine_transform(data, np.linalg.inv(to_t1), output_shape=self.ref.shape, order=1)
        require(np.count_nonzero(z[self.cortex]) > 0.65 * self.cortex.sum(), "Low cortical coverage")
        prefix = p.name.removesuffix("_stat-z.nii.gz")
        runs = []
        for run in sorted(p.parent.glob(prefix + "*_stat-z.nii.gz")):
            if re.fullmatch(
                re.escape(prefix) + r"(?:_ses-[a-zA-Z0-9]+)?_run-\d+_stat-z.nii.gz", run.name
            ):
                img, values = read_image(run, True)
                runs.append((run, np.linalg.inv(img.affine) @ self.ref.affine, values))
        self.key, self.z, self.runs = key, z, runs
        self.map_hash = {f.name: sha(f) for f in [p] + [r[0] for r in runs]}
        self.map_info = {
            "key": key,
            "source_shape": source.shape,
            "source_affine": source.affine.tolist(),
            "source_units": source.header.get_xyzt_units()[0],
            "nonzero_inside_brain": float(overlap),
        }

    def components(self, region, threshold):
        require(region in self.parcels, "Unknown cortical parcel")
        require(np.isfinite(threshold) and threshold > 0, "Use a positive display threshold")
        vox = np.argwhere(self.labels == LABELS[region])
        start = vox.min(0)
        crop = tuple(slice(a, b + 1) for a, b in zip(start, vox.max(0)))
        z = self.z[crop]
        ids, n = ndi.label((self.labels[crop] == LABELS[region]) & (z >= threshold))
        if not n:
            return []
        sizes = np.bincount(ids.ravel())
        peaks = ndi.maximum_position(z, ids, np.arange(1, n + 1))
        return [
            (int(sizes[i]), (start + peaks[i - 1]).tolist())
            for i in sorted(range(1, n + 1), key=lambda i: -sizes[i])
        ]

    def evidence(self, ijk):
        return {
            p.name: float(ndi.map_coordinates(a, apply_affine(x, ijk)[:, None], order=1, cval=np.nan)[0])
            for p, x, a in self.runs
        }

    def ras(self, ijk):
        return apply_affine(self.ref.affine, ijk).tolist()

    def voxel(self, ras):
        p = apply_affine(np.linalg.inv(self.ref.affine), ras)
        require(
            p.shape == (3,) and np.all(p >= 0) and np.all(p <= np.array(self.ref.shape) - 1),
            "Point is outside the T1",
        )
        return tuple(np.rint(p).astype(int))

    def draft(self, region, threshold, point=None, spacing=10.0, size=3):
        require(size in (1, 3, 5) and 0 < spacing <= 30, "Use 1, 3 or 5 rows and a valid spacing")
        require(np.isfinite(threshold) and threshold > 0, "Invalid display threshold")
        auto = point is None
        if auto:
            components = self.components(region, threshold)
            require(components, f"No component in {region} at z ≥ {threshold:g}")
            point = components[0][1]
        require(
            len(point) == 3
            and all(
                isinstance(v, (int, np.integer)) and 0 <= v < d for v, d in zip(point, self.ref.shape)
            ),
            "Invalid voxel",
        )
        ijk = tuple(point)
        require(
            region in self.parcels and self.labels[ijk] == LABELS[region],
            "Click inside the selected parcel",
        )
        require(self.z[ijk] >= threshold, "Click within the highlighted functional ROI")
        ras = self.ras(ijk)
        item = {
            "map_hash": self.map_hash,
            "t1_sha256": self.refhash,
            "region": region,
            "ras": ras,
            "key": self.key,
            "threshold": threshold,
            "selection": "largest component peak" if auto else "reviewer point",
            "z": float(self.z[ijk]),
            "run_z": self.evidence(ijk),
            "size": size,
            "spacing": spacing,
        }
        if size > 1:
            item["axes"] = plane(self.brain, ijk).tolist()
            for _, _, pt in grid_points(item):
                self.voxel(pt)
        return item


def check_landmarks(study, landmarks):
    if not landmarks:
        return
    require(set(landmarks) == set(LANDMARKS), "Mark all four landmarks or leave them for the navigator")
    for p in landmarks.values():
        ijk = study.voxel(p)
        require(not study.brain[ijk], "Landmark is inside the brain mask")
    bridge, tip, left, right = (landmarks[k] for k in LANDMARKS)
    require(
        left[0] < min(bridge[0], tip[0])
        and right[0] > max(bridge[0], tip[0])
        and bridge[2] > tip[2]
        and tip[1] > bridge[1] > max(left[1], right[1]),
        "Check landmark sides and nose positions",
    )


def write_checksums(folder):
    if (folder / "DRAFT.bsproj").is_file():
        shutil.copy2(Path(__file__).with_name("Relink.command"), folder / "Relink.command")
    files = sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.name != "SHA256SUMS" and not p.name.startswith(".")
    )
    (folder / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in files))


def package(folder):
    """Publish only checked files, with one enclosing directory for the navigator."""
    dest = folder.parent / (folder.name + ".zip")
    names = ["SHA256SUMS"]
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(Path(name).name == name and not (folder / name).is_symlink(), "Invalid bundle path")
        require(sha(folder / name) == digest, f"{name} has changed")
        names.append(name)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        archive = Path(tmp) / "transfer.zip"
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for name in names:
                z.write(folder / name, folder.name + "/" + name)
        archive.chmod(0o600)
        with zipfile.ZipFile(archive) as z:
            require(z.testzip() is None, "Transfer archive failed its integrity check")
        os.link(archive, dest)
    return dest


def export(study, items, landmarks, out, native=True):
    require(items, "Choose a cortical region and add a candidate first")
    check_landmarks(study, landmarks)
    out = Path(out).resolve()
    require(not out.exists(), "Choose a new output directory. Existing drafts are never overwritten.")
    require(not (out.parent / (out.name + ".zip")).exists(), "Transfer archive already exists")
    out.mkdir(mode=0o700, parents=True)
    try:
        _write(study, items, landmarks, out)
    except Exception:
        shutil.rmtree(out)
        raise
    if native:
        from brainsight_v17 import build

        build(out)
        require((out / "DRAFT.bsproj").is_file(), "Native writer did not produce DRAFT.bsproj")
    write_checksums(out)
    package(out)
    return out


def _write(study, items, landmarks, out):
    sub = "sub-" + study.subject
    anatomy = sub + "_T1w.nii"
    save_nii(out / anatomy, study.t1, study.ref)
    plan = {
        "subject": study.subject,
        "anatomy": anatomy,
        "overlays": [],
        "targets": [],
        "grids": [],
        "landmarks": [{"name": k, "ras": v} for k, v in landmarks.items()],
        "status": "RESEARCH DRAFT. Requires independent review. No coil poses or registration.",
        "frame": "native NIfTI scanner RAS+ mm",
        "affine": study.ref.affine.tolist(),
        "t1_sha256": study.refhash,
        "maps": [],
        "selection": items,
    }
    sources = list(study.inputs)

    def overlay(name, array, kind, lo, hi):
        file = sub + "_" + name + ".nii"
        save_nii(out / file, array, study.ref)
        plan["overlays"].append({"file": file, "name": name, "kind": kind, "min": lo, "max": hi})

    atlas = np.zeros(study.labels.shape, np.uint8)
    lines = ["index\tFreeSurfer_ID\tparcel"]
    for i, region in enumerate(study.parcels, 1):
        atlas[study.labels == LABELS[region]] = i
        lines.append(f"{i}\t{LABELS[region]}\t{region}")
    (out / "atlas.tsv").write_text("\n".join(lines) + "\n")
    overlay("aparc", atlas, "atlas", 0, len(study.parcels))
    nodes = ["grid\tcolumn\trow\tR_mm\tA_mm\tS_mm\taparc\tz\tin_functional_ROI"]
    done = set()
    for n, item in enumerate(items, 1):
        key = item["key"]
        study.select(key)
        threshold = item["threshold"]
        region = item["region"]
        p = study.voxel(item["ras"])
        require(
            item["map_hash"] == study.map_hash and item["t1_sha256"] == study.refhash, "Stale map or T1"
        )
        require(
            np.allclose(study.ras(p), item["ras"])
            and study.labels[p] == LABELS[region]
            and np.isclose(study.z[p], item["z"])
            and study.z[p] >= threshold,
            "Stale selection",
        )
        ident = f"{n:02d}_{region}"
        from brainsight_picker import grid_png, review_png

        review_png(study, item, out / f"review_{ident}.png")
        if (key, threshold) not in done:
            overlay(
                f"{n:02d}_" + key.replace("/", "_"),
                study.z,
                "z",
                threshold,
                max(float(study.z.max()), threshold + 0.1),
            )
            sources.extend([study.maps[key]] + [r[0] for r in study.runs])
            plan["maps"].append(study.map_info)
            done.add((key, threshold))
        roi = (study.labels == LABELS[region]) & (study.z >= threshold)
        overlay("ROI_" + ident, roi.astype(np.uint8), "roi", 0, 1)
        plan["targets"].append({"name": "DRAFT_" + ident, "ras": item["ras"]})
        if item["size"] > 1:
            grid_png(study, item, out / f"grid_{ident}.png")
            grid = {k: item[k] for k in ("size", "spacing", "axes", "ras")}
            grid["name"] = "GRID_" + ident
            plan["grids"].append(grid)
            for i, j, ras in grid_points(grid):
                v = study.voxel(ras)
                z = ndi.map_coordinates(
                    study.z, apply_affine(np.linalg.inv(study.ref.affine), ras)[:, None], order=1
                )[0]
                nodes.append(
                    "\t".join(
                        [
                            grid["name"],
                            str(i),
                            str(j),
                            *(f"{x:.4f}" for x in ras),
                            NAMES.get(study.labels[v], "-"),
                            f"{z:.3f}",
                            str(int(roi[v])),
                        ]
                    )
                )
    (out / "grid.tsv").write_text("\n".join(nodes) + "\n")
    plan["sources"] = {p.name: sha(p) for p in sources}
    expected = study.inputs_hash.copy()
    for item in items:
        expected.update(item["map_hash"])
    require(expected == plan["sources"], "Source files changed. Restart the planner.")
    plan["images"] = {p.name: sha(p) for p in sorted(out.glob("*.nii"))}
    (out / "plan.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    (out / "READ-ME.txt").write_text(f"""RESEARCH DRAFT  |  {sub}  |  Brainsight 2.3.12
Keep this folder together. T1 includes the face. Transfer only on approved systems.
If DRAFT.bsproj is absent, this is an image bundle only. Otherwise use 2.3.12 only.
On the navigator run Relink.command before opening LOCAL-DRAFT.bsproj. If Swift is
unavailable, open a copy of DRAFT.bsproj and locate the images manually.
Relink images by exact filename if prompted. Check plan.json image hashes.
Compare left/right and anatomical features at multiple slices with the source MRI.
Check each marker against the NIfTI scanner RAS coordinates and atlas label in plan.json.
Atlas labels are in atlas.tsv. ROI masks use the positive display threshold, uncorrected.
grid.tsv describes flat draft locations. Some lie outside cortex or the ROI. Inspect each.
Image landmarks entered: {len(landmarks)}. Confirm all four on the individual MRI and
perform and independently verify subject registration at the navigator every visit.
No coil position, orientation, stimulation parameters, or causal conclusion is supplied.
Stop if any file, alignment, landmark, grid or coordinate is ambiguous.
""")


def restore(study, path):
    saved = json.loads(Path(path).read_text())
    require(
        saved["subject"] == study.subject and saved["t1_sha256"] == study.refhash,
        "Saved plan belongs to a different participant or anatomy",
    )
    marks = {l["name"]: l["ras"] for l in saved["landmarks"]}
    check_landmarks(study, marks)
    return marks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject")
    parser.add_argument("--derivatives", type=Path, default=ROOT / "derivatives")
    parser.add_argument(
        "--anat-session", help="Only if the selected T1 is the GLM reference, e.g. ses-01"
    )
    parser.add_argument("--map", default=DEFAULT_MAP, help="task/contrast")
    parser.add_argument("--list", action="store_true", help="List available maps and parcel names")
    parser.add_argument("--region", action="append", help="Repeat to batch draft largest-component peaks")
    parser.add_argument("--threshold", type=float, default=3.1)
    parser.add_argument("--size", type=int, choices=[1, 3, 5], default=3)
    parser.add_argument("--spacing", type=float, default=10)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reuse-landmarks", type=Path, help="plan.json with exactly matching T1 hash")
    parser.add_argument("--images-only", action="store_true")
    args = parser.parse_args()
    study = Study(args.subject, args.derivatives, args.anat_session)
    if args.list:
        print("\n".join(study.maps), "\n", ", ".join(study.parcels))
        return
    marks = restore(study, args.reuse_landmarks) if args.reuse_landmarks else {}
    study.select(args.map)
    if args.region:
        require(args.out, "Supply --out with --region")
        items = [
            study.draft(r, args.threshold, spacing=args.spacing, size=args.size) for r in args.region
        ]
        print(export(study, items, marks, args.out, not args.images_only))
    else:
        from brainsight_picker import run

        run(study, args, marks)


if __name__ == "__main__":
    main()
