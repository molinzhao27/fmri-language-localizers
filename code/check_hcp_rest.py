"""Screen converted AP/PA resting BOLD files against the adult HCP Lifespan Prisma export.

Pass two .nii.gz files in acquisition order per session (AP then PA).
This checks exported parameters, not scanner safety, orientation, shim or preprocessing.
"""
import argparse
import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np

# VE11C Prisma export, 2022-01-26 package, pages 15–18 and 52–55.
TARGET = {
    "RepetitionTime": 0.800, "EchoTime": 0.037, "FlipAngle": 52,
    "MultibandAccelerationFactor": 8, "PercentPhaseFOV": 100,
    "BaseResolution": 104, "ReconMatrixPE": 104, "AcquisitionMatrixPE": 104,
    "PhaseResolution": 1, "MagneticFieldStrength": 3,
    "PixelBandwidth": 2290, "SliceThickness": 2,
    "EffectiveEchoSpacing": 0.00058, "TotalReadoutTime": 103 * 0.00058,
}
# Acceleration factors the converter writes only when they are in use: missing means off.
ABSENT_OR_ONE = ("PartialFourier", "ParallelReductionFactorInPlane")
OPPOSITE = {"L": "R", "R": "L", "P": "A", "A": "P", "I": "S", "S": "I"}
EXPECTED_SLICES = 72


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pe_direction(affine, pe):
    """Map BIDS PhaseEncodingDirection ('i'/'j'/'k' with optional '-') to an anatomical code."""
    if pe not in ("i", "i-", "j", "j-", "k", "k-"):
        return None
    axis = nib.aff2axcodes(affine)["ijk".index(pe[0])]
    return OPPOSITE.get(axis, "?") if pe.endswith("-") else axis


# Check matrix size, 2 mm isotropic voxels, and scanner export fields against HCP Lifespan
def differences(meta, shape, zooms):
    if tuple(shape) != (104, 104, EXPECTED_SLICES, 488):
        yield f"matrix/frames {shape}, expected (104, 104, {EXPECTED_SLICES}, 488)"
    if len(zooms) < 3 or any(not _is_number(z) or not math.isclose(z, 2, abs_tol=0.001) for z in zooms[:3]):
        yield f"voxel spacing {zooms[:3]}, expected 2 mm isotropic"
    for field, target in TARGET.items():
        value = meta.get(field)
        tolerance = 0.01 if field in ("EffectiveEchoSpacing", "TotalReadoutTime") else 0.001
        if not _is_number(value) or not math.isclose(value, target, rel_tol=tolerance):
            yield f"{field} {value}, expected {target:g}"
    for field in ABSENT_OR_ONE:
        value = meta.get(field)
        if value is not None and (not _is_number(value) or not math.isclose(value, 1, rel_tol=0.001)):
            yield f"{field} {value}, expected absent or 1"
    tr = meta.get("RepetitionTime")
    if len(zooms) >= 4 and _is_number(tr):
        if not _is_number(zooms[3]) or not math.isclose(zooms[3], tr, rel_tol=0.001, abs_tol=0.001):
            yield f"NIfTI TR zoom {zooms[3]} differs from JSON RepetitionTime {tr:g}"
    if "SliceTiming" in meta:
        st = meta["SliceTiming"]
        if not isinstance(st, list) or len(st) != EXPECTED_SLICES or not all(_is_number(v) for v in st):
            got = len(st) if isinstance(st, list) else type(st).__name__
            yield f"SliceTiming {got}, expected {EXPECTED_SLICES} finite slice timings"
        elif _is_number(tr) and any(v < 0 or v > tr + 1e-3 for v in st):
            yield f"SliceTiming values outside [0, RepetitionTime={tr:g}]"


# Validate an AP/PA resting-state pair and confirm phase-encoding polarity is P then A
def check_pair(paths):
    directions = []
    geoms = []
    for path in paths:
        path = Path(path)
        img = nib.load(path)
        geoms.append((tuple(img.shape), np.asarray(img.affine, dtype=float)))
        sidecar = path.with_name(path.name.removesuffix(".gz").removesuffix(".nii") + ".json")
        if not sidecar.is_file():
            yield f"{path.name} — missing JSON sidecar ({sidecar.name})"
            continue
        try:
            meta = json.loads(sidecar.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            yield f"{path.name} — unreadable JSON sidecar ({sidecar.name}): {exc}"
            continue
        for message in differences(meta, img.shape, img.header.get_zooms()):
            yield f"{path.name} — {message}"
        pe = meta.get("PhaseEncodingDirection", "")
        direction = pe_direction(img.affine, pe)
        if direction is None:
            yield f"{path.name} — missing or invalid PhaseEncodingDirection"
            continue
        directions.append(direction)
    if len(geoms) == 2:
        (shape_a, aff_a), (shape_b, aff_b) = geoms
        if shape_a[:3] != shape_b[:3]:
            yield f"AP/PA spatial grid mismatch: {shape_a[:3]} vs {shape_b[:3]}"
        if not (np.isfinite(aff_a).all() and np.isfinite(aff_b).all()) or not np.allclose(
            aff_a, aff_b, rtol=0.0, atol=1e-3
        ):
            yield "AP/PA affine mismatch: volumes do not share the same voxel grid"
    if directions != ["P", "A"]:
        yield f"phase encoding toward {directions}, expected posterior then anterior"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs=2, type=Path, metavar=("AP", "PA"))
    args = parser.parse_args()
    issues = list(check_pair(args.images))
    if issues:
        print(*issues, sep="\n")
        raise SystemExit(1)
    print("Screened BOLD fields match. Check the spin echoes and complete scanner protocol separately.")


if __name__ == "__main__":
    main()
