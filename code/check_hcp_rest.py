"""Screen converted AP/PA resting BOLD files against the adult HCP Lifespan Prisma export.

Pass two .nii.gz files in acquisition order per session (AP then PA).
This checks exported parameters, not scanner safety, orientation, shim or preprocessing.
"""
import argparse
import json
import math
from pathlib import Path

import nibabel as nib

# VE11C Prisma export, 2022-01-26 package, pages 15–18 and 52–55.
TARGET = {
    "RepetitionTime": 0.800, "EchoTime": 0.037, "FlipAngle": 52,
    "MultibandAccelerationFactor": 8, "PercentPhaseFOV": 100,
    "BaseResolution": 104, "ReconMatrixPE": 104, "AcquisitionMatrixPE": 104,
    "PhaseResolution": 1, "PixelBandwidth": 2290, "SliceThickness": 2,
    "EffectiveEchoSpacing": 0.00058, "TotalReadoutTime": 103 * 0.00058,
}


# Check matrix size, 2 mm isotropic voxels, and scanner export fields against HCP Lifespan
def differences(meta, shape, zooms):
    if tuple(shape) != (104, 104, 72, 488):
        yield f"matrix/frames {shape}, expected (104, 104, 72, 488)"
    if len(zooms) < 3 or any(not math.isclose(z, 2, abs_tol=0.001) for z in zooms[:3]):
        yield f"voxel spacing {zooms[:3]}, expected 2 mm isotropic"
    for field, target in TARGET.items():
        value = meta.get(field)
        tolerance = 0.01 if field in ("EffectiveEchoSpacing", "TotalReadoutTime") else 0.001
        if not isinstance(value, (int, float)) or not math.isclose(value, target, rel_tol=tolerance):
            yield f"{field} {value}, expected {target:g}"


# Validate an AP/PA resting-state pair and confirm phase-encoding polarity is P then A
def check_pair(paths):
    directions = []
    for path in paths:
        img = nib.load(path)
        meta = json.loads(path.with_name(path.name.removesuffix(".gz").removesuffix(".nii") + ".json").read_text())
        for message in differences(meta, img.shape, img.header.get_zooms()):
            yield f"{path.name} — {message}"
        pe = meta.get("PhaseEncodingDirection", "")
        if pe not in ("i", "i-", "j", "j-", "k", "k-"):
            yield f"{path.name} — missing or invalid PhaseEncodingDirection"
            continue
        axis = nib.aff2axcodes(img.affine)["ijk".index(pe[0])]
        directions.append({"P":"A", "A":"P"}.get(axis, "?") if pe.endswith("-") else axis)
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
