"""Add known surface values and menu choices to a private copy of the synthetic study."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import nibabel as nib
import numpy as np


def write_shape(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    array = nib.gifti.GiftiDataArray(np.asarray(values, dtype="<f4"), intent="NIFTI_INTENT_SHAPE")
    nib.save(nib.gifti.GiftiImage(darrays=[array]), path)


def main():
    source, destination = (Path(v) for v in sys.argv[1:])
    first = Path("firstlevel/sub-DEMO")
    original = "sub-DEMO_task-production_contrast-sprod_gt_evsem_stat-z.nii.gz"
    if not (source / first / original).is_file() or destination.exists():
        raise ValueError("Expected a synthetic study and a new fixture directory")
    shutil.copytree(source, destination)
    maps = destination / first
    temporal = maps / "temporal"
    volume = temporal / "volume/production"
    volume.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(maps / original, volume / "sprod_gt_evsem_stat-z.nii.gz")
    shutil.copyfile(maps / original, maps / original.replace("_stat-z", "_desc-unsmoothed_stat-z"))
    surface = destination / "surface/sub-DEMO"
    rest = destination / "rest/sub-DEMO"
    # Synthetic reviewed mask around the demo production peak in scanner RAS.
    t1 = nib.load(destination / "fmriprep/sub-DEMO/ses-01/anat/sub-DEMO_ses-01_desc-preproc_T1w.nii.gz")
    center = nib.affines.apply_affine(np.linalg.inv(t1.affine), [-48., -2., 26.])
    grid = np.ogrid[tuple(slice(n) for n in t1.shape)]
    mask = sum((v - c)**2 for v, c in zip(grid, center)) <= 8**2
    lesion = destination / "lesion/sub-DEMO/anat/sub-DEMO_space-T1w_desc-reviewed_mask.nii.gz"
    lesion.parent.mkdir(parents=True)
    image = nib.Nifti1Image(mask.astype(np.uint8), t1.affine)
    image.header.set_xyzt_units("mm")
    image.set_sform(t1.affine, 1)
    image.set_qform(t1.affine, 1)
    nib.save(image, lesion)
    metrics = lesion.with_name("sub-DEMO_space-T1w_desc-reviewed_metrics.json")
    metrics.write_text(json.dumps({
        "subject": "DEMO",
        "source": "reviewed",
        "mask_sha256": hashlib.sha256(lesion.read_bytes()).hexdigest(),
    }) + "\n")
    counts = {}
    for side in "LR":
        pial = destination / f"fmriprep/sub-DEMO/ses-01/anat/sub-DEMO_ses-01_hemi-{side}_pial.surf.gii"
        n = len(nib.load(pial).darrays[0].data)
        shape = f"sprod_gt_evsem_stat-z_hemi-{side}.shape.gii"
        write_shape(temporal / "surface/production" / shape, np.full(n, 5.5))
        write_shape(temporal / "surface/production" / shape.replace("_stat", "_run-t_stat"), np.full(n, -2.75))
        write_shape(maps / "surface/production" / shape, np.full(n, 4.25))
        write_shape(maps / "surface/production" / shape.replace("evsem", "fix"), np.full(n, -3.25))
        write_shape(surface / f"sub-DEMO_hemi-{side}_desc-myelin.shape.gii", np.linspace(0.7, 1.4, n))
        write_shape(surface / f"sub-DEMO_hemi-{side}_desc-boldSignal.shape.gii", np.full(n, 0.25))
        write_shape(rest / f"sub-DEMO_hemi-{side}_desc-restSignal.shape.gii", np.ones(n))
        counts[side] = np.ones(n, dtype=np.uint8)
    np.savez_compressed(surface / "sub-DEMO_task-production_desc-coverage.npz", runs=2, **counts)


if __name__ == "__main__":
    main()
