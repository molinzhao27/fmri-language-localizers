# Stroke lesion segmentation

Optional and off by default. `code/process_subject.sh --lesion LABEL` segments a chronic stroke lesion
from the T1w before fMRIPrep. The mask then shapes registration, resting-state denoising, QC tables,
surface panels, the 3D viewer and the report. Healthy controls run without `--lesion`, and their
outputs do not change.

## Method (replica of Truzman, Lambon Ralph & Halai, 2026)

`code/lesion_seg.py` reproduces the nnU-Net v2.3.1 inference of Truzman, Lambon Ralph & Halai (2026,
*Brain Communications*, fcag457). The upstream code is
[AjayHalai/Lesion-Segmentation-nnUNet](https://github.com/AjayHalai/Lesion-Segmentation-nnUNet)
(`scripts/run_lesionseg.sh`, `probabilities_to_file.py`, `mask_prediction.py`).

| Step | Chronic T1w (default) | Acute (`--acute --dwi D --adc A`) |
|---|---|---|
| Model | `Dataset013_ATLASv2` (ATLAS v2) | `Dataset110_SOOPDWI` (SOOP), `_0000` = DWI trace, `_0001` = ADC |
| Architectures | `3d_fullres` (`MODEL_1`) and `3d_fullres_resenc` (`MODEL_2`). Both use `nnUNetTrainer` and `nnUNetPlans`, folds `0 1 2 3 4`, and `--save_probabilities` | same |
| Ensemble | `nnUNetv2_ensemble -i MODEL_1 MODEL_2 -o ENSEMBLE` | same |
| Postprocessing | `nnUNetv2_apply_postprocessing` with the `ensembles/ensemble___…3d_fullres___…3d_fullres_resenc___0_1_2_3_4/` `postprocessing.pkl` and `plans.json` | same |
| Probability map | Mean of `probabilities[1]` from both models, as float32 | same |
| Brain restriction | `ants.abp_n4` on the input, SynthStrip (`synthstrip.1.pt`), then `(pred * brain > 0)` as uint8 | same, on the DWI trace |

Here, the nnU-Net worker counts `-npp`, `-nps` and `-np` are at most 2, because one case is segmented at
a time (upstream used 12). `-device` is `cuda` when PyTorch can run on the GPU and `cpu` otherwise.
Choose it explicitly with `--device`. `OPENBLAS` and `GOTO` threads are set to 2 as upstream. `OMP`
threads are 2 on a GPU and `--threads` (default 12) on the CPU.

`--no-brain-mask` skips N4 and SynthStrip and keeps the postprocessed prediction as it is. Use it when
SynthStrip cuts into the lesion. The run warns when masking removes more than 25% of the predicted
voxels. The metrics and the report then say that no brain mask was applied, and % brain is not
available.

**Voxel order.** nnU-Net ignores the image affine and was trained on volumes stored in x, y, z order. A
T1w stored in another axis order, such as sagittal slices first, is therefore permuted to RAS for
inference. The mask, probability map and brain mask are put back on the stored grid by the inverse
permutation, without resampling. Images that differ only by mirrored axes, such as LAS, are passed on
unchanged. `inference_axes` in the metrics records both orientations, for example
`{"stored": "PSR", "used": "RAS"}`. Masks made from permuted images before this was added have no
`inference_axes` and should be segmented again.

This replica fixes two upstream path bugs. Upstream, `probabilities_to_file.py` reads
`$tmpdir/MODEL_1` instead of `$tmpdir/$sub/MODEL_1`. Upstream, `mask_prediction.py` masks a file in
`$tmpdir` instead of the postprocessed prediction in `$tmpdir/$sub/PP`. Here, both steps read this
case's `MODEL_1`, `MODEL_2` and `PP` folders.

The probability map is written without SimpleITK. nnU-Net stores probabilities as `(class, z, y, x)`,
which is the `sitk.GetArrayFromImage` order. The `(2, 1, 0)` transpose gives the nibabel `(x, y, z)`
order. The affine is built from `sitk_stuff` (spacing, origin and an LPS direction, converted to RAS).
This matches upstream's `GetImageFromArray`, then `WriteImage`, then `nib.load`. When SimpleITK is
installed, the tests check this. Inference fails if the probability map, the prediction or the brain
mask are not on the voxel grid given to the models.

The acute model is included for completeness. The upstream acute script is not in the public
repository. Here, the acute model uses the same ensemble and masking, with SynthStrip applied to the
DWI trace (the `_0000` channel that upstream `mask_prediction.py` would pick up). Acute outputs stay
in DWI space under `lesion/sub-<label>/dwi/` and never become the active T1w mask.

## Outputs

These files are written to `derivatives/lesion/sub-<label>/`. Paths in the JSON files are relative
to the project root.

| File | Content |
|---|---|
| `anat/sub-<label>_space-T1w_desc-nnunet_mask.nii.gz` | Binary uint8 (0/1) on the input T1w grid |
| `anat/sub-<label>_space-T1w_desc-nnunet_probseg.nii.gz` | Float32 mean probability of the two architectures |
| `anat/sub-<label>_space-T1w_desc-synthstrip_mask.nii.gz` | SynthStrip brain mask (the % brain denominator) |
| `anat/sub-<label>_space-T1w_desc-reviewed_mask.nii.gz` | Optional human-edited mask. It always takes precedence and is never written or deleted by the pipeline |
| `anat/sub-<label>_space-T1w_desc-{nnunet,reviewed}_metrics.json` | Metrics for that mask (schema below) |
| `anat/sub-<label>_desc-lesion_qc.png` | Axial, coronal and sagittal T1w slices through the largest component of the active mask (red fill, yellow outline, and a cyan contour where the probability reaches 0.2) |
| `surf/sub-<label>_hemi-{L,R}_space-fsnative_desc-lesion_mask.func.gii` | Float32 0/1 per fsnative vertex (see below) |
| `surf/sub-<label>_hemi-{L,R}_space-fsnative_desc-lesionFraction_stat-frac.func.gii` | Fraction of the sampled depths in the lesion |

The metrics JSON contains these keys:

- Model: `schema_version` (1), `subject`, `source` (`nnunet` or `reviewed`), `model_dataset`,
  `nnunet_version`, `configs`, `folds`, `plans`, `trainer` and `modality`.
- Brain mask: `brain_masked`, `brain_mask_voxels_removed`, `brain_volume_cm3` and `pct_brain_volume`.
- Files: `input_t1w`, `input_t1w_sha256`, `mask_path`, `mask_sha256`, `probseg_path` and
  `probseg_sha256`.
- Size: `voxel_count`, `volume_mm3`, `volume_cm3` and `hemisphere_cm3`. Left and right are split at
  `hemisphere_x_mid_mm`, the centre of the brain mask (`hemisphere_basis` = `brain_centroid_ras_x`), or
  at scanner x = 0 without a brain mask (`scanner_ras_x`).
- Components: `component_count` and `components` (26-connected, largest first, each with its centroid
  in scanner RAS).
- Cautions: `small_lesion_lt20cm3`, `very_small_lesion_lt10cm3` and `caution_flags`.
- Scan quality: `mriqc_t1w`, the MRIQC values `snr_total`, `cnr`, `efc`, `fber`, `fwhm_avg`, `inu_med`,
  `qi_1` and `cjv` when Step 1 produced them.

Automated runs also record the exact `nnunet_commands`, the `device`, the input hashes and
`inference_axes`. Reviewed metrics record `reviewed_from_sha256`, the automated mask that was reviewed.

**Surface projection.** `lesion_seg.py project` samples the active mask at 5 points along each vertex's
white-to-pial line (fractions 0, 0.25, 0.5, 0.75 and 1). It uses scanner RAS, the inverse mask
affine and the nearest voxel. A vertex is a lesion vertex when any point lands in the lesion.
fMRIPrep's `from-orig_to-T1w` transform is applied when it exists (averaged T1ws). Each GIFTI records
`LesionSource` and `LesionMaskSHA256`. A projection that predates the active mask is refused until it
is regenerated.

## How the mask is used downstream

- **fMRIPrep:** `preprocess.py` hard-links the active mask into each generated BIDS view as
  `<T1w entities>_label-lesion_roi.nii.gz`. fMRIPrep then uses it as a cost-function mask in the ANTs
  T1w-to-MNI registration. `rawdata/` is never modified. The view folder gets a `lesion.json` record.
  The plan JSON gains `lesion_mask` and `lesion_source`. Preprocessing stops if the mask was segmented
  from a different T1w or is on another grid.
- **Resting state:** When a lesion projection exists, the cortical global signal used for GSR is
  computed from the vertices outside the lesion. Lesioned cortex is also left out before smoothing, so
  CSF or necrotic signal cannot spread into intact cortex, and out of the seeds. All participants use
  the unsmoothed signal for GSR, with or without a lesion. `rest_summary.tsv` gains
  `lesion_overlap_pct` and `contra_lesion_overlap_pct` (percentages of the vertices of the seed and of
  its homolog) and `lesion_flagged` (seed overlap of at least 25%). A seed with fewer than 5 intact
  vertices in every run gets `status` = `lesioned_empty` and no maps.
  `sub-<label>_rest_lesion.json` records the same values and the excluded vertex counts.
- **Regional QC:** `spatial.tsv` gains `lesion_pct`, the percentage of parcel cortical area in the
  lesion.
- **Surface panels and 3D viewer:** Lesioned cortex gets purple cross-hatching, distinct from the gray
  hatching for no data or weak BOLD signal (below 40% of the median). The viewer has a **Lesion**
  checkbox and a `Lesion: yes/no` readout.
- **Report:** The report gains a *Lesion Segmentation & QC* section. It shows the source, volume,
  % brain, L/R split, components, MRIQC T1w metrics and the QC figure. It also carries the small-lesion
  caution banner and the periventricular review reminder. `package_reports.py` bundles the QC PNG,
  but never the masks, probability map or metrics.
- **Checks and sync:** `check_outputs.py verify` fails on stale or inconsistent lesion outputs. It is
  silent for subjects without a lesion folder. `sync_from_pc.sh` copies `lesion/sub-*/` without
  `--delete`, and explicitly excludes any existing local `*_desc-reviewed_mask.nii.gz` so a mask
  reviewed on the Mac can never be overwritten regardless of timestamps. It also mirrors fMRIPrep's
  `*_from-orig_to-T1w_mode-image_xfm.txt` so the native viewer stays aligned with PC projections.

Without any lesion mask, every one of these outputs is unchanged.

## Setup: container and weights

1. Build the image (Python 3.11, PyTorch 2.0.0 with CUDA 11.8 wheels, nnU-Net v2.3.1, ANTsPy, nipreps
   SynthStrip, nibabel and SimpleITK). This needs root or `--fakeroot`:
   ```bash
   code/pull_containers.sh --lesion        # builds $CONTAINERS/nnunet-lesion.sif from code/nnunet_lesion.def
   ```
   Upstream leaves the supporting libraries unpinned. The `.def` pins them, and the image keeps its
   `pip freeze` in `/opt/lesion_env_freeze.txt`.
2. Download the authors' pretrained models from the Cambridge OneDrive folder linked in the upstream
   README. This is the `Lesion-Segmentation-nnUNet` folder: its `results/` folder and
   `work/synthstrip.1.pt`. The weights are not redistributed here and must stay out of git. Place
   them like this:
   ```
   $SOFTWARE/models/nnunet_lesion/results/Dataset013_ATLASv2/
       nnUNetTrainer__nnUNetPlans__3d_fullres/{dataset.json,plans.json,fold_0..4/checkpoint_final.pth}
       nnUNetTrainer__nnUNetPlans__3d_fullres_resenc/{...}
       ensembles/ensemble___nnUNetTrainer__nnUNetPlans__3d_fullres___nnUNetTrainer__nnUNetPlans__3d_fullres_resenc___0_1_2_3_4/{postprocessing.pkl,plans.json}
   $SOFTWARE/models/nnunet_lesion/results/Dataset110_SOOPDWI/...     (acute, optional)
   $SOFTWARE/models/nnunet_lesion/synthstrip.1.pt
   ```
   Set `NNUNET_RESULTS` and `SYNTHSTRIP_MODEL` to use other locations.
3. Record checksums once, right after the download. On later runs, `check-models` verifies every
   listed file of the model in use:
   ```bash
   (
     cd "$SOFTWARE/models/nnunet_lesion/results"
     models=(Dataset013_ATLASv2)
     [[ -d Dataset110_SOOPDWI ]] && models+=(Dataset110_SOOPDWI)
     find "${models[@]}" -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
     sha256sum ../synthstrip.1.pt > ../synthstrip.sha256     # check with: sha256sum -c ../synthstrip.sha256
   )
   python3 code/lesion_seg.py check-models                  # or inside the image; exit 1 lists problems
   ```
   Keep a copy of `SHA256SUMS` with the project records, so a later download can be compared against
   it.

## Running

```bash
code/process_subject.sh --lesion P001          # step 1.5 runs between MRIQC and fMRIPrep
code/process_subject.sh --reuse-lesion P001    # existing or reviewed mask, no inference
code/run_lesion_seg.sh P001 --device cpu       # inference only (adds --nv when a GPU is visible)
python3 code/lesion_seg.py run P001 --dry-run  # print the exact nnU-Net commands and model problems
```

With `--lesion`, `process_subject.sh` backs up only generated lesion files. It restores them if a
later step fails, unless fMRIPrep has already finished with the new mask: then both stay, so that they
match for `--reuse-preproc`. It never moves, deletes or rolls back a `desc-reviewed_mask.nii.gz` file. When a
mask already exists, every run refreshes its metrics. Full runs (without `--fast`) also regenerate
the fsnative projection after fMRIPrep.

## Human review

1. Open the QC figure (`anat/sub-<label>_desc-lesion_qc.png`) and the report section. Then check the
   mask on the T1w in all three planes, for example in fMRIViewer or FSLeyes.
2. Save corrections as `anat/sub-<label>_space-T1w_desc-reviewed_mask.nii.gz`. Use the exact input
   T1w grid/affine and strict binary values `0` and `1` (binarize `0/255` masks before running).
3. Run `image_python code/lesion_seg.py metrics P001` to write `desc-reviewed_metrics.json` and redraw
   the QC figure. Then run `code/process_subject.sh --reuse-lesion …` (without `--reuse-preproc` if
   registration must use the updated mask). Stale metrics, missing projections, or mismatched
   registration provenance are refused until regenerated.
4. If the T1w was exported or segmented again, an existing reviewed mask is refused because it was drawn
   on the earlier image. Review the new segmentation and save it over the old file. `metrics` then
   records it as a review of the current nnU-Net mask and says so. Nothing has to be deleted by hand.

## Caveats (from the paper and this implementation)

- **Small lesions:** Agreement with manual tracing falls for lesions below 20 cm³ and is lowest below
  10 cm³. The report shows a caution banner for both. Review these masks slice by slice.
- **Ventricles and periventricular tissue:** The model can label enlarged ventricles or ex vacuo
  dilatation as lesion, and can miss periventricular white-matter damage. Check these margins in
  every case.
- **Healthy controls:** The models were trained on stroke data. Any mask in a control is a false
  positive, so do not run `--lesion` on controls.
- **FreeSurfer and cavities:** Surfaces can cross, skip or wrap around a lesion cavity. The ribbon
  projection is only as good as the surfaces. Inspect `recon-all` output near the lesion before
  trusting surface-based results there.
- **T1w choice:** The mask is in the space of the first sorted T1w, the one fMRIPrep uses as its
  reference. A mask from another T1w is refused when the BIDS view is built.
- Research use only. These masks are not clinical diagnoses, and nothing here validates a
  stimulation target.
