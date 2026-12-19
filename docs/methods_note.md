# Single-subject fMRI data analysis methods

This note summarizes the preprocessing, modeling, validation, reporting, and visualization methods implemented in this repository. All primary analyses are run per participant in native T1w volume space and native cortical surface space (`fsnative`). Task and contrast configurations live in `TASKS` (`code/firstlevel.py`) and resting-state seeds live in `SEEDS` (`code/resting_state.py`).

## 1. Quality control and preprocessing

- **Raw scan QC (`code/run_mriqc.sh`):** MRIQC 24.0.2 runs on anatomical and functional scans with telemetry disabled. Long resting-state runs are processed individually.
- **BIDS view preparation (`code/preprocess.py`):** Per-visit and per-fieldmap-group BIDS views are generated under `work/passes/sub-*/` without altering `rawdata/`. The planner checks fieldmap `IntendedFor` links and opposite phase-encoding directions, verifies duplicate uncompressed images byte for byte, and strips invalid spin-echo slice times only in generated views.
- **Optional stroke lesion segmentation (`code/lesion_seg.py`, `process_subject.sh --lesion`):** Replicates the nnU-Net v2.3.1 inference of Truzman, Lambon Ralph & Halai (2026). The chronic T1w model (`Dataset013_ATLASv2`, folds 0–4) ensembles the `3d_fullres` and `3d_fullres_resenc` architectures, applies the ensemble postprocessing and restricts the mask to a SynthStrip brain mask of the N4-corrected T1w. Probabilities are averaged across the two architectures. The active mask is either a human-reviewed mask, which takes precedence, or the automated one. It is linked into the BIDS views as fMRIPrep's `_label-lesion_roi` cost-function mask and projected onto the fsnative white–pial ribbon. Details and caveats are in [lesion_segmentation.md](lesion_segmentation.md).
- **Anatomical and functional preprocessing (`code/run_fmriprep.sh`):** fMRIPrep 25.2.8 with FreeSurfer cortical surface reconstruction (using T2w pial refinement when available). BOLD preprocessing includes slice-timing correction to the midpoint of slice acquisition, head-motion estimation, susceptibility distortion correction, and 6-dof boundary-based registration (`bbregister`) to the participant's T1w.
  - **Distortion correction:** Linked opposite-polarity spin-echo pairs use PEPOLAR (FSL TOPUP via SDCFlows). Unlinked scans fall back to fieldmap-less SyN.
  - **Output spaces:** Task runs are written to native T1w, `MNI152NLin2009cAsym` (2 mm), and `fsnative` surfaces. Resting-state runs use `fsnative`.
- **Event timing (`code/shift_events.py`):** Removes the conversion offset (`OnsetShiftAdded_s` in `events.json`) so onsets are measured from the first saved volume, and drops events starting after the last volume.

## 2. Task first-level GLMs

Volume (`code/firstlevel.py`, Nilearn) and surface (`code/surface_glm.py`) GLMs are fitted per participant and task in native space.

- **Regressors:** Consecutive trials of the same condition are merged into blocks and convolved with the SPM canonical HRF plus its temporal derivative (to absorb small regional HRF latency shifts). Unmodeled control/fixation periods form the implicit baseline.
- **Spatial smoothing:** 5 mm FWHM Gaussian in native T1w volume space (plus an unsmoothed volume fit for comparison) and a separate 5 mm mesh-edge geodesic kernel on the native surface.
- **Temporal filtering and noise model:** Cosine high-pass drift terms with a 128 s cutoff (256 s for ProdLoc, whose mirrored block order separates repeated blocks by >250 s) and AR(1) prewhitening.
- **Confounds:** 12 motion terms (6 rigid-body parameters and their first differences), the first 5 combined white-matter/CSF aCompCor components, non-steady-state startup indicators, and one spike regressor per volume with framewise displacement (FD) > 0.9 mm. Reading, ALM semantic/rhyme, and ProdLoc include recorded button-press regressors where behavioral logs are available (no events are imputed). ProdLoc instruction screens and syllable-sequencing cues are modeled as nuisance regressors.
- **Pooling across runs:** Fixed effects over available runs per voxel or vertex. Coverage maps record per-voxel/vertex run counts.

| Task | Primary contrast(s) | Comparison |
|---|---|---|
| ALM semantic | `language_gt_control` | Semantic judgment vs symbol matching |
| ALM rhyme | `language_gt_control` | Rhyme judgment vs symbol matching |
| ALM sentence completion | `task_gt_control` | Covert sentence completion vs scrambled text |
| ALM word generation | `task_gt_control` | Covert word generation vs symbol viewing |
| Reading localizer | `sentence_gt_nonword` | Reading sentences vs nonword strings |
| Auditory localizer | `intact_gt_degraded` | Listening to intact vs degraded speech |
| ProdLoc (production) | `sprod_gt_fix`, `wprod_gt_fix`, `artic_gt_fix`, `sprod_gt_wprod`, `wprod_gt_artic`, `sprod_gt_scomp`, `scomp_gt_wcomp`, `sprod_gt_evsem`, `artic_gt_wcomp`, `speech_gt_comprehension` | Covert sentence/word production and nonword articulation vs fixation, reading, or event judgment |
| Syllable sequencing | `sequence_gt_unit`, `sequence_gt_rest`, `unit_gt_rest` | Whole-sequence vs single-syllable covert repetition and vs rest |

## 3. Block GLS temporal uncertainty

Because single-subject AR(1) models can underestimate variance at the block timescale, Step 5 refits the smoothed volume and surface task maps using generalized least squares (GLS) with a pooled cross-hemisphere temporal covariance shape (white noise, AR components, Gaussian kernels, and condition-specific block covariance components) and block-level residual variance scaling. When a task has multiple runs, a run-level t sensitivity map is also computed. Full model equations, simulations, rest-challenge tests, and caveats are documented in [temporal_model.md](temporal_model.md).

## 4. Resting-state functional connectivity

Native-surface seed-based connectivity (`code/resting_state.py`) uses 5 mm surface smoothing and simultaneous projection of a 0.01–0.10 Hz cosine passband with nuisance terms (up to 24 motion terms, 10 combined-mask aCompCor components, linear trend, cortical global signal and its derivative). Startup volumes and frames with FD > 0.5 mm or standardized DVARS > 1.5 (plus one adjacent frame on each side) are censored; runs losing more than 30% of frames are excluded, and remaining runs step down nuisance/padding complexity if needed to retain at least 20 residual degrees of freedom. Usable runs are combined by Fisher-z averaging weighted by residual dimension.

With a lesion projection, the cortical global signal is computed from unsmoothed normalized vertices outside the lesion (preventing smoothed lesion signal from diffusing into GSR, whereas lesion-free runs retain the original smoothed-cortex GSR), and seeds with at least 25% lesion overlap are flagged (`lesion_overlap_pct`, `lesion_flagged`). Eighteen bilateral anatomical seeds are computed from native FreeSurfer parcellations, expanding to 24 when bilateral HCP-MMP1 fsaverage annotations are supplied under `atlases/HCP-MMP1/`. Spatial comparisons exclude the seed and a 5 mm mesh buffer, and sensitivity checks test omitting global signal regression or DVARS censoring. Acquisition details and seed definitions are in [hcp_rest.md](hcp_rest.md).

## 5. Validation and diagnostics

- **Positive controls (`code/validate.py`):** Button-press motor lateralization in dorsal precentral/postcentral cortex (checked against session-level recorded hand where available), bilateral auditory response in Heschl's gyrus, and visual response in occipital cortex.
- **Timing sensitivity (`code/validate.py`):** Refits task models across half-TR onset shifts (−2 TR to +2 TR) to flag gross trigger offsets.
- **Synthetic label-shuffle diagnostics (`code/validate.py`, `code/surface_validation.py`):** Adds 100 synthetic block-contrast draws per original model across up to 8,192 common voxels (AR(1) and AR(3)) and 4,096 vertices per hemisphere (AR(1)) to measure false-positive inflation above nominal rates. GLS adds 600 synthetic draws, Gaussian-innovation simulations, within-visit run-difference checks, and resting-data challenge windows.
- **Regional and block checks (`code/block_check.py`, `code/regional_qc.py`):** Estimates unsmoothed, area-weighted per-block production responses in native regions, checks stimulus/list balance, and evaluates cortical signal dropout and alignment sensitivity.

## 6. Reports, 3D viewer, and Brainsight export

- **Surface maps, myelin proxy, and HTML report (`code/surface_report.py`, `code/make_report.py`):** Renders six-view panels on the participant's native pial surface (hatching regions with missing data, weak BOLD signal below 40% of cortical median, or partial run coverage), computes a bias-corrected T1w/T2w myelin proxy smoothed at 4 mm on the surface, and generates a per-participant HTML report (`derivatives/reports/sub-<label>.html`) with an embedded offline WebGL 3D viewer (including a straight-line ruler) and reading guide ([report_guide.html](report_guide.html)). `code/package_reports.py` bundles shareable report ZIPs without image volumes or run archives.
- **Native macOS review and export.** [fMRIViewer](../viewer/README.md) displays cortical surfaces and orthogonal T1w slices for review of task z, resting FC r, anatomical landmarks, flat or curved grids and trajectories. Both export modes provide NIfTI volumes, ROI masks, `grid.tsv`, `plan.json` and QC images. The `--images-only` path needs no Brainsight installation. Native drafts target **Brainsight 2.6b** using `viewer/engine/brainsight_v21.py` and the vendor’s `MNIICBM152-v21.bsproj` Core Data v21 template.
- **Spatial reference.** Oblique, flipped or non-1 mm T1w data are resampled onto a 1 mm RAS+ grid spanning the original voxel centres. Intensities use linear interpolation and labels use nearest neighbours. The exported affine maps this grid to scanner millimetres. The [coordinate transform](../viewer/docs/engine_contract.md#scanner-ras-to-brainsight-coordinates) reverses the first two voxel axes about their centres once, with `world = affine @ flip` and `to_internal = inv(world)` for scanner-space vertices and poses.
- **Functional display.** When available, the draft embeds bilateral **FreeSurfer Midthickness** and **FreeSurfer Pial** surfaces plus a separate, unblended **Skin** mesh. In **Targets** and **Session Perform**, **Blend in overlays** samples live volumetric maps. Midthickness samples within the cortical ribbon, reducing cerebrospinal fluid partial-volume dilution at the pial boundary. Pial preserves the full gyral and sulcal contours. A volume sample can differ from a native surface GLM or FC vertex value. Retain both readings and review threshold disagreements.
- **Verification.** Local validation covers the schema, Core Data v21 model and transfer checks. The [Brainsight protocol](../viewer/docs/brainsight.md) uses two asymmetric 3×3 phantom grids (18 nodes) and a separate synthetic surface study. Opening, overlay blending, Session Perform, save/reopen and physical tracker registration still require independent validation on the Brainsight 2.6b navigator before stimulation.

## 7. Interpretation limits

- Display thresholds (`|z| > 3.1` for task maps, `|r| > 0.25` for resting FC) are uncorrected and exploratory.
- Automated lesion masks are less reliable below 20 cm³ (and least reliable below 10 cm³), near the ventricles and periventricular white matter, and in healthy controls (any mask there is a false positive). Review them before interpreting lesion-adjacent results.
- Synthetic label-shuffle diagnostics and GLS simulations check calibration and stress-test designs; they do not supply family-wise corrected p-values for a selected cluster or peak.
- Repeated runs within a single visit share visit-level shifts (head position, alertness, distortion, stimulus order) and cannot establish cross-visit stability.
- All maps, coordinates, and Brainsight drafts are offline research outputs and are not validated for clinical or neurosurgical decision-making.
