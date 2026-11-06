# fMRI preprocessing pipeline for pilot participants

## Preprocessing

- **QC:** MRIQC 24.0.2 (image-quality metrics)
- **Anatomy:** fMRIPrep 25.2.7; cortical surfaces from the T1w with FreeSurfer 7.3.2
- **BOLD:**
  - Slice-timing correction (to each volume's midpoint)
  - Head-motion correction
  - Susceptibility distortion correction
  - Boundary-based registration to each participant's T1w (FreeSurfer bbregister)
- **Output spaces:** native T1w; MNI152NLin2009cAsym at 2 mm
- **Distortion correction:**
  - sub-NNC003: PEPOLAR (AP/PA spin-echo pair)
  - sub-NNC001, sub-NNC002: fieldmap-less SyN; their spin-echo fieldmaps have the same phase-encoding direction as the BOLD, so I couldn't use them
- **Event timing:**
  - Onsets are measured from the first saved volume, with a trigger delay of 0 TR
  - The task logs say the trigger comes one TR after the first volume, but the onset-timing fits don't support that
  - The best-fitting shift is most often -1.13 s (half a TR earlier), which a hemodynamic response faster than the SPM HRF could also explain
  - So 0 TR is provisional
  - Events that start after the last volume are dropped

## First-level models

- **Model:** GLM per task and participant, native T1w space, nilearn
- **Regressors:** consecutive trials of the same condition merged into blocks; SPM hemodynamic response function
- **Smoothing:** 5 mm FWHM Gaussian, per run
- **High-pass:** cosine drift regressors, 128 s cutoff; 256 s for the production localizer (ProdLoc), whose block order places a condition's two blocks up to 386 s apart
- **Noise model:** AR(1)
- **Confounds:**
  - 12 motion parameters (six rigid-body parameters and their derivatives)
  - First 5 aCompCor components (principal components of white-matter and CSF signal)
  - One spike regressor per volume with framewise displacement (FD, volume-to-volume head motion) above 0.9 mm
  - ProdLoc only: on-screen instruction before each block
- **Baseline:** control and fixation (not modeled)
- **Across runs:** fixed effects
- **Contrasts:** Table 1

| Task | Contrast | Compares | Figure |
|---|---|---|---|
| ALM semantic | language > control | semantic matching vs symbol matching | [map](figures/task-almsemanticvisual_contrast-language_gt_control.png) |
| ALM rhyme | language > control | rhyme judgment vs symbol matching | [map](figures/task-almrhymevisual_contrast-language_gt_control.png) |
| ALM sentence completion | task > control | covert sentence completion vs scrambled text | [map](figures/task-almsentencecompletion_contrast-task_gt_control.png) |
| ALM word generation | task > control | covert word generation vs symbol viewing | [map](figures/task-almwordgeneration_contrast-task_gt_control.png) |
| Reading | sentences > nonwords | reading sentences vs nonword strings | [map](figures/task-readinglocalizer_contrast-sentence_gt_nonword.png) |
| Auditory | intact > degraded | listening to intact vs degraded speech | [map](figures/task-auditorylocalizer_contrast-intact_gt_degraded.png) |
| ProdLoc | sentence production > fixation | covert sentence production vs fixation | [map](figures/task-production_contrast-sprod_gt_fix.png) |
| ProdLoc | articulation > fixation | covert nonword articulation vs fixation | [map](figures/task-production_contrast-artic_gt_fix.png) |
| ProdLoc | sentence > word production | covert sentence vs word production | [map](figures/task-production_contrast-sprod_gt_wprod.png) |

**Table 1.** Contrast mapped for each task. *The Figure column links each contrast's map.*

## Validation

`code/validate.py`:

- **Sensory/motor checks:** button presses, sounds, and written words activate motor, auditory, and visual cortex; 8 of 9 pass (exception: NNC003's sound check, from badly inserted earbuds)
- **Label-shuffle null test:** see Caveats
- **Onset timing check:** see Event timing

## Maps

- Figure 1: each localizer's z-map on every participant's inflated cortex
- **ALM semantic (language > control):** left frontal and temporal in all 3 participants; control > language mostly right hemisphere and occipital
- **ALM rhyme:** left frontal in all 3 participants; left temporal and parietal clusters clearest in NNC001; NNC003's map smaller
- **ALM sentence completion (NNC001, NNC003):** bilateral, stronger on the left
- **ALM word generation (NNC001 only):** bilateral frontal and precentral
- **Reading (sentences > nonwords):** left inferior frontal and temporal clusters in NNC002, NNC003; almost nothing in NNC001
- **Auditory (intact > degraded):** bilateral superior temporal in NNC001, NNC002; little in NNC003
- **ProdLoc sentence production > fixation:** bilateral sensorimotor in NNC001, NNC002; strongest in left frontal and precentral in NNC003; visual cortex in all three because every condition is presented on screen
- **ProdLoc articulation > fixation:** bilateral sensorimotor in NNC001, NNC002; weak in NNC003, who had one ProdLoc run
- **ProdLoc sentence > word production:** inconsistent across participants and runs (see Caveats)

![Each localizer's map on every participant's inflated cortex](figures/overview.png)

**Figure 1.** Fixed-effects z-maps sampled between each participant's white and pial surfaces, on the inflated cortex. One row per contrast, one column pair per participant. Shown where |z| > 3.1 (uncorrected); color scale to ±10, warm positive, cool negative.

## Caveats

- **Threshold:** maps are uncorrected at z > 3.1
- **Null test:**
  - With block labels shuffled, 2.8x-10.4x the expected 0.10% of voxels pass threshold under AR(1), worst for ProdLoc
  - Switching to AR(3) doesn't help (5.0x-18.6x)
  - So the maps contain more false positives than the threshold implies
- **Reading localizer:**
  - NNC001 has no reliable map: 0.16% of brain voxels pass threshold, fewer than its median shuffled map (0.27%)
  - In all 3 participants, the real map has no more voxels above threshold than the 95th percentile of shuffled maps
  - So the left clusters in NNC002 and NNC003 could be noise
- **Sentence > word production:**
  - Little overlap between runs: Dice 0.06 in NNC001, 0.07 in NNC002
  - In all 3 participants, the real map has no more voxels above threshold than the 95th percentile of shuffled maps
  - So this contrast can't be told apart from noise
- **NNC003 right auditory response:** weak; peak z 3.38 in right Heschl's gyrus, below the sound check's threshold of 4 (left: 5.96); the earbuds weren't inserted properly, which fits a sound response that is weak on both sides and stronger on the left
- **Comparisons:** the protocol was still changing across the 3 pilots, so I don't compare them

## Code

Repository: https://github.com/molinzhao27/fmri-language-localizers (private)

- `README.md`: setup and pipeline steps
- `code/process_subject.sh`: runs the pipeline for one participant
- `code/surface_figures.py`: draws the figures
