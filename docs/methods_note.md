# Language localizers in three pilot participants: methods and maps

This note describes the preprocessing, single-subject models, and activation maps for a set of language and speech-production localizers run on 3 pilot participants. The code for every step is in this repository.

## Data

We scanned 3 pilot participants (neurologically normal controls, one session each) on a 3T Siemens Prisma Fit. The BOLD acquisition used TR 2.26 s, TE 31 ms, 2.6 x 2.6 x 2.6 mm voxels, and a multiband acceleration factor of 2. We also collected 1 mm T1w (MPRAGE) and T2w (SPACE) anatomical images. Across participants we acquired 24 BOLD runs spanning 7 tasks. Table 1 lists the tasks and the number of runs per participant.

| Task | Participants' task | NNC001 | NNC002 | NNC003 |
|---|---|---|---|---|
| ALM semantic (Wilson et al. 2018) | word pairs: press if related in meaning; control: press if two symbol strings are identical | 1 | 2 | 1 |
| ALM rhyme | nonword pairs: press if they rhyme; control as in ALM semantic | 1 | 1 | 1 |
| ALM sentence completion (Black et al. 2017) | covertly produce a sentence's missing last word; control: scrambled text | 1 | – | 1 |
| ALM word generation (Black et al. 2017) | covertly generate words from a letter cue; control: look at a symbol | 1 | – | – |
| EvLab reading (Fedorenko et al. 2010) | read sentences or nonword strings, one word at a time | 1 | 2 | 1 |
| EvLab auditory (Scott et al. 2017) | listen to intact or acoustically degraded speech | 1 | 2 | 1 |
| ProdLoc (Hu et al. 2023) | covert sentence production, word production and nonword articulation; sentence and word reading; event judgment | 2 | 3 | 1 |

**Table 1.** Tasks and BOLD runs per participant. *Each cell is the number of runs; a dash means the task was not collected. The scanning protocol changed between participants, so they did not all receive the same tasks.*

All speech-production tasks used imagined (covert) articulation, with no overt movement or sound.

## Preprocessing

We ran MRIQC 24.0.2 for image-quality metrics. fMRIPrep 25.2.7 performed cortical surface reconstruction from the T1w using FreeSurfer 7.3.2, followed by slice-timing correction (to the middle of each volume's acquisition), head-motion correction, susceptibility distortion correction, and boundary-based registration of BOLD to each participant's T1w (FreeSurfer bbregister). Outputs were written in native T1w space and in MNI152NLin2009cAsym at 2 mm resolution. Distortion correction used PEPOLAR (AP/PA spin-echo pair) for sub-NNC003 and fieldmap-less SyN for sub-NNC001 and sub-NNC002, because both of their spin-echo fieldmaps were acquired in the same phase-encoding direction as the BOLD and could not be used. Event onsets are measured from the first saved volume with a trigger delay of 0 TR. The task logs describe the trigger as arriving one TR after the first volume, but button-press and onset-timing fits match best with no shift; events that start after the last acquired volume are dropped.

## First-level models

We fit a general linear model for each task and participant in native T1w space using nilearn, with no spatial normalization. Consecutive trials of the same condition were merged into blocks and convolved with the SPM canonical hemodynamic response function. We smoothed each run with a 5 mm FWHM Gaussian kernel, included cosine drift regressors with a 128 s high-pass cutoff, and used an AR(1) temporal autocorrelation model. Confound regressors included 12 motion parameters (six rigid-body parameters and their temporal derivatives), the first 5 anatomical CompCor components (aCompCor: principal components of the signal in white matter and CSF, capturing physiological noise), and one spike regressor for every volume whose framewise displacement (FD, the volume-to-volume head motion estimated from the realignment parameters) exceeded 0.9 mm. Control and fixation periods served as the unmodeled baseline. In the production localizer (ProdLoc), the on-screen instruction displayed before each block was modeled as a separate nuisance regressor. Runs of the same task were combined by fixed effects. Table 2 lists the contrast mapped for each task.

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

**Table 2.** Contrast mapped for each task. *The Figure column links each contrast's map at full size, one row per participant.*

A validation script (`code/validate.py`) checks that button presses, sounds, and written words activate motor, auditory, and visual cortex, runs a label-shuffle null test, and checks the onset timing. 13 of 15 graded checks pass; the two that don't (NNC003's sound check and one null test) are covered in the caveats below.

## Maps

Figure 1 shows each localizer's z-map on every participant's inflated cortical surface. Each row is one contrast and each column pair shows one participant's left and right hemispheres.

![Each localizer's map on every participant's inflated cortex](figures/overview.png)

**Figure 1.** Fixed-effects z-maps sampled between each participant's white and pial surfaces and shown on that participant's inflated cortical surface, lateral views of the left and right hemispheres. One row per contrast, one column pair per participant. Values are shown where |z| > 3.1 (uncorrected); the color scale runs to ±10, with warm colors for the positive direction of the contrast and cool colors for the negative direction.

The ALM semantic localizer (language > control) activates left frontal and temporal cortex in all 3 participants; the reverse direction (control > language) appears mostly in the right hemisphere and occipital cortex. The ALM rhyme localizer shows left frontal activation in all 3 participants, with left temporal and parietal clusters clearest in NNC001; NNC003's map is smaller. ALM sentence completion (NNC001 and NNC003) produces bilateral activation that is stronger on the left. ALM word generation (NNC001 only) shows bilateral frontal and precentral activation. The reading localizer (sentences > nonwords) produces left inferior frontal and temporal clusters in NNC002 and NNC003; it is essentially empty in NNC001. The auditory localizer (intact > degraded speech) activates bilateral superior temporal gyrus and sulcus in NNC001 and NNC002, with almost nothing in NNC003. ProdLoc sentence production and articulation versus fixation both activate precentral and postcentral (sensorimotor) cortex in both hemispheres, along with visual cortex because every condition is presented on screen; both contrasts are weaker in NNC003, who had a single ProdLoc run. Sentence > word production is sparse and inconsistent across participants.

Several caveats apply. The maps are uncorrected at z > 3.1. In the label-shuffle null test, the median fraction of brain voxels exceeding threshold ranged from 0.20% to 0.55% across tests, against a nominal 0.10%, so the voxelwise statistics are liberal and the maps should be read as permissive. NNC001's reading localizer shows no reliable map: 0.16% of brain voxels pass threshold, fewer than the median of its shuffled-label null (0.28%). Sentence > word production barely replicates between runs, with a Dice coefficient (the fraction of suprathreshold voxels shared by two maps relative to both maps' sizes) of 0.03 in NNC001 and 0.05 in NNC002. NNC003's right auditory response is weak: peak z of 3.38 in right Heschl's gyrus, below the sound check's threshold of 4 (left: 5.96); the cause is unknown. These are 3 pilot participants scanned under a protocol that was still changing, so we do not compare them.

## Code

See `README.md` for the pipeline steps and setup. `code/process_subject.sh` runs the whole pipeline for one participant, and `code/surface_figures.py` draws the figures.
