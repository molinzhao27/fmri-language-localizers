# Language and speech-production localizers: single-subject fMRI pipeline

Preprocessing and first-level analysis for a battery of language localizers (ALM semantic, rhyme,
sentence completion and word generation; EvLab reading and auditory localizers; ProdLoc speech
production), run per participant in native space. Developed on three pilot participants
(sub-NNC001 to NNC003; 3T Siemens Prisma, TR 2.26 s, 2.6 mm isotropic, multiband 2).

`docs/` has a short methods note and each task's maps on every pilot participant's cortex.
Imaging data are not in this repository.

## Steps

`code/process_subject.sh LABEL` runs these in order for one participant, in the background, and
resumes after a failure. Each step can also be run on its own.

| Step | Script | What it does |
|---|---|---|
| 1 | `run_mriqc.sh` | MRIQC 24.0.2 image-quality metrics and reports |
| 2 | `run_fmriprep.sh` | fMRIPrep 25.2.7: FreeSurfer surfaces, motion and distortion correction, slice timing, BOLD to T1w registration; outputs in T1w and MNI152NLin2009cAsym (2 mm) |
| 3 | `shift_events.py` | analysis-ready events (onsets relative to the first volume; events after the scan dropped) |
| 4 | `run_firstlevel.sh` → `firstlevel.py` | nilearn GLMs per task in T1w space: block regressors, SPM HRF, 5 mm smoothing, cosine high-pass (128 s; 256 s for ProdLoc, whose mirrored block order puts a condition's blocks ~250 s apart), AR(1), 12 motion + 5 aCompCor + FD > 0.9 mm spike regressors; fixed effects across runs. Every task is also fitted without smoothing (for steps 6 and 7). `--check-design` reports how much the high-pass inflates each contrast's standard error |
| 5 | `run_validate.sh` → `validate.py` | sensory/motor QC (button press, sound, written stimuli), label-shuffle null test (100 shuffles with the real design modelled; AR(1) vs AR(3)), onset-timing test |
| 6 | `run_target.sh` → `target.py` | candidate cortical array zones on left precentral cortex from unsmoothed ProdLoc maps: footprints must respond vs fixation and are ranked by speech vs visually matched conditions; leave-one-run-out check of whether each site is chosen again (needs the HCP-MMP1 atlas; optional) |
| 7 | `run_surface_report.sh` → `surface_report.py` | the main maps (5 mm smoothed and unsmoothed) on the participant's own pial surface: six-view panels for the report and a standalone 3D viewer (turn, zoom, threshold, click for z-values) |
| 8 | `make_report.py` | one HTML page per participant linking every report and map |

`run_figures.sh` → `surface_figures.py` draws each task's main contrast on every participant's
inflated surface (the figures in `docs/figures/`). `code/extras/` holds animation scripts that
are not part of the pipeline. `code/vendor/` has three.js r147 (MIT license), which the 3D viewer embeds
so it works offline.

## Setup

- Linux with Apptainer (`code/install_apptainer.sh`, Ubuntu) and the containers
  (`code/pull_containers.sh`).
- A FreeSurfer license at `~/.freesurfer/license.txt`.
- Paths and the machine's thread/memory budget are in `code/config.sh`. `PROJECT` is the dataset
  folder (`rawdata/` in BIDS; `derivatives/`, `work/`, `logs/` are created next to it), and
  `SOFTWARE` holds containers, caches and `atlases/`.

```
code/process_subject.sh NNC004          # full run (~4 h with FreeSurfer)
code/process_subject.sh --fast NNC004   # no FreeSurfer surfaces (~1 h); skips steps that need them
PROJECT=/path/to/other/dataset code/process_subject.sh P001
```

Progress goes to `logs/sub-<label>_pipeline.log`, the report to `derivatives/reports/sub-<label>.html`.
