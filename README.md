# Language and speech-production localizers: single-subject fMRI pipeline

Preprocessing and first-level analysis for a battery of language localizers (ALM semantic, rhyme,
sentence completion and word generation; EvLab reading and auditory localizers; ProdLoc speech
production; syllable sequencing), run per participant in native space. Developed on five pilot
participants (sub-NNC001 to NNC005; 3T Siemens Prisma, TR 2.26 s, 2.6 mm isotropic, multiband 2).

`docs/` has a short methods note and each task's maps on every pilot participant's cortex.
Imaging data are not in this repository.

## Steps

`code/process_subject.sh LABEL` runs these in order for one participant, in the background, and
resumes after a failure. Each step can also be run on its own.

| Step | Script | What it does |
|---|---|---|
| 1 | `run_mriqc.sh` | MRIQC 24.0.2 image-quality metrics and reports |
| 2 | `run_fmriprep.sh` | fMRIPrep 25.2.7: FreeSurfer surfaces, motion and distortion correction, slice timing, BOLD to T1w registration; outputs in T1w, MNI152NLin2009cAsym (2 mm) and on each participant's own surface (fsnative). Fieldmaps are used only when they are linked to the BOLD runs (`IntendedFor`); otherwise they are ignored and distortion is corrected without a fieldmap (SyN) |
| 3 | `shift_events.py` | analysis-ready events: onsets relative to the first volume, which is where the scanner trigger falls (a constant that the conversion added to the logged onsets, recorded as `OnsetShiftAdded_s` in the events.json, is taken off again); events outside the scan dropped |
| 4 | `run_firstlevel.sh` → `firstlevel.py` | nilearn GLMs per task in T1w space: block regressors, SPM HRF + temporal derivative, 5 mm smoothing, cosine high-pass (128 s; 256 s for ProdLoc, whose mirrored block order puts a condition's blocks ~250 s apart), AR(1), 12 motion + 5 combined-mask aCompCor + FD > 0.9 mm spike regressors, plus button-press (ALM, ProdLoc) and cue/instruction (syllableseq, ProdLoc) nuisance regressors; fixed effects across runs. Every task is also fitted without smoothing (for step 6). Then `run_surface_glm.sh` → `surface_glm.py` fits the same models on the participant's own cortical surface (medial wall masked out), smoothed 5 mm along the cortex instead of in the volume, so signal doesn't blur across the two sides of a sulcus. `--check-design` reports how much the high-pass inflates each contrast's standard error |
| 5 | `run_validate.sh` → `validate.py` | sensory/motor QC (button press checked in sensorimotor hand area and against `participants.tsv` `response_hand`, sound, written stimuli), full-rank label-shuffle null test (100 shuffles with the real design modelled, mean and median FPR; AR(1) vs AR(3)), onset-timing test (every task refit with canonical SPM HRF and onsets shifted by -4.5 to +4.5 s) |
| 6 | `run_surface_report.sh` → `surface_report.py` | the main maps (5 mm smoothed and unsmoothed) on the participant's own pial surface: six-view panels for the report, a T1w/T2w myelin map, and a standalone 3D viewer (turn, zoom, threshold, click for z-values; pick a task and any two of its conditions to compare) |
| 7 | `make_report.py` | one HTML page per participant linking every report and map |

`run_figures.sh` → `surface_figures.py` draws each task's main contrast on every participant's
inflated surface (the figures in `docs/figures/`). `package_reports.py OUT.zip` zips the report pages with everything they link to (no image volumes) for
sharing; open `index.html` after unzipping. `code/extras/` holds animation scripts that
are not part of the pipeline. `code/vendor/` has three.js r147 (MIT license), which the 3D viewer embeds
so it works offline.

## Setup

- Linux with Apptainer (`code/install_apptainer.sh`, Ubuntu) and the containers
  (`code/pull_containers.sh`).
- A FreeSurfer license at `~/.freesurfer/license.txt`.
- Paths and the machine's thread/memory budget are in `code/config.sh`. `PROJECT` is the dataset
  folder (`rawdata/` in BIDS; `derivatives/`, `work/`, `logs/` are created next to it), and
  `SOFTWARE` holds containers and caches.

```
code/process_subject.sh NNC004          # full run (~4 h with FreeSurfer)
code/process_subject.sh --fast NNC004   # no FreeSurfer surfaces (~1 h); skips steps that need them
PROJECT=/path/to/other/dataset code/process_subject.sh P001
```

Progress goes to `logs/sub-<label>_pipeline.log`, the report to `derivatives/reports/sub-<label>.html`.

### Without Apptainer: inside the Docker images

Where Apptainer is not installed, the scripts assume they are already running inside the
`nipreps/fmriprep` image (or, for `run_mriqc.sh`, the `nipreps/mriqc` image) and call the tools
directly. Start one long-lived container from each image with the dataset folder mounted, set
`PROJECT`, `SOFTWARE` and `FS_LICENSE` (path of the FreeSurfer license inside the container), and run
one job per participant so participants are processed side by side:

```
docker exec -e PROJECT=/workspace/fMRI -e SOFTWARE=/workspace/fMRI -e FS_LICENSE=/workspace/freesurfer_license.txt \
    -e TOTAL_THREADS=6 -e TOTAL_MEM_MB=9000 fmri /workspace/fMRI/code/process_subject.sh --foreground NNC004
docker exec ... fmri-mriqc /workspace/fMRI/code/run_mriqc.sh NNC004     # MRIQC has its own image
docker exec ... fmri python3 /workspace/fMRI/code/make_report.py NNC004  # again, to add MRIQC's table
```

`--foreground` keeps the run attached and writes progress to the terminal, for a job queue.
