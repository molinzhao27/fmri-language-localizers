# Language and speech-production localizers: single-subject fMRI pipeline

Preprocessing and first-level analysis for a battery of language localizers (ALM semantic, rhyme,
sentence completion and word generation; EvLab reading and auditory localizers; ProdLoc speech
production; syllable sequencing), run per participant in native space. Developed on five pilot
participants (sub-NNC001 to NNC005; 3T Siemens Prisma, TR 2.26 s, 2.6 mm isotropic, multiband 2).

`docs/` has a short methods note and each task's maps on every pilot participant's cortex.
Imaging data are not in this repository.

## Steps

`code/process_subject.sh LABEL` runs these in order for one participant, in the background, and
keeps prior analysis products under `work/previous/`. Each step can also be run on its own.

| Step | Script | What it does |
|---|---|---|
| 1 | `run_mriqc.sh` | MRIQC on anatomy and tasks, with each long rest scan processed separately. Metric submission and telemetry are disabled. |
| 2 | `run_fmriprep.sh` | `preprocess.py` creates separate BIDS views for each visit and fieldmap group. Task outputs include T1w and MNI152NLin2009cAsym (2 mm) volumes and fsnative surfaces. Rest uses fsnative. Linked reverse-encoding pairs use PEPOLAR. Unlinked scans use SyN. Per-run summaries must confirm the intended correction. |
| 3 | `shift_events.py` | analysis-ready events: onsets relative to the first volume, which is where the scanner trigger falls (a constant that the conversion added to the logged onsets, recorded as `OnsetShiftAdded_s` in the events.json, is taken off again); events outside the scan dropped |
| 4 | `firstlevel.py`, `surface_glm.py`, `resting_state.py` | Task GLMs use an SPM HRF and derivative, 128 s cosine high-pass (256 s for mirrored production), AR(1), 12 motion terms, five combined-mask aCompCor components and startup and motion indicators. Reading, ALM judgment and production include recorded key events where available. Production instructions and syllable cues are nuisance terms. Fit native T1w maps with and without 5 mm smoothing, plus a separate 5 mm native surface model. Save run effects, variances, coverage and visit maps. Rest uses separate denoising and signal masks. |
| 5 | `validate.py`, `surface_validation.py`, `block_check.py`, `regional_qc.py` | Sensory and hand controls, timing sensitivity, synthetic contrast diagnostics, cross-visit agreement, production block estimates, stimulus balance, dropout and regional alignment sensitivity. |
| 6 | `run_surface_report.sh` → `surface_report.py` | the main maps (5 mm smoothed and unsmoothed) on the participant's own pial surface: six-view panels for the report, a T1w/T2w myelin map, and a standalone 3D viewer (turn, zoom, threshold, click for z-values; pick a task and any two of its conditions to compare) |
| 7 | `make_report.py`, `check_outputs.py` | Build the report and verify run inventory, masks, draw counts, summaries, coverage and direct report links. `group_tables.py` refreshes cohort tables. |

`run_figures.sh` → `surface_figures.py` draws each task's main contrast on every participant's
inflated surface (the figures in `docs/figures/`). `package_reports.py OUT.zip` zips the report pages with everything they link to (no image volumes) for
sharing; open `index.html` after unzipping. `code/extras/` holds animation scripts that
are not part of the pipeline. `code/vendor/` has three.js r147 (MIT license), which the 3D viewer embeds
so it works offline.

## Reanalysis and safeguards

Run on the processing PC with `PROJECT` set to the dataset root. Keep all participant data on approved systems.

```bash
# The original AR(1) fit used 25.2.7. The new GLS analysis uses the default 25.2.8 image.
source code/config.sh
python3 code/preprocess.py plan NNC005
image_python -m unittest discover -s code/tests -v
code/process_subject.sh --foreground --reuse-preproc --reuse-qc NNC005
```

Fresh preprocessing uses fMRIPrep 25.2.8. See the [release notes](https://fmriprep.org/en/stable/changes.html)
for the FreeSurfer registration fix. Omit the reuse switches to run the acquisition-level tools. Reuse requires complete inputs.
The preprocessing plan checks B0 links and opposite encoding directions, verifies duplicate
uncompressed images byte for byte, and removes impossible spin-echo slice times only in generated
views. The original archives stay unchanged. A later pass sees only the earlier anatomical
derivatives and FreeSurfer reconstruction. The per-pass commands, filters and logs live in
`work/passes/sub-*/`. Keep this directory with the outputs. `--fast` skips surfaces and rest analysis.
Use `--reuse-qc` only after running the separate MRIQC container. An unavailable QC executable
without that switch yields `INCOMPLETE_QC`. The wrapper locks the participant and restores prior
analysis directories on failure. It does not roll back raw data or preprocessing tools' own outputs.
`DONE` means product checks passed. Read the scientific warnings before interpreting any maps.

Session-level hand records take precedence over participant defaults. EvLab reading RT is relative
to the probe. Motor timing uses the logged key clock after checking trial onsets and responses.
Matched ALM diaries include extra keys. Missing log data remain unknown. No motor events are imputed.
Production photos, list length and block order can differ between conditions. Check `*_stimuli.tsv`.
Use `run_firstlevel.sh --check-design LABEL` for a filter sensitivity check.

The 5 mm surface and 4 mm myelin kernels use the median width of impulse responses with distances
along mesh edges. Fixed effects use available runs per vertex. Visit comparisons and sampled
diagnostics require common support. The count maps in `firstlevel/sub-*/estimates` distinguish
partial coverage from absence. This folder contains time series samples. Keep it out of shared reports.
Rest uses simultaneous nuisance regression and a 0.01–0.10 Hz cosine band, startup exclusion,
FD above 0.5 mm or standardized DVARS above 1.5 with one adjacent frame each side, and
sensitivity checks for global signal regression and intensity-based censoring.
Spatial correlations exclude the seed and a 5 mm mesh buffer. The split-run result describes
within-visit repeatability when both runs came from the same visit.

See the [Prisma resting acquisition checklist and seed definitions](docs/hcp_rest.md).
Resting maps include 18 bilateral seeds, or 24 with the bilateral HCP-MMP1 annotations.
The rest output also records masks and per-run usable and weak vertex counts for each seed.

The [experimental temporal analysis](docs/temporal_model.md) is part of step 5. It refits the smoothed
task maps with generalized least squares (GLS), estimates block variability by condition, and adds a
run-level t sensitivity analysis when runs repeat. The revised viewer opens on the GLS surface.
The AR(1) maps, overlap, laterality and task-to-rest comparisons remain available for reference.
Use the within-visit agreement, simulated nulls, and rest challenge together. None establishes
reliable site-level inference. The archives in `firstlevel/sub-*/temporal` stay out of the share bundle.

The uncorrected display threshold is exploratory. Each original task model has one synthetic block contrast with
100 draws per model, across up to 8,192 common voxels (AR1 and AR3) or 4,096 vertices per hemisphere
(AR1). Draw −1 uses real labels. Draw maxima are sample maxima. This diagnostic cannot supply a
corrected site p-value. Production also has unsmoothed, area-weighted block estimates in anatomical
regions. The optional HCP-MMP1 fsaverage annotations under `atlases/HCP-MMP1/` add projected 55b
and 6v labels. These are group priors. A two-sided maximum-statistic sign check assumes independent
symmetric visit errors. Two visits cannot resolve p below 0.5. Alignment checks vary one image axis
without applying a shift. They are sensitive to the choice of cortical subset.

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

## Syncing derivatives to a review Mac

`code/sync_from_pc.sh [SUBJECT ...]` mirrors native BrainsightTMS inputs (T1w, brain mask, aparc+aseg, pial/midthickness surfaces, FreeSurfer sulc/curv/aparc.annot, task z-maps, rest FC maps) plus all HTML reports, check figures, MRIQC pages, and offline 3D viewers from `molinpc:/mnt/bigd/fMRI/derivatives/` into gitignored `derivatives/` (excluding rawdata, 4D BOLD, `*_space-*` volumes, `estimates/`, and `runs.npz`).
Run without arguments to sync all subjects, pass one or more subject labels (e.g. `code/sync_from_pc.sh NNC006`) to sync specific subjects plus cohort reports, or set `PC_HOST` to override the default LAN (`10.0.0.193`) / `molinpc` auto-detection.
