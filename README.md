# Single-subject fMRI data analysis pipeline and viewer

Single-subject native-space fMRI preprocessing, first-level task GLM and block-level GLS temporal uncertainty modeling, resting-state functional connectivity, quality reports, and a native macOS 3D/slice viewer (`fMRIViewer`) with Brainsight export.

Task and contrast definitions live in `TASKS` (`code/firstlevel.py`) and resting-state seeds live in `SEEDS` (`code/resting_state.py`), so any BIDS task or seed set can be added or changed there.

## Repository layout

- `code/`: BIDS-to-report fMRI pipeline (MRIQC, fMRIPrep, task GLMs, block GLS temporal uncertainty, resting-state connectivity, validation checks, static figures, and offline HTML/3D reports).
- `pipeline/`: Native macOS participant ingestion, Mac mini→PC relay, job monitoring, and derivative sync companion app (`fMRIPipeline`, Swift 6 / macOS 14+ + Python engine). See [pipeline/README.md](pipeline/README.md).
- `viewer/`: Native macOS 3D/slice viewer (`fMRIViewer`, Swift 6 / macOS 14+) and Python backend for Brainsight export (`viewer/engine/`, `viewer/app/`). See [viewer/README.md](viewer/README.md).
- `docs/`: Pipeline methods overview ([docs/methods_note.md](docs/methods_note.md)), optional stroke lesion segmentation ([docs/lesion_segmentation.md](docs/lesion_segmentation.md)), temporal uncertainty model ([docs/temporal_model.md](docs/temporal_model.md)), resting-state acquisition checklist and seed definitions ([docs/hcp_rest.md](docs/hcp_rest.md)), and the HTML report reading guide ([docs/report_guide.html](docs/report_guide.html)).
- `viewer/docs/`: Brainsight workflow and safety notes ([viewer/docs/brainsight.md](viewer/docs/brainsight.md)) and engine IPC/CLI contract ([viewer/docs/engine_contract.md](viewer/docs/engine_contract.md)).

**Scope and data:** The pipeline starts from BIDS `rawdata/`. DICOM-to-BIDS conversion and task presentation scripts live outside this repository. No participant imaging data, behavioral logs, or pilot results are stored in this repository.

## Requirements

**Processing pipeline (`code/`):**
- **OS & container runtime:** Linux with Apptainer (recommended; `code/install_apptainer.sh` for Ubuntu) or Docker.
- **Containers:** `nipreps/fmriprep:25.2.8` and `nipreps/mriqc:24.0.2` (pulled via `code/pull_containers.sh`). All neuroimaging Python packages (Nilearn, Nibabel, SciPy, NumPy, Pandas, Matplotlib) run inside the fMRIPrep container via `image_python`; no separate `requirements.txt` is needed for `code/`.
- **FreeSurfer license:** Free academic license file at `~/.freesurfer/license.txt` (or set `FS_LICENSE`).
- **Host tools:** `bash`, `python3` (standard library only for host wrapper/report scripts), `flock` (`util-linux`), plus `ssh` and `rsync` if using `code/sync_from_pc.sh`.
- **Hardware & disk:** Multi-core CPU and at least 16 GB RAM recommended (defaults in `code/config.sh` are 16 threads / 28 GB RAM; override with `TOTAL_THREADS` and `TOTAL_MEM_MB`). Plan ~4 h per participant for a full FreeSurfer run (~1 h with `--fast`) and ~20 GB+ free disk for container images, TemplateFlow cache, and working files.
- **Input data:** BIDS `rawdata/` containing native T1w, functional BOLD runs, and `events.tsv`/`events.json` (plus optional T2w, opposite-polarity spin-echo fieldmaps, `sessions.tsv` for response hand, and optional `atlases/HCP-MMP1/{lh,rh}.HCP-MMP1.annot` for the 6 extra HCP-MMP1 resting seeds and 55b/6v task labels).

**Native viewer & Brainsight export (`viewer/`):**
- **OS & toolchain:** macOS 14+ with Xcode Command Line Tools (Swift 6) and Python 3.12+ (`viewer/scripts/setup_venv.sh` installs pinned NumPy, SciPy, Nibabel, and Pillow in `viewer/.venv`).
- Native drafts target **Brainsight 2.5 (Core Data v20) only**. The Core Data v20 writer (`viewer/engine/brainsight_v20.py`) needs Swift and the vendor template at `/Library/Application Support/Rogue Research/Brainsight/ProjectTemplates/MNIICBM152-v20.bsproj`. The viewer and **Images only** export (`--images-only`) work without Brainsight installed.

## How to use the pipeline

### 1. Organize the input dataset

Put each participant's BIDS data under a dataset root (`PROJECT`):

```text
$PROJECT/
├── rawdata/
│   ├── dataset_description.json
│   ├── participants.tsv              # optional default response hand
│   └── sub-SUB01/
│       ├── sub-SUB01_sessions.tsv    # optional per-session response hand
│       └── ses-01/                   # or flat anat/func/fmap without sessions
│           ├── anat/  (*_T1w.nii.gz, optional *_T2w.nii.gz)
│           ├── fmap/  (optional opposite-polarity *_epi.nii.gz + JSON)
│           └── func/  (*_bold.nii.gz, *_bold.json, *_events.tsv, *_events.json)
└── atlases/HCP-MMP1/                 # optional: lh.HCP-MMP1.annot, rh.HCP-MMP1.annot
```

The pipeline creates `derivatives/`, `work/`, and `logs/` beside `rawdata/` and never modifies `rawdata/`.

### 2. One-time machine setup (Linux + Apptainer)

```bash
# Install Apptainer (Ubuntu) and pull fMRIPrep 25.2.8 + MRIQC 24.0.2 containers
code/install_apptainer.sh
SOFTWARE=/path/to/software code/pull_containers.sh

# Save your FreeSurfer license (or export FS_LICENSE=/path/to/license.txt)
mkdir -p ~/.freesurfer
cp /path/to/license.txt ~/.freesurfer/license.txt
```

Set `PROJECT` (dataset root) and `SOFTWARE` (containers/caches) in your shell environment, or edit the defaults in `code/config.sh`.

### 3. Run one participant end-to-end

```bash
export PROJECT=/path/to/dataset
export SOFTWARE=/path/to/software

# Preview the multi-pass fMRIPrep plan and check fieldmap links first
python3 code/preprocess.py plan SUB01

# Run all 7 steps in the background (~4 h full run with FreeSurfer; ~1 h with --fast)
code/process_subject.sh SUB01

# Watch progress (or pass --foreground to stay attached to the terminal)
tail -f "$PROJECT/logs/sub-SUB01_pipeline.log"
```

The last `===` line of the log and `logs/sub-SUB01_status` say how it ended:

| Status | Meaning |
|---|---|
| `DONE` | All outputs are complete and consistent, and no scientific control failed. |
| `DONE_REVIEW` | All outputs are complete and consistent, but at least one scientific control failed (for example, activation on the side of the wrong hand). The results are kept. Read the `CONTROL FAILED` lines in the log and the report before using them. |
| `INCOMPLETE_QC` | Like `DONE`, but MRIQC was not available. If a control also failed, the status is `DONE_REVIEW` and the log mentions the missing MRIQC. |
| `FAILED` | A step failed, an output is missing or inconsistent, or the run was stopped. The earlier results are back in place, unless a `WARNING` in the log says otherwise: then the next start tries again. If fMRIPrep had already finished, its new outputs stay, with the lesion mask they were made with, for `--reuse-preproc`. |

The log also lists every run and resting-state seed that was left out of the maps, with the reason (`NOTE:` lines). If no resting-state run is usable, but a task run is, only the resting-state maps are left out. To stop a run, send TERM to the PID in `logs/sub-SUB01_pipeline.pid`: it ends the current step with its containers and restores the earlier results, normally within a minute. After a power cut or `kill -9` the status still says `RUNNING`, and the next start puts the earlier results back before it does anything else.

Participants with only resting-state scans are supported: the task steps are skipped. `--fast` skips resting-state analysis, so it refuses these participants.

**Stroke patients (optional):** `code/process_subject.sh --lesion P001` adds step 1.5. It runs the nnU-Net v2.3.1 chronic T1w lesion segmentation of Truzman, Lambon Ralph & Halai (2026) between MRIQC and fMRIPrep. fMRIPrep then uses the mask for template registration. GSR leaves out lesioned cortex, rest seeds and regional QC get lesion overlap columns, and the surface panels, 3D viewer and report show the lesion. `--reuse-lesion` reuses an existing or human-reviewed mask (`desc-reviewed_mask.nii.gz`, which always takes precedence). This needs the separately built `nnunet-lesion.sif` (`code/pull_containers.sh --lesion`) and the authors' downloaded weights. See [docs/lesion_segmentation.md](docs/lesion_segmentation.md). Subjects without a lesion mask are unaffected.

### 4. Inspect and share the outputs

- **Per-subject HTML report:** open `$PROJECT/derivatives/reports/sub-SUB01.html` in a browser (includes MRIQC metrics, sanity checks, activation/overlap tables, surface panels, myelin map, resting-state maps, and a link to `guide.html`).
- **Offline 3D web viewer:** open `$PROJECT/derivatives/reports/viewer.html` (switch participants, threshold maps, compare any two task conditions, click vertices for z/r readouts, measure straight-line distances).
- **Shareable report ZIP (no raw/imaging volumes):**
  ```bash
  PROJECT=/path/to/dataset python3 code/package_reports.py reports.zip
  ```
  Unzip and open `index.html` in Chrome, Firefox, or Safari.

### 5. Re-run analysis only or run individual steps

To re-fit task GLMs, GLS temporal models, resting-state FC, validation, and reports without re-running MRIQC or fMRIPrep/FreeSurfer:

```bash
PROJECT=/path/to/dataset code/process_subject.sh --foreground --reuse-preproc --reuse-qc SUB01
```

Both flags are checked before any work starts:

- `--reuse-preproc` needs the record that a complete fMRIPrep run leaves in `derivatives/fmriprep/sub-<label>/.preprocessing_manifest.json`. It is refused, with a list of what differs, if a run was added or removed, or if a scan, its JSON metadata, a fieldmap link, the reference T1w, the lesion mask, the fMRIPrep version or an output has changed since. Corrected events do not matter, and a full run also serves `--fast`, but not the other way round.
- `--reuse-qc` compares the MD5 that MRIQC noted for each scan with the current file.

Participants processed before these records existed have to be adopted once:

```bash
PROJECT=/path/to/dataset python3 code/preprocess.py adopt SUB01      # add --fast if they were run with --fast
```

This verifies the outputs and looks for signs that they mix several runs or do not belong to the current scans (file times, logs, and the inputs kept in `work/passes/`). It refuses on any `PROBLEM`, unless you add `--force`, and lists what it could not prove. The record is marked `adopted`, and every later run repeats that list. `adopt --force` also allows reusing a complete run of another fMRIPrep version.

Individual steps can also be run on their own (e.g. `code/run_mriqc.sh SUB01`, `code/run_fmriprep.sh SUB01`, `code/run_firstlevel.sh SUB01`, `code/run_surface_glm.sh SUB01`, `code/run_resting_state.sh SUB01`, `code/run_validate.sh SUB01`, `code/run_surface_report.sh SUB01`, `python3 code/make_report.py SUB01`).

### 6. Review on macOS and export targets for Brainsight 2.5

1. Mirror review/viewer derivatives to your Mac (optional if working locally):
   ```bash
   PC_HOST=processing-host PC_DERIV=/path/to/derivatives code/sync_from_pc.sh SUB01
   ```
2. Set up and build `fMRIViewer.app` (one-time, from repo root on macOS):
   ```bash
   viewer/scripts/setup_venv.sh
   viewer/scripts/build_app.sh          # builds viewer/dist/fMRIViewer.app (--install for /Applications)
   ```
3. Launch `fMRIViewer.app`, open `derivatives/` and select the participant and anatomical session. Review task, resting-state and myelin maps on the 3D cortex and in three slice planes. Switch to TMS mode to review landmarks, targets, flat or curved grids and trajectories.
4. Choose **Export Project…** and a destination. Select **Brainsight 2.5 draft and images** for a native project or **Images only** for manual import. Check the reported reconstructions and warnings, then follow the [transfer and navigator checks](viewer/docs/brainsight.md) before using a draft.

## Pipeline steps

`code/process_subject.sh LABEL` runs steps 1–7 for one participant in the background and moves prior analysis products under `work/previous/` (`derivatives/.set_aside/previous/` if `work/` is on another disk). It keeps the two newest of these archives, plus the newest one with full resting-state or surface results while `derivatives/` has none (after `--fast`). Each step can also be run individually.

| Step | Script | What it does |
|---|---|---|
| 1 | `run_mriqc.sh` | Runs MRIQC 24.0.2 on anatomy and functional scans, with each long resting run processed separately. Metric submission and telemetry are disabled. |
| 1.5 (opt-in) | `run_lesion_seg.sh` → `lesion_seg.py` | With `--lesion`, segments a chronic stroke lesion from the T1w (nnU-Net v2.3.1 `Dataset013_ATLASv2`, ensemble of `3d_fullres` and `3d_fullres_resenc`, postprocessed and restricted to a SynthStrip brain mask unless `--no-brain-mask` is given; T1w images stored in another axis order are reordered for inference and mapped back). Writes metrics, a QC figure and, after fMRIPrep, fsnative projections to `derivatives/lesion/`. |
| 2 | `run_fmriprep.sh`, `preprocess.py` | Creates per-visit and per-fieldmap-group BIDS views and runs fMRIPrep 25.2.8 (FreeSurfer surfaces included). Task outputs include native T1w and MNI152NLin2009cAsym (2 mm) volumes plus `fsnative` surfaces; rest uses `fsnative`. Linked reverse-encoding pairs use PEPOLAR; unlinked scans fall back to SyN. |
| 3 | `shift_events.py` | Writes analysis-ready events with onsets relative to the first saved volume (removing `OnsetShiftAdded_s` recorded in `events.json` and dropping events past the end of the scan). |
| 4 | `firstlevel.py`, `surface_glm.py`, `resting_state.py` | Fits native T1w volume GLMs (5 mm smoothed and unsmoothed) and a 5 mm native-surface GLM using an SPM HRF plus temporal derivative, 128 s cosine high-pass (256 s for mirrored ProdLoc), AR(1), 12 motion terms, 5 combined-mask aCompCor components, startup and FD > 0.9 mm spike indicators, recorded key presses where available, and nuisance terms for production instructions and syllable cues. Computes native-surface seed-based resting connectivity. |
| 5 | `validate.py`, `surface_validation.py`, `block_check.py`, `regional_qc.py`, `temporal.py`, `temporal_compare.py`, `temporal_rest.py`, `temporal_simulation.py` | Runs sensory and hand positive controls, timing-shift checks, AR(1)/AR(3) synthetic label-shuffle diagnostics, cross-visit agreement, production block estimates, dropout/alignment sensitivity checks, and generalized least squares (GLS) temporal uncertainty fits with repeat-run t-maps, rest challenges, and simulations. |
| 6 | `run_surface_report.sh` → `surface_report.py` | Renders six-view pial surface panels (smoothed and unsmoothed), a T1w/T2w myelin proxy map, resting seed panels, and a standalone offline WebGL 3D viewer (rotation, zoom, thresholding, vertex readout, condition comparison, and straight-line ruler). |
| 7 | `make_report.py`, `check_outputs.py`, `group_tables.py` | Builds `derivatives/reports/sub-<label>.html`, verifies the inventory of used and excluded runs, masks, draw counts, coverage, and direct report links, and refreshes cohort summary tables. |

Additional utilities:
- `code/run_figures.sh` → `code/surface_figures.py`: draws each task's main contrast on inflated surfaces across participants.
- `code/package_reports.py OUT.zip`: bundles per-subject HTML reports and their linked figures/viewers (excluding NIfTI/GIFTI volumes and `runs.npz` archives) into a shareable ZIP with a top-level `index.html`.
- `code/extras/`: standalone visualization scripts outside the main pipeline.
- `code/vendor/`: Three.js r147 (MIT license), embedded in the offline 3D viewer.

## Running inside Docker (without Apptainer)

When `apptainer` is not on `PATH`, the scripts assume they are already running inside the `nipreps/fmriprep` container (or `nipreps/mriqc` for `run_mriqc.sh`) and invoke `fmriprep`, `mriqc`, and `python` directly:

```bash
docker exec -e PROJECT=/workspace/fMRI -e SOFTWARE=/workspace/fMRI \
  -e FS_LICENSE=/workspace/freesurfer_license.txt \
  -e TOTAL_THREADS=6 -e TOTAL_MEM_MB=9000 \
  fmri /workspace/fMRI/code/process_subject.sh --foreground SUB01

docker exec -e PROJECT=/workspace/fMRI -e SOFTWARE=/workspace/fMRI \
  fmri-mriqc /workspace/fMRI/code/run_mriqc.sh SUB01

docker exec -e PROJECT=/workspace/fMRI \
  fmri python3 /workspace/fMRI/code/make_report.py SUB01
```

## Running tests

```bash
source code/config.sh
image_python -m unittest discover -s code/tests -v
# Lesion tests also run on the Mac in viewer/.venv (analysis-module cases are skipped there):
PYTHONPATH=code viewer/.venv/bin/python -m unittest discover -s code/tests -p test_lesion_seg.py -v
```

## Safeguards and modeling notes

- **Preprocessing views and rollback:** `preprocess.py` validates B0 fieldmap links and opposite phase-encoding directions, verifies duplicate uncompressed images byte for byte, and strips impossible spin-echo slice times only in generated views (never modifying `rawdata/`). Keep `work/passes/sub-*/` with outputs for auditability. `process_subject.sh` locks each participant and restores prior analysis outputs on failure (it does not modify `rawdata/` or roll back MRIQC outputs).
- **fMRIPrep reruns:** A run replaces all of a participant's fMRIPrep outputs or none. The earlier outputs move to `work/previous_fmriprep/sub-<label>/` first (`derivatives/.set_aside/` if `work/` is on another disk), so a rerun temporarily needs the space for both. They come back if the run fails or is stopped; after a kill or power cut, the next start of `process_subject.sh` or `preprocess.py restore SUB01` puts them back. After a complete run, everything it made again is deleted there. The rest stays in a dated folder: runs no longer in `rawdata/`, anatomy of another session, or surfaces from before a `--fast` run. FreeSurfer surfaces are kept between runs, and made again if the reference T1w or T2w changed. If only file times or session names say so, the old surfaces stay in the dated folder. If it is only assumed that they match, every later run repeats that.
- **Provenance:** `sub-<label>_provenance.json` hashes the code that ran (its folder is in `code_dir`, which need not be `$PROJECT/code`), the inputs, and the participant's own row of `participants.tsv`. Adding other participants does not invalidate it.
- **Behavioral logs and design checks:** Session-level response-hand records override participant defaults. EvLab reading reaction times are measured relative to the probe; motor regressors use logged key clocks without imputing missing logs. Production stimulus lists and block orders can vary across conditions; inspect `*_stimuli.tsv` and run `code/run_firstlevel.sh --check-design SUB01` for filter sensitivity checks.
- **Surface smoothing, coverage, and privacy:** The 5 mm surface and 4 mm myelin kernels use median impulse-response width along mesh edges. Fixed effects pool available runs per vertex, while visit comparisons and sampled diagnostics require common support. Coverage maps under `derivatives/firstlevel/sub-*/estimates/` and temporal archives under `derivatives/firstlevel/sub-*/temporal/` contain time-series or run-level arrays and stay excluded from shared report bundles.
- **Runs, contrasts and timing:** Runs cut too short to help are left out of every task analysis; `sub-*_run_qc.tsv` says which and why. The ALM contrasts compare modelled task and control blocks. The timing check reports INDETERMINATE when there is no clear peak.
- **Temporal uncertainty (GLS):** Step 5 refits smoothed task maps with block-level GLS, estimates condition-specific block variability, and computes a run-level t sensitivity map when runs repeat. The 3D viewer opens on the GLS surface map by default while retaining AR(1) reference maps. See [docs/temporal_model.md](docs/temporal_model.md).
- **Resting-state connectivity:** Uses joint cosine bandpass (0.01–0.10 Hz) and nuisance projection, startup exclusion, FD > 0.5 mm or standardized DVARS > 1.5 censoring with adjacent frames (with progressive fallback if residual degrees of freedom fall below 20), and GSR/DVARS sensitivity checks. Z maps use effective degrees of freedom per seed–vertex pair; `rest_summary.tsv` records each seed's `status` and the `method_version`. Spatial correlations exclude the seed and a 5 mm mesh buffer. Includes 18 bilateral anatomical seeds, or 24 when bilateral HCP-MMP1 annotations are present under `atlases/HCP-MMP1/`. See [docs/hcp_rest.md](docs/hcp_rest.md).
- **Thresholds and inference:** Displayed |z| > 3.1 thresholds are uncorrected and exploratory. Synthetic block-label shuffles (100 draws per original model, up to 8,192 common voxels or 4,096 vertices/hemisphere) diagnose false-positive inflation rather than supplying corrected site p-values. Shared visit shifts limit site-level inference; no output here validates a clinical or stimulation target.

## Syncing derivatives to a review Mac

`code/sync_from_pc.sh [--dry-run] [--delete | --no-delete] [SUBJECT ...]` syncs native `fMRIViewer` inputs (T1w, brain mask, `aparc+aseg`, pial/midthickness/white surfaces, FreeSurfer sulc/annotations, `fmriprep/dataset_description.json`, task z-maps, rest FC, myelin, coverage, BOLD signal ratios, and stroke lesion derivatives) plus HTML reports, check figures, MRIQC pages, and offline 3D viewers from a remote processing host into gitignored `derivatives/` (excluding `rawdata/`, 4D BOLD time series, `*_space-*` volumes, `estimates/`, and any `runs.npz` this machine does not already have):

```bash
PC_HOST=processing-host PC_DERIV=/path/to/derivatives code/sync_from_pc.sh --dry-run SUB01
PC_HOST=processing-host PC_DERIV=/path/to/derivatives code/sync_from_pc.sh SUB01 SUB02
```

- **Host and user selection:** Omit subject labels to sync all subjects present under `PC_DERIV`. `PC_USER` defaults to the local `$USER` for direct LAN IP connections and, when explicitly set, overrides the SSH username for both IP addresses and hostnames (unless `PC_HOST` already specifies `user@`). Without an explicit `PC_USER`, hostname aliases such as `molinpc` use your `~/.ssh/config`. Set `LOCAL_PROJECT` to target a different local directory.
- **Nothing is removed without `--delete`,** interactive or not (`--no-delete` is the default). With `--delete`, files gone from the source are moved out of `firstlevel/`, `rest/`, `surface/` and `validation/`. Preview with `--dry-run --delete`.
- **Newer local files are kept.** Replaced and removed files go to `sync_backups/<timestamp>/` in the project folder. Every kept, replaced and removed file is listed, with a warning when a folder mixes versions or exists only locally. Unknown subject labels fail.
- **Hash-aware `derivatives/lesion/` syncing:** Lesion outputs are always synced additively with `--update` (never `--delete`). When a local `*_desc-reviewed_mask.nii.gz` exists, its SHA-256 digest is compared against the remote copy over SSH: if the hashes match, PC-computed review metrics, QC figure, and `fsnative` projections sync cleanly without overwriting the local reviewed mask; if they differ (or the remote lacks a reviewed mask), all local review files (`*_desc-reviewed_*`, `*_desc-lesion_qc.png`, `*_desc-lesion_mask.func.gii`) are preserved, with a warning.

## Native macOS viewer and Brainsight 2.5 export

Both export modes include the participant’s 1 mm scanner RAS+ T1w, functional NIfTI overlays, binary ROI masks, `grid.tsv`, `plan.json` and QC images. Oblique, flipped and non-1 mm inputs are resampled while preserving scanner coordinates. Native exports add `DRAFT.bsproj` with the available 3D reconstructions and `Relink.command` for the linked images.

In **Targets** and **Session Perform**, select **FreeSurfer Midthickness** first when reviewing live volumetric task z or resting-state r maps: sampling inside the cortical ribbon reduces dilution by cerebrospinal fluid at the pial boundary. **FreeSurfer Pial** preserves the outer gyral and sulcal contours for anatomical review, and **Skin** is a separate scalp surface. Because `Reconstruction.shouldBlend` is transient in Core Data v20, a native v20 draft cannot pre-enable **Blend in overlays** on `Isosurface` reconstructions in SQLite (`plan.json` still records `should_blend` as the intended review setting); verify whether and how Brainsight 2.5 supports overlay blending on imported `Isosurface` meshes on the target navigator, and always review 2D MPR slices and paint ROIs alongside 3D views. See the [viewer setup](viewer/README.md), [Brainsight workflow](viewer/docs/brainsight.md) and [engine contract](viewer/docs/engine_contract.md).

From the repository root on macOS (macOS 14+, Swift 6, Python 3.12+):

```bash
viewer/scripts/setup_venv.sh
viewer/scripts/build_app.sh            # builds viewer/dist/fMRIViewer.app (pass --install for /Applications)
(cd viewer && PYTHONPATH=engine .venv/bin/python -m unittest discover -s tests -v)
viewer/app/Checks/run.sh
```

Keep all participant T1w scans, surfaces, caches and Brainsight exports private on approved systems outside version control. **Offline research drafts only.** Local checks cover the schema, installed Core Data v20 model and transfer. Before stimulation, the lab must still validate opening, orientation, overlay blending, Session Perform, save/reopen, landmarks, trajectories and physical tracker registration on the Brainsight 2.5 navigator.
