# fMRIPipeline.app

Native macOS (Swift 6 / SwiftUI, macOS 14+) companion app for ingesting raw MRI DICOMs + Stim-PC behavioral logs (or pre-BIDSified folders), staging and validating BIDS locally, relaying data through the Mac mini to `molinpc`, launching and monitoring the 7-stage fMRI processing pipeline, uploading reviewed stroke lesion masks, and syncing derivatives/reports back for `fMRIViewer.app`.

## Prerequisites

- macOS 14+ with Xcode Command Line Tools (Swift 6.0+)
- Python 3.12+ (for `pipeline/engine/worker.py`)
- `dcm2niix` installed locally (e.g., `brew install dcm2niix`) for raw DICOM conversion
- Passwordless SSH configured to the Mac mini relay (`relay_host`) and/or processing PC (`molinpc`)

## Setup & Build

1. Create the local Python environment:
   ```bash
   ./scripts/setup_venv.sh
   ```
   *(Optional: pass `INSTALL_OPTIONAL_NIBABEL=1 ./scripts/setup_venv.sh` to install `nibabel` in addition to Python stdlib.)*

2. Build `pipeline/dist/fMRIPipeline.app`:
   ```bash
   ./scripts/build_app.sh
   ```
   Or build and install directly to `/Applications/fMRIPipeline.app`:
   ```bash
   ./scripts/build_app.sh --install
   ```

3. Run Swift package build and unit tests:
   ```bash
   cd app && swift build && swift test
   ```

## Workflow Overview

1. **Settings & Profiles (`Cmd+,`)**
   - Switch between dataset profiles (e.g., `Patients (Clinical / Stroke)` and `Controls / Pilot (NNC)`).
   - Run **Connection & Preflight Diagnostics** to verify `dcm2niix`, `fMRIViewer.app`, Mac mini relay SSH + disk space, `molinpc` SSH + disk space, and remote Apptainer containers (`fMRIPrep`, `MRIQC`, `nnU-Net Lesion`, FreeSurfer license).

2. **New Participant (`Cmd+N`)**
   - **Step 1 (Input & Metadata):** Drop DICOM folders/ZIPs + Stim-PC behavioral folder (or a pre-BIDSified folder), optional reviewed lesion mask `.nii.gz`, and enter participant metadata.
   - **Step 2 (Review Series & Matching):** Review auto-classified modalities, tasks, runs, clock-matched behavioral events, and PEPOLAR/SyN fieldmap pairing. Edits automatically revalidate BIDS paths and preflight checks. Each doubtful match or identity conflict blocks staging until it is corrected or confirmed on its own. An onset correction is offered only for a run that starts earlier or later than most of the others. If the runs are split evenly, the app says so and leaves the onsets alone.
   - **Step 3 (Stage, Relay & Launch):** Choose stroke lesion mode (`Auto nnU-Net`, `Reuse Reviewed`, or `Off`) and Full vs. Fast processing, then stage locally, relay to `molinpc`, verify `preprocess.py plan`, and launch `process_subject.sh`.
   - Changing the scans, behavior folder, subject or session after an inspection discards it: steps 2 and 3 stay closed until you inspect again.

3. **Participants & Jobs (`Cmd+R`)**
   - Track all subjects on the active profile with live 7-stage progress, auto-refresh polling while jobs are `RUNNING`, and live log tailing.
   - Upload a reviewed lesion mask (`--reuse-lesion`) and trigger one-click re-runs.
   - A subject with scans the last run has not seen is marked as needing processing. `DONE_REVIEW` (orange) is a finished run in which a scientific control failed, such as activation on the wrong side: the results are kept and need review.
   - Sync derivatives/reports back to the MacBook and launch **Open Report**, **Open in fMRIViewer** (with `FMRI_DERIVATIVES` set to the profile's local derivatives directory), or **Finder**.

## What is never overwritten silently

- **Scans:** an upload only adds files. It asks before adding a session to an existing ID, and before replacing a stored session, naming the ID, the session and how many files differ. A replaced session is moved to `rawdata_replaced/<timestamp>/` below the project root on the Mac mini and the PC. If it was the subject's only one, their lesion masks move along, so that another person's mask is never used for the new scans. An upload that was cut off simply continues. Nothing is uploaded while the subject is being processed.
- **Reviewed lesion masks:** checked against the subject's T1w first (complete `.nii.gz`, 3D, 0/1, not empty, same grid). The earlier mask is kept in `lesion_replaced/<timestamp>/` on all three machines.
- **Results on the Mac mini and this Mac:** files newer than the synced ones are kept, and replaced ones are saved in `sync_backups/<timestamp>/` next to the derivatives folder. The app counts both for each machine. It warns when a folder now mixes two versions, when the reviewed lesion masks differ, and when this Mac got a file the Mac mini had kept instead of the PC's.

These folders are never cleaned up automatically. Delete them yourself once you no longer need them.

## Troubleshooting

- **"sync_from_pc.sh ... is an older version":** update the repository on the Mac mini. The older script could overwrite newer files, so the app does not run it.
- **"must be a full path":** remote paths in a profile start with `/`; `~` is not expanded.
- **Engine not found:** Ensure `pipeline/engine/worker.py` is bundled (rebuild via `./scripts/build_app.sh`) or set `FMRIPIPELINE_ROOT=/path/to/fmri/pipeline` when launching from the terminal.
- **Python interpreter override:** Set `FMRIPIPELINE_PYTHON=/path/to/python3` if you do not use `pipeline/.venv/bin/python`.
- **IPC Contract:** See [docs/engine_contract.md](docs/engine_contract.md) for the exact newline-delimited JSON protocol between `WorkerClient.swift` and `engine/worker.py`.
