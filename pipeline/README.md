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
   - **Step 2 (Review Series & Matching):** Review auto-classified modalities, tasks, runs, clock-matched behavioral events, and PEPOLAR/SyN fieldmap pairing. Edits automatically revalidate BIDS paths and preflight checks.
   - **Step 3 (Stage, Relay & Launch):** Choose stroke lesion mode (`Auto nnU-Net`, `Reuse Reviewed`, or `Off`) and Full vs. Fast processing, then stage locally, relay to `molinpc`, verify `preprocess.py --plan`, and launch `process_subject.sh`.

3. **Participants & Jobs (`Cmd+R`)**
   - Track all subjects on the active profile with live 7-stage progress, auto-refresh polling while jobs are `RUNNING`, and live log tailing.
   - Upload a reviewed lesion mask (`--reuse-lesion`) and trigger one-click re-runs.
   - Sync derivatives/reports back to the MacBook and launch **Open Report**, **Open in fMRIViewer** (with `FMRI_DERIVATIVES` set to the profile's local derivatives directory), or **Finder**.

## Troubleshooting

- **Engine not found:** Ensure `pipeline/engine/worker.py` is bundled (rebuild via `./scripts/build_app.sh`) or set `FMRIPIPELINE_ROOT=/path/to/fmri/pipeline` when launching from the terminal.
- **Python interpreter override:** Set `FMRIPIPELINE_PYTHON=/path/to/python3` if you do not use `pipeline/.venv/bin/python`.
- **IPC Contract:** See [docs/engine_contract.md](docs/engine_contract.md) for the exact newline-delimited JSON protocol between `WorkerClient.swift` and `engine/worker.py`.
