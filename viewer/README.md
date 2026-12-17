# fMRIViewer and Brainsight export engine

Native macOS 3D/slice viewer (`fMRIViewer`) and Python backend (`engine/`) for inspecting single-subject native-space fMRI task maps, resting-state functional connectivity maps, and cortical surfaces, verifying anatomical landmarks, and exporting offline Brainsight bundles (targeting Brainsight 2.6b).

## Components

- `app/`: SwiftUI and SceneKit macOS application (`fMRIViewer`, Swift 6, macOS 14+).
- `engine/`: Python backend (`brainsight_surface.py` JSON-line worker and CLI, `brainsight_v17.py` Core Data writer, `brainsight_plan.py` batch/Tk planner, `brainsight_phantom.py` synthetic geometry test, `brainsight_audit.py` bundle/capture checker, `brainsight_pack.py` study packer).
- `scripts/`: `setup_venv.sh` (creates `viewer/.venv` with pinned NumPy, SciPy, Nibabel, and Pillow) and `build_app.sh` (builds and signs `viewer/dist/fMRIViewer.app` or installs to `/Applications`).
- `docs/`: [brainsight.md](docs/brainsight.md) (workflow, validation, and safety notes) and [engine_contract.md](docs/engine_contract.md) (IPC/CLI protocol and schemas).
- `tests/`: Python unit tests, dense-mesh worker benchmark, and Swift contract/schema checks.

## Prerequisites

- macOS 14 or newer with Xcode Command Line Tools (Swift 6).
- Python 3.12+ (tested on 3.13; `uv` is used automatically if installed).
- **Brainsight 2.6b (target navigator):** Use `--images-only` export bundles (1 mm RAS+ T1w, overlays, binary ROI masks, `grid.tsv`, `plan.json`) to import directly into Brainsight 2.6b with header registration. The legacy native `.bsproj` writer (`engine/brainsight_v17.py`) still writes the older Core Data v17 schema (requiring `MNIICBM152-v17.bsproj`) and has not yet been migrated to or validated on Brainsight 2.6b.

## Setup, build, and test

Run from `viewer/`:

```bash
./scripts/setup_venv.sh
./scripts/build_app.sh              # builds dist/fMRIViewer.app
./scripts/build_app.sh --install    # installs to /Applications/fMRIViewer.app
```

Run tests and synthetic demo check from `viewer/`:

```bash
PYTHONPATH=engine .venv/bin/python -m unittest discover -s tests -v
study_dir="$(mktemp -d)"
.venv/bin/python -B engine/brainsight_surface.py demo --out "$study_dir"
.venv/bin/python -B engine/brainsight_surface.py discover --root "$study_dir"
```

To build a synthetic asymmetric geometry test bundle for Brainsight 2.6b verification:

```bash
.venv/bin/python engine/brainsight_phantom.py /tmp/brainsight-phantom --images-only
```

## Privacy and safety

- Keep all participant T1w scans (which include identifiable facial anatomy), surfaces, caches, and Brainsight drafts private on approved systems outside version control.
- Brainsight exports are experimental offline research files without vendor certification. They generate no stimulation parameters or device commands. Independently verify orientation, landmarks, trajectories, and physical registration in Brainsight 2.6b before any navigation use.
