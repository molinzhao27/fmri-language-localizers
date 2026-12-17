# fMRIViewer and Brainsight 2.3.12 export engine

Native macOS 3D/slice viewer (`fMRIViewer`) and Python backend (`engine/`) for inspecting single-subject native-space fMRI task maps, resting-state functional connectivity maps, and cortical surfaces, verifying anatomical landmarks, and building offline Brainsight 2.3.12 research drafts.

## Components

- `app/`: SwiftUI and SceneKit macOS application (`fMRIViewer`, Swift 6, macOS 14+).
- `engine/`: Python backend (`brainsight_surface.py` JSON-line worker and CLI, `brainsight_v17.py` Core Data writer, `brainsight_plan.py` batch/Tk planner, `brainsight_phantom.py` synthetic geometry test, `brainsight_audit.py` bundle/capture checker, `brainsight_pack.py` study packer).
- `scripts/`: `setup_venv.sh` (creates `viewer/.venv` with pinned NumPy, SciPy, Nibabel, and Pillow) and `build_app.sh` (builds and signs `viewer/dist/fMRIViewer.app` or installs to `/Applications`).
- `docs/`: [brainsight.md](docs/brainsight.md) (workflow, validation, and safety notes) and [engine_contract.md](docs/engine_contract.md) (IPC/CLI protocol and schemas).
- `tests/`: Python unit tests, dense-mesh worker benchmark, and Swift contract/schema checks.

## Prerequisites

- macOS 14 or newer with Xcode Command Line Tools (Swift 6).
- Python 3.12+ (tested on 3.13; `uv` is used automatically if installed).
- Optional for native `.bsproj` creation: Brainsight 2.3.12 template at `/Library/Application Support/Rogue Research/Brainsight/ProjectTemplates/MNIICBM152-v17.bsproj`. Without it, image-only bundles (`--images-only`) remain available.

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

To build a synthetic asymmetric geometry test bundle for Brainsight 2.3.12 verification:

```bash
.venv/bin/python engine/brainsight_phantom.py /tmp/brainsight-phantom --images-only
```

## Privacy and safety

- Keep all participant T1w scans (which include identifiable facial anatomy), surfaces, caches, and Brainsight drafts private on approved systems outside version control.
- Brainsight `.bsproj` drafts are experimental offline research files without vendor certification. They generate no stimulation parameters or device commands. Independently verify orientation, landmarks, trajectories, and physical registration in Brainsight 2.3.12 before any navigation use.
