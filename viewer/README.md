# fMRIViewer and Brainsight 2.5 export

`fMRIViewer` is a native macOS 3D and slice viewer for single-subject fMRI. Inspect task z maps, resting-state correlations and cortical anatomy, review landmarks and plan targets or grids. The Python engine produces offline research bundles. Native projects target **Brainsight 2.5 (Core Data v20)** exclusively.

## Setup and build

Use macOS 14+ with Xcode Command Line Tools (Swift 6) and Python 3.12+ (tested on 3.13). From `viewer/`, run the following commands.

```bash
./scripts/setup_venv.sh             # installs pinned NumPy, SciPy, Nibabel and Pillow
./scripts/build_app.sh              # builds and signs dist/fMRIViewer.app
./scripts/build_app.sh --install    # optional install to /Applications/fMRIViewer.app
```

The app uses the local Python environment and bundles the engine. For native export, Swift must be on `PATH` and the Brainsight installation must provide `/Library/Application Support/Rogue Research/Brainsight/ProjectTemplates/MNIICBM152-v20.bsproj`. The viewer and image export work without that installation.

In TMS mode the T1 slices show the selected map with the same two-sided palette, threshold and colour-scale maximum as the 3D surface and its legend. They show the anatomy alone while the map cannot be used for planning, for example when you view a contrast in the reversed direction.

## Coil poses in TMS mode

Every oriented target in TMS mode is a trajectory, so it has a coil pose as well as a location. The engine computes the pose from the participant’s own anatomy in two steps and reports each step separately.

- **Scalp-flush trajectory (`skin_ray_v2`).** The engine intersects a ray from the cortical target with the triangles of the embedded Skin. It repeats the search for up to 24 rounds and accepts the result only when the coil axis agrees, within 0.05°, with the scalp normal averaged over a 28 mm patch (Gaussian σ = 18 mm). A flat coil face centred on the contact is then tangent to that averaged scalp. A contact that fails a check is never reported, for example when the ray crosses the Skin several times or the scan cuts off the patch. Such a trajectory falls back to the brain normal, is marked `brain_normal` and carries a warning.
- **Handle direction (`mid_normal_tensor_v1`).** With automatic alignment the engine fits the direction across the local gyrus in a 10 mm geodesic patch of the participant’s native FreeSurfer surface, which is the midthickness surface where it is available. It lays the handle along that direction and chooses the end that points backward. A fit that is too weak, with a coherence below 0.30, is never applied. The target then gets 0° and a warning. **Auto-align to gyrus** is on for new targets when the app starts. You can always set a manual angle from 0° to 360° with the **Coil angle** slider, turn the handle half a turn with **Flip 180°**, or return to the fitted direction with **Align**.

These poses are geometric proposals, not stimulation settings. “Flush” describes one tangent point. On a convex scalp the wings of a flat coil still stand off the head, and the engine models neither the coil housing nor hair. A separate screen warns when the Skin rises more than 2 mm above a 28 mm tangent disk around the contact, so that you review coil access there. +Y is only the geometric forward direction, away from the handle. The engine does not compute the induced electric field in V/m or any neural response. Those need a calibrated electromagnetic model, for example in SimNIBS 4, and verification by the trained operator. Read [Scalp contact and handle direction](docs/brainsight.md#scalp-contact-and-handle-direction) before you rely on a pose. It gives every threshold and caveat, and it explains how Brainsight stores the pose and passes it to SimNIBS.

On the command line, `pick` and the batch planner take `--angle-mode manual` or `--angle-mode gyrus`. `plan.json` records the method versions, the contact measures, the applied angle and the quality of the fit for every pose, and `grid.tsv` repeats them for the nodes of each grid. The [engine contract](docs/engine_contract.md#scalp-contact-solver) defines these fields.

## Export from TMS mode

Choose **Export Project…** after reviewing targets and either verifying all four landmarks or clearing them. The **Export Project** sheet then shows the export format, a summary of the plan and the functional maps to include. **Choose Folder & Export…** asks for the destination folder and starts the export.

To verify a landmark, choose **Review** in the sidebar. The 3D view and the T1 slices are centred on the point. Check it against the air–skin boundary on the slices, then choose **Verify**. Errors that block export appear in a red box and warnings in an amber box, each under the name of its landmark. Warnings cover weak T1 signal, a point near the scan edge, a T1 edge that disagrees with the point or the Skin, and mirrored ear landmarks that differ by more than 10 mm. Check the notch just above each tragus (not the tragus itself) and faint nose tips. The native draft embeds this Skin so Brainsight 2.5 can use it for surface refinement and validation (confirm the selected Skin on the target navigator). See [Landmarks on the embedded Skin and session validation](docs/brainsight.md#landmarks-on-the-embedded-skin-and-session-validation), which also explains what to check when session validation exceeds 5 mm.

- **Brainsight 2.5 draft and images** adds `DRAFT.bsproj` and `Relink.command`. The result sheet lists the embedded reconstructions when reported. Check all warnings, especially any missing surfaces or disagreement between a surface statistic and the volume.
- **Images only** (`--images-only`) creates a bundle for manual header registration. This remains selectable when the native writer is available. A failed native export reports an error.

Every export includes the map of each target. Under **Functional overlays** you can add the participant’s other task and resting-state maps. Check them one by one, use **Target maps only**, **All task** or **All rest**, or check **Export all available overlays** to include every map. Maps that targets use stay checked and carry a **Target** badge. The sheet counts the maps and estimates the added size: each map is an uncompressed NIfTI of about 4 bytes per T1w voxel. The individual choices are cleared when another participant or session loads. Extra maps start unchecked in Brainsight 2.5’s **Inspector → Overlays**. Turning one on updates the 2D MRI slices live (and 3D cortical surfaces where Brainsight 2.5 supports overlay blending on imported `Isosurface` meshes), without adding meshes. The result sheet reports how many functional maps were written. Batch exports use `--overlay KEY`, repeated for each map, or `--all-overlays`. See [Choose the functional maps](docs/brainsight.md#choose-the-functional-maps).

Both modes include the 1 mm RAS+ T1w, functional NIfTI overlays, binary ROIs, `atlas.tsv`, `grid.tsv`, `plan.json` and QC sheets. `plan.json` lists the SHA-256 hash of every image. `Relink.command` compares the linked images with it and refuses to link a changed or missing one. Oblique, flipped or non-1 mm input is resampled in the same scanner coordinate system. In native drafts the meshes are embedded. Only the anatomical and non-ROI overlay NIfTIs need relinking.

When the source anatomy supports them, three independent 3D reconstructions are available for review in **Targets** and **Session Perform**. Because `Reconstruction.shouldBlend` is transient in Core Data v20, a native v20 draft cannot pre-enable **Blend in overlays** on `Isosurface` reconstructions in the database (`plan.json` still records `should_blend` as the intended review setting). Verify whether and how Brainsight 2.5 supports overlay blending on imported `Isosurface` meshes on the target navigator, and always review 2D MPR slices and paint ROIs alongside 3D views. Where 3D overlay sampling is used, review resting FC r maps on FreeSurfer Midthickness: the projected rest volume is zero outside labelled cortex, so an r map can drop to zero at the target vertices on FreeSurfer Pial. Paint ROIs start hidden, and you can turn each one on as needed.

| Reconstruction | Review use |
|---|---|
| FreeSurfer Midthickness | Start here for functional maps. Sampling within the cortical ribbon reduces partial-volume dilution by cerebrospinal fluid at the pial boundary. Projected resting FC r maps are designed for this surface. |
| FreeSurfer Pial | Inspect the full outer gyral and sulcal contours and compare them with the slices. Task z maps can also display here when overlay blending is enabled, but resting FC r values can drop to zero. |
| Skin | Review scalp anatomy and landmark positions independently, without overlay blending. It is the same mesh that the viewer shows, and since detector version 1.1 it follows faint nose tips. Confirm on the target Brainsight 2.5 navigator that it is selected automatically so you do not need to build Rogue Research’s default Skin. |

## Synthetic checks

Run from `viewer/`. The app checks with `--integration` exercise the demo study, images-only export and, when available, native export with both cortical surfaces and Skin. Both exports include the demo’s one map that no target uses as an extra overlay, and a further images-only export checks that **Export all available overlays** writes the same maps.

```bash
PYTHONPATH=engine .venv/bin/python -m unittest discover -s tests -v
./app/Checks/run.sh --integration
study_dir="$(mktemp -d)"
.venv/bin/python -B engine/brainsight_surface.py demo --out "$study_dir"
.venv/bin/python -B engine/brainsight_surface.py discover --root "$study_dir"
```

To test image geometry and transfer, use the separate asymmetric phantom with two 3×3 grids (18 nodes). Run the [offline checks and navigator review](docs/brainsight.md) before interpreting any draft. To generate just the phantom images, append `--images-only` to the phantom command and skip the native model and transfer checks. To add one synthetic surface (`should_blend:true` in `plan.json`) for a surface check, append `--embedded` instead. The two options cannot be combined.

```bash
phantom="$(mktemp -d)/geometry-test"
.venv/bin/python engine/brainsight_phantom.py "$phantom"
swift tests/check_brainsight_model.swift /Applications/Brainsight.app "$phantom"
.venv/bin/python engine/brainsight_audit.py "$phantom"
```

## Components and limits

- `app/` contains the SwiftUI and SceneKit sources and Swift checks. `tests/` contains Python tests, worker benchmarks and Swift contract and schema checks.
- `engine/brainsight_surface.py` implements the [JSON-line worker and CLI](docs/engine_contract.md). `brainsight_plan.py` also supports batch and Tk planning. `brainsight_trajectory.py` solves the scalp contact and the grid geometry, and `brainsight_cortex.py` fits the handle direction on the native surfaces. `brainsight_v20.py` writes and verifies the native store. `brainsight_pack.py` prepares a private study for transfer.
- Keep identifiable T1w scans, face and skin geometry, caches, drafts and unencrypted ZIPs on approved systems outside version control.
- These research drafts have no vendor certification and contain no stimulation session or device commands. Local checks cover the schema, installed Core Data v20 model and transfer. Opening, overlay blending, Session Perform, save/reopen, trajectory review and tracker registration still require independent validation on the Brainsight 2.5 navigator before stimulation. Coil poses are geometric proposals. No local check validates scalp contact, coil access, handle direction or the induced field on a participant.
