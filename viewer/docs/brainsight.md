# Brainsight 2.6b research exports

Use the analysis Mac to prepare a private export folder and matching ZIP. Native drafts target **Brainsight 2.6b (Core Data v21)** only. The writer (`engine/brainsight_v21.py`) takes only the storage schema, the Core Data model tables and the model version metadata from the vendor’s `MNIICBM152-v21.bsproj` template. It drops the template’s saved window, tab and selected-view settings, then writes its own standard scenes and display properties. The anatomy and coordinates come from the individual participant. No MNI registration is inferred.

> **Validation boundary.** Local checks cover the file schema, installed `BSProjectDocument21` Core Data model and transfer/relink procedure. Live opening, 3D display, overlay blending, **Session Perform**, saving and reopening, and physical tracker registration still require independent validation on the Brainsight 2.6b navigator before stimulation. These experimental research drafts have no vendor certification and create no stimulation session, device commands or stimulation parameters.

## Choose the export

In `fMRIViewer`, select the participant and anatomical session, review the slices and cortex, then switch to TMS mode. Review every target, grid and trajectory. Verify all four image landmarks or clear them for later placement. Then choose **Export Project…**. The viewer checks the whole plan first. If a target, grid or landmark still needs attention, it reports the problem and goes no further. Otherwise the **Export Project** sheet opens. It shows the export format, a summary of the plan (the number of targets, the landmark status and any control targets) and the functional maps to include. Choose **Choose Folder & Export…** to pick the destination folder and start the export, or **Cancel** to return to the plan.

- **Brainsight 2.6b draft and images** includes `DRAFT.bsproj`, embedded 3D reconstructions when available and `Relink.command`. Native creation requires macOS, Swift on `PATH` and `/Library/Application Support/Rogue Research/Brainsight/ProjectTemplates/MNIICBM152-v21.bsproj`. The sheet selects this format by default when the Mac can write a native project. Review the reported reconstruction names and all export warnings.
- **Images only** (`--images-only` on the CLI) works without Brainsight. It also remains available on a Mac capable of writing a native project. When the Mac cannot write a native project, the sheet offers only this format and says why, for example `No Brainsight 2.6b template` or `Swift unavailable`. To import, create a project in Brainsight 2.6b, load the exported T1w as anatomical and add the matching maps and binary masks using header registration. Check positions against the QC sheets, `grid.tsv` and `plan.json`. This option includes no project or embedded surfaces.

Both participant bundles include the 1 mm scanner RAS+ T1w, functional and atlas NIfTI overlays, binary ROI masks, `atlas.tsv`, `grid.tsv`, `plan.json`, QC images, `READ-ME.txt` and `SHA256SUMS`. Keep them together. The ZIP is unencrypted. The T1 and Skin contain identifiable facial anatomy and bookmarks can contain local paths. Keep all copies on approved systems outside version control.

### Choose the functional maps

Every export includes the map that each target was placed on, with its thresholded overlay and ROI mask. In the **Functional overlays** part of the sheet you can add more task and resting-state maps of the same participant. They can then be compared in Brainsight without a second export.

- The checklist shows every map of the loaded participant, grouped by task, with the resting-state seeds last. A map that a target already uses is checked, cannot be unchecked and carries a **Target** badge, so you can see what is included automatically. A task contrast that has surface data but no native volume is greyed out and marked **No volume**, because only a volume can become a Brainsight overlay.
- **Target maps only** removes every extra map. **All task** adds every task map. **All rest** adds every resting-state map and appears only when the participant has resting-state seeds.
- **Export all available overlays** includes every map that can be exported. While it is on, every row is shown checked and locked. The checkbox stays on for later exports and other participants until you turn it off or quit the app. The individual map choices are different: they are cleared whenever another participant or session loads, so a map chosen for one participant is never requested for another.
- The line under the checklist counts the maps, for example `4 functional maps selected (1 target + 3 extra)` or `All 34 functional maps will be exported`. When the export includes extra maps, the sheet also estimates their size. Each map is written as an uncompressed 32-bit floating-point NIfTI on the 1 mm working grid. That is 4 bytes for every voxel of the exported T1w plus a 352-byte header, or about 43.5 MB for a 192 × 244 × 232 grid. The ZIP copy is compressed with deflate.

Each extra map is exported at the default display cutoff, z ≥ 3.1 for task maps and r ≥ 0.3 for resting-state maps, and its display range runs from that cutoff to the map’s maximum. The file name is the participant prefix, then `extra_` and a two-digit number in export order, then the map key, for example `sub-DEMO_extra_01_almsemanticvisual_language_gt_control.nii`. If no voxel of a map reaches the cutoff, the map is saved as a review file without a live overlay, and an export warning names it. With **Export all available overlays** on, a resting-state seed that cannot be loaded is skipped and named in an export warning. A map that you checked yourself, and any task map, stops the export with an error if it cannot be loaded. The result sheet reports how many live functional overlays were written, for example `5 functional maps · 9 overlays in total with the atlas and ROI masks`. The total also counts the atlas and the ROI masks. The number on the options sheet counts maps and the result counts live overlays, so the two can differ: a map saved as a review file and a skipped resting-state seed are not counted, and a map that targets use at two different cutoffs gets one overlay for each cutoff.

For a batch export, add `--overlay KEY` once for each extra map, or `--all-overlays`, to the planner command described in [Tk and batch planning](#tk-and-batch-planning). For an export through the engine, set `extra_overlays` or `include_all_overlays` in the request, as described in the [engine contract](engine_contract.md#export).

## Review the 3D surfaces and functional overlays

The native writer embeds up to three independently selectable reconstructions. No external mesh import or surface recomputation is needed.

| Reconstruction | Source and intended use | Blend in overlays |
|---|---|---|
| **FreeSurfer Midthickness** | Bilateral native midthickness, or the midpoint of matched pial and white vertices. Use first for functional maps. Sampling inside the cortical ribbon reduces partial-volume dilution by cerebrospinal fluid at the pial boundary. Projected resting-state r maps are designed for this surface. | On (`shouldBlend=1`) |
| **FreeSurfer Pial** | Bilateral outer cortical surface. Use for full gyral and sulcal anatomy and comparison with the T1w. Volume signal can be weaker at this boundary, and a projected resting-state r map can drop to zero at the target vertices. | On (`shouldBlend=1`) |
| **Skin** | Scalp reconstructed from the full-head T1w and brain mask. Review the outer head and landmark locations separately. | Off (`shouldBlend=0`) |

In Core Data each mesh is a persistent `Isosurface` with `ZTYPE=2` and a nil source dataset (`ZDATASET=NULL`). This selects the generic **Surface** window with **Blend in overlays** and no marching-cubes recompute button. Geometry is embedded independently of the maps. Changes to the enabled volumetric overlays drive the surface colours.

The anatomical T1w has `transparentBelowMin=1` and `transparentAboveMax=1` in its `DataSetProperty`. With both flags set, a blended FreeSurfer surface shows its uniform cortex colour (`CORTEX_COLOUR` in the writer) underneath the functional overlays. The anatomical display window spans the full T1w intensity range from its minimum to its maximum, so no voxel falls outside the window and the 2D MPR slices look the same as Brainsight’s default display. Paint ROIs start hidden in **Targets** and **Session Perform**, and you can turn each one on when you need it.

**Extra functional maps.** The draft turns on only the first functional map, which is normally the map of the first target. Every [extra map](#choose-the-functional-maps) starts unchecked in **Inspector → Overlays**. Each map is its own volume overlay, linked to every 2D MPR view and to the 3D views of both FreeSurfer surfaces. Turning a map on therefore updates the 2D MRI slices and, with **Blend in overlays** on, the colours of the single **FreeSurfer Midthickness** and **FreeSurfer Pial** reconstructions at the same time. The draft never adds a mesh for a map, so an export with many maps still has exactly the three reconstructions in the table above. Turn on one map at a time when you compare them, because maps that are on together are drawn over each other in the same colour scale and are hard to tell apart. If no target map has a live overlay, because none reached its cutoff, the first extra map starts on instead, and the export warns about it.

1. In **Targets**, choose **FreeSurfer Midthickness** in a 3D view. To control visibility, use the view selector’s **Customize… → Reconstructions** list. Hide Skin and Pial while assessing Midthickness.
2. Check **Blend in overlays** for that surface. In **Inspector → Overlays**, enable one functional volume and check its threshold, colour scale and opacity. The draft enables the first functional map by default. A separate reconstruction window may start with overlays hidden. The paint ROIs start hidden. Turn on one ROI when you want to compare it with the map, and keep the atlas and the other ROIs hidden while you judge the functional signal.
3. Toggle the map off and on. Switch between the task z and projected resting-state r maps when both are available, and turn on each extra map in turn. Compare the changing surface colours with the same locations in the slices. Repeat the task z check on **FreeSurfer Pial**. Judge projected resting-state r maps on Midthickness, because they can drop to zero at the target vertices on Pial (explained below). Select **Skin** separately and verify that it stays unblended.
4. Repeat the checks in **Session Perform** during an offline rehearsal. The navigator creates session views when a session is opened. Check the available reconstructions, target locations and overlay controls there, then save a working copy, close it and repeat after reopening.

For the corresponding controls, see the Brainsight 2.6b user manual in the app’s Help menu, figures 9-9 and 9-10 and chapters 13, 15 and 16.

**Interpret the displayed values carefully.** Brainsight blends the volume at the mesh. The viewer can display a native surface GLM, a coverage-normalized sample through the cortical ribbon or the original resting FC vertex. Task volumes are linearly interpolated onto the working T1 grid. For rest, each labelled cortical voxel uses the nearest same-hemisphere midthickness sample less than 3 mm away. Missing, unmapped and non-cortical values become zero. Projected resting-state r maps are therefore designed for **FreeSurfer Midthickness**. The rest volume is zero outside labelled cortical voxels, and Pial vertices sit on the boundary between grey matter and cerebrospinal fluid. As a result, Brainsight can sample zero at the target vertices on **FreeSurfer Pial** even when Midthickness shows the correlation clearly. Preserve surface and volume readouts, signed values and threshold-disagreement warnings. A patch visible on one surface may be weaker or absent on the other.

## Offline checks on the analysis Mac

First create two complementary synthetic studies. The **geometry phantom** tests image axes, markers and grid indexing. The **surface demo** supplies bilateral cortical geometry, Skin and task and rest maps. Its export below adds the demo’s second task map as an extra overlay, which starts unchecked in Brainsight. Use a new private destination. Run these commands from `viewer/` with the vendor template installed.

```bash
./scripts/setup_venv.sh
work="$(mktemp -d)"
python=.venv/bin/python
"$python" engine/brainsight_phantom.py "$work/geometry-test"
"$python" engine/brainsight_surface.py demo --out "$work/demo"
"$python" engine/brainsight_surface.py export \
  --root "$work/demo/derivatives" --subject DEMO --anat-session ses-01 \
  --request '{"targets":[{"name":"Task","key":"production/sprod_gt_evsem","region":"L-precentral","size":1},{"name":"FC","key":"rest/55b_L","region":"L-precentral","size":1}],"extra_overlays":["almsemanticvisual/language_gt_control"]}' \
  --out "$work/surface-test"

for folder in "$work/geometry-test" "$work/surface-test"; do
  (cd "$folder" && shasum -a 256 -c SHA256SUMS)
  swift tests/check_brainsight_model.swift /Applications/Brainsight.app "$folder"
  "$python" engine/brainsight_audit.py "$folder"
done
```

To rehearse surface blending on the phantom as well, build a second phantom with `"$python" engine/brainsight_phantom.py "$work/surface-phantom" --embedded` and run the same three checks on it. This adds one synthetic blended surface, `TEST Asymmetric surface`, whose narrow end meets the left sphere and whose wider end meets the right cube. Its `CHECK-FIRST.txt` then includes the surface checks. `--embedded` cannot be combined with `--images-only`.

Only use trusted projects and helpers. Keep each original folder beside its matching ZIP. Repeat these checks for participant bundles before transfer.

- **Store read-back.** `brainsight_v21.py` validates the draft against `plan.json`, including image geometry, poses and embedded mesh data. `tests/check_brainsight_model.swift` independently opens the store read-only against the installed `BSProjectDocument21.mom` and checks entity counts.
- **Transfer rehearsal.** `brainsight_audit.py` verifies the master, archive contents, hashes and helper, extracts to a temporary path and runs `Relink.command`. It checks that only file bookmarks change, including a comparison of embedded mesh data, and uses Foundation to confirm resolution to the moved files while the originals still exist.
- **Optional capture check.** Use `"$python" engine/brainsight_audit.py "$work/geometry-test" --capture /path/to/opening.png` only with a fresh full-resolution 2.6b synthetic **Targets** capture in the expected 3 × 2 layout. The check covers the opening coronal and transverse slices only. It cannot assess the lateral grid, 3D blending or tracker accuracy. Establish a new capture baseline for the navigator build and review any layout or display-scale mismatch manually.

## Transfer and validate on the navigator

1. Transfer the matching ZIP on an approved system, extract the whole folder and keep an untouched master. In a fresh working copy, run `shasum -a 256 -c SHA256SUMS` before opening or saving anything. Stop on any mismatch.
2. For a native export, run `./Relink.command` in the extracted directory on a Mac with Swift, then open `LOCAL-DRAFT.bsproj` in Brainsight 2.6b. The helper writes a new copy and rewrites only the anatomical and non-ROI overlay `.nii` bookmarks. The embedded paint ROIs and meshes stay intact. Without Swift, open a copy of `DRAFT.bsproj` and locate the verified `.nii` files by exact name. Never overwrite the master.
3. Start with the phantom’s `CHECK-FIRST.txt`. Select NIfTI scanner coordinates in millimetres. Inspect each marker and all four landmark beads in three planes. Check the left sphere at `(−31, 17, 13)` (z = 5, inside the ROI) and right cube at `(24, −23, −16)` (z = 8, outside it), regardless of screen orientation.
4. Check **both 3×3 grids, 18 nodes in total**, at 10 mm spacing. The first grid’s centre coincides with the left sphere and the other eight nodes hit satellites at S = 13 mm. The tilted left lateral grid is off the opening slices. Its centre is `(−40, 10, −20)`, its +X satellite is `(−40, 0, −20)` and its +Y satellite is `(−34, 10, −12)`. Verify all nine lateral node names, signs and positions. Save a copy and repeat after reopening.
5. Use the surface demo to run the [3D and overlay checks](#review-the-3d-surfaces-and-functional-overlays). Compare a participant draft against a manually created reference project in the same build, including origin, orientation, widely separated slices, surfaces, overlays, masks, landmarks, targets, grid nodes and trajectory poses. Verify tracker and head registration independently with the trained operator.

Record the software build, inputs and discrepancies. A blank view, conversion prompt, missing content, crash, wrong side, swapped axes, incorrect spacing, pose or unexpected overlay behaviour is a failed check. Stop and investigate against the master and source MRI. Revalidate after any change to the writer, input conventions, template or navigator build.

## Anatomy, coordinates and provenance

Use the full-head fMRIPrep T1w with scanner sform, its matching brain mask, native `desc-aparcaseg_dseg` and the relevant functional maps. Choose the anatomical session used by the source GLM. The engine rejects ambiguous anatomy, template coordinates, conflicting coded qform and sform, nonfinite anatomy and inconsistent labels. Cortical targeting requires the native atlas. A fast preprocessing run that omitted FreeSurfer may support anatomy review only.

**Resampling.** The working and export grid is 1 mm RAS+. Oblique, flipped and non-1 mm T1w inputs are resampled onto a grid covering the original voxel centres, with linear interpolation for intensities and nearest-neighbour sampling for labels and masks. Scanner coordinates in millimetres remain unchanged. Padded corners outside the acquired volume cannot become target nodes. Interpolation adds no spatial resolution.

**Coordinates.** Use the exported T1 affine and shape. The internal-to-scanner transform is `world = affine @ flip`, where `flip` sends `(i,j,k)` to `(nx−1−i, ny−1−j, k)`. The writer uses `to_internal = inv(world)` once for scanner-RAS+ vertices, landmarks and target poses. The loader has already resolved FreeSurfer coordinates. A second flip or source-to-working voxel transform would displace the meshes. The exported NIfTIs carry sform code 1 (scanner), so every image’s `WorldTransform` row uses the NIfTI sform scanner coordinate system, `NIfTI:S:Scanner` (`ZSOURCE=1`, `ZTYPE=1`), and stores `world` as its matrix. Brainsight computes each grid node’s pose in `-[BSGridNode realPosition]` as `parent @ adjustment @ flat @ Rz(nodeTwist)`. This composition order was confirmed against the installed Brainsight 2.6b1 binary. The writer sets node twist to zero and stores each node’s adjustment so that this product equals the planned node pose. See the [matrix and grid-pose convention](engine_contract.md#scanner-ras-to-brainsight-coordinates).

**Source checks.** A coarse task-map check requires over 80% of nonzero voxels inside the brain mask and nonzero signal in over 65% of cortex. These checks cannot rule out local distortion, a small registration error or a different participant with similar anatomy. The pipeline’s first-level Nilearn maps may lack a units flag. For those maps the engine interprets transforms in millimetres. The atlas uses the individual’s native Desikan–Killiany parcellation with compact indices in `atlas.tsv`.

**Missing geometry.** Cortex requires both native pial hemispheres. When measured midthickness and matched white inputs are both unavailable for a hemisphere, only Pial can be exported for cortex. Display-only meshes and approximate inward offsets never substitute for missing native data. The writer reports omissions, including unavailable Skin. Invalid or ambiguously transformed supplied geometry fails validation.

**Review records.** `plan.json` retains source hashes, original and working affines, resampling status, selection and model information, thresholds, run values, landmarks and warnings. Each `reconstructions` entry gives its name, kind, `should_blend`, `scanner_ras` frame, vertex and face counts, hemisphere ranges where applicable, source hashes and two SHA-256 digests. `geometry_sha256` covers the vertex and face counts, the scanner-space coordinates, the unit normals and the triangle indices. `rrmesh_sha256` covers the exact mesh bytes embedded in the project, so it changes if any stored bit changes. The `images` dictionary contains only NIfTI hashes. The [engine contract](engine_contract.md#plan-and-embedded-geometry) describes how to compare the manifest and embedded geometry.

- A binary ROI includes every part of the selected parcel meeting the positive display threshold. Custom selections use all labelled cortex. Inspect the review PNGs for coverage, dropout and alignment, particularly near lesions and in inferior temporal cortex.
- `grid.tsv` lists exact scanner-space node locations, task z or resting r, and separate volume readouts. Task z is interpolated at the node. Voxel labels and volume membership use the nearest T1 voxel. Inspect out-of-ROI nodes, nearby gyri, sulci, depth and field spread with the study team.
- In a native draft each grid node is named with explicit one-based column and row numbers, for example `GRID_02_Task (1,1)`. These names match the `brainsight_node` column of `grid.tsv`. If you change a grid’s size in Brainsight, Brainsight regenerates the nodes with its own zero-based names, and they no longer match `grid.tsv`.
- The [viewer engine](engine_contract.md#geometry-and-orientation) supports curved grids and independent node trajectories. Check the target and scalp contact separately, including the handle direction along −Y. A `brain_normal` fallback has no measured scalp contact. Verify pose, twist and accessibility independently before stimulation.

## Tk and batch planning

With Python 3.12+ and Tk, double-click `viewer/engine/Brainsight.command` and enter the participant code, or run these examples from `viewer/`. Adjust the derivatives path to match the analysis Mac.

```bash
engine/Brainsight.command SUB01 --derivatives ../derivatives --list
engine/Brainsight.command SUB01 --derivatives ../derivatives
engine/Brainsight.command SUB01 --derivatives ../derivatives \
  --map production/sprod_gt_evsem --region L-precentral --region L-superiortemporal \
  --size 3 --spacing 10 --out ../derivatives/brainsight/new-draft
```

- Choose a contrast and left or right FreeSurfer parcel. The initial view contrasts sentence production with picture judgment. Pictures occur in both conditions. Difficulty, decision, response and other differences can remain. Check the participant’s task logs and report against the hypothesis.
- **Find cluster** moves to the highest interpolated z in the largest six-connected suprathreshold component in that parcel. **Next** cycles through other components by size. Cyan marks the parcel edge. Gold marks suprathreshold voxels inside it and orange marks those outside. Click to move the crosshairs and scroll to change slices. Use the printed orientation labels. In the Tk axial and coronal views the participant’s left is at left.
- Review pooled z, per-run values and the visit and run identifiers in `plan.json`. Temporal GLS maps have no per-run z values, so their `run_z` entries are empty. Run values are descriptive because the location was selected on the pooled map. Visual input, effort or movement can contribute to a peak. The pilot data involve covert speech and the project’s shuffle checks show excess positives. The z threshold of 3.1 is for display only.
- **Add at crosshairs** records a point inside the functional ROI. Width 1 gives a marker alone. Widths 3 and 5 add flat square grids. A brain-mask gradient blurred at 9 mm sigma defines the plane. These axes do not estimate a coil pose or field direction. A [language mapping study](https://onlinelibrary.wiley.com/doi/10.1002/hbm.70340) used 1 cm spacing. The configurable 3×3 preview does not imply nine independent stimulation sites or 10 mm accuracy.
- Select **Anatomy only**, identify each landmark on the skin in three planes and click **Record**. Use **Show** to review a point. Place all four or leave them for the navigator. **Build research draft** writes under `derivatives/brainsight/sub-<ID>/<timestamp>/` by default. It does not open the navigator.

The batch example selects a largest-component peak for each requested parcel. Add `--images-only` to omit the native draft or `--reuse-landmarks path/to/plan.json` to reuse a reviewed set. Supply `--anat-session ses-01` only if it is the correct reference.

To export more functional maps than the targets use, add `--overlay KEY` once for each extra map, for example `--overlay almsemanticvisual/language_gt_control --overlay rest/55b_L`. Add `--all-overlays` instead to include every task map that has a native volume and every resting-state seed. Both options need `--region`, and an unknown key stops the export with an error. The extra maps start unchecked in the draft, as described in [Extra functional maps](#review-the-3d-surfaces-and-functional-overlays). `--list` prints the map keys that can become overlays, followed by the parcel names.

## Landmarks and interpretation

The Brainsight 2.6b user manual, chapter 14, describes the nasal bridge, nose tip and **notch just above each tragus**. Earplugs can deform the tragus itself. Each landmark must be reproducible on the MRI and participant. If a scan cuts off a landmark or the anatomy is ambiguous, resolve it with the trained operator. Never invent missing coordinates.

The tool reuses image landmarks only when the subject and T1 hash match. The operator must register and verify the participant at every visit, check independent locations near the regions of interest and recheck after movement. Registration error can be substantial even with neuronavigation, as discussed by [Matilainen et al.](https://pubmed.ncbi.nlm.nih.gov/38479018/). The software does not validate the stimulation field. The lab remains responsible for study approval, participant screening, calibration, protocol and safety.

For a causal claim, define the speech outcome and comparison task in advance, include [controls for sensory and nonspecific effects](https://doi.org/10.1038/s41596-025-01182-4) and test reproducibility on independent data. An fMRI peak alone cannot establish that a location is necessary for speech.
