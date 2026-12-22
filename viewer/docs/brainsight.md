# Brainsight 2.5 research exports

Use the analysis Mac to prepare a private export folder and matching ZIP. Native drafts target **Brainsight 2.5 (Core Data v20)** only. The writer (`engine/brainsight_v20.py`) takes only the storage schema, the Core Data model tables and the model version metadata from the vendor’s `MNIICBM152-v20.bsproj` template. It drops the template’s saved window, tab and selected-view settings, then writes its own standard scenes and display properties. The anatomy and coordinates come from the individual participant. No MNI registration is inferred.

> **Validation boundary.** Local checks cover the file schema, installed `BSProjectDocument20` Core Data model (73 entities, version 20) and transfer/relink procedure. Live opening, 3D display, overlay blending, **Session Perform**, saving and reopening, and physical tracker registration still require independent validation on the Brainsight 2.5 navigator before stimulation. These experimental research drafts have no vendor certification and create no stimulation session, device commands or stimulation parameters. Coil poses in a draft are geometric proposals. Check scalp contact, coil access and handle direction on the navigator and on the participant, as described in [Scalp contact and handle direction](#scalp-contact-and-handle-direction).

## Choose the export

In `fMRIViewer`, select the participant and anatomical session, review the slices and cortex, then switch to TMS mode. Review every target, grid and trajectory, including each warning about [scalp contact and handle direction](#scalp-contact-and-handle-direction). Verify all four image landmarks or clear them for later placement, as described in [Landmarks on the embedded Skin and session validation](#landmarks-on-the-embedded-skin-and-session-validation). Then choose **Export Project…**. The viewer checks the whole plan first. If a target, grid or landmark still needs attention, it reports the problem and goes no further. Otherwise the **Export Project** sheet opens. It shows the export format, a summary of the plan (the number of targets, the landmark status and any control targets) and the functional maps to include. Choose **Choose Folder & Export…** to pick the destination folder and start the export, or **Cancel** to return to the plan.

- **Brainsight 2.5 draft and images** includes `DRAFT.bsproj`, embedded 3D reconstructions when available and `Relink.command`. Native creation requires macOS, Swift on `PATH` and `/Library/Application Support/Rogue Research/Brainsight/ProjectTemplates/MNIICBM152-v20.bsproj`. The sheet selects this format by default when the Mac can write a native project. Review the reported reconstruction names and all export warnings.
- **Images only** (`--images-only` on the CLI) works without Brainsight. It also remains available on a Mac capable of writing a native project. When the Mac cannot write a native project, the sheet offers only this format and says why, for example `No Brainsight 2.5 template` or `Swift unavailable`. To import, create a project in Brainsight 2.5, load the exported T1w as anatomical and add the matching maps and binary masks using header registration. Check positions against the QC sheets, `grid.tsv` and `plan.json`. This option includes no project or embedded surfaces.

Both participant bundles include the 1 mm scanner RAS+ T1w, functional and atlas NIfTI overlays, binary ROI masks, `atlas.tsv`, `grid.tsv`, `plan.json`, QC images and `READ-ME.txt`. Keep them together. The ZIP is unencrypted. The T1 and Skin contain identifiable facial anatomy and bookmarks can contain local paths. Keep all copies on approved systems outside version control.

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

| Reconstruction | Source and intended use | Intended review setting (`plan.json` `should_blend`) |
|---|---|---|
| **FreeSurfer Midthickness** | Bilateral native midthickness, or the midpoint of matched pial and white vertices. Use first for functional maps. Sampling inside the cortical ribbon reduces partial-volume dilution by cerebrospinal fluid at the pial boundary. Projected resting-state r maps are designed for this surface. | `true` (verify overlay blending in Brainsight 2.5) |
| **FreeSurfer Pial** | Bilateral outer cortical surface. Use for full gyral and sulcal anatomy and comparison with the T1w. Volume signal can be weaker at this boundary, and a projected resting-state r map can drop to zero at the target vertices. | `true` (verify overlay blending in Brainsight 2.5) |
| **Skin** | Scalp reconstructed from the full-head T1w and brain mask, with a locally adaptive nose tip (detector version 1.1). It is the same mesh that the viewer shows and that the landmark checks use. Confirm on the target navigator that Brainsight 2.5 selects it automatically for the session, as described in [Brainsight uses the embedded Skin](#brainsight-uses-the-embedded-skin). Review the outer head and landmark locations separately. | `false` (unblended) |

In Core Data v20 each mesh is written as a persistent `Isosurface` (`ZTYPE=2`, `ZDATASET=NULL`) with v20’s required non-optional `ZBOX1` (`RRBox` v1), `ZTHRESHOLDMIN1=0`, `ZTHRESHOLDMAX1=0`, and embedded `RRMesh` v5 geometry (using `NSMutableData` buffers). This selects the generic **Surface** window with no marching-cubes recompute button. Geometry is embedded independently of the maps, with no functional values baked into vertex colours. **Important Core Data v20 limitation:** unlike Core Data v21, `Reconstruction.shouldBlend` is transient in Core Data v20 (there is no `ZSHOULDBLEND` column in SQLite), so a native v20 draft cannot pre-enable **Blend in overlays** on `Isosurface` reconstructions in the database. `plan.json` still records `should_blend` (`true` for cortical surfaces, `false` for `Skin`) as the intended review setting. Verify whether and how Brainsight 2.5 supports overlay blending on imported `Isosurface` meshes on the target Brainsight 2.5 navigator, and always verify 2D MPR slices and paint ROIs alongside 3D views.

The anatomical T1w has `transparentBelowMin=1` and `transparentAboveMax=1` in its `DataSetProperty`. With both flags set, a blended FreeSurfer surface shows its uniform cortex colour (`CORTEX_COLOUR` in the writer) underneath the functional overlays. The anatomical display window spans the full T1w intensity range from its minimum to its maximum, so no voxel falls outside the window and the 2D MPR slices look the same as Brainsight’s default display. Paint ROIs start hidden in **Targets** and **Session Perform**, and you can turn each one on when you need it.

**Extra functional maps.** The draft turns on only the first functional map, which is normally the map of the first target. Every [extra map](#choose-the-functional-maps) starts unchecked in **Inspector → Overlays**. Each map is its own volume overlay, linked to every 2D MPR view and to the 3D views of both FreeSurfer surfaces. Turning a map on therefore updates the 2D MRI slices live (and, where Brainsight 2.5 enables **Blend in overlays** on imported `Isosurface` meshes, the colours of the single **FreeSurfer Midthickness** and **FreeSurfer Pial** reconstructions at the same time). The draft never adds a mesh for a map, so an export with many maps still has exactly the three reconstructions in the table above. Turn on one map at a time when you compare them, because maps that are on together are drawn over each other in the same colour scale and are hard to tell apart. If no target map has a live overlay, because none reached its cutoff, the first extra map starts on instead, and the export warns about it.

1. In **Targets**, choose **FreeSurfer Midthickness** in a 3D view. To control visibility, use the view selector’s **Customize… → Reconstructions** list. Hide Skin and Pial while assessing Midthickness.
2. Check whether and how **Blend in overlays** is available and enabled for that imported `Isosurface` in Brainsight 2.5. In **Inspector → Overlays**, enable one functional volume and check its threshold, colour scale and opacity. The draft enables the first functional map by default. A separate reconstruction window may start with overlays hidden. The paint ROIs start hidden. Always verify the 2D MPR slices and paint ROIs alongside 3D views; turn on one ROI when you want to compare it with the map, and keep the atlas and the other ROIs hidden while you judge the functional signal.
3. Toggle the map off and on. Switch between the task z and projected resting-state r maps when both are available, and turn on each extra map in turn. Compare any 3D surface colours with the same locations in the 2D MPR slices. Repeat the task z check on **FreeSurfer Pial**. Judge projected resting-state r maps on Midthickness, because they can drop to zero at the target vertices on Pial (explained below). Select **Skin** separately and verify that it stays unblended.
4. Repeat the checks in **Session Perform** during an offline rehearsal. The navigator creates session views when a session is opened. Check the available reconstructions, target locations and overlay controls there, then save a working copy, close it and repeat after reopening.

For the corresponding controls on the target navigator, see the Brainsight 2.5 user manual in the app’s Help menu (chapters covering reconstructions, targets, overlays and sessions).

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
  swift tests/check_brainsight_model.swift /Applications/Brainsight.app "$folder"
  "$python" engine/brainsight_audit.py "$folder"
done
```

To rehearse embedded surface display on the phantom as well, build a second phantom with `"$python" engine/brainsight_phantom.py "$work/surface-phantom" --embedded` and run the same three checks on it. This adds one synthetic surface, `TEST Asymmetric surface` (`should_blend:true` in `plan.json`), whose narrow end meets the left sphere and whose wider end meets the right cube. Its `CHECK-FIRST.txt` then includes the surface checks. `--embedded` cannot be combined with `--images-only`.

Only use trusted projects and helpers. Keep each original folder beside its matching ZIP. Repeat these checks for participant bundles before transfer.

- **Store read-back.** `brainsight_v20.py` validates the draft against `plan.json`, including image geometry, poses, Core Data v20 archive formats (`RRTransform` v2, `RRMesh` v5, `RRStructuredGrid` v4, `RRLookupTable` v3, `RRBox` v1, `RRPoint` v1) and embedded mesh data. `tests/check_brainsight_model.swift` independently opens the store read-only against the installed `BSProjectDocument20.mom` (73 entities, `com.rogue-research.xcdatamodel-version == 20`, `NSStoreModelVersionIdentifiers == ["BSProjectDocument20"]`) and checks entity counts.
- **Transfer rehearsal.** `brainsight_audit.py` verifies the master, archive contents, hashes and helper, extracts to a temporary path and runs `Relink.command`. It checks that only file bookmarks change, including a comparison of embedded mesh data, and uses Foundation to confirm resolution to the moved files while the originals still exist.
- **Optional capture check.** Use `"$python" engine/brainsight_audit.py "$work/geometry-test" --capture /path/to/opening.png` only with a fresh full-resolution Brainsight 2.5 synthetic **Targets** capture in the expected 3 × 2 layout. The check covers the opening coronal and transverse slices only. It cannot assess the lateral grid, 3D blending or tracker accuracy. Establish a new capture baseline for the navigator build and review any layout or display-scale mismatch manually.

## Transfer and validate on the navigator

1. Transfer the matching ZIP on an approved system, extract the whole folder and keep an untouched master. Work in a fresh copy before opening or saving anything.
2. For a native export, run `./Relink.command` in the extracted directory on a Mac with Swift, then open `LOCAL-DRAFT.bsproj` in Brainsight 2.5. The helper first compares every image it links with the SHA-256 hashes in `plan.json`. It names each changed or missing file and links nothing until all of them match. It then writes a new copy and rewrites only the anatomical and non-ROI overlay `.nii` bookmarks. The embedded paint ROIs and meshes stay intact. Without Swift the helper still checks the images. Once it reports that they match, open a copy of `DRAFT.bsproj` and locate the `.nii` files by exact name. The helper does not check files it does not link: ROI NIfTIs, tables, QC images and the draft itself. For an images-only bundle, compare `shasum -a 256 *.nii` with `images` in `plan.json`. Never overwrite the master.
3. Start with the phantom’s `CHECK-FIRST.txt`. Select NIfTI scanner coordinates in millimetres. Inspect each marker and all four landmark beads in three planes. Check the left sphere at `(−31, 17, 13)` (z = 5, inside the ROI) and right cube at `(24, −23, −16)` (z = 8, outside it), regardless of screen orientation.
4. Check **both 3×3 grids, 18 nodes in total**, at 10 mm spacing. The first grid’s centre coincides with the left sphere and the other eight nodes hit satellites at S = 13 mm. The tilted left lateral grid is off the opening slices. Its centre is `(−40, 10, −20)`, its +X satellite is `(−40, 0, −20)` and its +Y satellite is `(−34, 10, −12)`. Verify all nine lateral node names, signs and positions. Save a copy and repeat after reopening.
5. Use the surface demo to run the [3D and overlay checks](#review-the-3d-surfaces-and-functional-overlays). Compare a participant draft against a manually created reference project in the same build, including origin, orientation, widely separated slices, surfaces, overlays, masks, landmarks, targets, grid nodes and trajectory poses. Verify tracker and head registration independently with the trained operator. If session validation exceeds 5 mm, work through [When session validation exceeds 5 mm](#when-session-validation-exceeds-5-mm).

Record the software build, inputs and discrepancies. A blank view, conversion prompt, missing content, crash, wrong side, swapped axes, incorrect spacing, pose or unexpected overlay behaviour is a failed check. Stop and investigate against the master and source MRI. Revalidate after any change to the writer, input conventions, template or navigator build.

## Anatomy, coordinates and provenance

Use the full-head fMRIPrep T1w with scanner sform, its matching brain mask, native `desc-aparcaseg_dseg` and the relevant functional maps. Choose the anatomical session used by the source GLM. The engine rejects ambiguous anatomy, template coordinates, conflicting coded qform and sform, nonfinite anatomy and inconsistent labels. Cortical targeting requires the native atlas. A fast preprocessing run that omitted FreeSurfer may support anatomy review only.

**Resampling.** The working and export grid is 1 mm RAS+. Oblique, flipped and non-1 mm T1w inputs are resampled onto a grid covering the original voxel centres, with linear interpolation for intensities and nearest-neighbour sampling for labels and masks. Scanner coordinates in millimetres remain unchanged. Padded corners outside the acquired volume cannot become target nodes. Interpolation adds no spatial resolution.

**Coordinates.** Use the exported T1 affine and shape. The internal-to-scanner transform is `world = affine @ flip`, where `flip` sends `(i,j,k)` to `(nx−1−i, ny−1−j, k)`. The writer uses `to_internal = inv(world)` once for scanner-RAS+ vertices, landmarks and target poses. The loader has already resolved FreeSurfer coordinates and [warns](engine_contract.md#surface-coordinate-frames) when a surface seems displaced from the cortical ribbon by about 2 mm or more. A second flip or source-to-working voxel transform would displace the meshes. The exported NIfTIs carry sform code 1 (scanner), so every image’s `WorldTransform` row in Core Data v20 uses `NIfTI:Scanner` (`ZTYPE=1`, with no persistent `ZSOURCE` column because `source` is transient in v20, unlike v21’s `(ZSOURCE=1, ZTYPE=1)` `NIfTI:S:Scanner`) and stores `world` as its matrix. Brainsight computes each grid node’s pose in `-[BSGridNode realPosition]` as `parent @ adjustment @ flat @ Rz(nodeTwist)`. This composition order was confirmed by historical static inspection of a Brainsight 2.6b1 binary; the `TargetNode`, `Grid` and `Trajectory` Core Data entity hashes are identical between Core Data v20 and v21, and live verification on the target Brainsight 2.5 navigator is still required before stimulation. The writer sets node twist to zero and stores each node’s adjustment so that this product equals the planned node pose. See the [matrix and grid-pose convention](engine_contract.md#scanner-ras-to-brainsight-coordinates).

**Source checks.** A coarse task-map check requires over 80% of nonzero voxels inside the brain mask and nonzero signal in over 65% of cortex. These checks cannot rule out local distortion, a small registration error or a different participant with similar anatomy. The pipeline’s first-level Nilearn maps may lack a units flag. For those maps the engine interprets transforms in millimetres. The atlas uses the individual’s native Desikan–Killiany parcellation with compact indices in `atlas.tsv`.

**Missing geometry.** Cortex requires both native pial hemispheres. When measured midthickness and matched white inputs are both unavailable for a hemisphere, only Pial can be exported for cortex. Display-only meshes and approximate inward offsets never substitute for missing native data. The writer reports omissions, including unavailable Skin. Invalid or ambiguously transformed supplied geometry fails validation.

**Review records.** `plan.json` retains source hashes, original and working affines, resampling status, selection and model information, thresholds, run values, landmarks and warnings. For every trajectory it also records how the pose was obtained: the solver version (`trajectory_version`), whether the scalp contact was accepted (`contact_status`), the contact measures, whether the angle was manual or automatic (`angle_mode`), the angle that was applied (`coil_angle`) and the gyrus fit with its coherence, status and source surface. The engine computes each pose again during export and writes that fresh result. The [engine contract](engine_contract.md#plan-and-embedded-geometry) lists the keys. Each `reconstructions` entry gives its name, kind, `should_blend`, `scanner_ras` frame, vertex and face counts, hemisphere ranges where applicable, source hashes and two SHA-256 digests. `geometry_sha256` covers the vertex and face counts, the scanner-space coordinates, the unit normals and the triangle indices. `rrmesh_sha256` covers the exact mesh bytes embedded in the project, so it changes if any stored bit changes. The `images` dictionary contains only NIfTI hashes. The [engine contract](engine_contract.md#plan-and-embedded-geometry) describes how to compare the manifest and embedded geometry.

- A binary ROI includes every part of the selected parcel meeting the positive display threshold. Custom selections use all labelled cortex. Inspect the review PNGs for coverage, dropout and alignment, particularly near lesions and in inferior temporal cortex.
- `grid.tsv` lists exact scanner-space node locations, task z or resting r, and separate volume readouts. Task z is interpolated at the node. Voxel labels and volume membership use the nearest T1 voxel. Inspect out-of-ROI nodes, nearby gyri, sulci, depth and field spread with the study team. When the draft has a trajectory or a curved grid, each row also gives the pose of its node: the scalp contact, the depth, the Z and Y axes, the contact measures and the angle and gyrus fit of the grid centre. `grid.tsv` has rows only for grids, so the pose of a single target is in `plan.json` alone. The [engine contract](engine_contract.md#scanner-ras-to-brainsight-coordinates) lists the columns.
- In a native draft each grid node is named with explicit one-based column and row numbers, for example `GRID_02_Task (1,1)`. These names match the `brainsight_node` column of `grid.tsv`. If you change a grid’s size in Brainsight, Brainsight regenerates the nodes with its own zero-based names, and they no longer match `grid.tsv`.
- The [viewer engine](engine_contract.md#geometry-and-orientation) supports curved grids and a separate trajectory for every node. [Scalp contact and handle direction](#scalp-contact-and-handle-direction) explains how each pose is computed and what it does not show. Check the target and the scalp contact separately, including the handle direction along −Y. A `brain_normal` fallback has no measured scalp contact. Verify pose, twist and accessibility independently before stimulation.

## Scalp contact and handle direction

Every oriented target that you place in the viewer is a trajectory. It stores a coil pose as well as a location. The engine works the pose out from the participant’s own anatomy in two separate steps.

1. **Scalp-flush trajectory.** The engine finds the direction in which the coil axis leaves the head. It chooses the direction so that a flat coil face, centred where the axis crosses the scalp, lies tangent to the scalp at that point. The method is named `skin_ray_v2`.
2. **Handle direction.** The engine then turns the coil about that axis. In automatic mode it fits the direction across the local gyrus with the method named `mid_normal_tensor_v1`. In manual mode it uses the angle that you set.

The two steps report their results separately. A good scalp contact says nothing about the handle direction, and a confident handle fit says nothing about whether the coil can reach the scalp.

> **Geometry only.** Everything in this section is geometry computed from the T1w, the embedded Skin and the FreeSurfer surfaces. The thresholds are engineering choices for these research drafts. They are not vendor specifications or clinical guidance. The engine does not compute the induced electric field, and it does not model a real coil housing, hair, a cap or compression of the scalp. A trained operator must check contact, access and handle direction on the participant before stimulation.

The thresholds were chosen in an offline benchmark on seven pilot participants, with 124 cortical sites and curved grids around them. The benchmark used an exploratory version of both methods, and its figures have not been measured again with the engine code. The thresholds were chosen and tested on the same participants, so treat them as exploratory. The figures quoted below as benchmark results all come from it.

### Coil axes

A pose is a right-handed set of three unit vectors, X, Y and Z, given in scanner RAS+ coordinates.

| Axis | Meaning for a figure-of-eight coil |
|---|---|
| ±X | The two wings lie along X, one on each side of the centre. |
| −Y | The handle extends along −Y. |
| +Y | **Forward**, along the junction of the wings and away from the handle. This is a geometric label only, as explained in [Forward is a geometric direction](#forward-is-a-geometric-direction). |
| +Z | Outward. Z points from the cortical target through the scalp contact and away from the head. |

Brainsight uses the same axes (see the Brainsight 2.5 user manual for the target navigator’s coil axis diagram). Historical static inspection of a Brainsight 2.6b1 app and its coil mesh, `TMSCoil.vtk`, confirmed that the wings lie along ±X, the handle extends along −Y, and the origin is the centre of the contact face with +Z pointing up through the casing, and that the formulas Brainsight uses for its target, angle and twist errors have the same signs. The `TargetNode`, `Grid` and `Trajectory` Core Data entity hashes are identical between Core Data v20 and v21, and live verification on the target Brainsight 2.5 navigator is still required before stimulation.

The coil angle is the twist about Z in degrees. Positive angles turn the coil counter-clockwise when you look down on the scalp from outside. At the top of the head, 0° points the handle to the participant’s left and 90° points it backward. Elsewhere the 0° reference is carried over the scalp by the smallest rotation, so the same number means a different direction on another part of the head. Judge the direction from the drawn handle, not from the number.

### Scalp-flush trajectory

`skin_ray_v2` works on the embedded Skin, which is the same mesh that Brainsight uses during the session. The cortical target never moves.

1. **Reference direction.** The engine blurs the brain mask with a 9 mm Gaussian and takes the outward direction of its gradient at the target. This brain normal stays fixed for the rest of the calculation. A node of a flat grid uses the brain normal at its own position. For a node of a curved grid, the reference is the outward normal of the cortical envelope at that node.
2. **First guess.** The engine ranks nearby outward-facing Skin vertices to get a first guess of the scalp normal. The guess only starts the search. It is never reported as a contact.
3. **Exact crossing.** The engine casts a ray from the target along the current direction and intersects it with the triangles of the Skin, in double precision. It keeps every crossing, outward and inward, so that a ray that leaves the head and enters it again, for example through an ear, is noticed. Crossings less than 0.000001 mm apart count as one, because a ray through an edge that two triangles share hits both.
4. **Scalp normal at the scale of the coil.** At the first crossing the engine averages the Skin’s vertex normals within 28 mm of that point. Each normal is weighted by a Gaussian of its distance from the crossing, with σ = 18 mm. Only vertices that face outward relative to the brain normal are used (dot product above 0.25). The average follows the scalp over an area about the size of the middle of a coil, so a small bump or crease cannot swing the coil.
5. **Repeat.** The engine measures the angle between the current direction and this smoothed normal, takes the smoothed normal as the new direction and repeats steps 3 and 4. It stops when the angle is at most 0.005°, or after 24 rounds. It keeps the round with the smallest angle, and the shorter ray if two rounds tie. The reported direction and contact therefore always belong to the same ray.

The result counts as a scalp contact only if all of these checks pass.

- The scan contains the whole head, not only the brain, and the target lies inside the head mask.
- The ray crosses the Skin exactly once, going outward. A ray with several crossings, such as one through an ear and then the scalp, is rejected.
- The final angle between the direction and the smoothed normal is at most 0.05°.
- The contact is more than 1 mm from every edge of the acquired scan, including the edges of zero padding.
- The ray does not graze the Skin. The angle between the ray and the normal of the triangle that it crosses is at most 60° (cosine at least 0.5).
- The direction is within 40° of the brain normal.
- At most 5% of the weight of the smoothing patch lies on vertices within 1 mm of a scan edge. A patch that the scan cuts off would give a biased normal.
- The contact is close to the nearest point of the scalp. The distance along the ray may exceed the shortest distance from the target to the Skin by at most 1.0 mm.

If any check fails, the engine does not report a contact. The trajectory then uses the brain normal as its axis and is marked `brain_normal`. It has no `scalp_ras`, its depth is at most an estimate from the head mask, and a warning gives the reason, for example `The ray has multiple Skin crossings. Using the brain-normal fallback.` When the depth is such an estimate, the warning also says `Depth is estimated from the head mask.` The engine never describes a missing or rejected contact as flush. Move such a target, or check it with particular care on the participant.

An accepted contact is marked `scalp_normal`. These values are recorded in `plan.json` for the target and for every grid node. `grid.tsv` repeats them for every node of a grid.

| Value | Meaning |
|---|---|
| `scalp_ras` | The contact, where the axis crosses the Skin. It lies exactly on the axis, at the target plus `depth_mm` times Z. |
| `depth_mm` | The distance from the cortical target to the contact along the axis. |
| `tilt_deg` | The remaining angle between Z and the smoothed scalp normal at the contact. It is at most 0.05°. |
| `angle_from_brain_deg` | The angle between Z and the brain normal. Above 30° the engine adds a steep-angle warning, because such a site is often near an ear or the face. |
| `min_skin_distance_mm` | The shortest distance from the target to any point of the Skin. |
| `disk_rise_mm` | The result of the access screen described in the next section. |

In the benchmark the angle between the coil axis and the smoothed scalp normal at the actual crossing had a mean of 2.72° and a maximum of 12.48° with the previous method, which blended the contact ray with the normal. With the repeated search the mean was 0.0020° and the maximum 0.0049°. The search needed a median of five rounds and at most nine. The ray was on average 0.15 mm longer than the shortest distance to the Skin, and at most 0.67 mm longer.

### What flush contact does not guarantee

“Flush” means one thing here. At the contact, the coil axis is at right angles to the scalp as averaged over the middle of the coil. A flat coil face centred on the contact is then tangent to that averaged scalp at one point. It does not mean that the whole coil touches the head.

- **The wings stand off a convex scalp.** A flat face that touches a sphere of radius ρ at its centre is ρ − √(ρ² − d²) above the sphere at a distance d from the centre. That is roughly d²/(2ρ) while d is small compared with ρ. On a sphere of radius 85 mm the gap is about 14 mm at 47 mm from the centre, which is where the wing openings of Brainsight’s coil model are centred. In the benchmark, the gap between the tangent plane and the Skin 25 mm from the contact along X had a median of 3.0 mm and ranged from −1.0 to 7.9 mm over 248 probes. A negative gap means that tissue rose above the plane. At none of the 124 sites were both probes within 0.1 mm of the scalp.
- **The scalp under the contact is a smoothed one.** The axis is at right angles to the scalp averaged over a 28 mm patch, not to the small triangle that it crosses. In the benchmark the axis was on average 6.55° from the normal of the crossed triangle.
- **The coil is not modelled.** The engine treats the coil face as a flat plane. It does not know the shape of your coil’s housing, and it does not model hair, a cap or compression of the scalp.
- **A 28 mm disk screens for obstacles.** The engine looks at every Skin vertex that lies above the tangent plane at the contact and within 28 mm of the coil axis, measured sideways. `disk_rise_mm` is the largest height of such a vertex above the plane. When it exceeds 2 mm the engine adds the warning `Skin rises … mm above the 28 mm tangent disk. Review coil access.` Some part of the Skin, such as an ear or an uneven stretch of scalp, then stands where the flat coil face would be. The contact itself can still be valid, and the warning is kept either way. This 28 mm is a sideways radius about the axis. It is a separate use of the same length as the 28 mm smoothing patch in step 4. The disk covers only the middle of a coil. Brainsight’s coil model is about 188 mm wide across the wings, so the absence of this warning does not show that the coil fits.
- **Brainsight does not model contact either.** Historical static inspection of a Brainsight 2.6b1 app found no calculation of coil contact or air gap (confirm on the target Brainsight 2.5 navigator). During a session the coil is wherever the tracker sees it. Brainsight’s target error is the sideways distance from the target to the coil’s axis, so it does not change as the coil moves along the axis. The operator must bring the coil down onto the scalp and judge the contact.

### Gyrus-perpendicular handle direction

In automatic mode the engine turns the coil about Z so that the handle line runs across the local gyrus, at right angles to its sulcal walls. The coil’s Y axis then crosses the gyrus. `mid_normal_tensor_v1` fits this direction once, at the centre of the target.

1. **Surface.** The engine uses the participant’s native FreeSurfer surface for the hemisphere of the target. It prefers the measured midthickness surface, which lies halfway through the cortical ribbon. Without it, it uses the midpoint of the matched pial and white surfaces, which the engine has already validated. With neither, it uses the native pial surface itself and records that in the result. It never uses a display-only mesh built from the brain mask, an estimated inward offset or the sulcal shading that the viewer draws.
2. **Vertex.** The fit starts from the surface vertex that the pick identified. This is the clicked vertex for a click on the cortex and the peak vertex for the peak of a resting-state seed. For a click on a slice and for the peak of a task map it is the surface vertex nearest to the target. The vertex must be labelled cortex and lie within 3 mm of the target. The hemisphere comes from the selection, the parcel and the cortical label at the target, and these must agree. It is never guessed from the sign of the R coordinate.
3. **Patch.** The engine collects the cortical vertices that can be reached from that vertex along the edges of the surface within 10 mm. Distance measured along the surface is called geodesic distance. A point on the far bank of a sulcus can be a few millimetres away in a straight line but much further along the surface, so the patch stays on connected cortex around the target.
4. **Weights.** Each vertex counts in proportion to the surface area around it, which is one third of the area of every triangle that it belongs to, times a Gaussian of its geodesic distance with σ = 5 mm.
5. **Normals in the coil plane.** The engine computes the surface normal at each vertex on this same surface and keeps only the part that lies in the plane of the coil face, at right angles to Z. It does not rescale that part to unit length. A normal that points straight at the coil, as on the crown of a gyrus, therefore adds almost nothing. A normal that lies in the coil plane, as on a sulcal wall, adds its full length.
6. **Dominant line.** Write t for the two in-plane components of a normal and w for its weight. The engine forms the 2 × 2 matrix M = Σ w t tᵀ / Σ w and takes the eigenvector with the larger eigenvalue. This is the in-plane direction along which the weighted normals are longest on average. Because t tᵀ is the same for t and −t, the two walls of a gyrus, whose normals point in opposite directions, add up instead of cancelling. The eigenvector is the line along which the wall normals lie, which is the direction across the gyrus. The handle is laid along this line.
7. **Which way the handle points.** A line has two ends, so the fit does not say on which side of the coil the handle goes. The engine picks the end that points more backward, with a smaller pull downward and toward the side of the head that the target is on. In symbols it picks the handle direction H with the larger H · pref. Here pref is −A + 0.25 s R − 0.25 S, projected into the coil plane and scaled to unit length. s is −1 for the left hemisphere and +1 for the right. R is the rightward normal of the head’s fitted mid-sagittal plane, A is the scanner’s anterior direction projected onto that plane and S = R × A. If the plane cannot be fitted, the scanner’s own axes are used and a warning says so.

The engine accepts the fit only if the patch supports one clear direction. It applies three rules and records two of the measures.

| Measure | Meaning | Fit rejected when |
|---|---|---|
| Coherence, `gyrus_coherence` | How strongly the normals favour one line. It is the difference of the two eigenvalues of M divided by their sum. It is 0 when the normals point equally in all in-plane directions and 1 when they all lie on one line. | below 0.30 |
| Trace, `gyrus_trace` | The sum of the two eigenvalues, which is the weighted mean squared length of the in-plane parts of the normals. It is near 0 when the whole patch faces the coil. | below 0.05 |
| Effective sample size | (Σ w)² / Σ w², the number of equally weighted vertices that would carry the same information. It is not recorded. | below 10 |

When the fit is rejected, or when the target has no native surface or no cortical vertex within 3 mm, the engine reports no automatic direction. A warning gives the reason, for example `Gyrus alignment unavailable. Low coherence of the gyrus direction (< 0.30).` In automatic mode the engine then uses 0° instead and adds the warning `Using the 0° fallback angle. Review handle direction.` It never applies a rejected fit silently. 0° is only the fixed reference of the angle scale, not a recommendation, so set the angle by hand for such a target.

Two review flags can come with an accepted direction.

- **Ambiguous direction.** `gyrus_sign_score` is |H · pref|, from 0 to 1. Below 0.10 the handle line is almost at right angles to the preferred direction, so the choice between its two ends is nearly arbitrary. The engine still applies the angle, but it marks the result `ambiguous_sign` and adds the warning `Gyrus handle polarity is ambiguous. Review the direction or flip by 180°.` Treat the direction as a candidate until you have reviewed it.
- **Handle toward the face.** If the handle has any forward component (H · A ≥ 0), the engine adds the warning `The suggested handle points anteriorly. Review face and coil access.` It does this whatever the score.

The preference for a backward handle is a convention for access. It cannot show that the handle clears the face or the shoulder, and it says nothing about which direction of current is physiologically better.

In the benchmark the fit was accepted at 106 of the 124 sites, and the median coherence over all sites was 0.595. The rule chose a backward handle at 105 of the 106. The remaining site had a forward handle although its score, 0.128, was above 0.10, which is why the two flags are separate. Between neighbouring surface vertices where both fits were accepted, the handle direction changed by at most 10.94°. Where one of the two neighbours fell back to 0°, the direction could jump by more than 90°. So review the angle again whenever you move a target, especially when its coherence is near 0.30.

### Manual angle and Flip 180°

You can always overrule the automatic direction. The viewer has these controls in TMS mode.

- **Auto-align to gyrus.** This checkbox decides how the next target starts. It is on when the app starts. With it on, a new target gets the automatic direction in the same step that finds its scalp contact. Changing the checkbox changes no target that already exists.
- **Coil angle.** The slider sets a manual angle from 0° to 360° in steps of 5°. An automatic angle is rarely a multiple of 5°, so the knob rests on the nearest step while the label shows the true angle, rounded to a whole degree. The angle becomes manual only when you move the knob to another step. In manual mode the engine uses your angle. It still reports its own fit as `gyrus_angle`, with the coherence and the flags, so that you can compare the two.
- **Align.** This button returns the selected target to the automatic direction. It is unavailable where the engine found no clear gyrus direction.
- **Flip 180°.** This button sets a manual angle 180° away from the current one. The handle moves to the opposite end of the same line and the forward direction reverses. Use it when the automatic direction is ambiguous or points the handle toward the face.

A change of grid size, spacing or curvature keeps the mode of the target. For an automatic target the engine fits the direction again in the same step. **Snap to Peak** fits it again at the new centre, so check the direction after a snap.

Below the slider the viewer summarizes each pose: how the angle was chosen, the coherence of the fit, the scalp contact and any flag. It writes `Flush` for an accepted contact. Read that word as [What flush contact does not guarantee](#what-flush-contact-does-not-guarantee) defines it. The automatic controls appear only with an engine that supports the alignment. With an older engine the viewer offers manual angles only.

For a grid the coil angle also turns the grid itself, because its columns and rows follow X and Y. After a flip of 180°, node (i, j) lies where node (−i, −j) was, so the node names and the rows of `grid.tsv` change places. The engine recomputes the grid, the node values and the names after every change of angle. Check the node names again after a flip.

### Forward is a geometric direction

+Y is called forward because it points along the midline of the coil, away from the handle. With automatic alignment this line crosses the local gyrus at right angles. That is all the pose says.

- **It is not the direction of the induced current.** Under the centre of a figure-of-eight coil the induced electric field lies along the Y line. Which way it points along that line depends on the coil model, the direction of the current in the windings, the pulse waveform and the stimulator’s current-direction setting. Brainsight’s pose stores none of these. The two coil models named for SimNIBS in historical static inspection of a Brainsight 2.6b1 app show the problem. For the same sign of the rate of change of current, the primary field under the centre points along +Y for the Magstim 70 mm figure-of-eight model and along −Y for the MagVenture MC-B70 model. This was computed offline from the SimNIBS coil files. It was not measured.
- **It is not a field strength or an activation.** The electric field at the target in V/m, and whether neurons respond to it, depend on the coil, the stimulator output and the participant’s head. Estimating them needs a calibrated electromagnetic model of the individual head and of the real coil, for example in SimNIBS 4, and verification by the trained operator under the study protocol. The engine computes neither.
- **It is a geometric fit, not a physiological optimum.** The fit finds the line along which the cortical normals of a 10 mm patch lie most strongly. The benchmark compared it with anatomy only. No motor responses or other recordings were used.

### Curved grids

A grid has one centre and several nodes. The engine treats them in this order.

1. It solves the centre first. It finds the scalp contact and then the handle direction, automatic or manual.
2. It places the nodes. On a curved grid each node is bent onto the cortical envelope.
3. It solves a separate scalp contact for every node with `skin_ray_v2`, using the node’s own reference normal.
4. It does not fit the handle again at the nodes. It carries the centre’s frame to each node by the smallest rotation that turns the centre’s Z into the node’s Z. The engine function for this is `transport_frame`. The handle direction therefore changes smoothly over the grid, and the choice between the two ends of the handle line is made only once.

The centre node has exactly the centre pose. Because the 0° reference depends on Z, the same handle direction has a different angle number at each node. `grid.tsv` gives that number as `local_coil_angle`.

A node whose contact fails a check falls back to its own reference normal and is marked `brain_normal`. A warning names it, for example `Grid node (1, -1) needs review. The ray has multiple Skin crossings. Using the brain-normal fallback.` The grid is then not scalp-flush at that node. The engine does not replace a rejected direction with a neighbour’s. Reduce the size or the spacing of the grid, or review that node with particular care.

Off-centre disk-rise warnings are condensed in the combined review and export warning list so a grid near an ear does not repeat the same line for every node. When one off-centre node rises above 2 mm, the summary names it (`Grid node (i, j). Skin rises … mm above the 28 mm tangent disk. Review coil access.`). When several do, one line reports the count and the highest node (`Skin rises more than 2 mm above the 28 mm tangent disk at N off-centre grid nodes. Maximum rise … mm at node (i, j). Review coil access.`). Each node’s own `grid_points[].contact_warnings` entry and the `disk_rise_mm` column of `grid.tsv` keep every individual node’s value.

On every trajectory grid, flat or curved and at any spacing, the engine also compares every node with its neighbours in the same row and column. If Z or the handle direction changes by more than 25° between two neighbours, it adds a warning that names both nodes. The 25° limit was examined only at 6 mm and 10 mm spacing. Wider spacing usually changes direction more between neighbours, so more pairs can exceed it.

In the benchmark every node had an accepted contact in 120 of 124 grids of 3 × 3 nodes at 6 mm spacing, and in 84 of 124 grids of 5 × 5 nodes at 10 mm spacing. Rejected nodes are therefore common on large grids. No two accepted neighbours differed by more than 25°.

### How Brainsight stores and uses the pose

- **Target.** A trajectory target is stored in the `ZPOSITION` field of its row as one 4 × 4 matrix. Its columns are X, Y and Z in Brainsight’s internal coordinates. Its translation is the **cortical target**, not the scalp contact. Brainsight reads this matrix back unchanged as the pose of the target.
- **Scalp contact.** The project does not store the contact. It is recorded in `plan.json` and `grid.tsv`. When Brainsight needs a point on the scalp, for its SimNIBS export or a robot projection, it takes the outermost crossing of the line through the target along Z with the chosen surface, within 300 mm. An accepted `skin_ray_v2` trajectory crosses the embedded Skin exactly once, so that crossing is the recorded contact when the chosen surface is the embedded `Skin`. This does not hold for a `brain_normal` fallback.
- **Grid nodes.** The grid’s own `ZPOSITION` holds the centre pose. Each node stores its flat offset in `ZPOSITION` and a correction in `ZTRANSFORM`. The correction is chosen so that the pose that Brainsight composes for the node equals the planned node pose. The grid’s curvature and node twist are zero. See the [matrix and grid-pose convention](engine_contract.md#scanner-ras-to-brainsight-coordinates).

Two actions in Brainsight replace exported poses. Avoid them on a draft, or export a new draft afterwards.

- **Editing a grid.** If you change a grid’s size, spacing or curvature, or move the whole grid, Brainsight regenerates the `ZTRANSFORM` of every node. With zero curvature the result is a flat grid whose nodes are all parallel, and the exported node poses are lost. Moving a single node rewrites only that node. Opening the project does not change the nodes.
- **Snap to.** **Snap to** changes a pose in up to three ways, and the first two happen on every snap.
  1. It moves the target onto the snap surface. The target is then no longer the cortical point that you planned.
  2. It replaces Z by the normal of the snap surface at the new position, which it interpolates from the vertex normals of the triangle there. For a grid it also curves the grid onto the snap surface, which regenerates every node pose.
  3. If you also choose an orientation surface that differs from the snap surface, Brainsight then tilts the target, or every node of a grid, once more by a rule of its own. That rule aims Z mostly along the line from the target to one vertex of the orientation surface next to the crossing.

  In each step Brainsight keeps the twist as a stored angle, which is a different rule from the engine’s. The rule in step 3 was read from historical static inspection of a Brainsight 2.6b1 app and re-implemented for an offline test. It was not run in Brainsight 2.5. On a synthetic ellipsoid head with 0.8 mm mesh edges, applying it to a scalp-flush pose changed Z by a median of 0.6° to 2.9°, depending on the depth of the target and the roughness of the mesh, and by at most 8.9°. Compared with a handle carried along by the smallest rotation, the handle direction changed by up to 30.2°, with the largest changes at lateral sites. A coarser Skin mesh would change Z more. Steps 1 and 2 were not part of that test.

### SimNIBS export from Brainsight

Brainsight can write a SimNIBS simulation for selected targets (see the Brainsight 2.5 user manual for the target navigator’s SimNIBS workflow). The points below come from historical static inspection of a Brainsight 2.6b1 app and its bundled script; the `TargetNode`, `Grid` and `Trajectory` Core Data entity hashes are identical between Core Data v20 and v21, but no live SimNIBS run was made from a v20 draft in Brainsight 2.5, so verify the result on the target Brainsight 2.5 navigator and in SimNIBS before you rely on it.

- For each target Brainsight takes the stored pose, keeps its rotation and moves its origin to the outermost Skin crossing S described above. It adds no distance between the coil and the scalp.
- It converts the pose to scanner coordinates with the world transform W of the anatomical image and relabels the axes: `matsimnibs = W · [X Y Z | S] · diag(−1, 1, −1, 1)`. In SimNIBS terms, x = −X, y = +Y and z = −Z, and the coil centre is S. This agrees with the [SimNIBS coil position convention](https://simnibs.github.io/simnibs/build/html/documentation/sim_struct/position.html) and its [figure of the coil axes](https://simnibs.github.io/simnibs/build/html/_downloads/46a4ff127db96296fb4238660aec96f0/coil_axesorientation.pdf), in which the coil’s z axis points into the head and its y axis points away from the handle. The handle stays on the same side.
- Brainsight needs W to be a scanner-type world transform (`ZTYPE=1`, `NIfTI:Scanner` in Core Data v20; `source` is transient with no `ZSOURCE` column). The writer marks an image that way only when its NIfTI sform code is 1 (scanner). The engine requires a scanner sform on the source T1w and writes sform code 1 on every exported image, so a draft from this engine meets the requirement. With a T1w that had no scanner sform, Brainsight’s SimNIBS run would stop with an error (0x416) before it writes a script.
- If the line of any selected target misses the surface, Brainsight stops the whole run (error 0x40d).
- SimNIBS works in the world coordinates of the T1w that its head model was built from. Build the head model from a T1w in the same scanner coordinates as the exported one, and check the coil position in SimNIBS.

The [engine contract](engine_contract.md#brainsight-storage-and-simnibs) gives the same matrix written directly from `plan.json`.

### Review each pose

1. In the viewer, look at the coil mark of every target and grid node. The legend names its parts. **Handle −Y** is the dark bar that ends in a thick grip. **Forward +Y** is the blue bar that ends in a cone. Read the cone as “away from the handle”, not as a current direction. For the selected target, and for a new pick, a thin cross called the **Gyrus guide** appears where the engine found a gyrus direction. Its long line runs across the gyrus, where an aligned handle lies, and its short line runs along the gyrus.
2. Read every warning of the target. Treat a `brain_normal` fallback, a steep angle, a rise above the tangent disk, a 0° fallback angle, an ambiguous direction and a forward-pointing handle as open questions that you must settle before you export.
3. After export, compare the pose columns of `grid.tsv` and the target records of `plan.json` with what you reviewed.
4. On the navigator, check each trajectory in **Targets** against the T1w and the Skin: the target location, the point where the axis leaves the scalp, the handle side and the numbering of the grid nodes. Rehearse on the asymmetric phantom first.
5. On the participant, the trained operator decides whether the coil can sit at the contact with the handle as planned, and adjusts if it cannot. Record any change.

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
- **Add at crosshairs** records a point inside the functional ROI. Width 1 gives a marker alone. Widths 3 and 5 add flat square grids. A flat grid does not follow the head, and a warning names each node that lies in the air outside it. A brain-mask gradient blurred at 9 mm sigma defines the plane. These axes do not estimate a coil pose or field direction. A [language mapping study](https://onlinelibrary.wiley.com/doi/10.1002/hbm.70340) used 1 cm spacing. The configurable 3×3 preview does not imply nine independent stimulation sites or 10 mm accuracy.
- Select **Anatomy only**, identify each landmark on the skin in three planes and click **Record**. Use **Show** to review a point. Place all four or leave them for the navigator. **Build research draft** writes under `derivatives/brainsight/sub-<ID>/<timestamp>/` by default. It does not open the navigator.

The batch example selects a largest-component peak for each requested parcel. Add `--images-only` to omit the native draft or `--reuse-landmarks path/to/plan.json` to reuse a reviewed set. Supply `--anat-session ses-01` only if it is the correct reference.

A batch target is a flat marker grid unless you ask for more. These options apply to every `--region` of the run and need at least one.

- `--trajectory` drafts a [scalp-flush trajectory](#scalp-flush-trajectory) for each target and for every grid node.
- `--curved` bends each grid along the cortical envelope.
- `--angle DEG` sets a manual coil angle.
- `--angle-mode gyrus`, or the shorter `--align-gyrus`, fits the [handle direction across the gyrus](#gyrus-perpendicular-handle-direction) at each target. It turns trajectories on by itself. Leave `--angle` out with it, because a nonzero angle stops the run.

```bash
engine/Brainsight.command SUB01 --derivatives ../derivatives \
  --map production/sprod_gt_evsem --region L-precentral \
  --size 3 --spacing 6 --curved --angle-mode gyrus \
  --out ../derivatives/brainsight/new-oriented-draft
```

A batch run shows no preview, so nobody has seen its poses before the draft is written. Read every warning in `READ-ME.txt` or `plan.json`, check the pose columns of `grid.tsv`, and review each pose as described in [Review each pose](#review-each-pose). A target that fell back to `brain_normal` or to the 0° angle is still written, with its warning.

To export more functional maps than the targets use, add `--overlay KEY` once for each extra map, for example `--overlay almsemanticvisual/language_gt_control --overlay rest/55b_L`. Add `--all-overlays` instead to include every task map that has a native volume and every resting-state seed. Both options need `--region`, and an unknown key stops the export with an error. The extra maps start unchecked in the draft, as described in [Extra functional maps](#review-the-3d-surfaces-and-functional-overlays). `--list` prints the map keys that can become overlays, followed by the parcel names.

## Review a stroke lesion

The macOS viewer prefers the reviewed native T1w mask (`desc-reviewed_mask.nii.gz`) over the automated nnU-Net ATLASv2 result (`desc-nnunet_mask.nii.gz`). Check the source, volume and cautions in the **Lesion** section. **Show lesion** switches the magenta overlay on both the cortex and the three T1 planes. Always check the volume, including deep regions that the cortical projection cannot show. Confirm that the selected anatomical session matches the mask and that any `fsnative` projection was regenerated after review.

Inspect small masks **below 20 cm³**, especially those **below 10 cm³**, and check periventricular margins against the original anatomy. An empty mask gives no usable distance. A warning identifies a target or grid node inside the mask or within 5 mm of a positive voxel centre. This threshold is a research review convention; voxel-center distances can overstate surface clearance by ~0.5 mm, and a larger distance cannot establish safety or rule out missed tissue. The check covers target points only and does not model the coil path, field spread or registration error.

In Brainsight 2.5 exports, `lesion_mask.nii.gz` is written aligned to the exported T1w grid (and embedded as a Paint ROI in native v20 drafts). Verify orientation and boundaries in all three planes. Hiding the viewer overlay does not suppress export or warnings. Check `plan.json` for the source mask hash, aligned image hash, volume, review flags, warnings and target/node measurements. In `grid.tsv`, `in_lesion` is `1` inside and `0` outside; `distance_to_lesion_mm` is `0.0000` inside and blank for an empty mask. Without a lesion input, the export omits the mask, metadata and columns.

## Landmarks on the embedded Skin and session validation

Place and verify the four landmarks in the viewer. The native draft embeds the same Skin that the viewer shows; confirm on the target Brainsight 2.5 navigator that it is selected automatically during the session.

### Brainsight uses the embedded Skin

A native draft stores the viewer’s Skin as a Core Data v20 `Isosurface` (`ZTYPE=2`, `ZDATASET=NULL`, non-optional `ZBOX1`, `ZTHRESHOLDMIN1=0`, `ZTHRESHOLDMAX1=0`, embedded `RRMesh` v5 geometry) with the name (`ZNAME`) `Skin`. It is the same mesh, with the same vertices, faces and normals, that the viewer shows and that the landmark checks measure against. Historical static inspection of a Brainsight 2.6b1 binary shows that `mainSkinReconstruction` prefers, in this order, a reconstruction whose name contains “skin”, then one of type 0 (a Skin computed by Brainsight itself), then one whose name contains “scalp” and finally an anatomical fallback, taking the earliest-created object in each group. Confirm on the target Brainsight 2.5 navigator that Brainsight selects the embedded `Skin` automatically so you do not need to build Rogue Research’s default Skin. A session uses the selected Skin for surface refinement points and snapping, and validation measures **Distance to Skin** against it. The landmarks themselves are stored as crosshair positions. The four-point landmark fit and the **Closest Landmark** reading do not use any Skin.

- After export, check that the result sheet lists `Skin` under **Embedded reconstructions** and that no export warning says that the Skin is unavailable.
- On the navigator, confirm in **Targets** and in a rehearsal session that `Skin` is the only skin reconstruction.
- Do not create a second Skin in the same project. Brainsight may keep the earlier mesh selected, so the session would not use the Skin that you expect. To compare Rogue Research’s Skin with ours, build it in a separate copy of the project.

### How the Skin follows faint nose tips

The Skin starts from a whole-head mask. The mask keeps voxels brighter than the larger of 15% of the median brain intensity and five times the background noise, then closes gaps and fills the inside. The receive coil picks up little signal at the front of the nose, so a faint nose tip can fall below this threshold. In an offline investigation of six pilot scans, two nose tips peaked at only 4.9% and 14.1% of the median brain intensity. The global 15% threshold cut both tips off. So did the thresholds estimated for Rogue Research’s own Skin on the same scans, which were about 16–21% of the median brain intensity.

Detector version 1.1 (`DETECTOR_VERSION = "1.1"` in the engine) therefore follows the local T1 contrast at the front of the nose.

- The correction is confined to a patch in front of the face. The patch is defined in a head frame taken from the fitted mid-sagittal plane of the brain. The origin is the centre of the brain mask on that plane, x points right, y is the scanner’s anterior direction projected onto the plane and z points up. The frame leaves out the landmark detector’s estimate of head pitch. The patch has full weight from 117 mm in front of the origin, within 10 mm of the midline and from 95 mm below to 5 mm above the origin. The weight falls smoothly to zero at 103 mm in front of the origin, 22 mm from the midline, 120 mm below and 25 mm above the origin.
- Inside the patch the edge of the Skin follows the local image instead of the global threshold. The local level is 45% of the nearby maximum of the lightly smoothed T1, but never lower than 4% of the median brain intensity or five times the background noise. The patch weight blends this local edge with the original mask.
- If no voxel in the patch is brighter than its local level, the Skin is unchanged. Tissue that is not connected to the head, such as a separate object in front of the face, is removed. Only holes that are completely enclosed are filled.
- If the mid-sagittal plane cannot be fitted, or its symmetry error exceeds 4 mm, the Skin uses the global threshold alone.
- Only the outer connected surface is kept. Internal air pockets no longer leave separate inner surfaces, so the viewer, the landmark checks and the exported Skin use exactly the same mesh.
- The Skin cache includes the detector version, so a Skin cached by version 1.0 is rebuilt instead of reused.

The offline investigation used the same six scans both to develop and to test the nasal field. Its figures come from the exploratory version of the field that detector version 1.1 implements, and they have not been measured again with the engine code. In it, the closest distance from the T1-derived tip to the Skin fell from 13.76 to 1.11 mm and from 3.80 to 0.02 mm at the two faint tips, and from 1.96 to 0.07 mm at a third tip whose signal was 15.4%. A model of Rogue Research’s default Skin missed the two faint tips by 19.75 and 10.54 mm. Over 7,212 face samples, the 95th percentile of the distance along the surface normal fell from 2.27 to 1.32 mm. On 248,788 scalp vertices more than 35 mm above the origin, the largest movement was 0.000108 mm and the largest change in normal direction was 0.00653°. This does not test every target or trajectory. The engine tests check the same property on a synthetic head: scalp vertices more than 35 mm above the origin must move less than 0.001 mm and keep identical normals. One bright tip moved slightly away from the T1 estimate, from 0.04 to 0.43 mm. The correction cannot restore a tip that the scan cut off, and the landmark checks below still flag weak or cropped tips.

The engine never moves a landmark. Every check, every export and every `--reuse-landmarks` run checks the saved positions again against the current Skin. A saved automatic point must still match the new automatic proposal within 0.1 mm. If it does not, the check reports that the edited coordinates must be marked as manual, which blocks export, and `--reuse-landmarks` stops with `Saved landmarks are incomplete, unverified or invalid`. Place the point again in the viewer, which marks it as manual, check it on the T1 slices and verify it. A draft exported before detector version 1.1 can miss a faint nose tip by several millimetres. Export a new draft before the session.

### Landmark checks in the viewer

In TMS mode the **Landmarks** section of the sidebar lists the four landmarks and shows how many are verified.

1. Choose **Auto** to propose all four points, or choose a landmark by its name (or press 1–4) to place it yourself. While a landmark is chosen, a click on the Skin in the 3D view places it there. A click on a 2D slice only moves the cursor and the slices. Choose **Set here**, or press Return, to place the landmark at the cursor once the slices show it.
2. Choose **Review** on a placed landmark. The 3D view turns to the point, and the axial, coronal and sagittal T1 slices are centred on it. If only the 3D view is showing, choose **Show T1 slices** in the landmark panel at the bottom of the view. Check the point against the air–skin boundary of the T1, not only against the Skin. After you move the cursor, **Saved point** centres the slices on the saved position again without moving the landmark.
3. Choose **Verify** when the point is right. The button then reads **Verified**. Choose it again to clear the confirmation. Moving a landmark always clears its confirmation.

On the slices, a landmark on the displayed slice has a solid ring, and a landmark up to three slices away has a fainter dashed ring. The chosen landmark has a larger, thicker ring and is drawn on top. Green rings are verified and orange rings are not.

The viewer checks the landmarks with the engine again after every change. Errors that block export appear in a red **Blocks export** box. Warnings appear in an amber **Warnings** box. Warnings do not block export, but read each one and check the point on the T1 slices before you verify it. In the sidebar each message starts with the short name of its landmark, wraps in full and can be selected and copied. A red or amber icon on a landmark’s row marks a message, and the row’s tooltip lists that landmark’s messages. The landmark panel at the bottom of the view shows the messages of the chosen landmark. An icon next to the section title shows the most serious message. Notes about progress, such as landmarks that still need verification, appear as grey lines.

For every landmark, placed by hand or automatically, the engine compares the point with the T1 along the line through it at right angles to the Skin. It can add these warnings.

- **Weak local T1 signal.** The brightest T1 value within 3 mm inward from the point is below 10% of the median brain intensity. Faint nose tips often cause this warning. The message gives the peak as a percentage of the median brain intensity.
- **Near the acquired scan edge.** The point is less than 3 mm from the edge of the acquired image, so the landmark may be cut off. The message gives the margin. For a manual point this sentence replaces the shorter **Near scan edge** warning, which still appears for a margin from 3 to 10 mm. An automatic proposal within 10 mm of the edge still blocks export.
- **T1 air–skin transition.** The engine finds where the T1 signal first rises from air into tissue, at the level halfway between the air outside and the tissue just inside. It warns when this edge is more than 2.5 mm from the point, or more than 2.5 mm from the Skin along the same line. The message gives both distances.
- **Mirrored ear landmarks.** The left notch is mirrored across the mid-sagittal plane. When it lands more than 10 mm from the right notch, both ear rows show **Asymmetric ear notches**, and the left notch also shows the total difference and its anterior–posterior (A–P) part in millimetres. A large A–P difference often means that one point sits on the tragus itself, or on a tragus that an earplug has shifted, instead of on the notch just above it.

Before you verify them, check the **notch just above each tragus** (not the tragus itself) and every faint nose tip on the 2D T1 slices. The [engine contract](engine_contract.md#skin-landmarks-and-review) gives the exact rules.

### When session validation exceeds 5 mm

During validation in Brainsight, a point touched with the pointer shows two different readings.

- **Distance to Skin** is the distance from the pointer tip to the nearest point on the selected Skin. Rogue Research’s 3–5 mm guidance for validation applies to this reading.
- **Closest Landmark** names the nearest MRI landmark and gives the straight-line (Euclidean) distance from the pointer tip to it. It does not read the Skin. A large value at a landmark means that the four-point registration, the landmark placement on the MRI or on the person, or the tracking is off.

Work through these checks in order. Record both readings at each landmark before you add any refinement points.

1. Check the four-point registration first. Touch each landmark again with the pointer and note which landmark Brainsight names as closest and how far away it is. Do not add surface refinement points until these readings are acceptable. Refinement fits the pointer samples to the selected Skin. It cannot correct a misplaced landmark, and samples collected on a faint nose tip or a folded ear can pull a correct registration away from the landmarks. After any refinement, recheck all four landmarks and independent scalp points, including points near the target.
2. Check that the ear landmarks on the MRI and on the person are both the **notch just above each tragus**, not the tragus itself. Earplugs can shift the tragus. In the viewer, a mirrored ear warning with a large A–P difference points to this problem.
3. Check that the head tracker is rigid and has not slipped. A rotation of only 3° moves a point 100 mm away, such as the nose, by about 5.2 mm. Recheck after any movement of the tracker or the head.
4. Check the pointer calibration, and check that the pointer has no unexpected tip offset. An offset moves both readings along the pointer’s axis.
5. If the recorded physical landmark positions are available, compare the six distances between the four landmarks with the same distances on the MRI. A rigid fit cannot change distances. If any pair differs by more than 10 mm, at least one of those two landmarks must be more than 5 mm from its match, whatever the fit.

If the readings at the nasion or the nose tip still exceed 5 mm after these checks, do not rely on the registration. Save a closed copy of the project with the session and report it under the study protocol.

## Landmarks and interpretation

The Brainsight 2.5 user manual (landmarks section) describes the nasal bridge, nose tip and **notch just above each tragus**. Earplugs can deform the tragus itself. Each landmark must be reproducible on the MRI and participant. If a scan cuts off a landmark or the anatomy is ambiguous, resolve it with the trained operator. Never invent missing coordinates.

The tool reuses image landmarks only when the subject and T1 hash match. The operator must register and verify the participant at every visit, check independent locations near the regions of interest and recheck after movement. Registration error can be substantial even with neuronavigation, as discussed by [Matilainen et al.](https://pubmed.ncbi.nlm.nih.gov/38479018/). The software does not validate the stimulation field. The lab remains responsible for study approval, participant screening, calibration, protocol and safety.

For a causal claim, define the speech outcome and comparison task in advance, include [controls for sensory and nonspecific effects](https://doi.org/10.1038/s41596-025-01182-4) and test reproducibility on independent data. An fMRI peak alone cannot establish that a location is necessary for speech.
