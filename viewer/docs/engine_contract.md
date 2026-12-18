# Brainsight research engine contract · version 1

Use `engine/brainsight_surface.py` for every Swift request. The wire protocol remains version 1. Native `.bsproj` output targets **Brainsight 2.6b (Core Data v21)** exclusively. The writer, `engine/brainsight_v21.py`, uses the local `MNIICBM152-v21.bsproj` template and `BSProjectDocument21` model. Images-only export is independent of the vendor installation.

All request and response positions are native NIfTI scanner RAS+ millimetres. Positive axes are right, anterior and superior. Keep the T1, surfaces, caches, slices, request files, draft and ZIP private. The T1 and skin include the face. These are offline research drafts. The engine produces no physical registration, stimulation session, stimulation parameters or device commands. Independently review trajectory orientation, twist and accessibility in the navigator.

## Transport

Run from `viewer/` with the environment created by `scripts/setup_venv.sh` (Python 3.12+, tested with 3.13). The worker accepts UTF-8 newline-delimited JSON on stdin. It processes requests in order, flushes one response per line and sends diagnostics to stderr. No startup message is emitted. A caller must drain stderr independently and discard stale replies by ID.

```sh
.venv/bin/python -B engine/brainsight_surface.py serve
```

```json
{"id":1,"cmd":"ping","args":{}}
{"id":1,"ok":true,"result":{"version":1,"ready":true}}
{"id":"bad","cmd":"load","args":{}}
{"id":"bad","ok":false,"error":"the following arguments are required: --root, --subject, --cache"}
```

IDs are strings or integers. A malformed request without a usable ID returns `id:null`. A handler error leaves the worker running. EOF and `shutdown` exit cleanly. `args` defaults to `{}`. Use snake_case keys and finite JSON numbers. Send arrays for `ras` and landmark rows, an object for `request` and a real boolean for `images_only`. A null option is omitted except for the strict pick booleans `curved` and `trajectory`. `request` and `landmarks` also accept a filename or inline JSON text. Clients should ignore extra response keys.

One-shot calls use the same commands, result objects and defaults. stdout contains the bare result with no envelope. An error prints `Error: …` to stderr and exits 1. Use hyphens in option names, three separate numbers for `--ras` and presence of `--images-only` for true. The command name `check_landmarks` keeps its underscore.

```bash
study_dir="$(mktemp -d)"
engine=(.venv/bin/python -B engine/brainsight_surface.py)
"${engine[@]}" demo --out "$study_dir"
common=(--root "$study_dir" --subject DEMO --anat-session ses-01)
"${engine[@]}" load "${common[@]}" --cache "$study_dir/cache"
"${engine[@]}" pick "${common[@]}" --map rest/55b_L --peak-in-region L-precentral --size 5 --spacing 6 --angle 37 --curved --trajectory
"${engine[@]}" landmarks "${common[@]}"
"${engine[@]}" check_landmarks "${common[@]}" --landmarks '[]'
```

### Commands and options

`S` expands to `--root PATH --subject ID [--anat-session ses-XX]`. A root may be the derivatives directory or its parent, including a packed directory. A subject is alphanumeric with optional `sub-` prefix. Use the selected session consistently. Multiple native T1 files require explicit selection. `serve` is CLI-only. Every other row is also a worker command.

| Command | CLI arguments after the command |
|---|---|
| `serve` | none |
| `ping` | none, returns `{"version":1,"ready":true}` |
| `shutdown` | none, returns `{"shutdown":true}` |
| `discover` | `--root PATH` |
| `load` | `S --cache DIR` |
| `overlay` | `S --map KEY --cache DIR` |
| `pick` | `S --map KEY [--ras R A S] [--peak-in-region NAME] [--hemisphere L/R] [--vertex INDEX] [--threshold T] [--size N] [--spacing MM] [--angle DEG] [--curved or --flat] [--trajectory or --marker-only]` |
| `landmarks` | `S [--cache DIR]` |
| `head` | `S --cache DIR`, same as `landmarks` with a cache |
| `check_landmarks` | `S --landmarks JSON_OR_FILE` |
| `slices` | `S --ras R A S --out DIR [--map KEY] [--threshold T] [--landmarks JSON_OR_FILE]` |
| `export` | `S --request JSON_OR_FILE --out NEW_FOLDER [--images-only]` |
| `demo` | `--out DIR` |

Use a private cache per application session. The worker holds one active study keyed by resolved derivatives root, subject and session. A switch releases its arrays, head reconstruction, hemisphere meshes and midthickness trees. Map caches retain up to three volumes with their run evidence and eight pairs of surface arrays. File and discovery-directory fingerprints include inode, size and nanosecond modification time. An input change drops the study. Reload before export. Export always constructs a fresh study and rechecks SHA-256 digests. A one-shot client must preserve both `t1_sha256` and each pick's `map_hash` to detect changes since preview.

### Schema notation

The blocks below describe result keys. `T?` is nullable, `key?` may be omitted, `[T]` is an array, `{K:T}` is a dictionary and `+` combines object fields. `num` is a finite JSON number. `V` is three numbers, `I` three integers, `A` four rows of four numbers, `B` three rows of three numbers and `SHA` a lowercase 64-character SHA-256 string. All indices start at zero except explicitly named Brainsight nodes.

## Discovery and load

```text
Capabilities = {has_v21_template:bool, can_build_native:bool}
discover = Capabilities + {derivatives_root:str, subjects:[Subject]}
Subject = {id:str, anat_session:str?, anat_sessions:[str], has_surfaces:bool,
           task_count:int, map_count:int, rest_seed_count:int}

load = Capabilities + {
  subject:str, anat_session:str?, t1_sha256:SHA, t1_shape:I, affine:A,
  resampled:bool, center_ras:V, has_atlas:bool, meshes:{side:Cortex}, skin:Skin?,
  parcel_names:{decimal_ID:str}, landmark_names:[str], tasks:[Group],
  default_map:str?, warnings:[str]
}
Group = {id:str, label:str, contrasts:[Contrast]}
Contrast = {key:str, label:str, kind:"task"|"rest", has_volume:bool,
            model:"temporal_gls"|"legacy_ar1"|"rest_fc", unit:"z"|"r", default_threshold:num}
Mesh = {path:str, n_verts:int, n_faces:int, sha256:SHA}
Cortex = Mesh + {native:bool, alignment_fraction:num?}
Skin = Mesh + {t1_sha256:SHA, detector_version:str}
```

`discover` reports subjects with a native T1. Counts for tasks and maps exclude rest. `has_surfaces` indicates paired native pial files, with detailed validation deferred to load. `has_v21_template` tests for `/Library/Application Support/Rogue Research/Brainsight/ProjectTemplates/MNIICBM152-v21.bsproj`. `can_build_native` additionally requires macOS and Swift on `PATH`. The Swift app offers native export only when both flags are true. A missing or false `can_build_native` leaves the explicit images-only option. Source, template and store validation can still fail during export.

The T1 needs a scanner sform (code 1), millimetres, matching coded qform and sform within 0.0001 mm, `SkullStripped:false` in the sidecar and a matching brain mask. Standalone `head`, `landmarks`, `check_landmarks` and anatomy-only `slices` read only the T1, sidecar and brain mask. A later `load` reuses that anatomy and any computed skin and proposals. Cortex targeting needs the aligned native aparcaseg. Oblique, flipped or non-unit data are resampled to a 1 mm RAS+ grid covering the original voxel centres. The identity tolerance is 0.000001. Intensity sampling is linear and discrete labels use nearest neighbour. Use the returned affine to map working-grid voxel centres to scanner RAS. The engine also checks the acquired source bounds so padded corners outside an oblique scan cannot become grid nodes. The source T1 hash identifies the original file.

`meshes` has `L` and/or `R` keys and may be empty. `center_ras` is a viewing centre. A mesh derived from the mask is display-only (`native:false`). Native surfaces must have consistent geometry. Where an atlas is available at least 80% of the midthickness points must be within one voxel of ipsilateral cortex. Ambiguous transforms are rejected. `skin:null` is accompanied by a warning. The default map can be null. A rest contrast has `has_volume:false` because the source is a GIFTI pair. Its native overlay is computed on demand.

## Binary files and overlays

Use absolute response paths. New content is published by atomic rename under separate cache subdirectories. A caller may retain earlier files until its asynchronous readers finish. Each slice request gets a new subdirectory. Remove obsolete files only after readers release them.

All scalars are little-endian. Arrays are contiguous with no padding. Triples are interleaved per vertex or triangle. Cortex and skin share the same 8-byte header. Let `V` and `F` denote vertex and face counts in this table.

| File | Byte offset | Type and contents |
|---|---:|---|
| `mesh_L.bin`, `mesh_R.bin`, `skin.bin` | 0 | `uint32 V, uint32 F` |
| all three | 8 | `float32[V,3]` absolute RAS positions |
| all three | `8+12V` | `float32[V,3]` outward normal vectors |
| all three | `8+24V` | `uint32[F,3]` zero-based triangle indices |
| cortex only | `8+24V+12F` | `float32[V]` sulcal shading in [0,1] |
| cortex only | `8+28V+12F` | `int32[V]` aparc IDs, 0 for unknown |
| `overlay_L.bin`, `overlay_R.bin` | 0 | `float32[V]` signed values in corresponding mesh vertex order, no header |

Check total bytes before reading. Skin uses `8+24V+12F`, cortex `8+32V+12F` and overlays `4V`. Skin cache entries include a `skin.sha256` sidecar. The descriptor binds the mesh to the T1 and detector version. The cache path is also derived from the detector version, the head inputs and the affine, so a Skin cached by an earlier detector version is rebuilt instead of reused.

```text
overlay = {key:str, kind:"task"|"rest", model:str, unit:"z"|"r", default_threshold:num,
           min:num, max:num, overlay_L:str, overlay_R:str, warnings:[str]}
```

Temporal GLS wins by key in both spaces. If only its volume exists, derive the surface by linear sampling at midthickness. If only its surface exists, keep the key view-only. A legacy AR(1) volume cannot silently supply that target. Rest uses the matched `rest/<seed>` GIFTIs and requires native pial and midthickness (or matching white) surfaces. Missing samples become zero in display files. The engine excludes missing values from peak searches and rejects a missing clicked correlation. No task fallback is used for any rest request.

## Picking and grids

Supply exactly one selection mode.

* A slice click uses `ras:[R,A,S]`. An optional `hemisphere` constrains the snap. An unconstrained task click near the brain with no nearby cortical label can return `region:"custom"`.
* A cortex click uses `hemisphere:"L"` or `"R"` plus `vertex` as a zero-based integer. `hemi` is an alias. A string such as `"L:123"` also supplies the side. Optional `ras` must be within 6 mm of that pial or midthickness vertex. The engine snaps from midthickness to a labelled voxel within 3 mm on the same side, parcel and locally connected bank. It fails if no match exists.
* `peak_in_region` uses an exact parcel name such as `L-precentral`. A task peak is the maximum of the largest suprathreshold component, falling back to the parcel maximum for review if necessary. A rest peak is the maximum finite correlation over the parcel's surface vertices, followed by the same constrained snap.

`threshold` defaults to 3.1 for z and 0.3 for r. It must be positive and at most 1 for r. `size` is 1, 3 or 5 (default 3), `spacing` is in (0,30] mm (default 10) and `angle` is finite degrees (default 0). Worker requests use independent booleans `curved` and `trajectory`. Both default to false for legacy picks and export targets. Send both explicitly on each pick and export. Size 1 always returns `curved:false`. A single marker requires angle 0. A single trajectory accepts a twist angle.

```text
pick = {
  key:str, map_kind:"task"|"rest", model:str, unit:"z"|"r", threshold:num,
  map_hash:SHA, t1_sha256:SHA, ras:V, ijk:I, region:str, hemisphere:side?,
  vertex:int?, surface_vertex:int?, snap_mm:num, surface_label:str?, volume_label:str,
  label_mismatch:bool, threshold_disagreement:bool, mismatch:bool,
  value:num, z:num, rest_r:num?, surface_value:num?, volume_value:num,
  z_surface:num?, z_volume:num?, volume_map:str?, run_z:{filename:num?},
  in_seed:bool?, in_roi:bool, volume_in_roi:bool, requires_override:bool,
  curved:bool, trajectory:bool, trajectory_method:Method, scalp_ras:V?,
  depth_mm:num?, axes:B, axes_method:str, angle_sign:1|-1,
  grid_points:[Node], grid_in_volume:bool, nodes_outside:[[i,j]], warnings:[str]
}
Method = "scalp_normal"|"brain_normal"|"unoriented_marker"
Node = {
  axes:B, scalp_ras:V?, depth_mm:num?, trajectory_method:Method,
  i:int, j:int, ras:V, region:str, unit:"z"|"r", value:num, z:num, in_roi:bool,
  in_volume:bool, volume_value:num?, volume_in_roi:bool,
  surface_vertex?:int, surface_distance_mm?:num
}
```

Use `value` with `unit`. In pick and node responses `z` is a compatibility alias for `value` even for r. In the exported selection `z` is null for rest. Task `value` comes from the snapped volume. `z_surface` and `z_volume` expose the two readouts separately. `volume_map` is the task key. Missing run samples are null. Temporal GLS maps have no per-run z maps, so their `run_z` is an empty object. For rest, `value` and `rest_r` are the exact selected vertex's r, `run_z` is empty, and `z_surface`, `z_volume` and `volume_map` are null. `in_seed` is nullable when seed membership is unknown. Display the seed warning when supplied.

`ras` and `ijk` identify the snapped voxel centre. `vertex` preserves an explicit vertex selection or a rest peak. `surface_vertex` may also identify a nearest sample for a slice click. On resize and export preserve the returned `vertex` if present. Do not replace a null `vertex` with `surface_vertex`. Retain `hemisphere`, `key`, `threshold`, `region`, `ras` and the opaque `map_hash` from the same pick.

The projected rest volume assigns each labelled cortical voxel the nearest same-hemisphere midthickness sample at distance **less than 3 mm**. Unmapped, non-finite and non-cortical voxels are zero. `volume_value` and `volume_in_roi` describe this image or the native task image. `in_roi` at the centre checks cortical membership and `value >= threshold`. `requires_override` is true if either centre membership fails. `mismatch` combines parcel and threshold disagreement. Preserve all warnings.

### Geometry and orientation

* In trajectory mode the rows of `axes` are the right-handed scanner RAS vectors `[X,Y,Z]`. X spans the coil wings, Y points forward along the junction, the handle extends along −Y and Z points outward. The zero-angle frame is transported from the superior pole with X posterior. Positive angles rotate X toward Y about +Z. At the inferior antipode the half-turn uses X. Each node inherits the centre twist by the shortest rotation from the centre Z to its own Z. `angle_sign` is +1.
* A 9 mm Gaussian brain-mask gradient gives the initial outward direction. The engine scores nearby outward-facing skin vertices by normal alignment and distance, then averages neighbouring normals. For `scalp_normal`, `scalp_ras` is the selected vertex and `depth_mm` is its Euclidean distance d from the target. Z is the normalized blend of the contact ray and smoothed normal with ray weight `0.0025 d² / (1 + 0.0025 d²)`. The blended axis need not intersect that vertex exactly. `brain_normal` indicates a missing, clipped or unsuitable skin patch. Its contact is null and depth is the estimated mask exit or null.
* In marker mode `trajectory_method` is `unoriented_marker`. The grid plane uses the existing brain gradient with projected posterior X, switching to projected superior when the first projection's length is below 0.3. Positive angles turn toward superior on lateral surfaces. A flat legacy preview can include the estimated exit depth. A failed plane is an error for grids. A single marker can return identity axes with `axes_method:"unoriented_marker"` and null depth. Point markers have no exported orientation.
* For a local preview from axes at angle a use `d = angle_sign × (new_angle − a) × π / 180`, `X′ = cos(d)X + sin(d)Y` and `Y′ = Z × X′`. Re-pick before accepting any change. Always use returned node coordinates and axes for the validated grid.

Flat positions are `ras + spacing × (i X + j Y)` with j outermost and i innermost, each from −floor(size/2) to +floor(size/2). Curved grids bend each radial offset along a circular arc of the same length toward −Z. The working envelope is an 8 mm spherical closing of the brain mask with its signed distance blurred at 2 mm sigma. The centre is exact. The solver follows its relative depth, easing extreme offsets toward −8 to +2 mm, keeping flat or concave directions planar and limiting the bend to 1.4 radians. The envelope bridges narrow sulci. Reduce size or spacing if the bend limit leaves a node outside both the envelope allowance and the head mask. Inspect individual nodes for anatomical fit.

Task node values use linear interpolation. Their membership uses the nearest voxel. Rest nodes sample the nearest midthickness vertex in the target hemisphere, preserving the clicked vertex at the centre. The distance and vertex are reported for in-volume rest nodes. Missing node correlations display as zero. Rest `in_roi` compares the vertex r with the threshold and the nearest voxel label with the requested parcel. `volume_in_roi` always describes the voxel ROI. For custom targets the parcel mask is all labelled cortex. A node outside the T1 has `in_volume:false`, a null volume value, zero display value and false membership. Unlabelled nodes use `region:"-"`. Block acceptance if `grid_in_volume:false`. Export rejects any such node and identifies the target.

## Skin, landmarks and review

```text
landmarks = head = {
  landmark_names:[str], landmarks:[Proposal], t1_sha256:SHA, detector_version:str,
  note:str, warnings:[str], skin?:Skin?, frame:Frame?,
  qc:{threshold:num, sigma_bg:num, defaced:bool, fov_clipped:[str]}
}
Frame = {origin:V, x:V, y:V, z:V, msp_rms_mm:num}
Proposal = {
  name:str, ras:V?, normal:V?, verified:false, source:"auto",
  status:"proposed"|"unavailable", confidence:"review_required"|"unavailable",
  reason:str?, warnings:[str], qc:object, detector_version:str
}
```

`landmarks` includes `skin` only when `cache` is provided. `head` requires the cache. Both return four rows in this order, also supplied by `load.landmark_names`.

1. `Nasion`
2. `Nose tip`
3. `Left notch above tragus`
4. `Right notch above tragus`

Every proposal starts unverified. An unavailable row has null position and normal, a reason and warnings. Show its reason and the response note. Never infer a coordinate from the opposite ear. The fitted mid-sagittal frame has right, anterior and superior axes. The detector uses the sagittal profile, nasal saddle and independently visible auditory canals with a local tragus and concavity search. A canal entrance in `qc` is diagnostic information. Only the notch position belongs in the landmark list. Diagnostic keys are additive and depend on which checks ran.

**Skin, detector version 1.1.** `detector_version` is `"1.1"`. The whole-head mask keeps voxels above the larger of 15% of the median brain intensity and five times the background noise σ, closes gaps and fills the interior. A Gaussian blur of the mask (σ 0.8 voxel) is meshed at 0.5 with Surface Nets and Taubin smoothing. At the front of the nose, receive-coil signal can fall below the global threshold, so version 1.1 blends in a locally adaptive field there. The blend uses the unpitched brain-symmetry frame: the origin is the brain-mask centroid on the fitted mid-sagittal plane, x is the plane normal, y is scanner anterior projected onto the plane and z = x × y. The detector’s principal-axis pitch is not applied. The weight w is the product of smoothstep ramps that rise over y 103–117 mm, fall over |x| 10–22 mm, fall over z 5–25 mm and rise over z −120 to −95 mm. Let S be the T1 divided by the median brain intensity and blurred at σ 0.45 voxel, and H the 5-voxel maximum filter of the same image blurred at σ 0.60 voxel. The local level is T = max(0.04, 5σ/median, 0.45 H), and the blended field is (1 − w) × field + w × S/(S + T). The blend runs on a grid covering the whole acquisition plus two air voxels, so it can reach a tip outside the thresholded crop. Afterwards the 6-connected foreground component with the largest brain overlap is kept, detached components are cleared and only enclosed voids are filled. Fractional edge values are preserved. The field is unchanged if no weighted voxel exceeds T, if the symmetry frame cannot be fitted or if its RMS exceeds 4 mm. Surface Nets then keeps only the largest connected shell, so internal air pockets leave no inner surfaces. `skin.bin`, every landmark check and the exported `Skin` reconstruction use this one mesh with identical vertices, faces and normals. The engine never moves a supplied landmark to the new surface.

`check_landmarks` accepts any subset of `[{name,ras,source,verified}]`. Send `source:"manual"` after moving a point and clear its verification. `source` defaults to manual, `verified` defaults to false and null positions count as missing. A named dictionary of coordinates works for inspection. It carries no confirmation. The four standard names above, in any letter case, and the aliases `Tip of nose`, `Left tragus` and `Right tragus` are normalized on input. Always emit the standard names.

```text
check_landmarks = {
  valid:bool, complete:bool, can_export:bool, landmarks:[Checked],
  missing:[str], unexpected:[str], unverified:[str], errors:[str], warnings:[str]
}
Checked = {name:str, ras:V, normal:V?, source:"manual"|"auto", verified:bool,
           confirmed:bool, warnings:[str], detector_version:str?, qc:object}
```

`valid` means no validation errors. `complete` means all four coordinates are present. `can_export` requires zero entries or four valid, explicitly verified entries. An incomplete set can be valid for editing. Duplicate, unknown, misplaced, swapped and unverifiable entries block export. Auto coordinates must agree with fresh proposals within 0.1 mm. An explicit human confirmation is required for each retained point.

Geometry checks for automatic proposals require skin distance ≤1.5 mm, brain clearance ≥8 mm, field-of-view and detected padding clearance ≥10 mm, symmetry RMS ≤4 mm and facial midline distance ≤6 mm. The nasal profile needs a saddle ≥3 mm deep, nasion-to-tip separation 30–65 mm and a tip at least 12 mm anterior and below the nasion. The notches must be 115–170 mm apart, within 10 mm of reflected symmetry and within 8 mm of equal distance to the nasion. For explicitly manual placements, mild FOV edge proximity (a margin from 3 to 10 mm), midline RMS >4 mm, facial midline offset 6–15 mm, nasion-tip separation 15–30 / 65–90 mm, notch spacing 80–115 / 170–220 mm, and ear asymmetry produce non-blocking soft warnings rather than hard errors (skin distance up to 3 mm is accepted; gross errors such as wrong side, posterior face, or insufficient brain clearance still block export). A margin below 3 mm gives the scan-edge sentence described below, for manual and automatic points alike. For a manual point it replaces the soft `fov_clipped`. An automatic point with a margin below 10 mm still fails with `fov_clipped`. The mirrored-ear check runs whatever the notch spacing. A mismatch over 10 mm marks both ears with `notch_asymmetry`. The equal-distance check, `nasion_notch_asymmetry`, runs only when the notches are 115–170 mm apart and the mirrored mismatch is at most 10 mm. If the mid-sagittal frame cannot be fitted at all, every supplied point fails with `poor_midline_symmetry`. All soft landmark warnings are preserved in `check_landmarks`, per-landmark `warnings`, `plan.json`, `READ-ME.txt`, and `export.warnings`. A missing face, clipped anatomy or absent tissue can make individual or all automatic rows unavailable. These are conservative software checks on a research proposal. Inspect every point against the individual anatomy and independently verify registration on the navigator.

`check_landmarks`, export and `--reuse-landmarks` also compare every supplied point, manual or automatic, with the T1. They never move the point. The engine takes the outward normal of the nearest Skin vertex and samples the working T1, divided by the median brain intensity, every 0.05 mm along that normal from 8 mm outside to 11 mm inside the point. Samples outside the acquired volume are skipped. The `landmarks` command does not run these image checks. They run when its proposals are sent to `check_landmarks`. The following soft warnings can result, and none of them blocks export.

* **Weak signal.** The maximum within 3 mm inward is below 0.10: `Weak local T1 signal (peak X% of median brain intensity within 3 mm inward). Verify this landmark carefully on 2D T1 slices.`
* **Scan edge.** The margin to the volume border, a zero-padding cut or the acquired source edge is below 3 mm: `Near the acquired scan edge (X mm margin). This landmark may be cropped. Check the 2D T1 slices.`
* **Edge disagreement.** Searching from outside inward, the T1 edge is the first rise that stays above max(0.04, 5σ/median) for 1 mm and has measured air before it. It lies where the signal crosses halfway between the median outside baseline, taken 1.5–4 mm before the rise, and the peak within the first 3 mm of tissue. Only an edge at most 8 mm inward counts. The Skin offset is the nearest crossing of an outward-facing Skin triangle within 8 mm along the same normal, or zero when the point is a Skin vertex. The warning appears when the edge is more than 2.5 mm from the point or more than 2.5 mm from the Skin offset: `T1 air–skin transition is X mm from the landmark and Y mm from Skin along the local normal. Inspect the orthogonal 2D T1 slices.` The Skin part is left out when no crossing is found.
* **Ear asymmetry.** When the mirrored mismatch exceeds 10 mm, `Left notch above tragus` also gets `Mirrored ear landmarks differ by X mm total, including Y mm anterior–posterior (A–P). Check the notch just above each tragus on 2D T1 slices. Earplugs can shift the tragus itself.` The A–P part is measured along the unpitched anterior axis of the symmetry frame.

In the top-level `errors` and `warnings`, a message about one landmark starts with its standard name, a colon and a space, for example `Nose tip: Weak local T1 signal …`. Per-landmark `warnings` hold the same messages without the prefix. A message without a landmark prefix concerns the whole set, for example `Duplicate landmark Nasion.`, `Mark all four landmarks or omit them. missing=[…] unexpected=[]` or `Unverified landmarks require explicit confirmation: …`. The Swift viewer relies on this prefix to show a message under its landmark. It matches a standard name and a colon at the start of the message, ignoring letter case, and it treats the last two messages above as progress notes. Keep the prefix on any new per-landmark message. The viewer shows `errors` as blocking and `warnings` as non-blocking, and it replaces engine codes such as `fov_clipped` with readable labels.

## Slices

```text
slices = {
  size:[width,height], shape:I, ijk:I, ras:V, affine:A, key:str?, threshold:num?,
  unit:("z"|"r")?, has_overlay:bool, warnings:[str],
  axial:Plane, coronal:Plane, sagittal:Plane
}
Plane = {path:str, box:[left,top,width,height], axes:[horizontal,vertical,fixed],
         flip_x:bool, labels:[left,right,top,bottom]}
```

Each request publishes three 384×384 PNGs. With no map, key, unit and threshold are null. A view-only task key yields anatomy and a warning. Rest slices use the actual projected r image. Optional landmark dots appear within three slices of the fixed plane. The crosshair marks the nearest voxel to the requested RAS position.

| Plane | Axes | flip_x | Left, right, top, bottom |
|---|---|---|---|
| axial | 0,1,2 | true | R, L, A, P |
| coronal | 0,2,1 | true | R, L, S, I |
| sagittal | 1,2,0 | false | P, A, S, I |

Convert a tap to the original PNG's top-left pixel coordinates after undoing any UI scaling or letterboxing. Reject taps outside the half-open `box`. Start with the returned `ijk`, keeping its fixed index. Let `a,b` be the first two axis indices. Compute `u = floor((x−left) × shape[a] / width)` and `v = floor((y−top) × shape[b] / height)`. Set `ijk[a]` to `shape[a]−1−u` when flipped, otherwise `u`. Set `ijk[b] = shape[b]−1−v`. Apply the affine to the resulting voxel centre. The older Tk review and exported QC sheets use their own printed neurological labels.

## Export

Send a fresh, unused output folder and a request object. Use `images_only:true` only after the user chooses an image bundle. When false or omitted the engine requires native creation and fails if unavailable. It never silently downgrades. The Swift viewer sends the chosen mode to a fresh interpreter, which reloads anatomy, geometry and functional inputs from disk. The following example selects a demo rest peak by region and adds the demo’s production task map as an extra overlay. For reviewed targets preserve the full pick fields below.

```json
{"targets":[{"key":"rest/55b_L","region":"L-precentral","name":"FC","threshold":0.3,"size":5,"spacing":6,"angle":37,"curved":true,"trajectory":true,"allow_below_threshold":false}],"landmarks":[],"extra_overlays":["production/sprod_gt_evsem"]}
```

```text
request = {subject?:str, anat_session?:str?, t1_sha256?:SHA, targets:[Target], landmarks?:[Mark],
           extra_overlays?:[Extra], include_all_overlays?:bool}
Target = {key:str, name?:str, region?:str, ras?:V, point?:I, hemisphere?:side?,
          vertex?:int?, threshold?:num, size?:int, spacing?:num, angle?:num,
          curved?:bool, trajectory?:bool, allow_below_threshold?:bool, map_hash?:SHA}
Mark = {name:str, ras:V, verified:true, source:"manual"|"auto"}
Extra = str | {key:str, threshold?:num}
export = {
  folder:str, zip:str, has_bsproj:bool, reconstructions?:[str], warnings:[str],
  summary:{subject:str, targets:int, grids:int, landmarks:int, overlays:int,
           functional_overlays:int, overrides:[str]}
}
```

* Send at least one target. Pass the original `key`, `map_hash`, `ras`, `region`, `hemisphere`, `vertex` and `threshold` plus the last validated grid settings. Preserve `load.t1_sha256` at request level. Supplied subject and session must match the normalized study. Hash fields are optional for direct batch creation. Swift should always supply them.
* `point` is a working-grid voxel triple and is mutually exclusive with `ras`. A vertex requires its side. A region alone triggers peak selection. `map` and `coil_angle` are compatibility aliases for `key` and `angle`. Conflicting aliases fail. The engine recomputes all poses and node locations from the selected anatomy and settings.
* A threshold override requires explicit `allow_below_threshold:true` on that target. This never bypasses a missing map, invalid geometry or an out-of-bounds grid. The default is false. Failures include the target index and name. Names are ASCII-folded and sanitized with a region fallback and a numeric prefix. `summary.overrides` contains the resulting target names.
* Omit landmarks, send `[]`, or supply all four confirmed rows. The engine repeats the geometry, source and verification checks on fresh anatomy. `verified:true` must reflect human review. Any edit requires fresh confirmation.
* `extra_overlays` adds functional maps beyond those the targets use. Each entry is a map key from `load.tasks`, or an object with `key` and an optional display `threshold`. Only task maps with a native volume (`has_volume:true`) and resting-state seeds can become overlays. An unknown or unavailable key fails the export. A repeated key keeps its first entry. A key that a target already uses is skipped, because the target already exports that map. The default cutoffs are z 3.1 and r 0.3. `include_all_overlays:true` exports every available map in catalog order, which is the `load.tasks` order with the task maps first and the resting-state seeds last. Explicit entries can still set their cutoffs in this mode. A resting-state seed that the request does not list and that cannot be loaded is skipped with a warning instead of failing the export. A listed key that cannot be loaded still fails the export. The defaults, an empty list and `false`, export only the target maps. The CLI accepts both fields only inside `--request`.
* Extra maps are written in export order as overlays named `extra_01_<key>`, `extra_02_<key>` and so on, with every character other than letters, digits, `_` and `-` in the key replaced by `_`. The file is `sub-<ID>_` plus that name plus `.nii`. Their `plan.json` `maps` records carry `extra:true`. A map with no voxel at or above its cutoff is saved for review without a live overlay, and a warning names the file. `summary.functional_overlays` counts the live task z and rest r overlays, target maps and extra maps together. `summary.overlays` also counts the atlas and the ROI masks. Older engines omit `functional_overlays`, and the Swift viewer then shows only the total.
* The Swift viewer sends only keys that the loaded study lists, that can become overlays and that no target uses, in `load.tasks` order. With **Export all available overlays** checked it sends `include_all_overlays:true` with an empty `extra_overlays`. It clears the per-map choice whenever another study loads, so a key chosen for one participant never reaches another participant’s request.
* Existing folders and ZIPs are preserved. Timestamped app names of the form `Brainsight_sub-ID_YYYYMMDD_HHMMSS` automatically get a suffix on collision. Use the returned paths. Failures in image writing, native building, hashing or packaging remove the newly created private draft and any partial archive.

The folder and adjacent ZIP contain the T1 and overlays in the same 1 mm scanner RAS+ grid, `atlas.tsv`, `grid.tsv`, `plan.json`, QC images, `READ-ME.txt` and `SHA256SUMS`. Native builds also include `DRAFT.bsproj` and `Relink.command`. The ZIP contains one enclosing directory. Check its manifest after transfer. Review the asymmetric phantom in the actual navigator before interpreting any native grid convention.

`export.reconstructions` is an optional top-level list of embedded names. For example, a complete native demo reports `["FreeSurfer Midthickness", "FreeSurfer Pial", "Skin"]`. Show the reported count and names and preserve `warnings`, including omissions and disagreements. An absent field means no summary was supplied. An empty list means no embedded reconstruction. `has_bsproj` identifies the native draft independently of this list.

### Plan and embedded geometry

`plan.json` retains source and working affines, source shape, resampling flag, T1 digest, `sources` keyed by source-relative path, output `images` digests, `maps` with model and projection or sampling provenance, `overlays`, `selection`, `targets`, `grids`, `landmarks` and `warnings`. Each `selection[].map_hash` is a **per-file dictionary**. The opaque pick token is stored as `selection[].source_digest` for bridge exports. Rest records include both source GIFTI hashes, `r`, `z:null`, `unit:"r"` and projection details. Projected correlations are preserved as signed float32. An ROI is the positive threshold mask intersected with the parcel. Custom targets share an all-cortex ROI per map and threshold. An empty ROI adds a warning.

`plan.json` stores detailed records in `reconstructions`. The validated vertex, normal and face arrays go directly to the native writer. Only the metadata below is needed in the manifest. `images` contains hashes of `.nii` files only. The relinker handles the anatomical image and non-ROI volume overlays. Paint segmentations and embedded meshes have no external file bookmarks.

```text
Reconstruction = {
  name:str, kind:"cortex_midthickness"|"cortex_pial"|"skin", should_blend:bool,
  frame:"scanner_ras", vertex_count:int, face_count:int, hemispheres:{side:Ranges},
  bounds_ras_mm:[V,V], sources:{path:SHA}, geometry_sha256:SHA, rrmesh_sha256:SHA
}
Ranges = {vertex_range:[start,stop], face_range:[start,stop],
          method:"midthickness"|"pial_white_average"|"pial"}
```

For bilateral cortex the half-open ranges concatenate L then R. Right face indices are offset by the left vertex count. Midthickness uses the native midthickness mesh or matched pial/white midpoints. Pial uses the outer cortical mesh. An estimated inward offset or a display-only hemisphere cannot substitute for measured geometry. Skin comes from the full-head T1 and mask and has an empty `hemispheres` dictionary. It is the detector version 1.1 mesh described in [Skin, landmarks and review](#skin-landmarks-and-review), with the same vertices, faces and normals as the viewer’s `skin.bin`. The synthetic phantom built with `--embedded` adds one blended record with `kind:"phantom"`. The reader accepts that kind only for the synthetic `TESTONLY` subject.

The embedded `RRMesh` v6 archive uses little-endian float64 points and normals with one three-index triangle strip per face. Strip offsets run from 0 through `3 × face_count` in steps of 3, including the terminal offset. `geometry_sha256` binds the counts, scanner-space coordinates, unit normals and triangle connectivity, independently of bookmark paths and of the archive’s index width. It hashes the vertex and face counts as two little-endian uint64 values, then the coordinates and unit normals as little-endian float32 with magnitudes below 1e-12 written as zero, then the faces as little-endian int64. `rrmesh_sha256` is the SHA-256 of the four stored `RRMesh` buffers in order (points, triangle indices, strip offsets and normals), exactly as they are embedded in the project. It therefore changes with any stored bit, including the index width. The reader decodes the mesh back into scanner space and checks it and both digests against the manifest without the source derivatives.

The writer persists each mesh as a v21 `Isosurface` (`ZTYPE=2`, `dataSet=nil`, `ZDATASET=NULL`). This selects the generic **Surface** window without a marching-cubes recompute button. The mesh stores geometry, with no functional values baked into vertex colours. **FreeSurfer Midthickness** and **FreeSurfer Pial** use `shouldBlend=1`. **Skin** uses `shouldBlend=0`. Each reconstruction has its own views for review in **Targets** and **Session Perform**. The draft contains no recorded sessions or samples.

The Skin row has `ZNAME` `Skin`. Brainsight 2.6b chooses a session’s skin surface in `mainSkinReconstruction`. Static inspection of the installed 2.6b1 binary shows that this method prefers an `Isosurface` whose name contains “skin”, then type 0, then a name containing “scalp”, then an anatomical fallback, and takes the earliest-created object in each group. The embedded Skin is therefore selected without any operator action, and Rogue Research’s default Skin is not needed. Sessions use the selected mesh for surface refinement and snapping, and the **Distance to Skin** validation reading measures against it. Landmarks are stored as crosshair positions, and neither the four-point landmark fit nor the **Closest Landmark** reading uses a Skin. Do not add a second skin to the project, because Brainsight may keep the earlier mesh selected. Changing only the stored type to 0 would also leave out state that a native type 0 reconstruction needs. Confirm the selected Skin on the navigator.

With **Blend in overlays** on, enable the desired volume in **Inspector → Overlays**. Prefer Midthickness for live task z overlays, and use it for projected resting FC r overlays, which are designed for it. Midthickness samples inside the cortical ribbon and reduces cerebrospinal fluid partial-volume dilution at the pial boundary. The projected rest volume is zero outside labelled cortical voxels, and Pial vertices sit on the boundary between grey matter and cerebrospinal fluid, so an r map can drop to zero at the target vertices on Pial. Pial retains the full gyral and sulcal contours for anatomy. The navigator samples volume data, while the viewer can show a native surface GLM, a coverage-normalized ribbon sample or the selected FC vertex. Keep surface and volume values and threshold warnings distinct.

The anatomical `DataSetProperty` sets `transparentBelowMin=1` and `transparentAboveMax=1`, and its display window spans the full T1 intensity range from minimum to maximum. With both flags set, blended FreeSurfer surfaces show the uniform `CORTEX_COLOUR` underneath the functional overlays. No voxel lies outside the full window, so the 2D MPR slices look identical to Brainsight’s default display. Only the first functional map starts visible. Extra maps start unchecked in **Inspector → Overlays**. Every functional overlay, extra or not, is linked to all 2D MPR views and to the 3D views of both FreeSurfer surfaces. Turning one on therefore updates the slices and, with **Blend in overlays** on, the single **FreeSurfer Midthickness** and **FreeSurfer Pial** meshes live. The writer never adds a mesh for a map. If no target map has a live overlay, the first extra map starts visible instead and a warning says so. Paint ROIs start hidden in **Targets** and **Session Perform** and can be turned on as needed.

### Scanner RAS+ to Brainsight coordinates

Use the **exported** T1 `affine` and `shape` after any resampling. `flip` reverses x and y about the voxel-grid centre, taking internal zero to voxel `(nx−1, ny−1, 0)`. `world` maps Brainsight internal coordinates to scanner RAS+ millimetres. For homogeneous column vectors the inverse maps scanner-space vertices, targets and landmarks into the project.

```python
import numpy as np
from numpy.linalg import inv

flip = np.diag([-1., -1., 1., 1.])
flip[:2, 3] = np.asarray(shape[:2]) - 1
world = affine @ flip
to_internal = inv(world)
point_internal = to_internal @ [R, A, S, 1.]
```

The working grid has 1 mm RAS+ axes. Its double flip has determinant +1, so preserve triangle winding. Rotate each normal by `to_internal[:3, :3]` and renormalize it. Cortex and skin vertices are already in scanner RAS+. Do not apply the original `source_affine`, a voxel resampling transform, an additional FreeSurfer transform or a second axis flip to these vertices.

Every image’s `WorldTransform` row uses the NIfTI sform scanner coordinate system, `NIfTI:S:Scanner` (`ZSOURCE=1`, `ZTYPE=1`), and stores `world` as its matrix. The writer selects this source and type for images whose sform code is 1 (scanner), which includes every NIfTI the engine exports.

Each target and grid has an `annotation_type` of `marker` (default) or `trajectory`. Trajectory targets store `axes`, `scalp_ras`, `depth_mm` and `trajectory_method`. Grids store `curved`. A curved grid or a trajectory grid also stores a complete `nodes` array with signed `i`, `j`, `ras` and the same pose fields as the target. Marker nodes use their axes for grid geometry.

The v21 store uses annotation type and trajectory shape (0, 0) for markers and (1, 2) for trajectories. Children inherit the grid annotation. With `M` built from axis columns and RAS translation, the internal trajectory pose is `to_internal @ M`. A point marker stores only the transformed translation. The node position stays a flat translation `F` and its adjustment is `inv(parent) @ to_internal @ M_node @ inv(F)`. Global curvature and node twist are zero. Brainsight composes a node’s pose in `-[BSGridNode realPosition]` as `parent @ adjustment @ flat @ Rz(nodeTwist)`, where `flat` is `F` and `Rz(nodeTwist)` rotates about the node’s Z axis. This composition order was confirmed against the installed Brainsight 2.6b1 binary. With zero node twist the last factor is the identity, so the composed pose equals `to_internal @ M_node`. The reader verifies the reconstructed pose of every node.

`grid.tsv` row order follows pick. `column` and `row` are signed offsets. `brainsight_node` uses one-based `(column+radius+1,row+radius+1)`. The native draft names each grid node the same way, with explicit one-based numbers such as `GRID_02_Task (1,1)`. Editing a grid’s size in Brainsight regenerates its nodes with Brainsight’s own zero-based names, which then no longer match `grid.tsv`. Coordinates are rounded to four decimals in mm. `unit` and `value` carry the node statistic. The z column stays blank for r. Compare `in_functional_ROI` with `volume_in_ROI` and `volume_value` to distinguish a surface readout from the projected image. A bundle with any curved grid or trajectory appends `scalp_R_mm`, `scalp_A_mm`, `scalp_S_mm`, `depth_mm`, `traj_Zx`, `traj_Zy`, `traj_Zz` and `envelope_residual_mm`. Unknown and inapplicable values are blank.

## Synthetic data and companion CLIs

`demo` writes `sub-DEMO/ses-01` within the destination's derivatives hierarchy. It includes full-head T1 anatomy, a mask, aparc, bilateral surfaces, two task maps with run images, and one rest FC pair with a seed mask. Use a new temporary destination. Ground truth is returned only for testing.

```text
demo = {subject:"DEMO", derivatives_root:str, maps:[str], surfaces:{L:str,R:str},
        landmark_truth:{name:V}, canal_truth:{L:V,R:V}}
```

Run these scripts from `viewer/` using `.venv/bin/python`.

* `engine/brainsight_pack.py ID --derivatives PATH --out NEW.tmsdata [--anat-session ses-XX]` copies the selected inputs into a private directory outside Git. It follows file symlinks under their logical names, verifies hashes and publishes by rename. The result has `subject`, `out`, `manifest`, `file_count` and `total_bytes`. `MANIFEST.json` records the copied relative paths, byte counts, hashes and selected models.
* `engine/brainsight_plan.py ID [--derivatives PATH] [--anat-session ses-XX] [--list] [--map KEY] [--region PARCEL …] [--overlay KEY …] [--all-overlays] [--threshold T] [--size N] [--spacing MM] [--reuse-landmarks PLAN] [--out DIR] [--images-only]` is the batch or Tk planner. Repeat `--region` to batch peaks and provide `--out`. Repeat `--overlay` to add each extra functional map, or use `--all-overlays` to add every available one. Both behave like `extra_overlays` and `include_all_overlays` in an export request and require `--region`. Without regions it opens Tk. `--list` prints the map keys that can become overlays, then the parcels. The default key is `production/sprod_gt_evsem`. The default root is `BRAINSIGHT_DERIVATIVES` or the sibling `fmri/derivatives`. `engine/Brainsight.command` launches this planner.
* `engine/brainsight_phantom.py NEW_FOLDER [--images-only | --embedded]` creates an asymmetric image-geometry check with two 3×3 grids (18 nodes), a left sphere, a right cube and four landmarks. The tilted lateral grid lies outside the opening slices. `--images-only` skips the native draft. `--embedded` builds the native draft with one synthetic blended surface, `TEST Asymmetric surface`. It is a tapered ellipsoid whose narrow end meets the left sphere (z = 5) and whose wider end meets the right cube (z = 8), and `CHECK-FIRST.txt` then adds surface checks. The two options cannot be combined. Use the separate `demo` study for embedded cortical and Skin checks.
* `engine/brainsight_audit.py FOLDER` checks the original native bundle and matching ZIP, runs `Relink.command` in a temporary extraction, verifies bookmark resolution and compares all database contents except the bookmarks. The alternative `--capture PNG` checks two opening slices of a synthetic capture only.

## Verification

Run these checks from `viewer/`. The Swift integration check compares the demo’s native and images-only exports when native creation is available.

```sh
PYTHONPATH=engine .venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=engine .venv/bin/python tests/benchmark_worker.py --dense --samples 30
./app/Checks/run.sh --integration
```

The benchmark uses synthetic 163,842-vertex hemispheres and times complete requests, including JSON, IPC and PNG writes. The tests compile the Swift contract fixture against the actual app models when Swift is available.

Local verification covers `brainsight_v21.py` store read-back, the installed `BSProjectDocument21.mom` schema and entity counts via `tests/check_brainsight_model.swift`, and transfer via `Relink.command` and `brainsight_audit.py`. Follow the [offline and navigator checks](brainsight.md) for both synthetic studies. Live opening, overlay blending, Session Perform, save/reopen and physical tracker registration in Brainsight 2.6b remain unverified and must be validated independently before stimulation.
