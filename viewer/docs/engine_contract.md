# Brainsight research engine contract · version 1

Use `engine/brainsight_surface.py` for every Swift request. All positions are absolute native NIfTI scanner RAS+ millimetres. Positive axes are right, anterior and superior. Keep the T1, surfaces, caches, slices, request files, draft and ZIP private. The T1 and skin include the face. These are research drafts. Optional trajectory poses require independent review of orientation, twist and accessibility in Brainsight 2.6b. The engine produces no registration, stimulation parameters or device commands. (Note: the native `.bsproj` writer currently emits the legacy Core Data v17 format; use `images_only:true` for direct Brainsight 2.6b import until migrated to 2.6b's native project format.)

## Transport

Run from `viewer/` with the environment created by `scripts/setup_venv.sh` (Python 3.12+, tested with 3.13). The worker accepts UTF-8 newline-delimited JSON on stdin. It processes requests in order, flushes one response per line and sends diagnostics to stderr. No startup message is emitted. A caller must drain stderr independently and discard stale replies by ID.

```sh
cd viewer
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
cd viewer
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
Capabilities = {has_v17_template:bool, can_build_native:bool}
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

`discover` reports subjects with a native T1. Counts for tasks and maps exclude rest. `has_surfaces` indicates paired native pial files, with detailed validation deferred to load. `has_v17_template` tests local template presence. `can_build_native` also requires macOS and Swift on PATH. Native creation may still fail during validation.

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

Check total bytes before reading. Skin uses `8+24V+12F`, cortex `8+32V+12F` and overlays `4V`. Skin cache entries include a `skin.sha256` sidecar. The descriptor binds the mesh to the T1 and detector version.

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

Use `value` with `unit`. In pick and node responses `z` is a compatibility alias for `value` even for r. In the exported selection `z` is null for rest. Task `value` comes from the snapped volume. `z_surface` and `z_volume` expose the two readouts separately. `volume_map` is the task key. Missing run samples are null. For rest, `value` and `rest_r` are the exact selected vertex's r, `run_z` is empty, and `z_surface`, `z_volume` and `volume_map` are null. `in_seed` is nullable when seed membership is unknown. Display the seed warning when supplied.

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

`check_landmarks` accepts any subset of `[{name,ras,source,verified}]`. Send `source:"manual"` after moving a point and clear its verification. `source` defaults to manual, `verified` defaults to false and null positions count as missing. A named dictionary of coordinates works for inspection. It carries no confirmation. Case-insensitive canonical names and the aliases `Tip of nose`, `Left tragus` and `Right tragus` are normalized on input. Always emit canonical names.

```text
check_landmarks = {
  valid:bool, complete:bool, can_export:bool, landmarks:[Checked],
  missing:[str], unexpected:[str], unverified:[str], errors:[str], warnings:[str]
}
Checked = {name:str, ras:V, normal:V?, source:"manual"|"auto", verified:bool,
           confirmed:bool, warnings:[str], detector_version:str?, qc:object}
```

`valid` means no validation errors. `complete` means all four coordinates are present. `can_export` requires zero entries or four valid, explicitly verified entries. An incomplete set can be valid for editing. Duplicate, unknown, misplaced, swapped and unverifiable entries block export. Auto coordinates must agree with fresh proposals within 0.1 mm. An explicit human confirmation is required for each retained point.

Geometry checks for automatic proposals require skin distance ≤1.5 mm, brain clearance ≥8 mm, field-of-view and detected padding clearance ≥10 mm, symmetry RMS ≤4 mm and facial midline distance ≤6 mm. The nasal profile needs a saddle ≥3 mm deep, nasion-to-tip separation 30–65 mm and a tip at least 12 mm anterior and below the nasion. The notches must be 115–170 mm apart, within 10 mm of reflected symmetry and within 8 mm of equal distance to the nasion. For explicitly manual placements, mild FOV edge proximity (<10 mm), midline RMS >4 mm, facial midline offset 6–15 mm, nasion-tip separation 15–30 / 65–90 mm, notch spacing 80–115 / 170–220 mm, and ear asymmetry produce non-blocking soft warnings rather than hard errors (skin distance up to 3 mm is accepted; gross errors such as wrong side, posterior face, or insufficient brain clearance still block export). All soft landmark warnings are preserved in `check_landmarks`, per-landmark `warnings`, `plan.json`, `READ-ME.txt`, and `export.warnings`. A missing face, clipped anatomy or absent tissue can make individual or all automatic rows unavailable. These are conservative software checks on a research proposal. Inspect every point against the individual anatomy and independently verify registration on the navigator.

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

Send a fresh, unused output folder and a request object. Use `images_only:true` only after the user chooses an image bundle. When false or omitted the engine requires native creation and fails if unavailable. It never silently downgrades. The following example selects a demo rest peak by region. For reviewed targets preserve the full pick fields below.

```json
{"targets":[{"key":"rest/55b_L","region":"L-precentral","name":"FC","threshold":0.3,"size":5,"spacing":6,"angle":37,"curved":true,"trajectory":true,"allow_below_threshold":false}],"landmarks":[]}
```

```text
request = {subject?:str, anat_session?:str?, t1_sha256?:SHA, targets:[Target], landmarks?:[Mark]}
Target = {key:str, name?:str, region?:str, ras?:V, point?:I, hemisphere?:side?,
          vertex?:int?, threshold?:num, size?:int, spacing?:num, angle?:num,
          curved?:bool, trajectory?:bool, allow_below_threshold?:bool, map_hash?:SHA}
Mark = {name:str, ras:V, verified:true, source:"manual"|"auto"}
export = {
  folder:str, zip:str, has_bsproj:bool, warnings:[str],
  summary:{subject:str, targets:int, grids:int, landmarks:int, overlays:int, overrides:[str]}
}
```

* Send at least one target. Pass the original `key`, `map_hash`, `ras`, `region`, `hemisphere`, `vertex` and `threshold` plus the last validated grid settings. Preserve `load.t1_sha256` at request level. Supplied subject and session must match the normalized study. Hash fields are optional for direct batch creation. Swift should always supply them.
* `point` is a working-grid voxel triple and is mutually exclusive with `ras`. A vertex requires its side. A region alone triggers peak selection. `map` and `coil_angle` are compatibility aliases for `key` and `angle`. Conflicting aliases fail. The engine recomputes all poses and node locations from the selected anatomy and settings.
* A threshold override requires explicit `allow_below_threshold:true` on that target. This never bypasses a missing map, invalid geometry or an out-of-bounds grid. The default is false. Failures include the target index and name. Names are ASCII-folded and sanitized with a region fallback and a numeric prefix. `summary.overrides` contains the resulting target names.
* Omit landmarks, send `[]`, or supply all four confirmed rows. The engine repeats the geometry, source and verification checks on fresh anatomy. `verified:true` must reflect human review. Any edit requires fresh confirmation.
* Existing folders and ZIPs are preserved. Timestamped app names of the form `Brainsight_sub-ID_YYYYMMDD_HHMMSS` automatically get a suffix on collision. Use the returned paths. Failures in image writing, native building, hashing or packaging remove the newly created private draft and any partial archive.

The folder and adjacent ZIP contain the T1 and overlays in the same 1 mm scanner RAS grid, `atlas.tsv`, `grid.tsv`, `plan.json`, QC images, `READ-ME.txt` and `SHA256SUMS`. Native builds also include `DRAFT.bsproj` and `Relink.command`. The ZIP contains one enclosing directory. Check its manifest after transfer. Review the asymmetric phantom in the actual navigator before interpreting any native grid convention.

`plan.json` retains source and working affines, source shape, resampling flag, T1 digest, `sources` keyed by source-relative path, output `images` digests, `maps` with model and projection or sampling provenance, `overlays`, `selection`, `targets`, `grids`, `landmarks` and `warnings`. Each `selection[].map_hash` is a **per-file dictionary**. The opaque pick token is stored as `selection[].source_digest` for bridge exports. Rest records include both source GIFTI hashes, `r`, `z:null`, `unit:"r"` and projection details. Projected correlations are preserved as signed float32. An ROI is the positive threshold mask intersected with the parcel. Custom targets share an all-cortex ROI per map and threshold. An empty ROI adds a warning.

Each target and grid has an `annotation_type` of `marker` (also the legacy default) or `trajectory`. Trajectory targets store `axes`, `scalp_ras`, `depth_mm` and `trajectory_method`. Grids store `curved`. A curved grid or a trajectory grid also stores a complete `nodes` array with signed `i`, `j`, `ras` and the same pose fields as the target. Marker nodes use their axes for grid geometry.

The v17 store uses annotation type and trajectory shape (0, 0) for markers and (1, 2) for trajectories. Children inherit the grid annotation. With `M` built from axis columns and RAS translation, the internal pose is `inverse(world) × M`. The node position stays a flat translation F and its adjustment is `inverse(parent) × inverse(world) × M_node × inverse(F)`. Global curvature and node twist are zero. The reader verifies the reconstructed pose of every node.

`grid.tsv` row order follows pick. `column` and `row` are signed offsets. `brainsight_node` uses one-based `(column+radius+1,row+radius+1)`. Coordinates are rounded to four decimals in mm. `unit` and `value` carry the node statistic. The legacy z column stays blank for r. Compare `in_functional_ROI` with `volume_in_ROI` and `volume_value` to distinguish a surface readout from the projected image. A bundle with any curved grid or trajectory appends `scalp_R_mm`, `scalp_A_mm`, `scalp_S_mm`, `depth_mm`, `traj_Zx`, `traj_Zy` and `traj_Zz`. Unknown and inapplicable values are blank.

## Synthetic data and companion CLIs

`demo` writes `sub-DEMO/ses-01` within the destination's derivatives hierarchy. It includes full-head T1 anatomy, a mask, aparc, bilateral surfaces, two task maps with run images, and one rest FC pair with a seed mask. Use a new temporary destination. Ground truth is returned only for testing.

```text
demo = {subject:"DEMO", derivatives_root:str, maps:[str], surfaces:{L:str,R:str},
        landmark_truth:{name:V}, canal_truth:{L:V,R:V}}
```

Run these scripts from `viewer/` using `.venv/bin/python`.

* `engine/brainsight_pack.py ID --derivatives PATH --out NEW.tmsdata [--anat-session ses-XX]` copies the selected inputs into a private directory outside Git. It follows file symlinks under their logical names, verifies hashes and publishes by rename. The result has `subject`, `out`, `manifest`, `file_count` and `total_bytes`. `MANIFEST.json` records the copied relative paths, byte counts, hashes and selected models.
* `engine/brainsight_plan.py ID [--derivatives PATH] [--anat-session ses-XX] [--list] [--map KEY] [--region PARCEL …] [--threshold T] [--size N] [--spacing MM] [--reuse-landmarks PLAN] [--out DIR] [--images-only]` is the batch or Tk planner. Repeat `--region` to batch peaks and provide `--out`. Without regions it opens Tk. `--list` prints candidate keys and parcels. The default key is `production/sprod_gt_evsem`. The default root is `BRAINSIGHT_DERIVATIVES` or the sibling `fmri/derivatives`. `engine/Brainsight.command` launches this planner.
* `engine/brainsight_phantom.py NEW_FOLDER [--images-only]` creates an asymmetric geometry check with two 3×3 grids, including a tilted lateral grid. `engine/brainsight_audit.py FOLDER [--capture PNG]` checks the transferred native bundle or a synthetic opening screenshot. The local v17 template lives under `/Library/Application Support/Rogue Research/Brainsight/ProjectTemplates/MNIICBM152-v17.bsproj`. Native transfer checks also need Swift. `brainsight_v17.py` is the library used by these commands.

## Verification

Run from `viewer/`:

```sh
cd viewer
PYTHONPATH=engine .venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=engine .venv/bin/python tests/benchmark_worker.py --dense --samples 30
```

The benchmark uses synthetic 163,842-vertex hemispheres and times complete requests, including JSON, IPC and PNG writes. The tests compile the Swift contract fixture against the actual app models when Swift is available. Synthetic accuracy checks do not establish participant accuracy or navigator compatibility.
