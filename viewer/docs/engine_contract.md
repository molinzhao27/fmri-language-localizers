# Brainsight research engine contract · version 1

Use `engine/brainsight_surface.py` for every Swift request. The wire protocol remains version 1. Native `.bsproj` output targets **Brainsight 2.5 (Core Data v20)** exclusively. The writer, `engine/brainsight_v20.py`, uses the local `MNIICBM152-v20.bsproj` template and `BSProjectDocument20` model (73 entities, `com.rogue-research.xcdatamodel-version == 20`, `NSStoreModelVersionIdentifiers == ["BSProjectDocument20"]`). Images-only export is independent of the vendor installation.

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

IDs are strings or integers. A malformed request without a usable ID returns `id:null`. A handler error leaves the worker running. EOF and `shutdown` exit cleanly. `args` defaults to `{}`. Use snake_case keys and finite JSON numbers. Send arrays for `ras` and landmark rows, an object for `request` and a real boolean for `images_only`. A null option is omitted except for the strict pick booleans `curved` and `trajectory` and the pick option `angle_mode`, which must be the string `"manual"` or `"gyrus"` whenever the key is present. `request` and `landmarks` also accept a filename or inline JSON text. Clients should ignore extra response keys.

One-shot calls use the same commands, result objects and defaults. stdout contains the bare result with no envelope. An error prints `Error: …` to stderr and exits 1. Use hyphens in option names, three separate numbers for `--ras` and presence of `--images-only` for true. The command name `check_landmarks` keeps its underscore.

```bash
study_dir="$(mktemp -d)"
engine=(.venv/bin/python -B engine/brainsight_surface.py)
"${engine[@]}" demo --out "$study_dir"
common=(--root "$study_dir" --subject DEMO --anat-session ses-01)
"${engine[@]}" load "${common[@]}" --cache "$study_dir/cache"
"${engine[@]}" pick "${common[@]}" --map rest/55b_L --peak-in-region L-precentral --size 5 --spacing 6 --angle 37 --curved --trajectory
"${engine[@]}" pick "${common[@]}" --map rest/55b_L --peak-in-region L-precentral --size 3 --spacing 6 --angle-mode gyrus --curved --trajectory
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
| `overlay` | `S --map KEY --cache DIR [--version block/blockVolume/runT/smoothed/surface/unsmoothed]` |
| `inspect` | `S --hemisphere/--hemi L/R --vertex INDEX [--map KEY] [--sign 1/-1]` |
| `pick` | `S --map KEY [--ras R A S] [--peak-in-region NAME] [--hemisphere L/R] [--vertex INDEX] [--threshold T] [--size N] [--spacing MM] [--angle DEG] [--angle-mode manual/gyrus] [--curved or --flat] [--trajectory or --marker-only]` |
| `landmarks` | `S [--cache DIR]` |
| `head` | `S --cache DIR`, same as `landmarks` with a cache |
| `check_landmarks` | `S --landmarks JSON_OR_FILE` |
| `slices` | `S --ras R A S --out DIR [--map KEY] [--threshold T] [--vmax V] [--landmarks JSON_OR_FILE] [--show-lesion or --no-show-lesion]` |
| `export` | `S --request JSON_OR_FILE --out NEW_FOLDER [--images-only]` |
| `demo` | `--out DIR` |

Use a private cache per application session. The worker holds one active study keyed by resolved derivatives root, subject and session. A switch releases its arrays, head reconstruction, hemisphere meshes and midthickness trees. Map caches retain up to three volumes with their run evidence and eight pairs of surface arrays. File and discovery-directory fingerprints include inode, size and nanosecond modification time. An input change drops the study. Reload before export. Export always constructs a fresh study and rechecks SHA-256 digests. A one-shot client must preserve both `t1_sha256` and each pick's `map_hash` to detect changes since preview.

### Schema notation

The blocks below describe result keys. `T?` is nullable, `key?` may be omitted, `[T]` is an array, `{K:T}` is a dictionary and `+` combines object fields. `num` is a finite JSON number. `V` is three numbers, `I` three integers, `A` four rows of four numbers, `B` three rows of three numbers and `SHA` a lowercase 64-character SHA-256 string. All indices start at zero except explicitly named Brainsight nodes.

## Discovery and load

```text
Capabilities = {has_v20_template:bool, can_build_native:bool}
discover = Capabilities + {derivatives_root:str, subjects:[Subject]}
Subject = {id:str, anat_session:str?, anat_sessions:[str], has_surfaces:bool,
           task_count:int, map_count:int, rest_seed_count:int, has_lesion?:bool,
           lesion_error?:str}

load = Capabilities + {
  subject:str, anat_session:str?, t1_sha256:SHA, t1_shape:I, affine:A,
  resampled:bool, center_ras:V, has_atlas:bool, meshes:{side:Cortex}, skin:Skin?,
  parcel_names:{decimal_ID:str}, landmark_names:[str], tasks:[Group],
  default_map:str?, supports_gyrus_alignment?:bool, warnings:[str],
  has_lesion?:bool, lesion?:Lesion?, viewer:ViewerMetadata
}
Lesion = {source:"reviewed"|"nnunet", mask_path:str, mask_sha256:SHA, probseg_path:str?,
          volume_cm3:num, small_lesion_lt20cm3:bool, very_small_lesion_lt10cm3:bool,
          caution_flags:[str], model_dataset:str?}
Group = {id:str, label:str, contrasts:[Contrast]}
Contrast = {key:str, label:str, kind:"task"|"rest", has_volume:bool,
            model:"temporal_gls"|"legacy_ar1"|"rest_fc", unit:"z"|"r", default_threshold:num}
ViewerMetadata = {
  threshold:num, vmax:num, rest_threshold:num, rest_vmax:num, hatch_mm:num,
  tasks:[ViewerTask], rest:ViewerRest?, myelin:ViewerMyelin?
}
ViewerTask = {id:str, title:str, levels:[[str,str]], first:[str,str], pairs:[ViewerPair]}
ViewerPair = {a:str, b:str, contrast:str, map_key:str, versions:[str]}
ViewerRest = {threshold:num, vmax:num, seeds:[ViewerRestSeed]}
ViewerRestSeed = {key:str, name:str, map_key:str}
ViewerMyelin = {available:true, range:[num,num], map_key:"myelin"}
Mesh = {path:str, n_verts:int, n_faces:int, sha256:SHA}
Cortex = Mesh + {native:bool, alignment_fraction:num?, flags_path:str, lesion_path?:str}
Skin = Mesh + {t1_sha256:SHA, detector_version:str}
```

`discover` reports subjects with a native T1. Counts for tasks and maps exclude rest. `has_surfaces` indicates paired native pial files, with detailed validation deferred to load. `has_v20_template` tests for `/Library/Application Support/Rogue Research/Brainsight/ProjectTemplates/MNIICBM152-v20.bsproj`. `can_build_native` additionally requires macOS and Swift on `PATH`. The Swift app offers native export only when both flags are true. A missing or false `can_build_native` leaves the explicit images-only option. Source, template and store validation can still fail during export.

`load.supports_gyrus_alignment` is true when the engine accepts `angle_mode` on `pick` and in export targets and returns the contact and alignment fields described in [Picking and grids](#picking-and-grids). It describes the engine, not the participant. It is also true for a participant without native surfaces, whose picks then report `alignment_status:"unavailable"`. An engine from before this change omits the key. A client must treat a missing or false key as “manual angles only”, send no `angle_mode` and show no automatic mode.

The T1 needs a scanner sform (code 1), millimetres, matching coded qform and sform within 0.0001 mm, `SkullStripped:false` in the sidecar and a matching brain mask. Standalone `head`, `landmarks`, `check_landmarks` and anatomy-only `slices` read the T1, sidecar, brain mask and any active lesion inputs. A later `load` reuses that anatomy and any computed skin and proposals. Cortex targeting needs the aligned native aparcaseg. Oblique, flipped or non-unit data are resampled to a 1 mm RAS+ grid covering the original voxel centres. The identity tolerance is 0.000001. Intensity sampling is linear and discrete labels use nearest neighbour. Use the returned affine to map working-grid voxel centres to scanner RAS. The engine also checks the acquired source bounds so padded corners outside an oblique scan cannot become grid nodes. The source T1 hash identifies the original file.

`meshes` has `L` and/or `R` keys and may be empty. `center_ras` is a viewing centre. A mesh derived from the mask is display-only (`native:false`). Native surfaces must have consistent geometry. Where an atlas is available at least 80% of the midthickness points must be within one voxel of ipsilateral cortex. See [Surface coordinate frames](#surface-coordinate-frames) for how the frame is chosen and reported. `skin:null` is accompanied by a warning. The default map can be null. A rest contrast has `has_volume:false` because the source is a GIFTI pair. Its native overlay is computed on demand. Each `Cortex` descriptor includes `flags_path` pointing to its per-vertex uint8 flag mask (`flags_L.bin` / `flags_R.bin`).

#### Surface coordinate frames

Surfaces must resolve to scanner RAS. FreeSurfer's own files hold tkRAS coordinates, which are scanner RAS minus `c_ras`. fMRIPrep's native surfaces are already in scanner RAS. The 80% check above cannot separate the two frames when `c_ras` is a few millimetres, so the engine also reads the GIFTI transform, its space codes and `VolGeomC_R/A/S` (`c_ras`), and compares each frame with the undilated cortical ribbon:

- When only one frame passes the 80% check, that frame is used.
- When both pass and the file has a scanner or aligned transform (`xformspace` 0, 1 or 2) that moves the surface by at least 1 mm, the header decides. A transform whose translation equals `c_ras` is applied. One that differs from the recorded `c_ras` is stale, for example after fMRIPrep zeroed `c_ras`, and is not applied. Without `c_ras` the space codes decide. When the header is silent or the ribbon fits the other frame better, the stored coordinates are kept with a warning if they fit better by at least 5 percentage points. Otherwise the load fails with `Ambiguous scanner RAS transform`.
- When both pass and the file has only a nonzero `c_ras`, the header cannot tell, because `mris_convert --to-scanner` adds `c_ras` and still records it. `c_ras` is added only when that improves the fit by at least 5 percentage points. A warning appears when the fits are closer than that and the shift is at least 1 mm.
- Surfaces of one hemisphere that record different `c_ras` values are refused.

The engine then moves the chosen surface by up to 8 mm in 2 mm steps. It warns `L surface may be displaced by about …` when some shift raises the share of midthickness vertices inside the undilated ribbon by 5 percentage points or more. The surface is still loaded as stored. Frame warnings appear in `load`, in every pick on that hemisphere, in `plan.json` and in `READ-ME.txt`. A shift under about 2 mm, or one that leaves the overlap nearly unchanged, is not detected, so check the surface outline on the T1.

`load.viewer` (`ViewerMetadata`) supplies the interactive 3D viewer catalog and display defaults matching the offline web viewer: `threshold` (3.1), `vmax` (10.0), `rest_threshold` (0.25), `rest_vmax` (0.8), `hatch_mm` (4.0), ordered task groups (`tasks`, each with condition `levels`, default condition pair `first`, and contrast `pairs` listing every discovered display `version`), `rest` (or null without resting seeds), and `myelin` (with `available:true`, `[vmin, vmax]` 2nd–98th percentile cortical `range`, and `map_key:"myelin"`, or null when bilateral myelin maps are absent).

### Optional lesion inputs

Within `derivatives/lesion/sub-ID/anat/`, the engine prefers `sub-ID_space-T1w_desc-reviewed_mask.nii.gz` over `sub-ID_space-T1w_desc-nnunet_mask.nii.gz`. It reads only the active source's matching `*_metrics.json`, verifies any supplied mask digest and reports source volume in cm³ (computed from voxel count and native voxel volume when omitted). The optional `sub-ID_space-T1w_desc-nnunet_probseg.nii.gz` is recorded for provenance. Binary membership always comes from the active mask. `load` returns absolute paths. Without either mask, `has_lesion` is false and `lesion` is null. The packed study retains the active files. Reload after adding or replacing a mask, metrics or projection. They participate in cache invalidation and the opaque pick hash.

The native binary image must have finite 0/1 samples and valid millimetre geometry. When the active metrics identify a raw `input_t1w` and the selected fMRIPrep anatomy folder has the matching `*_from-orig_to-T1w_mode-image_xfm.txt`, the engine applies that ITK fixed-to-moving affine during resampling and records its hash. Otherwise it assumes shared scanner RAS. The engine aligns the mask to the working T1 with nearest-neighbour sampling and keeps uint8 values. It rejects out-of-bounds foreground and a nonempty mask that disappears on resampling. Inspect alignment in all three planes, especially for lesions below 20 cm³, lesions below 10 cm³ and periventricular margins. The subject-level filenames carry no session identifier. Verify the selected anatomy and regenerate surface projections after a review edit.

For a native mesh, `surf/sub-ID_hemi-L_space-fsnative_desc-lesion_mask.func.gii` (or R) supplies one binary value per vertex. If absent or tagged with a different `LesionSource` or `LesionMaskSHA256`, scanner RAS samples across white, midthickness and pial surfaces are combined by union. Approximate meshes use the volume. Deep lesions may have no cortical vertices. The surface tint is for display only.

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
| `flags_L.bin`, `flags_R.bin` | 0 | `uint8[V]` bitmask in mesh order, no header, linked by `Cortex.flags_path`: bit 1 (`TASK_WEAK`, task BOLD signal < 40% median), bit 2 (`MEDIAL_WALL`), bit 4 (`REST_WEAK`, rest signal < 40% median) |
| `lesion_L.bin`, `lesion_R.bin` | 0 | optional `uint8[V]` binary 0/1 in mesh order, no header, linked by `lesion_path` |
| `overlay_L.bin`, `overlay_R.bin` | 0 | `float32[V]` signed values in corresponding mesh vertex order, no header |
| `nodata_L.bin`, `nodata_R.bin` | 0 | `uint8[V]` binary 0/1 in mesh order, no header, linked by `overlay.nodata_L` / `nodata_R` (`1` = missing/non-finite cortical vertex outside the medial wall) |
| `partial_L.bin`, `partial_R.bin` | 0 | optional `uint8[V]` binary 0/1 in mesh order, no header, linked by `overlay.partial_L` / `partial_R` (present for `version:"surface"` when run counts exist; `1` = cortical vertex with fewer valid runs than total) |

Check total bytes before reading. Skin uses `8+24V+12F`, cortex `8+32V+12F`, overlays `4V`, and `flags`/`lesion`/`nodata`/`partial` masks `V`. Skin cache entries include a `skin.sha256` sidecar. The descriptor binds the mesh to the T1 and detector version. The cache path is also derived from the detector version, the head inputs, the affine and any active lesion mask, so a Skin cached by an earlier detector version or for another lesion mask is rebuilt instead of reused.

```text
overlay = {
  key:str, kind:"task"|"rest"|"myelin", model:str, unit:"z"|"r"|"ratio",
  version:"block"|"blockVolume"|"runT"|"smoothed"|"surface"|"unsmoothed"|"rest"|"myelin",
  default_threshold:num, default_vmax:num, vmin:num, min:num, max:num,
  overlay_L:str, overlay_R:str, nodata_L:str, nodata_R:str,
  partial_L?:str, partial_R?:str, warnings:[str]
}
```

For `overlay`, `--version` (worker key `version`) selects a specific display version of a task map: `"block"` (`Block GLS · surface`, `model:"temporal_gls"`), `"blockVolume"` (`Block GLS · volume`, `model:"temporal_gls"`), `"runT"` (`Run t · surface`, `model:"run_t"`), `"smoothed"` (`AR(1) · volume`, `model:"legacy_ar1"`), `"surface"` (`AR(1) · surface`, `model:"legacy_ar1"`), or `"unsmoothed"` (`AR(1) · unsmoothed`, `model:"legacy_ar1"`). Passing `--version` for `"myelin"` or `"rest/<seed>"` fails. When omitted on a task map, the engine picks the highest-priority available version in order `block`, `blockVolume`, `surface`, `smoothed`, `runT`, `unsmoothed`.

* `"myelin"` returns `kind:"myelin"`, `unit:"ratio"`, `model:"myelin"`, `version:"myelin"`, `default_threshold:0`, and `vmin`/`default_vmax`/`max` from the bilateral cortical myelin range.
* `"rest/<seed>"` returns `kind:"rest"`, `unit:"r"`, `model:"rest_fc"`, `version:"rest"`, `default_threshold:0.3` (legacy planning cutoff; interactive display uses `viewer.rest.threshold`), `vmin:-0.8`, and `default_vmax:0.8`.
* Volume task versions (`blockVolume`, `smoothed`, `unsmoothed`) sample 6 evenly spaced depths from pial to white surfaces (falling back to midthickness when white is absent), normalize by the volume coverage mask, and mark vertices with less than 50% in-mask support in `nodata_L`/`nodata_R`. `partial_L` and `partial_R` are returned only for `version:"surface"` when per-vertex run counts are present.

For TMS planning (`pick` and `export`), Temporal GLS wins by key in both spaces. If only its volume exists, derive the surface by linear sampling at midthickness. If only its surface exists, keep the key view-only. A legacy AR(1) volume cannot silently supply that target. Rest uses the matched `rest/<seed>` GIFTIs and requires native pial and midthickness (or matching white) surfaces. Missing samples become zero in display files and are flagged in `nodata_L`/`nodata_R` (medial-wall vertices remain separate in `flags_L`/`flags_R`). The engine excludes missing values from peak searches and rejects a missing clicked correlation. No task fallback is used for any rest request.

### Vertex inspection (`inspect`)

`inspect` reads one pial surface vertex directly without snapping, target selection, or cache file publication. Repeated `inspect` requests on the same `(map, hemisphere)` serve directly from memory after checking the lightweight inspection file stamp.

* Required options: `--hemisphere` / `--hemi` (`"L"` or `"R"`) and `--vertex` (zero-based integer in `[0, V)`).
* Optional options: `--map KEY` (a task map key, `"rest/<seed>"`, `"myelin"`, or omitted/null for anatomy and myelin only) and `--sign` (`1` or `-1`, default `1`; negates displayed task `values[].value` for reversed contrast comparisons without altering `rest_r` or `myelin`).

```text
inspect = {
  hemisphere:"L"|"R", vertex:int, ras:V, region:str?,
  medial_wall:bool, weak_signal:bool,
  values:[InspectValue], rest_r:num?, rest_no_data:bool, myelin:num?,
  in_lesion:bool?, distance_to_lesion_mm:num?,
  surface_runs?:int, runs?:int
}
InspectValue = {version:str, label:str, value:num?, no_data:bool}
```

For a task `--map`, `values` lists every available model version for that key in catalog order (with `value:null` and `no_data:true` on medial wall or missing data), and `surface_runs`/`runs` are included on non-medial-wall vertices when run coverage is available. For `"rest/<seed>"`, `values` is empty and `rest_r`/`rest_no_data` carry the resting-state readout. When `--map` is `"myelin"` or omitted, `values` is empty and `rest_r` is null (`rest_no_data:false`). `weak_signal` reflects `REST_WEAK` for rest maps, `TASK_WEAK` for task/anatomy inspections, and `false` for `"myelin"`. When an active lesion mask exists and the vertex lies inside the working T1 volume, `in_lesion` and `distance_to_lesion_mm` report exact membership and distance in mm; otherwise both are null.

## Picking and grids

Supply exactly one selection mode.

* A slice click uses `ras:[R,A,S]`. An optional `hemisphere` constrains the snap. An unconstrained task click near the brain with no nearby cortical label can return `region:"custom"`.
* A cortex click uses `hemisphere:"L"` or `"R"` plus `vertex` as a zero-based integer. `hemi` is an alias. A string such as `"L:123"` also supplies the side. Optional `ras` must be within 6 mm of that pial or midthickness vertex. The engine snaps from midthickness to a labelled voxel within 3 mm on the same side, parcel and locally connected bank. It fails if no match exists.
* `peak_in_region` uses an exact parcel name such as `L-precentral`. A task peak is the maximum of the largest suprathreshold component, falling back to the parcel maximum for review if necessary. A rest peak is the maximum finite correlation over the parcel's surface vertices, followed by the same constrained snap.

`threshold` defaults to 3.1 for z and 0.3 for r. It must be positive and at most 1 for r. `size` is 1, 3 or 5 (default 3), `spacing` is in (0,30] mm (default 10) and `angle` is finite degrees (default 0). Worker requests use independent booleans `curved` and `trajectory`. Both default to false for legacy picks and export targets. Send both explicitly on each pick and export. Size 1 always returns `curved:false`. A single marker requires angle 0. A single trajectory accepts a twist angle.

`angle_mode` chooses how the handle direction of a trajectory is set. `"manual"` is the default and uses `angle` as the twist about Z. `"gyrus"` asks the engine to fit the twist with the [gyrus handle alignment](#gyrus-handle-alignment). It requires `trajectory:true` and an `angle` that is omitted or 0. Otherwise the pick fails with `angle_mode 'gyrus' requires trajectory=true` or `Use angle 0 or omit angle for angle_mode 'gyrus'`. Any value other than these two strings fails with `angle_mode must be 'manual' or 'gyrus'`, and so does a null. A worker request in `gyrus` mode that sends `angle` must send a finite number, so a null `angle` fails there with `Invalid grid angle`. The CLI option is `--angle-mode manual` or `--angle-mode gyrus`. Send the key only to an engine whose `load.supports_gyrus_alignment` is true.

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
  angle_mode:"manual"|"gyrus", input_coil_angle?:num, coil_angle?:num,
  grid_points:[Node], grid_in_volume:bool, nodes_outside:[[i,j]], warnings:[str],
  in_lesion?:bool, distance_to_lesion_mm?:num?
}
Method = "scalp_normal"|"brain_normal"|"unoriented_marker"
Node = {
  axes:B, scalp_ras:V?, depth_mm:num?, trajectory_method:Method,
  i:int, j:int, ras:V, region:str, unit:"z"|"r", value:num, z:num, in_roi:bool,
  in_volume:bool, volume_value:num?, volume_in_roi:bool,
  surface_vertex?:int, surface_distance_mm?:num, envelope_residual_mm?:num,
  local_coil_angle?:num, in_lesion?:bool?, distance_to_lesion_mm?:num?
}
```

A trajectory pick also carries every field of `Contact` and `Alignment`, which the [scalp contact solver](#scalp-contact-solver) and the [gyrus handle alignment](#gyrus-handle-alignment) define. A marker pick carries neither group. These are the pose fields of a trajectory pick. The Swift viewer decodes the response as `PickResponse`. It reads the fields of this table, except `input_coil_angle`, together with `contact_warnings` and `alignment_warnings`, as optional values, so a reply from an engine without them still decodes.

| Field | Meaning |
|---|---|
| `angle_mode` | The mode that was applied, `"manual"` or `"gyrus"`. A preview that had to fall back to a point marker reports `"manual"`. |
| `input_coil_angle` | The angle that the request supplied, unchanged. It is 0 in `gyrus` mode. |
| `coil_angle` | The twist about Z that the returned `axes` use, in degrees in [0, 360). In `manual` mode it is the input angle reduced to that range. In `gyrus` mode it is `gyrus_angle`, or 0 when the fit was rejected or unavailable. Keep its full precision. |
| `gyrus_angle` | The fitted twist in degrees in [0, 360), or null. It is reported in both modes, so a client can show the fit next to a manual angle. |
| `gyrus_coherence` | The coherence of the fit, from 0 to 1, or null when no patch was available. The fit needs at least 0.30. |
| `gyrus_sign_score` | `|H · pref|`, from 0 to 1, or null without an accepted fit. Below 0.10 the handle polarity is ambiguous. |
| `alignment_method` | `"mid_normal_tensor_v1"`, or `"pial_normal_tensor_v1"` when only the native pial surface was available. |
| `alignment_status` | `"ok"`, `"ambiguous_sign"`, `"low_coherence"` or `"unavailable"`. |
| `trajectory_version` | `"skin_ray_v2"` on every trajectory pose from this engine. |
| `contact_status` | `"ok"` for an accepted scalp contact, `"fallback"` for a `brain_normal` pose. |
| `tilt_deg` | The final angle between Z and the smoothed Skin normal at the contact, at most 0.05. Null for a fallback. |
| `min_skin_distance_mm` | The exact shortest distance from the target to the Skin. Null for a fallback. |
| `disk_rise_mm` | The largest Skin rise above the 28 mm tangent disk. Above 2 mm it comes with an access warning. Null for a fallback. |

The same block also holds `gyrus_trace`, `alignment_vertex`, `alignment_hemisphere`, `alignment_source`, `angle_from_brain_deg`, `contact_warnings` and `alignment_warnings`. `warnings` holds the site warnings first, then contact warnings of the centre and nodes (with off-centre disk-rise warnings condensed into one sentence naming either the single affected node or the node count and worst node), alignment warnings when `angle_mode` is `"gyrus"`, and finally the summary warnings, with repeated messages removed. Show `warnings` to the user. In `"manual"` mode, `alignment_warnings` remains on the per-pose record for provenance rather than entering top-level `warnings`. Each entry of `grid_points` keeps its own uncondensed `contact_warnings` (and `grid.tsv` keeps every node’s `disk_rise_mm`).

In a trajectory grid each `Node` has its own `Contact` fields and a `local_coil_angle`. Node (0, 0) repeats the pose of the centre, including its angle and alignment fields. `envelope_residual_mm` appears on the nodes of a curved grid. A marker pick with a grid reports `coil_angle` equal to `input_coil_angle`, which there is the legacy grid angle.

Use `value` with `unit`. In pick and node responses `z` is a compatibility alias for `value` even for r. In the exported selection `z` is null for rest. Task `value` comes from the snapped volume. `z_surface` and `z_volume` expose the two readouts separately. `volume_map` is the task key. Missing run samples are null. Temporal GLS maps have no per-run z maps, so their `run_z` is an empty object. For rest, `value` and `rest_r` are the exact selected vertex's r, `run_z` is empty, and `z_surface`, `z_volume` and `volume_map` are null. `in_seed` is nullable when seed membership is unknown. Display the seed warning when supplied.

`ras` and `ijk` identify the snapped voxel centre. `vertex` preserves an explicit vertex selection or a rest peak. `surface_vertex` may also identify a nearest sample for a slice click. On resize and export preserve the returned `vertex` if present. Do not replace a null `vertex` with `surface_vertex`. Retain `hemisphere`, `key`, `threshold`, `region`, `ras` and the opaque `map_hash` from the same pick. For a pick in `gyrus` mode also retain the resolved `coil_angle` at full precision, because the export compares it with a fresh fit. [Export](#export) describes how to send it back, and how a client can also send `surface_vertex` for an optional check.

The projected rest volume assigns each labelled cortical voxel the nearest same-hemisphere midthickness sample at distance **less than 3 mm**. Unmapped, non-finite and non-cortical voxels are zero. `volume_value` and `volume_in_roi` describe this image or the native task image. `in_roi` at the centre checks cortical membership and `value >= threshold`. `requires_override` is true if either centre membership fails. `mismatch` combines parcel and threshold disagreement. Preserve all warnings.

### Lesion distances

When a mask exists, picks and all grid nodes carry `in_lesion` and `distance_to_lesion_mm`. The nearest working voxel determines membership. Inside points have distance zero. Outside distances use the nearest positive voxel centre, with an exact 3D Euclidean distance transform in millimetres at voxel centres and an exact nearest-boundary-centre query at fractional positions. Empty masks yield false membership and null distance. Outside-T1 nodes have null values and remain ineligible for export.

The engine warns for a target or any flat, curved or trajectory node inside the mask or within **5.0 mm inclusive** (and for trajectory poses with a scalp contact, additionally warns if the target-to-scalp ray intersects the lesion or passes within **2.0 mm**). Export fails closed for any target whose centre or grid node is inside or within 5.0 mm of the lesion unless `allow_lesion_proximity:true` is explicitly set on that target (see [Export](#export)). Note that voxel-centre distances can overstate surface clearance by up to ~0.9 mm on a 1 mm grid. This research review flag evaluates the target coordinates only. It cannot certify clearance, trajectory safety, segmentation accuracy or registration.

### Geometry and orientation

* In trajectory mode the rows of `axes` are the right-handed scanner RAS vectors `[X,Y,Z]`. X spans the coil wings, Y points forward along the junction, the handle extends along −Y and Z points outward. The zero-angle frame is transported from the superior pole with X posterior. Positive angles rotate X toward Y about +Z. At the inferior antipode the half-turn uses X. Each node inherits the centre twist by the shortest rotation from the centre Z to its own Z. `angle_sign` is +1.
* A 9 mm Gaussian brain-mask gradient gives the reference outward direction n0. The [scalp contact solver](#scalp-contact-solver), `skin_ray_v2`, then finds Z. For `scalp_normal`, `scalp_ras` is the exact intersection of the ray from the target along Z with a Skin triangle, `depth_mm` is the distance t along that ray, and `scalp_ras = ras + depth_mm × Z`. Z agrees with the coil-scale smoothed Skin normal at that intersection within 0.05°. `brain_normal` indicates a missing, clipped or rejected contact. Its Z is n0, its contact is null and its depth is the estimated mask exit or null. Every trajectory pose from this engine carries `trajectory_version:"skin_ray_v2"`, whichever method it reports.
* A trajectory plan written by an earlier engine has no `trajectory_version`. Its Z was a normalized blend of the contact ray and the smoothed normal with ray weight `0.0025 d² / (1 + 0.0025 d²)`, and its `scalp_ras` was a Skin vertex that the axis did not necessarily pass through. The reader still accepts such a plan, as described in [Brainsight storage and SimNIBS](#brainsight-storage-and-simnibs).
* The centre twist is either the manual angle or the result of the [gyrus handle alignment](#gyrus-handle-alignment), `mid_normal_tensor_v1`. `coil_angle` reports the angle that was applied.
* In marker mode `trajectory_method` is `unoriented_marker`. The grid plane uses the existing brain gradient with projected posterior X, switching to projected superior when the first projection's length is below 0.3. Positive angles turn toward superior on lateral surfaces. A flat legacy preview can include the estimated exit depth. A failed plane is an error for grids. A single marker can return identity axes with `axes_method:"unoriented_marker"` and null depth. Point markers have no exported orientation.
* For a local preview from axes at angle a use `d = angle_sign × (new_angle − a) × π / 180`, `X′ = cos(d)X + sin(d)Y` and `Y′ = Z × X′`. For a trajectory, a is the returned `coil_angle`. Re-pick before accepting any change. Always use returned node coordinates and axes for the validated grid. An angle that the user edits is a manual angle, so re-pick with `angle_mode:"manual"` and the new angle. A flip of the handle is the manual angle `(coil_angle + 180) mod 360`. The twist also turns the grid, so after a flip node (i, j) lies where node (−i, −j) was. Take the node values and names from the new response.

Flat positions are `ras + spacing × (i X + j Y)` with j outermost and i innermost, each from −floor(size/2) to +floor(size/2). Curved grids bend each radial offset along a circular arc of the same length toward −Z. The working envelope is an 8 mm spherical closing of the brain mask with its signed distance blurred at 2 mm sigma. The centre is exact. The solver follows its relative depth, easing extreme offsets toward −8 to +2 mm, keeping flat or concave directions planar and limiting the bend to 1.4 radians. The envelope bridges narrow sulci. Reduce size or spacing if the bend limit leaves a node outside both the envelope allowance and the head mask. Inspect individual nodes for anatomical fit.

Task node values use linear interpolation. Their membership uses the nearest voxel. Rest nodes sample the nearest midthickness vertex in the target hemisphere, preserving the clicked vertex at the centre. The distance and vertex are reported for in-volume rest nodes. Missing node correlations display as zero. Rest `in_roi` compares the vertex r with the threshold and the nearest voxel label with the requested parcel. `volume_in_roi` always describes the voxel ROI. For custom targets the parcel mask is all labelled cortex. A node outside the T1 has `in_volume:false`, a null volume value, zero display value and false membership. Unlabelled nodes use `region:"-"`. Block acceptance if `grid_in_volume:false`. Export rejects any such node and identifies the target. On a marker grid, a node inside the T1 but outside the head mask stays valid and adds a warning that names it: `Grid nodes (2, -2), (2, 2) outside the head. Reduce grid size or spacing.` The check needs full-head anatomy.

### Scalp contact solver

`skin_ray_v2` runs for the centre of every trajectory and separately for every node of a trajectory grid. It works on the one Skin mesh that `skin.bin` and the exported `Skin` reconstruction hold. It never moves the target p. Its reference direction n0 stays fixed. At a centre and at a node of a flat grid, n0 is the 9 mm brain-mask gradient at that point. At a node of a curved grid it is the cortical envelope normal at that node.

1. **Seed.** The engine ranks outward-facing Skin vertices near p by their alignment with n0, their normal alignment and their distance. The smoothed normal at the best vertex is the first direction z. This vertex only seeds the search and is never reported as a contact.
2. **Intersection.** The engine finds every positive crossing of the ray `p + t z` with a Skin triangle in float64. Candidate triangles come from a k-d tree of triangle centroids. The tree is queried every 4 mm along the part of the ray inside the mesh bounding box, with radius R + 2 mm, where R is the largest distance from a triangle corner to its centroid. The test uses the signed areas of the three sub-triangles as seen along the ray. Divided by their sum, they are the barycentric coordinates of the crossing. The test keeps crossings of both senses, so that a ray that enters the head again is detected. Crossings within 10⁻⁶ mm of each other are merged, which removes the duplicates on shared edges and corners. The first crossing must leave the head, which means a positive cosine between the face normal and z.
3. **Smoothed normal.** At the first crossing c the engine takes the Skin vertices within 28 mm of c whose normal satisfies `normal · n0 > 0.25`. It weights their normals by `exp(−r² / (2 × 18²))`, with r the distance from c in mm, and normalizes the sum. This is the Skin normal at the scale of a coil, with σ = 18 mm.
4. **Iteration.** The tilt is the angle between z and that smoothed normal. The engine keeps the evaluated tuple (z, c, t) with the smallest tilt, and the shorter t on a tie. It stops when the tilt is at most 0.005°, or after 24 iterations. Otherwise the smoothed normal becomes the next z. A returned Z is therefore never paired with the crossing of a different ray.
5. **Acceptance.** The kept tuple becomes the contact only if every check in the table passes. Otherwise the pose falls back to `brain_normal`.

| Check | Condition for acceptance |
|---|---|
| Anatomy | The head envelope covers the whole head, and p lies inside the head mask. |
| Crossings | The ray has exactly one positive crossing, and it leaves the head. |
| Convergence | The tilt is at most 0.05°. |
| Scan edge | c is more than 1 mm from the border of the working volume, from every zero-padding cut and, for resampled data, from the edge of the acquired source volume. |
| Grazing | The cosine between the normal of the crossed face and Z is at least 0.5. |
| Direction | The angle between Z and n0 is at most 40°. |
| Clipped patch | At most 5% of the summed weight of the smoothing patch lies on vertices within 1 mm of such an edge. |
| Nearest point | `t − D ≤ 1.0` mm. D is the exact shortest distance from p to the Skin, taken over triangle interiors, edges and corners. |

```text
Contact = {
  trajectory_version:"skin_ray_v2", contact_status:"ok"|"fallback",
  tilt_deg:num?, angle_from_brain_deg:num, min_skin_distance_mm:num?,
  disk_rise_mm:num?, contact_warnings:[str]
}
```

An accepted pose has `trajectory_method:"scalp_normal"` and `contact_status:"ok"`. Its `scalp_ras` is c and its `depth_mm` is t. A rejected pose has `trajectory_method:"brain_normal"`, `contact_status:"fallback"`, Z = n0, `scalp_ras:null` and null `tilt_deg`, `min_skin_distance_mm` and `disk_rise_mm`. Its single entry in `contact_warnings` states the failed check and ends with `Using the brain-normal fallback.` Its `depth_mm` is the first exit from the head mask along n0, searched in 0.5 mm steps, or null. When a depth was estimated this way, the warning adds `Depth is estimated from the head mask.` The engine never reports a rejected or missing contact as a measured one.

* `tilt_deg` is the final angle between Z and the smoothed normal at `scalp_ras`.
* `angle_from_brain_deg` is the angle between Z and n0, and it is 0 for a fallback. Above 30° an accepted pose gets a steep-angle warning.
* `min_skin_distance_mm` is D.
* `disk_rise_mm` is an access screen. The engine takes every Skin vertex that lies above the tangent plane at `scalp_ras` and whose lateral distance from the axis is at most 28 mm. The value is the largest height of such a vertex above the plane, or 0 when there is none. Above 2 mm an accepted pose gets the warning `Skin rises X mm above the 28 mm tangent disk. Review coil access.` The pose stays accepted. This 28 mm lateral radius is a separate quantity from the 28 mm radius of the smoothing patch.

An accepted contact means that a plane through `scalp_ras` at right angles to Z is tangent to the smoothed Skin at that point. It does not mean that a coil housing touches the scalp over its width, and the disk screen is not a coil model. A flat face on a convex scalp leaves a gap under the wings. See [What flush contact does not guarantee](brainsight.md#what-flush-contact-does-not-guarantee). All thresholds are research engineering choices from an offline benchmark on seven pilot participants.

On a trajectory grid, each node other than the centre gets its own contact from this solver. A failed node falls back by itself and its warning is prefixed with `Grid node (i, j) needs review. `. A node outside the T1 gets a fallback with null depth and the reason `Grid node (i, j) is outside the T1.`, so that the preview can show it and export can reject it by name. A node inside the T1 whose trajectory cannot be computed at all, for example because the brain mask gives no clear outward direction there, is an error for the whole pick: `Grid node (i, j) has no usable trajectory. … Reduce grid size or spacing.` At every spacing the engine also compares each node with its neighbours at (i − 1, j) and (i, j − 1). If the angle between their Z axes or between their handle directions exceeds 25°, it adds a warning that names both nodes and gives both angles. The 25° limit was examined only at 6 and 10 mm.

### Gyrus handle alignment

`mid_normal_tensor_v1` fits one handle line at the centre of a trajectory. The engine runs it for every trajectory centre in both angle modes. In `gyrus` mode it applies the fitted angle. In `manual` mode it only reports the fit next to the manual angle.

1. **Hemisphere and vertex.** The hemisphere comes from the selection, from the `L-` or `R-` prefix of the region and from the aparc label of the target voxel. Any disagreement between them is an error. The hemisphere is never inferred from the sign of the R coordinate. The vertex is the pick’s `surface_vertex`. Without one, as for a batch peak of a task map, it is the vertex of the alignment surface nearest to the target. It must be a cortical vertex within 3 mm of the target.
2. **Surface.** Only native geometry is used. The engine takes the measured midthickness surface (`alignment_source:"midthickness"`), or else the midpoint of matched pial and white vertices (`"pial_white_mid"`), or else the native pial surface with its own normals and edge lengths (`"pial"`). In the pial case `alignment_method` is `"pial_normal_tensor_v1"`. A hemisphere without a native pial surface gives `alignment_status:"unavailable"`. A display-only mesh derived from the brain mask, an estimated inward offset and the sulcal display shading are never used. A surface file that changed since load is an error (`Source files changed. Reload.`).
3. **Patch.** The engine takes the cortical vertices inside the 10 mm Euclidean ball around the vertex, connects them by a graph of edge lengths and runs a bounded Dijkstra search from the vertex. It keeps the vertices whose distance d along the surface (the geodesic distance) is at most 10 mm. A bank that is near in space but not connected inside the ball is left out.
4. **Weights.** `w = area × exp(−d² / 50)`. `area` is one third of the summed area of the triangles at the vertex. The Gaussian has σ = 5 mm.
5. **Tensor.** The vertex normals are area-weighted unit normals computed on the alignment surface itself. With `[X0, Y0, Z]` the zero-angle frame for Z, each normal n gives the two tangent components `t = (n · X0, n · Y0)`. t is not normalized, so a normal along Z contributes almost nothing and a normal in the coil plane contributes fully. The tensor is `M = Σ w t tᵀ / Σ w`. Opposite walls of a gyrus give opposite t but the same `t tᵀ`, so they reinforce one line. The handle line is the eigenvector of the larger eigenvalue λ₂ of M. It is the direction at right angles to the local sulcal walls, across the gyrus.
6. **Quality.** `gyrus_trace = λ₁ + λ₂` and `gyrus_coherence = (λ₂ − λ₁) / (λ₁ + λ₂)`, clipped to [0, 1]. The fit is rejected with `alignment_status:"low_coherence"` when the effective sample size `(Σ w)² / Σ w²` is below 10, when the trace is below 0.05 or when the coherence is below 0.30. The rules are tested in that order.
7. **Polarity.** The preference vector is `pref = −A + 0.25 s R − 0.25 S`, projected onto the plane normal to Z and normalized, with s = −1 for L and +1 for R. R is the x axis of the fitted mid-sagittal frame. A is scanner anterior projected onto the symmetry plane and S = R × A, which is the unpitched frame that the Skin section describes. Without a fitted frame, R, A and S are the scanner axes and a warning says so. The handle H is the end of the line with `H · pref ≥ 0`, so it points posteriorly, with a quarter weight toward inferior and toward the side of the target’s hemisphere. `gyrus_sign_score = |H · pref|`.
8. **Angle.** `Y = −H` and `gyrus_angle = atan2(−Y · X0, Y · Y0)` in degrees, reduced to [0, 360).

```text
Alignment = {
  gyrus_angle:num?, gyrus_coherence:num?, gyrus_trace:num?, gyrus_sign_score:num?,
  alignment_method:"mid_normal_tensor_v1"|"pial_normal_tensor_v1",
  alignment_status:"ok"|"ambiguous_sign"|"low_coherence"|"unavailable",
  alignment_vertex:int?, alignment_hemisphere:side?,
  alignment_source:("midthickness"|"pial_white_mid"|"pial")?, alignment_warnings:[str]
}
```

| `alignment_status` | Meaning | `gyrus_angle` |
|---|---|---|
| `ok` | The fit passed the three quality rules and `gyrus_sign_score` is at least 0.10. | number |
| `ambiguous_sign` | The fit passed, but `gyrus_sign_score` is below 0.10, so the choice between the two ends of the line is close to arbitrary. `gyrus` mode still applies the angle and adds `Gyrus handle polarity is ambiguous. Review the direction or flip by 180°.` | number |
| `low_coherence` | One of the three quality rules failed. `gyrus_coherence` and `gyrus_trace` are still reported. | null |
| `unavailable` | There is no hemisphere, no native surface or no cortical vertex within 3 mm. | null |

In `gyrus` mode `coil_angle` is `gyrus_angle` for `ok` and `ambiguous_sign`. For the other two statuses it is 0, and the warning `Using the 0° fallback angle. Review handle direction.` is added. The engine never applies a rejected fit. In `manual` mode `coil_angle` is the input angle reduced to [0, 360). A handle with `H · A ≥ 0` adds the warning `The suggested handle points anteriorly. Review face and coil access.` in either status that has an angle. A client should require a direction review for `ambiguous_sign` and for this warning before it presents the angle as settled.

The grid nodes are not fitted. Each node frame is `transport_frame(centre_axes, node_Z)`, the shortest rotation that takes the centre Z to the node Z, applied to the solved centre frame. The polarity is therefore chosen once for the whole grid, and node (0, 0) carries the centre pose unchanged. `local_coil_angle` on a node is `atan2(−Y · X0, Y · Y0)` for the node’s own Y and its own zero-angle frame, in degrees in [0, 360). It differs between nodes because the zero-angle reference depends on Z. On the centre node it equals `coil_angle`.

+Y is only the geometric forward direction, at right angles to the fitted gyrus line. The fit measures cortical surface orientation in a 10 mm patch. It does not compute the induced electric field in V/m, the direction of the induced current or any neural response. Those depend on the coil model, the winding and current direction, the waveform and the individual head, and they need a calibrated electromagnetic model such as SimNIBS 4 and verification by the operator. See [Forward is a geometric direction](brainsight.md#forward-is-a-geometric-direction).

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
  size:[width,height], shape:I, ijk:I, ras:V, affine:A, key:str?, threshold:num?, vmax:num?,
  unit:("z"|"r")?, has_overlay:bool, warnings:[str],
  axial:Plane, coronal:Plane, sagittal:Plane
}
Plane = {path:str, box:[left,top,width,height], axes:[horizontal,vertical,fixed],
         flip_x:bool, labels:[left,right,top,bottom]}
```

Each request publishes three 384×384 PNGs. The optional worker boolean `show_lesion` defaults to true. A translucent magenta fill and crisp contour mark the active mask over anatomy and any functional overlay. The Swift toggle also controls the cortical tint. Hiding it leaves proximity checks and export enabled. With no map, key, unit, threshold and vmax are null. A view-only task key yields anatomy and a warning. Rest slices use the actual projected r image. The overlay uses the scale of the 3D map and its legend: nilearn's two-sided `cold_hot` over ±`vmax`, shown where |value| is above `threshold`, so negative effects appear in blue. It is blended over the anatomy at 72%. Send the `vmax` of the legend. It must be positive and defaults to 10 for z maps and 0.8 for rest r. The stored contrast direction is drawn. Optional landmark dots appear within three slices of the fixed plane. The crosshair marks the nearest voxel to the requested RAS position.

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
          vertex?:int?, surface_vertex?:int?, threshold?:num, size?:int, spacing?:num,
          angle?:num, angle_mode?:"manual"|"gyrus", expected_coil_angle?:num,
          curved?:bool, trajectory?:bool, allow_below_threshold?:bool,
          allow_lesion_proximity?:bool, map_hash?:SHA}
Mark = {name:str, ras:V, verified:true, source:"manual"|"auto"}
Extra = str | {key:str, threshold?:num}
export = {
  folder:str, zip:str, has_bsproj:bool, reconstructions?:[str], warnings:[str],
  summary:{subject:str, targets:int, grids:int, landmarks:int, overlays:int,
           functional_overlays:int, overrides:[str], lesion_overrides:[str]}
}
```

* Send at least one target. Pass the original `key`, `map_hash`, `ras`, `region`, `hemisphere`, `vertex` and `threshold` plus the last validated grid settings. Preserve `load.t1_sha256` at request level. Supplied subject and session must match the normalized study. Hash fields are optional for direct batch creation. Swift should always supply them.
* `point` is a working-grid voxel triple and is mutually exclusive with `ras`. A vertex requires its side. A region alone triggers peak selection. `map` and `coil_angle` are compatibility aliases for `key` and `angle`. Conflicting aliases fail. The engine recomputes all poses and node locations from the selected anatomy and settings. It never accepts axes, a scalp contact or node poses from a client.
* `angle_mode` is `"manual"` or `"gyrus"` and defaults to `"manual"`. Any other value, including null, fails. In `manual` mode `angle` is the twist about Z. In `gyrus` mode the target needs `trajectory:true`. The engine then uses no supplied angle as an input and fits the handle again on the fresh anatomy. `angle` and `coil_angle` may each be omitted, 0 or the resolved `coil_angle` of the reviewed pick. Any other value fails with `For angle_mode 'gyrus', angle must be zero or match the resolved coil_angle.`
* A `gyrus` target should carry the angle that was reviewed, so that a fresh export cannot silently apply a different automatic angle. There are two ways to send it. A nonzero `angle` or `coil_angle` must agree with the fresh fit within 0.00001°, compared around the full turn, or the export fails with the error above. A value of exactly 0 is not compared, because 0 also stands for an angle that was not supplied. `expected_coil_angle` is always compared, also when it is 0, and a mismatch fails with `Stale expected_coil_angle. Review the automatic angle again.` A client can also send the reviewed pick’s `surface_vertex` unchanged. If the freshly located surface vertex differs, the export fails with `Surface vertex changed during export. Re-pick the target.` These comparisons run only in `gyrus` mode, and both fields are optional. The pick’s `map_hash` token covers the surface files and the cortex mask that the alignment reads, so a change in them between pick and export already fails with `Source files changed. Reload.` In the Swift viewer the target is an `ExportTargetPayload`, whose `angle_mode`, `expected_coil_angle` and `surface_vertex` are optional. For a gyrus-aligned trajectory the viewer sends `angle_mode:"gyrus"`, the resolved angle as both `angle` and `expected_coil_angle`, and the reviewed pick’s `surface_vertex`. For a manual target it omits all three, so that request is the same as before this change.
* A threshold override requires explicit `allow_below_threshold:true` on that target. This never bypasses a missing map, invalid geometry or an out-of-bounds grid. The default is false. Failures include the target index and name. Names are ASCII-folded and sanitized with a region fallback and a numeric prefix. `summary.overrides` contains the resulting target names.
* **Lesion proximity export gate:** When an active lesion mask exists and a target or any of its grid nodes lies inside the lesion or within **5.0 mm inclusive**, export fails closed (`Target '<name>' is inside or within 5 mm of the lesion; confirm lesion override before exporting.`) unless that target sets explicit boolean `allow_lesion_proximity:true` (default `false`). `summary.lesion_overrides` (and `plan.json` `summary.lesion_overrides`) records the resulting exported target names that required and received a lesion proximity override.
* Omit landmarks, send `[]`, or supply all four confirmed rows. The engine repeats the geometry, source and verification checks on fresh anatomy. `verified:true` must reflect human review. Any edit requires fresh confirmation.
* `extra_overlays` adds functional maps beyond those the targets use. Each entry is a map key from `load.tasks`, or an object with `key` and an optional display `threshold`. Only task maps with a native volume (`has_volume:true`) and resting-state seeds can become overlays. An unknown or unavailable key fails the export. A repeated key keeps its first entry. A key that a target already uses is skipped, because the target already exports that map. The default cutoffs are z 3.1 and r 0.3. `include_all_overlays:true` exports every available map in catalog order, which is the `load.tasks` order with the task maps first and the resting-state seeds last. Explicit entries can still set their cutoffs in this mode. A resting-state seed that the request does not list and that cannot be loaded is skipped with a warning instead of failing the export. A listed key that cannot be loaded still fails the export. The defaults, an empty list and `false`, export only the target maps. The CLI accepts both fields only inside `--request`.
* Extra maps are written in export order as overlays named `extra_01_<key>`, `extra_02_<key>` and so on, with every character other than letters, digits, `_` and `-` in the key replaced by `_`. The file is `sub-<ID>_` plus that name plus `.nii`. Their `plan.json` `maps` records carry `extra:true`. A map with no voxel at or above its cutoff is saved for review without a live overlay, and a warning names the file. `summary.functional_overlays` counts the live task z and rest r overlays, target maps and extra maps together. `summary.overlays` also counts the atlas and the ROI masks. Older engines omit `functional_overlays`, and the Swift viewer then shows only the total.
* The Swift viewer sends only keys that the loaded study lists, that can become overlays and that no target uses, in `load.tasks` order. With **Export all available overlays** checked it sends `include_all_overlays:true` with an empty `extra_overlays`. It clears the per-map choice whenever another study loads, so a key chosen for one participant never reaches another participant’s request.
* Existing folders and ZIPs are preserved. Timestamped app names of the form `Brainsight_sub-ID_YYYYMMDD_HHMMSS` automatically get a suffix on collision. Use the returned paths. Failures in image writing, native building, hashing or packaging remove the newly created private draft and any partial archive.

The folder and adjacent ZIP contain the T1 and overlays in the same 1 mm scanner RAS+ grid, `atlas.tsv`, `grid.tsv`, `plan.json`, QC images and `READ-ME.txt`. Native builds also include `DRAFT.bsproj` and `Relink.command`. The ZIP contains one enclosing directory. Review the asymmetric phantom in the actual navigator before interpreting any native grid convention.

`export.reconstructions` is an optional top-level list of embedded names. For example, a complete native demo reports `["FreeSurfer Midthickness", "FreeSurfer Pial", "Skin"]`. Show the reported count and names and preserve `warnings`, including omissions and disagreements. An absent field means no summary was supplied. An empty list means no embedded reconstruction. `has_bsproj` identifies the native draft independently of this list.

### Plan and embedded geometry

`plan.json` retains source and working affines, source shape, resampling flag, T1 digest, `sources` keyed by source-relative path, output `images` digests, `maps` with model and projection or sampling provenance, `overlays`, `selection`, `targets`, `grids`, `landmarks` and `warnings`. Each `selection[].map_hash` is a **per-file dictionary**. The opaque pick token is stored as `selection[].source_digest` for bridge exports. Rest records include both source GIFTI hashes, `r`, `z:null`, `unit:"r"` and projection details. Projected correlations are preserved as signed float32. An ROI is the positive threshold mask intersected with the parcel. Custom targets share an all-cortex ROI per map and threshold. An empty ROI adds a warning.

**Lesion provenance.** When a lesion is available, both export modes add `lesion_mask.nii.gz` as a binary ROI in the T1 grid (and embed it as a Paint ROI in native v20 drafts). The plan's `lesion` object records source, relative `mask_path`, source `mask_sha256`, volume, size flags, model, caution flags, warnings, output `file` and `export_sha256`. The output digest also appears in `images`. `selection`, `targets` and every grid's `nodes` include `in_lesion` and `distance_to_lesion_mm`, including nodes of flat marker grids. `grid.tsv` appends `in_lesion` (0 or 1) and `distance_to_lesion_mm` (blank for an empty mask). Subjects without masks retain the prior export layout.

**Pose provenance.** The engine computes every pose again during export and writes that fresh result, not the values that the client reviewed. `selection[]` holds the complete recomputed record of each target. For a trajectory, the `targets[]` entry holds the groups below, and so does the `grids[]` entry when the target has a grid.

| Group | Keys |
|---|---|
| Frame | `axes`, `scalp_ras`, `depth_mm`, `trajectory_method` |
| Contact | `trajectory_version`, `contact_status`, `tilt_deg`, `angle_from_brain_deg`, `min_skin_distance_mm`, `disk_rise_mm`, `contact_warnings` |
| Angle | `angle_mode`, `input_coil_angle` (the manual input, or 0 in `gyrus` mode), `coil_angle` (the exact angle that was applied) |
| Alignment | `gyrus_angle`, `gyrus_coherence`, `gyrus_trace`, `gyrus_sign_score`, `alignment_method`, `alignment_status`, `alignment_source`, `alignment_hemisphere`, `alignment_vertex`, `alignment_warnings` |
| Surface selection | `hemisphere`, `vertex` (the clicked vertex, or null) and `surface_vertex`. They are present when the target has a located surface site, which is every target of an `export` request and every resting-state batch target. A batch target of a task map has none. |

A marker target with a grid records only the angle group, in which `coil_angle` is the legacy grid angle. A single marker records only `angle_mode:"manual"`. Each entry of `grids[].nodes` keeps its own frame and contact group, and node (0, 0) repeats the centre.

The surface files behind the alignment are bound like the map files. Their digests are stored in `selection[].display_hash` for every trajectory target, including a batch target without a pick, and they enter `sources`. The final rehash of all sources must match, or the export fails with `Source files changed. Reload.` During the write the engine compares the recomputed pose with the drafted one. A difference fails with `Stale coil_angle. Review the orientation again.`, `Stale grid axes`, `Stale grid nodes`, `Stale trajectory`, `Stale surface selection` or `Stale surface inputs`. The combined per-target warnings (including condensed off-centre disk-rise warnings, plus alignment warnings when `angle_mode` is `"gyrus"`) are copied to the top-level `warnings` with the prefix `Target N (name): `, and from there to `READ-ME.txt` and `export.warnings`, while individual per-node `contact_warnings` and per-pose `alignment_warnings` remain preserved in `selection[]`, `targets[]` and `grids[]`.

`plan.json` stores detailed records in `reconstructions`. The validated vertex, normal and face arrays go directly to the native writer. Only the metadata below is needed in the manifest. `images` contains hashes of `.nii` files only. The relinker handles the anatomical image and non-ROI volume overlays. It compares each with its hash in `images` and refuses to link when one is changed, missing or has no hash. The bundle has no separate checksum file. Paint segmentations and embedded meshes have no external file bookmarks.

```text
Reconstruction = {
  name:str, kind:"cortex_midthickness"|"cortex_pial"|"skin", should_blend:bool,
  frame:"scanner_ras", vertex_count:int, face_count:int, hemispheres:{side:Ranges},
  bounds_ras_mm:[V,V], sources:{path:SHA}, geometry_sha256:SHA, rrmesh_sha256:SHA
}
Ranges = {vertex_range:[start,stop], face_range:[start,stop],
          method:"midthickness"|"pial_white_average"|"pial"}
```

For bilateral cortex the half-open ranges concatenate L then R. Right face indices are offset by the left vertex count. Midthickness uses the native midthickness mesh or matched pial/white midpoints. Pial uses the outer cortical mesh. An estimated inward offset or a display-only hemisphere cannot substitute for measured geometry. Skin comes from the full-head T1 and mask and has an empty `hemispheres` dictionary. It is the detector version 1.1 mesh described in [Skin, landmarks and review](#skin-landmarks-and-review), with the same vertices, faces and normals as the viewer’s `skin.bin`. The synthetic phantom built with `--embedded` adds one record (`should_blend:true` in `plan.json`) with `kind:"phantom"`. The reader accepts that kind only for the synthetic `TESTONLY` subject.

Native Core Data v20 drafts write keyed archives using `RRTransform` v2, `RRMesh` v5 (with `NSMutableData` buffers), `RRStructuredGrid` v4 (in `ZDATASET.ZSTRUCTUREDGRID`), `RRLookupTable` v3, `RRBox` v1, and `RRPoint` v1. `geometry_sha256` binds the counts, scanner-space coordinates, unit normals and triangle connectivity, independently of bookmark paths and archive encoding. It hashes the vertex and face counts as two little-endian uint64 values, then the coordinates and unit normals as little-endian float32 with magnitudes below 1e-12 written as zero, then the faces as little-endian int64. `rrmesh_sha256` is the SHA-256 of the stored `RRMesh` v5 buffers in order, exactly as they are embedded in the project, so it changes with any stored bit. The reader decodes the mesh back into scanner space and checks it and both digests against the manifest without the source derivatives.

The writer persists each mesh as a Core Data v20 `Isosurface` (`ZTYPE=2`, `dataSet=nil`, `ZDATASET=NULL`) with v20’s required non-optional `ZBOX1` (`RRBox` v1), `ZTHRESHOLDMIN1=0`, `ZTHRESHOLDMAX1=0`, and embedded `RRMesh` v5 geometry (using `NSMutableData` buffers). This selects the generic **Surface** window without a marching-cubes recompute button. The mesh stores geometry, with no functional values baked into vertex colours. Unlike Core Data v21, `Reconstruction.shouldBlend` is transient in Core Data v20 (there is no `ZSHOULDBLEND` column in SQLite), so a native v20 draft cannot pre-enable **Blend in overlays** on `Isosurface` reconstructions in the database. `plan.json` still records `should_blend` (`true` for **FreeSurfer Midthickness** and **FreeSurfer Pial**, `false` for **Skin**) as the intended review setting. Verify whether and how Brainsight 2.5 supports overlay blending on imported `Isosurface` meshes on the target navigator, and always review 2D MPR slices and paint ROIs alongside 3D views. Each reconstruction has its own views for review in **Targets** and **Session Perform**. The draft contains no recorded sessions or samples.

The Skin row has `ZNAME` `Skin`. Historical static inspection of a Brainsight 2.6b1 binary shows that `mainSkinReconstruction` prefers an `Isosurface` whose name contains “skin”, then type 0, then a name containing “scalp”, then an anatomical fallback, and takes the earliest-created object in each group. Confirm on the target Brainsight 2.5 navigator that the embedded `Skin` is selected automatically without operator action so Rogue Research’s default Skin is not needed. Sessions use the selected mesh for surface refinement and snapping, and the **Distance to Skin** validation reading measures against it. Landmarks are stored as crosshair positions, and neither the four-point landmark fit nor the **Closest Landmark** reading uses a Skin. Do not add a second skin to the project, because Brainsight may keep the earlier mesh selected. Changing only the stored type to 0 would also leave out state that a native type 0 reconstruction needs. Confirm the selected Skin on the navigator.

Where Brainsight 2.5 supports **Blend in overlays** on imported `Isosurface` meshes, enable the desired volume in **Inspector → Overlays** (and always review the 2D MPR slices and paint ROIs alongside 3D views). Prefer Midthickness for live task z overlays, and use it for projected resting FC r overlays, which are designed for it. Midthickness samples inside the cortical ribbon and reduces cerebrospinal fluid partial-volume dilution at the pial boundary. The projected rest volume is zero outside labelled cortical voxels, and Pial vertices sit on the boundary between grey matter and cerebrospinal fluid, so an r map can drop to zero at the target vertices on Pial. Pial retains the full gyral and sulcal contours for anatomy. The navigator samples volume data, while the viewer can show a native surface GLM, a coverage-normalized ribbon sample or the selected FC vertex. Keep surface and volume values and threshold warnings distinct.

The anatomical `DataSetProperty` sets `transparentBelowMin=1` and `transparentAboveMax=1`, and its display window spans the full T1 intensity range from minimum to maximum. With both flags set, blended FreeSurfer surfaces show the uniform `CORTEX_COLOUR` underneath the functional overlays. No voxel lies outside the full window, so the 2D MPR slices look identical to Brainsight’s default display. Only the first functional map starts visible. Extra maps start unchecked in **Inspector → Overlays**. Every functional overlay, extra or not, is linked to all 2D MPR views and to the 3D views of both FreeSurfer surfaces. Turning one on therefore updates the 2D MPR slices live (and, where Brainsight 2.5 supports **Blend in overlays** on imported `Isosurface` meshes, the single **FreeSurfer Midthickness** and **FreeSurfer Pial** meshes). The writer never adds a mesh for a map. If no target map has a live overlay, the first extra map starts visible instead and a warning says so. Paint ROIs start hidden in **Targets** and **Session Perform** and can be turned on as needed.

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

Every image’s `WorldTransform` row in Core Data v20 uses `NIfTI:Scanner` (`ZTYPE=1`, with no persistent `ZSOURCE` column because `source` is transient in v20, unlike v21’s `(ZSOURCE=1, ZTYPE=1)` `NIfTI:S:Scanner`), and stores `world` as its matrix. The writer selects this type for images whose sform code is 1 (scanner), which includes every NIfTI the engine exports.

Each target and grid has an `annotation_type` of `marker` (default) or `trajectory`. Trajectory targets store `axes`, `scalp_ras`, `depth_mm` and `trajectory_method`, together with the contact, angle and alignment groups listed under [Plan and embedded geometry](#plan-and-embedded-geometry). Grids store `curved`. A curved grid or a trajectory grid also stores a complete `nodes` array with signed `i`, `j`, `ras` and the same pose fields as the target. Marker nodes use their axes for grid geometry.

The v20 store uses annotation type and trajectory shape (0, 0) for markers and (1, 2) for trajectories. Children inherit the grid annotation. With `M` built from axis columns and RAS translation, the internal trajectory pose is `to_internal @ M`. A point marker stores only the transformed translation. The node position stays a flat translation `F` and its adjustment is `inv(parent) @ to_internal @ M_node @ inv(F)`. Global curvature and node twist are zero. Brainsight composes a node’s pose in `-[BSGridNode realPosition]` as `parent @ adjustment @ flat @ Rz(nodeTwist)`, where `flat` is `F` and `Rz(nodeTwist)` rotates about the node’s Z axis. This composition order was confirmed by historical static inspection of a Brainsight 2.6b1 binary; the `TargetNode`, `Grid` and `Trajectory` Core Data entity hashes are identical between Core Data v20 and v21, and live verification on the target Brainsight 2.5 navigator is still required before stimulation. With zero node twist the last factor is the identity, so the composed pose equals `to_internal @ M_node`. The reader verifies the reconstructed pose of every node.

`grid.tsv` row order follows pick. `column` and `row` are signed offsets. `brainsight_node` uses one-based `(column+radius+1,row+radius+1)`. The native draft names each grid node the same way, with explicit one-based numbers such as `GRID_02_Task (1,1)`. Editing a grid’s size in Brainsight regenerates its nodes with Brainsight’s own zero-based names, which then no longer match `grid.tsv`. Coordinates are rounded to four decimals in mm. `unit` and `value` carry the node statistic. The z column stays blank for r. Compare `in_functional_ROI` with `volume_in_ROI` and `volume_value` to distinguish a surface readout from the projected image. `grid.tsv` has rows only for grids. The pose of a single trajectory target is recorded in `plan.json` alone.

A bundle with any curved grid or trajectory appends the extended columns below to every row, in this order, after the 14 base columns. The base columns keep their names and order, so a reader of the earlier format still finds them. Unknown and inapplicable values are blank.

| Extended columns, in order | Scope | Content |
|---|---|---|
| `scalp_R_mm`, `scalp_A_mm`, `scalp_S_mm` | node | The scalp contact of the node in scanner RAS+ mm. Blank without an accepted contact. |
| `depth_mm` | node | The distance from the node to its contact along Z, or the estimated depth of a fallback. |
| `traj_Zx`, `traj_Zy`, `traj_Zz` | node | The outward axis Z of the node. Blank on a marker grid. |
| `envelope_residual_mm` | node | The signed distance of a curved-grid node from the cortical envelope level of the centre. Blank on a flat grid. |
| `angle_mode`, `coil_angle`, `input_coil_angle` | grid | The mode, the angle applied at the centre and the angle that was supplied. |
| `gyrus_angle`, `gyrus_coherence`, `gyrus_trace`, `gyrus_sign_score`, `alignment_method`, `alignment_status`, `alignment_vertex`, `alignment_hemisphere`, `alignment_source` | grid | The gyrus fit at the centre. Blank on a marker grid. |
| `local_coil_angle` | node | The twist of the node relative to its own zero-angle frame. On the centre node it equals `coil_angle`. |
| `trajectory_version`, `contact_status`, `angle_from_brain_deg`, `tilt_deg`, `min_skin_distance_mm`, `disk_rise_mm` | node | The contact record of the node. `tilt_deg`, `min_skin_distance_mm` and `disk_rise_mm` are blank for a fallback. |
| `traj_Yx`, `traj_Yy`, `traj_Yz` | node | The forward axis +Y of the node. The handle direction is its negative. Blank on a marker grid. |

Columns with grid scope hold the value of the grid centre, repeated on every row of that grid. The eight columns from `scalp_R_mm` to `envelope_residual_mm` are written with ten significant digits. The later columns keep the full precision of the engine’s numbers.

### Brainsight storage and SimNIBS

The Brainsight runtime behaviour in this section comes from historical static inspection of a Brainsight 2.6b1 app and its coil mesh, `TMSCoil.vtk`. The `TargetNode`, `Grid` and `Trajectory` Core Data entity hashes are identical between Core Data v20 and v21, but this behaviour was not exercised in a live Brainsight 2.5 session and must be verified on the target Brainsight 2.5 navigator before stimulation.

**Stored pose.** The table lists where the v20 store keeps each part of a pose.

| Object | Field | Content |
|---|---|---|
| Trajectory target | `ZPOSITION` | `to_internal @ M`. The columns of M are X, Y and Z and its translation is the cortical target `ras`. Brainsight’s `-[BSTarget realPosition]` returns this matrix unchanged. |
| Grid | `ZPOSITION` | `to_internal @ M` for the centre pose. `ZCURVATURE` and `ZNODETWIST` are 0. |
| Grid node | `ZPOSITION` | The flat offset F of the node, a pure translation. |
| Grid node | `ZTRANSFORM` | The adjustment `inv(parent) @ to_internal @ M_node @ inv(F)`. It carries the position of the node on a curved grid and its full rotation. |

The translation is the cortical target, never the scalp contact. `scalp_ras`, `depth_mm` and every contact and alignment value are recorded only in `plan.json` and `grid.tsv`. Brainsight’s coil frame has its wings along ±X, its handle along −Y and +Z pointing out of the head, with the origin at the centre of the contact face. `axes` uses the same frame, so +Y is forward and −Y is the handle.

**Contact check in the reader.** `_check_contact` in `brainsight_v20.py` validates the contact of every target, grid centre and grid node whenever the module loads `plan.json`. That happens in `build`, before a native project is written, and in `validate`, when a draft is read back.

* A marker must have no `scalp_ras`, no `depth_mm` and no trajectory method other than `unoriented_marker`.
* `trajectory_method` must be `scalp_normal`, `brain_normal` or absent. A `scalp_normal` pose needs a `scalp_ras`, and a `brain_normal` pose must have none. A depth, when present, must be positive.
* The contact must lie outward along the axis: `(scalp_ras − ras) · Z > 0`.
* For `trajectory_version:"skin_ray_v2"` the contact must close exactly along the exported axis. `depth_mm` must be present and positive, and `‖scalp_ras − ras − depth_mm × Z‖ ≤ 1e-4` mm. A contact at the right distance but off the axis fails, and so does a changed depth on the right line. The error is `Inconsistent scalp contact for <name>`.
* A plan without `trajectory_version` was written by an earlier engine with the blended axis. For it only the distance is compared: `‖scalp_ras − ras‖` must equal `depth_mm` within 1e-4 mm when a depth is given.

The writer keeps everything else as before: the translation at the cortical target, the axis columns, the native shape codes, the parent transform, the node adjustment and a node twist of zero.

**Node poses can be overwritten in Brainsight.** Brainsight composes a node pose without any constraint, so `ZTRANSFORM` can hold any rotation. It regenerates the `ZTRANSFORM` of every node from its own spherical formula when the user changes the grid’s size, spacing or curvature or moves the whole grid. With zero curvature the regenerated grid is flat with parallel nodes. Moving one node rewrites only that node, and loading a project changes none. **Snap to** always moves the target onto the snap surface and replaces Z by that surface’s normal at the new point, interpolated from the vertex normals of the triangle there. For a grid it also curves the grid onto the snap surface, which regenerates every node `ZTRANSFORM`. With an orientation surface that differs from the snap surface, it then replaces Z once more, for the target or for every node, by Brainsight’s own blend of the line from the target to one vertex of that surface and that vertex’s normal. In each step it keeps the twist as an Euler angle instead of transporting the handle. Each of these actions discards the exported pose.

**SimNIBS.** Historical static inspection of Brainsight 2.6b1 shows that it exports the pose of a target to SimNIBS as

```text
matsimnibs = W · [X Y Z | S] · diag(−1, 1, −1, 1)
```

* `[X Y Z | S]` is the stored pose with its translation replaced by S. S is the outermost crossing of the line `p + t Z` with the projection surface within 300 mm of the target. Brainsight adds no offset along Z and its script sets no `distance`, so the coil centre is exactly at S.
* W is the world transform of the anatomical image. It maps internal coordinates to the scanner coordinates of the T1. Brainsight takes W only from a `WorldTransform` whose type is not 0. In Core Data v20, the writer sets `ZTYPE = 1` (`NIfTI:Scanner`; `source` is transient with no `ZSOURCE` column) only for an image with sform code 1 (scanner). The engine requires a scanner sform on the source T1 and writes sform code 1 on every exported NIfTI, so its drafts meet this requirement. Without a scanner sform the SimNIBS run would stop with error 0x416 before a script is written.
* The right-hand factor relabels the axes to the SimNIBS coil frame: x = −X, y = +Y and z = −Z. The handle stays along −y, and z points into the head, as the [SimNIBS position documentation](https://simnibs.github.io/simnibs/build/html/documentation/sim_struct/position.html) requires. The relabelling is a half turn about Y, so the frame stays right-handed. Brainsight writes the 16 values with six decimals.
* A target whose line misses the surface stops the whole run with error 0x40d.

`W @ to_internal` is the identity, so the same matrix follows directly from a `plan.json` pose in scanner RAS+.

```python
import numpy as np

X, Y, Z = np.asarray(target["axes"])
matsimnibs = np.eye(4)
matsimnibs[:3, :3] = np.column_stack([-X, Y, -Z])
matsimnibs[:3, 3] = target["scalp_ras"]
```

This equals Brainsight’s export only when S is the recorded contact. That is the case for `contact_status:"ok"`, where the ray crosses the embedded Skin exactly once, provided the embedded `Skin` is the projection surface. It is not the case for a `brain_normal` fallback, whose `scalp_ras` is null. SimNIBS uses the world coordinates of the T1 that its head model was built from, as [Coordinates in SimNIBS](https://simnibs.github.io/simnibs/build/html/documentation/coordinates.html) explains, so that head model must share the scanner coordinates of the exported T1. The engine writes no SimNIBS file and runs no simulation, and no SimNIBS run was made from a draft. The pose also carries no coil model, current direction or `didt`, so it fixes neither the sign nor the strength of the induced field.

## Synthetic data and companion CLIs

`demo` writes `sub-DEMO/ses-01` within the destination's derivatives hierarchy. It includes full-head T1 anatomy, a mask, aparc, bilateral surfaces, two task maps with run images, and one rest FC pair with a seed mask. Use a new temporary destination. Ground truth is returned only for testing.

```text
demo = {subject:"DEMO", derivatives_root:str, maps:[str], surfaces:{L:str,R:str},
        landmark_truth:{name:V}, canal_truth:{L:V,R:V}}
```

Run these scripts from `viewer/` using `.venv/bin/python`.

* `engine/brainsight_pack.py ID --derivatives PATH --out NEW.tmsdata [--anat-session ses-XX]` copies the selected inputs into a private directory outside Git. It follows file symlinks under their logical names, verifies hashes and publishes by rename. The result has `subject`, `out`, `manifest`, `file_count` and `total_bytes`. `MANIFEST.json` records the copied relative paths, byte counts, hashes and selected models.
* `engine/brainsight_plan.py ID [--derivatives PATH] [--anat-session ses-XX] [--list] [--map KEY] [--region PARCEL …] [--overlay KEY …] [--all-overlays] [--threshold T] [--size N] [--spacing MM] [--trajectory] [--curved] [--angle DEG] [--angle-mode manual/gyrus or --align-gyrus] [--allow-lesion-proximity] [--reuse-landmarks PLAN] [--out DIR] [--images-only]` is the batch or Tk planner. Repeat `--region` to batch peaks and provide `--out`. Repeat `--overlay` to add each extra functional map, or use `--all-overlays` to add every available one. Both behave like `extra_overlays` and `include_all_overlays` in an export request and require `--region`. Pass `--allow-lesion-proximity` (with `--region`) to confirm exporting batch targets inside or within 5 mm of an active lesion mask. Without the geometry options a batch target is a flat marker grid. `--trajectory` drafts a trajectory for each batch target and node, `--curved` bends the grids along the cortical envelope and `--angle DEG` sets a manual angle. `--angle-mode gyrus`, or its shorthand `--align-gyrus`, applies the [gyrus handle alignment](#gyrus-handle-alignment) and turns trajectories on by itself. It fails together with a nonzero `--angle`, and the two spellings cannot be combined. A batch peak of a task map has no surface vertex, so the fit starts from the vertex of the alignment surface nearest to the peak. A batch peak of a resting-state seed is itself a surface vertex, and the fit starts there. All of these geometry options require `--region`. Read the contact and alignment warnings of a batch draft in `plan.json` or `READ-ME.txt`, because a batch run shows no preview. Without regions it opens Tk. `--list` prints the map keys that can become overlays, then the parcels. The default key is `production/sprod_gt_evsem`. The default root is `BRAINSIGHT_DERIVATIVES` or the sibling `fmri/derivatives`. `engine/Brainsight.command` launches this planner.
* `engine/brainsight_phantom.py NEW_FOLDER [--images-only | --embedded]` creates an asymmetric image-geometry check with two 3×3 grids (18 nodes), a left sphere, a right cube and four landmarks. The tilted lateral grid lies outside the opening slices. `--images-only` skips the native draft. `--embedded` builds the native draft with one synthetic surface, `TEST Asymmetric surface` (`should_blend:true` in `plan.json`). It is a tapered ellipsoid whose narrow end meets the left sphere (z = 5) and whose wider end meets the right cube (z = 8), and `CHECK-FIRST.txt` then adds surface checks. The two options cannot be combined. Use the separate `demo` study for embedded cortical and Skin checks.
* `engine/brainsight_audit.py FOLDER` checks the original image or native bundle and matching ZIP (including any aligned lesion mask), runs `Relink.command` in a temporary extraction for native drafts, verifies bookmark resolution and compares all database contents except the bookmarks. The alternative `--capture PNG` checks two opening slices of a synthetic capture only.

## Verification

Run these checks from `viewer/`. The Swift integration check compares the demo’s native and images-only exports when native creation is available.

```sh
PYTHONPATH=engine .venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=engine .venv/bin/python tests/benchmark_worker.py --dense --samples 30
./app/Checks/run.sh --integration
```

The benchmark uses synthetic 163,842-vertex hemispheres and times complete requests, including JSON, IPC and PNG writes. The tests compile the Swift contract fixture against the actual app models when Swift is available.

Local verification covers `brainsight_v20.py` store read-back, the installed `BSProjectDocument20.mom` schema (73 entities, `com.rogue-research.xcdatamodel-version == 20`, `NSStoreModelVersionIdentifiers == ["BSProjectDocument20"]`) and entity counts via `tests/check_brainsight_model.swift`, and transfer via `Relink.command` and `brainsight_audit.py`. Follow the [offline and navigator checks](brainsight.md) for both synthetic studies. The [scalp contact solver](#scalp-contact-solver) and the [gyrus handle alignment](#gyrus-handle-alignment) are covered by unit tests on synthetic geometry and on the demo study, and their thresholds come from an offline benchmark on seven pilot participants. No pose was compared with a measured coil position, with an electromagnetic model or with a physiological response. Live opening, overlay blending on imported `Isosurface` meshes, Session Perform, save/reopen and physical tracker registration in Brainsight 2.5 remain unverified and must be validated independently before stimulation.
