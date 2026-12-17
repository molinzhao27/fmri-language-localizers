# Brainsight 2.3.12 research drafts

Use the analysis Mac to build a folder and a matching ZIP for each participant. Transfer the ZIP on an approved system and extract it on the navigator. The ZIP is unencrypted. Keep the project and the linked NIfTI files together. Open **a working copy** with Brainsight **2.3.12** on the navigator. Do not double-click the only copy on a Mac with 2.6 installed. [Rogue Research's compatibility note](https://www.rogue-research.com/2019/) says a newer version can convert a 2.3 project irreversibly.

**Experimental file writer.** This tool builds a version 17 Core Data store from the local Brainsight template. The implementation infers the project representation from files on this Mac. It has no vendor certification. A successful write, matching hashes and a database round trip cannot establish correct display, accurate physical registration or field delivery. Do not use these files for navigation until the lab has independently validated the workflow on its system. This is an offline research tool for study design. It creates no stimulation session or device commands.

## First check the format

1. Start with the **synthetic test** folder. Copy the whole folder, check the hashes and retain an untouched master. In Terminal inside a fresh copy, run `shasum -a 256 -c SHA256SUMS` before opening the project. A subsequent save may change the project hash.
2. On a Mac with Swift command-line tools, run the included `Relink.command` in the extracted folder. It checks hashes and writes a separate `LOCAL-DRAFT.bsproj` with local image links. Use File → Open Project in 2.3.12 to open this copy. Without Swift, open a working copy of `DRAFT.bsproj` directly. If prompted to locate images, choose the exact filenames from this folder. Never point a draft at another scan, even of the same participant.
3. Follow `CHECK-FIRST.txt`. Inspect the two differently shaped objects, overlays, ROI, four landmarks and all nine grid points with the NIfTI scanner coordinate system selected. Check each point in all three planes. The sphere should be on the participant's left and the cube on the right, regardless of display convention. Verify the numbers against the file. Save a copy, close and reopen it. A blank view, wrong side, swapped axes, wrong point type, conversion prompt, incorrect node spacing or missing content is a failed test. Stop and use the source images for investigation.
4. For a real dataset, compare a manually created reference project in the same software with the generated draft. Verify the image origin, orientation, landmarks, overlays, masks and points at widely separated locations. Record the software build and discrepancies. Revalidate after any change to the writer, input convention, templates or Brainsight version. A file test does not test the tracker or head registration.

On the analysis Mac, 2.3.12 displayed the synthetic markers on the sphere and cube, the tilted grid over the satellite dots and a LeftSphere ROI volume of 515 mm³. The overlay and landmark panels opened. Overlays start hidden. Enable them one at a time. **Go To crashed in the OpenGL rendering path on this Mac.** Check the opening slices first and treat any crash as a failed workflow validation. The actual navigator, physical registration and accuracy remain untested.

## Choose regions on this Mac

Double-click **viewer/engine/Brainsight.command** in Finder and enter the participant code, for example `SUB01`. Alternatively run the following from `viewer/`.

```sh
cd viewer
engine/Brainsight.command SUB01
```

- Choose a contrast and left or right FreeSurfer parcel. The initial view uses sentence production versus picture judgment. Pictures occur in both conditions. Difficulty, decision, response and other differences can remain. Review contrasts suited to the actual hypothesis and check the participant's task logs and report.
- **Find cluster** goes to the highest interpolated z in the largest contiguous area meeting the display threshold within that parcel. **Next** cycles through other clusters by size. The parcel edge is cyan. Gold shows the parcel above threshold and orange shows other suprathreshold voxels. Click to move the crosshairs and scroll to change slices. In the axial and coronal views the participant's left is at left. The zoom menu enlarges around the crosshairs.
- Read the pooled z and per-run values. Review the visit and run identifiers in `plan.json`. Run values are descriptive because the location was selected on the pooled map. A peak can represent visual input, effort or movement. The pilot data involve covert speech and the project's shuffle checks show excess positives. The z threshold of 3.1 is for display only.
- **Add at crosshairs** records a point within the selected functional ROI. Change contrasts and parcels to add further candidates. Width 1 gives a marker alone. Widths 3 and 5 add square grids. Inspect the count of points inside the ROI. **Remove selected** removes the highlighted entry.
- To record MRI landmarks, select **Anatomy only**, identify a point on the individual skin surface in the three planes and click **Record**. Use **Show** to review a recorded point. Place the complete set or leave all four for the navigator. **Build research draft** writes under `derivatives/brainsight/sub-<ID>/<timestamp>/`. It does not open the project or change the navigator.
- **Protect the folder like the raw MRI.** The T1 contains identifiable facial anatomy. Native file references can contain local paths. Keep all drafts on approved systems outside version control. No upload is needed.

## What is automated

The input is the full-head fMRIPrep preprocessed T1, its corresponding brain mask and `desc-aparcaseg_dseg`, and the pipeline's pooled native-space volume z maps. Only axis-aligned 1 mm RAS+ T1 images with a scanner sform are accepted. The tool rejects ambiguous anatomy, template coordinates, conflicting qform and sform, nonfinite data and inconsistent labels. A coarse check requires over 80% of nonzero map voxels inside the T1 brain mask and nonzero values over 65% of cortex. These are engineering checks for gross mismatches. They cannot rule out local distortion, small registration errors or a wrong subject with similar anatomy. Confirm the source GLM used exactly this reference T1. Some Nilearn maps lack units. For firstlevel outputs only, the tool interprets these transforms in millimetres, as in the pipeline.

- Maps are interpolated linearly onto the native T1 grid. This does not add spatial resolution. The atlas uses the participant's native Desikan–Killiany parcellation with compact indices listed in `atlas.tsv`. No MNI registration is inferred. No surface-RAS or template coordinates are substituted.
- A binary ROI contains **all** parts of one parcel above the selected positive threshold. The marker is one candidate inside that mask. The review PNGs show its location. Inspect coverage, dropout and alignment with anatomy, particularly near lesions and in inferior temporal cortex.
- The legacy Tk planner uses flat grids centered on the selected voxel and oriented using the local gradient of a brain mask blurred at 9 mm sigma. The axes describe the grid plane only. They are not estimates of a coil pose, field direction or cortical accessibility. A [published language mapping study](https://onlinelibrary.wiley.com/doi/10.1002/hbm.70340) used 1 cm spacing. The default 3 × 3 footprint is a configurable preview choice. It does not imply nine independent stimulation sites or 10 mm targeting precision.
- The [viewer engine](engine_contract.md#geometry-and-orientation) also supports curved grids and automatic trajectories. Each node has an independent pose. Check the target and scalp contact separately, including the direction of the handle along −Y. A `brain_normal` fallback has no measured scalp contact. These research drafts require independent verification of coil pose, twist and accessibility in Brainsight 2.3.12 before stimulation.
- `grid.tsv` gives intended scanner coordinates and interpolated z at each exact node. The label and membership flag use the nearest T1 voxel. Grid PNGs show that nearest voxel and its z. Out-of-ROI nodes remain visible for review. Do not treat them as approved targets. Review adjacent gyri, depth, sulci and field spread with the study team.
- `plan.json` records source hashes, transforms, thresholds, candidates, run values, landmarks and output image hashes. The project writer checks stored coordinates and ROI voxels against this plan. The plan and MRI files remain usable if the native format fails. In 2.3.12 load the T1 as anatomical and the matching maps and binary masks as overlays using header registration, then verify visually. See the bundled **Brainsight TMS v2.3** manual, chapters 6, 8, 11–13.

## Landmarks and the causal question

Rogue Research recommends the nasal bridge, nose tip and the **notch just above each tragus**. Earplugs can deform the tragus itself. See [Selecting Anatomical Landmarks](https://www.rogue-research.com/wp-content/uploads/Brainsight-NIBS-2.5.11.pdf#page=125) and chapter 11 of the supplied 2.3 manual. A reproducible point on both the MRI and the participant matters more than a plausible automatic estimate. If the scan cuts off a landmark or the anatomy is ambiguous, resolve it with the trained operator. Never invent missing coordinates.

The tool can reuse image landmarks only when the subject and T1 hash match. The operator must register and verify the actual participant every visit, check independent locations near the regions of interest and recheck after movement. Registration error can be substantial even with neuronavigation, as shown by [Matilainen et al.](https://pubmed.ncbi.nlm.nih.gov/38479018/). The software does not validate the stimulation field. The lab remains responsible for study approval, participant screening, calibration, protocol and safety.

For a causal claim, define the speech outcome and comparison task in advance, include appropriate control conditions for sensory and nonspecific effects, and test reproducibility on independent data. See the discussion of [control conditions in TMS](https://doi.org/10.1038/s41596-025-01182-4). An fMRI peak alone cannot establish that a location is necessary for speech.

## Rebuild and test

The analysis Mac has a local environment in `viewer/.venv` (via `scripts/setup_venv.sh`). Elsewhere, use Python 3.12+ with Tk, Swift command-line tools on macOS and the locally installed vendor template `/Library/Application Support/Rogue Research/Brainsight/ProjectTemplates/MNIICBM152-v17.bsproj`. For image export alone use `--images-only`. No Brainsight install is needed for that path.

Run from `viewer/`:

```sh
cd viewer
./scripts/setup_venv.sh
engine/Brainsight.command SUB01 --list
engine/Brainsight.command SUB01 --map production/sprod_gt_evsem --region L-precentral \
  --region L-superiortemporal --size 3 --spacing 10 --out ../derivatives/brainsight/new-draft
.venv/bin/python engine/brainsight_phantom.py ../derivatives/brainsight/new-test
PYTHONPATH=engine .venv/bin/python -m unittest discover -s tests -v
```

Batch mode uses the peak within the largest six-connected component for each requested parcel. These are mechanical examples for review. Add `--reuse-landmarks path/to/plan.json` to reuse a reviewed set. Use `--anat-session ses-01` only when it really is the reference. Supply `--derivatives /path/to/derivatives` to change the data root.

For an independent read-only schema and entity count check, run `swift tests/check_brainsight_model.swift "/path/to/Brainsight.app" /path/to/draft` with the 2.3.12 application. Current macOS may warn about legacy value transformers. Open only trusted project files.

## Recheck a capture or rehearse transfer without desktop access

Run these commands from `viewer/`. The first reads a saved screenshot of the **synthetic test only**. The other two check trusted local exports on the analysis Mac. Each prints its measurements as JSON and returns a nonzero exit status on failure.

```sh
cd viewer
.venv/bin/python engine/brainsight_audit.py ../derivatives/brainsight/geometry-test \
  --capture ../derivatives/brainsight/geometry-opening.png
.venv/bin/python engine/brainsight_audit.py ../derivatives/brainsight/geometry-test
.venv/bin/python engine/brainsight_audit.py ../derivatives/brainsight/sub-SUB01/example-draft
```

**Capture check.** The reference PNG is the original Brainsight 2.3.12 Targets view of a test build with the same plan and image hashes as the packaged test. It predates the relinking rehearsal. The checker locates the two upper coronal and transverse silhouettes in the six-panel layout. It estimates their centers and scales from the outlines and calculates the expected sites from the bright regions in the synthetic MRI. It then matches the colored dots one-to-one and checks the opening crosshairs. It uses no exported point coordinates. The local maximum dot discrepancies were 0.053 pixels coronal and 0.545 pixels transverse. The 2-pixel cutoff is a display regression check chosen for this capture. The sphere marker and center grid node share one visible location.

Keep the opening slices, radiological orientation, default zoom, colors and 3 × 2 layout. Use the original full-resolution PNG. A different display scale, layout or color profile can prevent measurement. Review such results manually. A match only covers 10 visible positions in two slices. It cannot verify other slices, landmark placement, a saved copy or any physical targeting accuracy.

**Transfer check.** Keep the original folder beside its matching ZIP. The checker validates the master, compares the archive against its manifest and the included helper against the local source, then runs that helper on a temporary extracted copy. It compares all SQLite tables except the bookmark field and asks macOS Foundation to resolve each bookmark to the new file while the original is still available. The temporary copy is discarded. A local pass leaves cross-computer loading, saving and reopening in 2.3.12 to be checked on the navigator. If the navigator cannot resolve a link, stop and verify the image and project against the untouched master before proceeding.
