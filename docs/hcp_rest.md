# Resting fMRI on the Prisma

## Reference for a new acquisition

Use the [HCP Lifespan Prisma distribution](https://www.humanconnectome.org/study/hcp-lifespan-aging/project-protocol/imaging-protocols-hcp-aging) linked by the [HCP protocol catalog](https://www.humanconnectome.org/hcp-protocols). This is the adult Lifespan acquisition. The [original Young Adult acquisition](https://www.humanconnectome.org/hcp-protocols-ya-3t-imaging) uses different hardware, phase encoding and timing. Keep those protocols distinct.

The public [Prisma package dated 2022-01-26](https://www.humanconnectome.org/storage/app/media/protocols/HCP_VE11C_Prisma_2022.01.26.zip) includes a README and two scanner exports. The full 2021-06-25 export lists the adult rest series on pages 15–18 and 52–55. Have the MR physicist verify scanner software, coil, sequence version, licensing and local approvals before import. The package targets VE11C and a 32-channel head coil. A scanner family match alone is insufficient.

| Item | Adult Lifespan reference |
|---|---|
| Sessions | Two sessions, AP then PA in each, four runs total |
| Rest | Eyes open, fixation, 488 frames per run, 6 min 30.4 s of samples, console time about 6 min 40 s |
| Sampling | TR 800 ms, TE 37 ms, flip 52°, multiband 8 |
| Coverage | 2 mm isotropic, 72 slices, 208 × 208 mm, 104 × 104 matrix |
| Phase direction | 100% phase FOV, 100% phase resolution, no partial Fourier or in-plane acceleration |
| Readout | Echo spacing about 0.58 ms, bandwidth 2,290 Hz/pixel, expected effective readout about 60 ms for 104 phase samples |
| Field maps | Matched AP and PA spin-echo EPI pair for each rest session |

See [Harms et al.](https://doi.org/10.1016/j.neuroimage.2018.09.060) for the design. Four runs yield 26 min 1.6 s of sampled data before censoring. Two separate days improve the test of stability across days. Separate days are a study design choice.

## Verify a pilot export before the next study visit

1. Use the reference series and its matching field maps together. Check image orientation and polarity in reconstructed images and converted BIDS metadata. The export uses the sequence polarity inversion for PA. Console names and an AP label in the routine settings alone can mislead.
2. Verify the NIfTI matrix, voxel spacing, frame count and BIDS sidecars against the table. Inspect effective echo spacing and total readout from the actual export. Do not overwrite metadata to make an acquisition match. Check field map links, shim, coverage, registration and dropout, especially in temporal cortex. Review motion, physiology recordings, alertness, fixation and retained duration.
3. Record the acquisition version and keep the old long-TE runs in a separate stratum. Estimate AP/PA agreement within each session and independent agreement between sessions. Preserve single-run summaries. A comparison of the first two runs only cannot establish cross-session stability.
4. The native-surface connectivity branch here uses fMRIPrep, nuisance regression, censoring and band-pass filtering. Its seeds are study-specific. For processing parity, also retain the correct structural and field-map inputs and plan a separate validated [HCP pipeline](https://github.com/Washington-University/HCPpipelines) branch. The [2026 AABC release](https://www.humanconnectome.org/study/hcp-lifespan-aging/data-releases) recommends multimodal registration and cleaning of spatially and temporally structured noise. That data release does not imply a new scanner prescription.

Run this read-only check once per AP/PA pair, in acquisition order, with converted NIfTI files and their adjacent JSON sidecars. It flags missing fields for review. It does not validate the spin echoes or certify equivalence to HCP.

```bash
python3 code/check_hcp_rest.py path/to/AP_bold.nii.gz path/to/PA_bold.nii.gz
```

## Run quality and pooling

A 488-frame run at TR 0.8 s has 71 cosine dimensions in the 0.01–0.10 Hz pass band. With 37 independent nuisance terms, only 34 dimensions remain before censoring. Inspect each run in `sub-*_rest_runs.tsv`. The table reports the actual residual dimension, flags values below 40 and lists the censoring mode, nuisance counts and reason for each fallback or exclusion.

The standard model censors startup frames and each FD > 0.5 mm or standardized DVARS > 1.5 spike with one neighboring frame on each side. Runs losing more than 30% of frames under that rule are skipped before fitting. Otherwise the pipeline keeps the first joint projection with at least 20 residual dimensions.

1. Use padded censoring, 10 combined-mask aCompCor components and 24 motion terms.
2. Remove neighbor padding. Continue to censor startup frames and spikes.
3. Keep padding off and use the first five aCompCor components.
4. Also drop squared motion terms, keeping the six parameters and their derivatives.

Each attempt retains the same pass band, linear trend, cortical global signal and its derivative. Sensitivity fits reuse the selected model while omitting global signal terms or DVARS censoring. Reduced nuisance control can leave more motion artifact. Compare the run notes and sensitivity results before interpreting pooled maps.

Runs still below 20 dimensions are skipped. If none qualify, the analysis stops. Only usable runs contribute to signal, common coverage, duration and connectivity. Pooling weights each Fisher z by that run’s residual dimension and converts the mean back to Pearson r. The first two usable runs supply the split-half comparison.

## Seed definitions

The original seven keys are retained for comparison. Their missing contralateral partners bring the bilateral set to 12. Left and right posterior middle temporal, posterior superior temporal and supramarginal seeds bring it to 18. With both HCP-MMP1 annotations, bilateral projected 55b, precentral 55b and 6v bring it to 24. The anatomical posterior boundary matches the task block analysis. The original posterior temporal seed also includes the banks of the superior temporal sulcus. The broader and narrower seeds overlap.

The seed mask archive stores anatomical masks and midthickness vertex areas. Connectivity averages standardized vertex signals over usable seed vertices in each run. The coverage TSV counts valid and weak vertices, which can overlap. Treat signal loss as missing evidence. Map-to-map comparisons exclude the corresponding seed and a 5 mm mesh buffer. Seed maps describe correlations and do not establish functional necessity or decoding performance.
