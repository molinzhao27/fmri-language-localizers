# Temporal uncertainty in single-participant task maps

The experimental analysis answers a within-participant question conditional on the acquired runs.
All thresholds are for visualization. Choosing a peak or a region on these same maps adds selection
bias. No step here certifies a cortical border, decoding performance, or a safe implant location.

> **Maps made before this version (note of 2026-12-22).** The NNC005 maps delivered on 2026-12-14
> were produced by commit `b0c4c31`. That model split the training sites into two halves (left and
> right hemisphere, or either side of the median x coordinate), used AR and Gaussian components in
> units of TR, fitted the pooled criterion once instead of profiling each site's scale, and left the
> ALM control blocks unmodelled. The current code will not reproduce those maps exactly. Figures
> quoted from them, wherever they appear, describe the old algorithm.

## Which runs, blocks and sites count

- Runs come from `firstlevel.filter_usable_runs`, as in every other task analysis: a run is left out
  when a contrast condition was not scanned or cannot be estimated, or when it was cut so short that
  averaging it in would make the estimate worse. See [methods_note.md](methods_note.md).
- The block GLS and the shuffled-block tests also need to see how much one block differs from the
  next. They use the usable runs that contain at least three more blocks than the task has
  conditions (`validate.block_runs`): two directions of block-to-block variation are the fewest that
  give a variance, and a shuffled-block regressor uses up another. A run left out here still counts
  in the AR(1) maps. The scripts print each one, and `summary.tsv` gives the number of runs used.
- A site needs valid, varying signal in every run used. Active lesion sites are excluded before
  smoothing, from the maps and from the covariance training.

## Model

1. Rebuild each run's design X as in the AR(1) analysis: slice reference, SPM response and
   derivative for each condition, button presses, cosine cutoff, motion, outliers and retained
   aCompCor components. Instructions and cues are nuisance columns of X. Fixation and rest are the
   implicit baseline. The ALM tasks have no rest, so their control blocks are a condition in X and
   the contrast is language − control or task − control. Form B from the canonical response to
   each individual block of the compared conditions, control blocks included.
2. Divide the sites into two interleaved folds: a 3D checkerboard in the volume, alternate valid
   vertices within each hemisphere on the surface. Both folds cover both hemispheres equally, so a
   difference between hemispheres or a lesion on one side cannot bias the covariance. Each fold is
   analysed with the covariance learned from a fixed random sample of the other one.
3. The covariance shape C is a nonnegative mixture of white noise with a positive floor, five
   exponential kernels (0.6 to 30 s), two Matérn-3/2 kernels (2 and 8 s) and one component B_g B_g′
   for each repeated condition g. The time constants are in seconds, so runs with different TRs get
   the same model. The condition components allow block variances to differ between conditions. An
   individual site can depart from the pooled shape. See `temporal_model.py` for the constants.
4. Fit the weights by restricted maximum likelihood, profiled over the scale of each training site.
   Project the training series onto the complement of X. Then alternate four times between fitting
   the weights to the mean outer product of the scaled series and rescaling each site by its
   whitened RMS. Uncertainty in the estimated shape is not propagated.
5. Let W be the inverse Cholesky factor of C. Fit ordinary least squares to Wy and WX. Estimate
   the variance scale from squared residuals projected onto the space spanned by WB after removing
   WX, divided by its numerical rank. This retains variation at the block timescale. Under Gaussian
   noise with known correct whitening, this residual projection is orthogonal to the fitted effect
   and the single-run t reference is exact. Estimated covariance, dependence, nonstationarity and
   condition-specific response drift can violate that argument. The scale has as many degrees of
   freedom as blocks minus conditions: 18 for a matching run of 20 blocks, 10 for a completion run
   of 12, and typically 6 for a production run.
6. Average the run effects with equal weights. The variance of the mean is the sum of run variances
   divided by the squared run count. Welch–Satterthwaite degrees of freedom equal the squared sum of
   variances divided by the sum of squared variances over individual degrees of freedom. This is
   approximate. Convert the t statistic to a signed normal equivalent. A separate t across whole
   run estimates uses n − 1 degrees of freedom and assumes independent, comparable normal effects.
   A shared visit shift can invalidate both methods. Single-run tasks cannot estimate between-run
   variability. The two methods reuse the same data and do not provide independent replication.

`temporal_model.py` also removes the mean of any block group that is missing from X. With every
compared condition in X this removes nothing, so no condition mean is counted twice.

### Why the ALM control blocks are modelled

They fill half of every ALM run. Left out of the model, they are absorbed unevenly by the drift
terms and the intercept, and part of any response common to both kinds of block (visual input, for
example) appears as language > control. On synthetic runs with
alternating 20-s blocks, the unmodelled version put 4.7% (20 blocks) and 8.6% (12 blocks) of such a
response into the GLS contrast, and 2.4% and 4.4% into an unweighted fit. With control modelled the
leak is zero to rounding error, the degrees of freedom stay at 18 and 10, and the GLS standard error
rises by 2% and 4%.

The AR(1) maps become slightly more liberal in exchange. On pure AR(1) noise (coefficient 0.3, one
run) the share of voxels above z = 3.1 rose from 2.8 to 3.1 times nominal with 20 blocks and from 3.2
to 3.8 times with 12. A single short run can therefore get a WARN in the shuffle test on ideal noise.

### Folds are not independent

Neighbouring sites share noise through smoothing and physiology, and interleaved folds put
neighbours on opposite sides, so a fold's covariance is not learned from independent data. In synthetic production runs with true mean zero, the nominal two-sided
5% became 4.7% when the training sample held about 58 independent sites and 6.0% when it held only
about 14 (halves of the sample: 4.5% and 5.4%); with independent sites it was 5.1% either way. The
cost is small unless the sample is very smooth, and halves would bring back the difference between
hemispheres.

## Checks and interpretation

- The first 100 synthetic draws use seed 0, another 500 seed 805619. Each shuffles the labels of the
  blocks in every run and appends the resulting null contrast and its derivative to the real design.
  Draws can repeat, and one that the design or the residual blocks cannot support is drawn again.
  The covariance fitted to the original design stays fixed and the residual scale is recomputed. The
  AR(1) model is re-estimated on each augmented design. Both tails are reported. The denominator is
  the one-sided standard normal tail at 3.1. Spatial sample size does not equal independent sample
  size.
- Mirrored production blocks mean that the real model absorbs the pair means. Shuffled labels test
  mostly differences between the early and late blocks. Use this as a stress test. It cannot supply
  a p-value or correction factor for the scientific contrast.
- Each task's first named contrast is simulated with its actual design, including nuisance time
  series. Every block, control blocks included, evokes the same response, about 3 noise SDs high. The true
  difference between conditions is therefore zero, and a design that leaves out a condition shows up
  as false positives. The noise uses independent Gaussian innovations, 4,096 training and
  65,536 test sites per scenario, with deterministic task and scenario seeds. White noise, AR(0.4),
  a 64% white plus 36% AR(0.85) variance mixture, and alternating sites with AR(0.1) or AR(0.7) test
  serial dependence. Three cases add to unit-variance AR(0.4) noise independent block amplitudes of
  SD 0.5, or SD 1.5 on blocks overlapping the positive contrast and 0.5 elsewhere, or that same
  imbalance in opposite directions at alternate sites. The final two cases instead add random
  condition coefficients of SD 0.3, shared within run or within visit respectively. Their population
  mean is zero. Their realized effect within a run or visit can be nonzero. These test
  generalization beyond that run or visit. They do not measure the actual drift in this participant.
- Simulation intervals for positive tails describe Monte Carlo uncertainty conditional on training.
  An injected 0.5-unit effect checks recovery. It has no physiological interpretation. Rest challenge
  windows preserve the task design, including task nuisance columns. They use separate preprocessed
  resting data, excluding weak cortex, lesions and startup, with antialiasing before resampling. Each
  modeled run fits within a single acquisition. Windows can recur across tasks. Mismatched acquisition,
  sampling, nuisance and task state preclude treating this as a matched negative control.
- Compare differences of run estimates within each visit on the same vertices for both models.
  Their variance is the sum of estimated variances under independence. A departure from the
  two-sided 5% reference can reflect genuine changes in behavior, correlated errors or model failure.
  Larger studies should reserve independent visits and a task-protocol negative control before
  choosing the model, contrasts, regions, multiplicity procedure or targets.

## Reproduction and files

The normal subject workflow runs these steps automatically. To reproduce just the new analysis,
use a clean analysis directory with the current task fits, samples, coverage and validation tables
and the original preprocessed data. The current analysis image is fMRIPrep 25.2.8,
Nilearn 0.11.1. Invoke the scripts from the project root.

```bash
source code/config.sh
image_python code/temporal.py SUB01
image_python code/temporal_compare.py SUB01
image_python code/temporal_rest.py SUB01
image_python code/temporal_simulation.py SUB01
code/run_surface_report.sh SUB01
python3 code/make_report.py SUB01
```

In `derivatives/firstlevel/sub-*/temporal/{surface,volume}/TASK/`, `runs.npz` includes the run and
contrast order, support, double-precision effects in percent signal units, variances and degrees of
freedom. For surfaces, concatenate supported left then right vertices. For volumes, index the mask
in NumPy order. Map files are float32. The suffix `_run-t_stat-z` marks the sensitivity analysis.
The validation tree contains fitted weights, per-draw tables, model comparisons and simulation
results. The report packager excludes run archives and imaging files.
