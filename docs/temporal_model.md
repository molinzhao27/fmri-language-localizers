# Temporal uncertainty in single-participant task maps

The experimental analysis answers a within-participant question conditional on the acquired runs.
All thresholds are for visualization. Choosing a peak or a region on these same maps adds selection
bias. No step here certifies a cortical border, decoding performance, or a safe implant location.

## Model

1. Rebuild each run's task and nuisance design X using the recorded slice reference, SPM response
   and derivative, press model, cosine cutoff, motion, outliers, and retained aCompCor components.
   Form B from the canonical response to each individual task block, including implicit control
   blocks. Instructions and cues stay in X. Require common coverage across all runs for a task.
2. Estimate the temporal covariance shape on a sample from the opposite hemisphere (surface) or
   opposite side of the median world x coordinate (volume). Spatial halves share physiology.
   Compute Q as an orthonormal basis for the complement of X. Standardize each projected training
   time series Q′y by its RMS and form their mean outer product S. Fit nonnegative weights to
   minimize log determinant of V plus trace of V⁻¹S, where V = Q′CQ. This pooled, normalized
   restricted-likelihood criterion estimates covariance shape. It does not fit an exact individual
   restricted likelihood or propagate uncertainty in the estimated shape.
3. C is a mixture of white noise, six AR correlations, three Gaussian kernels with distinct
   timescales in TRs, and one B_g B_g′ component per repeated condition g. Components have unit
   mean diagonal and the white component has a positive floor. See `temporal_model.py` for constants.
   The condition components allow block variances to differ across conditions in the training
   sample. An individual location may depart from that pooled shape.
4. Let W be the inverse Cholesky factor of C. Fit ordinary least squares to Wy and WX. Estimate
   the variance scale from squared residuals projected onto the space spanned by WB after removing
   WX, divided by its numerical rank. This retains variation at the block timescale. Under Gaussian
   noise with known correct whitening, this residual projection is orthogonal to the fitted effect
   and the single-run t reference is exact. Estimated covariance, dependence, nonstationarity and
   condition-specific response drift can violate that argument. For production, 12 blocks minus
   six conditions typically give six scale degrees of freedom per run.
5. Average the run effects with equal weights. The variance of the mean is the sum of run variances
   divided by the squared run count. Welch–Satterthwaite degrees of freedom equal the squared sum of
   variances divided by the sum of squared variances over individual degrees of freedom. This is
   approximate. Convert the t statistic to a signed normal equivalent. A separate t across whole
   run estimates uses n − 1 degrees of freedom and assumes independent, comparable normal effects.
   A shared visit shift can invalidate both methods. Single-run tasks cannot estimate between-run
   variability. The two methods reuse the same data and do not provide independent replication.

## Checks and interpretation

- The first 100 synthetic draws use the original seed and identical label schedules. Another 500
  draws use seed 805619. Draws sample with replacement and can repeat. The fitted covariance from
  the original design stays fixed. A canonical synthetic column and derivative are appended.
  Residual scale is recomputed with the augmented design. The legacy AR estimate was re-estimated
  on each augmented design. Both tails are reported for GLS. The denominator is the one-sided
  standard normal tail at 3.1. Spatial sample size does not equal independent sample size.
- Mirrored production blocks mean that the real model absorbs the pair means. Shuffled labels test
  mostly differences between the early and late blocks. Use this as a stress test. It cannot supply
  a p-value or correction factor for the scientific contrast.
- Each task's first named contrast is tested with its actual design, including nuisance time series.
  The simulations use independent Gaussian innovations, 4,096 training and 65,536 test sites per
  scenario, with deterministic task and scenario seeds. White noise, AR(0.4), a 64% white plus
  36% AR(0.85) variance mixture, and alternating sites with AR(0.1) or AR(0.7) test serial dependence.
  Other cases add to unit-variance AR(0.4) noise independent block amplitude SD 0.5, or SD 1.5 on
  blocks overlapping the positive contrast and 0.5 elsewhere. The final two cases instead add
  random condition coefficients of SD 0.3, shared within run or within visit respectively. Their
  population mean is zero. Their realized effect within a run or visit can be nonzero. These test
  generalization beyond that run or visit. They do not measure the actual drift in this participant.
- Simulation intervals for positive tails describe Monte Carlo uncertainty conditional on training.
  An injected 0.5-unit effect checks recovery. It has no physiological interpretation. Rest challenge
  windows preserve the task design, including task nuisance columns. They use separate preprocessed
  resting data, excluding weak cortex and startup, with antialiasing before resampling. Each modeled
  run fits within a single acquisition. Windows can recur across tasks. Mismatched acquisition,
  sampling, nuisance and task state preclude treating this as a matched negative control.
- Compare differences of run estimates within each visit on the same vertices for both models.
  Their variance is the sum of estimated variances under independence. A departure from the
  two-sided 5% reference can reflect genuine changes in behavior, correlated errors or model failure.
  Larger studies should reserve independent visits and a task-protocol negative control before
  choosing the model, contrasts, regions, multiplicity procedure or targets.

## Reproduction and files

The normal subject workflow runs these steps automatically. To reproduce just the new analysis,
use a clean analysis directory with the current task fits, samples, coverage and validation tables
and the original preprocessed data. On molinpc the current analysis image is fMRIPrep 25.2.8,
Nilearn 0.11.1. Invoke the scripts from the project root.

```bash
source code/config.sh
image_python code/temporal.py NNC005
image_python code/temporal_compare.py NNC005
image_python code/temporal_rest.py NNC005
image_python code/temporal_simulation.py NNC005
code/run_surface_report.sh NNC005
python3 code/make_report.py NNC005
```

In `derivatives/firstlevel/sub-*/temporal/{surface,volume}/TASK/`, `runs.npz` includes the run and
contrast order, support, double-precision effects in percent signal units, variances and degrees of
freedom. For surfaces, concatenate supported left then right vertices. For volumes, index the mask
in NumPy order. Map files are float32. The suffix `_run-t_stat-z` marks the sensitivity analysis.
The validation tree contains fitted weights, per-draw tables, model comparisons and simulation
results. The report packager excludes run archives and imaging files.

