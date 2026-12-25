# UQ step 1b: force-based LLPR repairs the last-layer Bayesian method, but does not beat the committee

**Date:** 2026-12-25. **Job:** 316962 (`uq_step1b`, 8 CPU, 2 h 28 min, exit 0, 7.1 GB). Follows [step 1](2026-12-25_uq-step1-distance-llpr.md).

## Question
Step 1 found that last-layer prediction rigidity (LLPR) built on *energy* features fails to rank *force* errors. Does using the gradients of those features, so that it describes forces, fix it?

## Method
- `llpr_force`: Bayesian linear model on the baseline's 48 last-layer features, fitted on energies and forces of the 428 training frames. Per-atom force uncertainty from the feature gradients.
- Same target and evaluation as step 1: baseline (seed 0) per-atom force error; frame score = max over H, O, Au.
- Regulariser chosen on the 47 validation frames: 1e-10, the smallest tried. The fit is flat from 1e-10 to 1e-6 (NLL −1.2971 to −1.2966), so the exact value hardly matters.

## Results (Spearman ρ, frame max score vs frame max force error)
| Method | valid (47) | test (333) | H_transfer (42) | plateau (58) | all 480 | atom ρ | AUROC test vs Htr | AUROC test vs plateau |
|---|---|---|---|---|---|---|---|---|
| llpr_frame (energy, step 1) | 0.26 | 0.00 | 0.21 | 0.40 | 0.09 | 0.00 | 0.60 | 0.49 |
| **llpr_force** | **0.47** | 0.39 | 0.71 | 0.55 | 0.50 | 0.44 | 0.90 | 0.54 |
| committee | 0.43 | **0.41** | **0.91** | 0.37 | **0.54** | 0.44 | **0.92** | **0.65** |
| mahal | 0.22 | 0.32 | 0.68 | **0.63** | 0.48 | 0.31 | 0.84 | 0.60 |
| gp_var (step 3) | 0.46 | 0.30 | 0.78 | 0.39 | 0.42 | 0.37 | 0.82 | 0.44 |
| gp_err (step 3) | – | 0.29 | 0.66 | 0.47 | 0.45 | **0.45** | 0.90 | 0.53 |

`llpr_force` atom ρ by element: H 0.18, O 0.14, Au 0.49.

**95 % intervals for llpr_force** (2000 paired resamples, seed 0):
| Split | ρ | minus committee | minus Mahalanobis |
|---|---|---|---|
| test | 0.39 [0.29, 0.48] | [−0.11, 0.06] | [−0.02, 0.14] |
| H_transfer | 0.71 [0.48, 0.85] | **[−0.41, −0.06]** | [−0.16, 0.24] |
| plateau, single frames | 0.55 [0.34, 0.72] | [−0.00, 0.37] | [−0.26, 0.08] |
| plateau, blocks of 5 | [0.26, 0.74] | [−0.05, 0.41] | [−0.30, 0.16] |
| plateau, blocks of 10 | [0.19, 0.73] | [−0.09, 0.43] | [−0.28, 0.18] |

Blocks are consecutive frames within each of the two plateau source trajectories. Rank correlation of `llpr_force` over 480 frames: 0.74 with committee, 0.75 with Mahalanobis.

## Interpretation
1. **The step 1 explanation holds:** energy features were the problem. With force features the overall ρ goes from 0.09 to 0.50.
2. **It is the most even single-model score:** close to the committee on test, and higher on plateau (0.55 vs 0.37), though that gain is not significant.
3. **It is clearly worse than the committee on H_transfer,** the only difference from the committee whose interval excludes zero.
4. **It does not detect plateau frames** (AUROC 0.54, near chance), like the other methods. It can rank errors within the pool, not flag the pool.

## What it means for the thesis
- `llpr_force` needs one trained model instead of five, so it is a fair cheap competitor to the committee and should be in the comparison.
- The committee stays the reference on proton transfer, Mahalanobis on plateau. No method wins both.

## Caveats
- Resampling frames one by one ignores correlation; use the block rows for plateau. H_transfer and test have no block version here.
- One baseline model; 42 and 58 frames in the two hard sets; many methods compared without correction.
- The regulariser sits at the edge of its grid.
- `llpr_force` is **not** among the strategies in the running benchmark; only the energy version (`top_llpr_frame`) is.

## Sources
- `05uq_methods/uq_step1b_llpr_forces.py` → `results/step1b/{metrics,sensitivity}.csv`; `uq_step1b_compare.py` → `results/step1b/bootstrap.csv` (login node); step 1 and step 3 `metrics.csv`; plateau trajectories from `data/active_learning/selection_metadata.csv`.

## Open questions
- Is `llpr_force` calibrated (step 6, waiting for the bootstrap ensemble)?
- Does selecting frames with it give a better model? That needs one more benchmark run.
- Would combining committee and Mahalanobis or `llpr_force` cover both hard cases?
