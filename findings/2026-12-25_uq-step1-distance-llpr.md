# UQ step 1: descriptor distances and last-layer Bayesian scores vs the committee

**Date:** 25 Dec 2026. **Job:** 316924 (`uq_step1`, 8 CPU, 5 min 55 s, exit 0, 4.1 GB RAM).
**Code:** `05uq_methods/uq_step1.py`, `05uq_methods/uq_common.py` (commit c1f43cd).
**Outputs:** `05uq_methods/results/step1/{metrics.csv, frame_scores.csv, sensitivity.csv, atom_scores.npz}`.

## What was tested
Every score rates the **baseline model** (seed 0) and is compared with that model's own per-atom
force error |ΔF| against DFT, computed from `04committee/results/predictions.npz` (member
`baseline_s0`) and `DFT_forces` in the residual xyz files. All methods are fitted only on the 428
frames the baseline trained on. Ne (frozen wall) is excluded; frame score = max over H/O/Au atoms.

- **knn1/5/20**: mean distance to the k nearest training atoms of the same element (standardised 64-d descriptors)
- **mahal**: Mahalanobis distance per element (shrinkage covariance)
- **gmm**: negative log-density, full-covariance Gaussian mixture per element (K chosen by BIC)
- **llpr_frame**: last-layer prediction rigidity on frame energy features (Bigi et al. 2024)
- **lpr_atom**: local prediction rigidity, per-atom features, same covariance (Chong et al. 2023)
- **ll_mahal**: Mahalanobis distance in last-layer feature space (48-d), per element
- **committee**: 5-member force spread (existing method; reference)

Check done first: the last-layer features rebuild the baseline energy exactly (difference below
print precision on a test frame; layer-1 and layer-2 readout inputs equal the saved descriptors
to 3e-9 and 5e-9). Side finding: `predictions.npz` energies are residual + LR totals; the
committee force errors are unaffected.

## Results (Spearman ρ, frame max score vs frame max-atom force error, unless marked)

| method | valid (47) | test (333) | H_transfer (42) | plateau (58) | all 480 | atom ρ (all) | AUROC test vs Htr | AUROC test vs plateau |
|---|---|---|---|---|---|---|---|---|
| knn1 | 0.20 | 0.28 | 0.88 | 0.45 | 0.43 | 0.29 | 0.81 | 0.57 |
| knn5 | 0.16 | 0.28 | 0.85 | 0.40 | 0.42 | 0.30 | 0.81 | 0.56 |
| knn20 | 0.21 | 0.28 | 0.81 | 0.40 | 0.42 | 0.30 | 0.81 | 0.55 |
| mahal | 0.22 | 0.32 | 0.68 | **0.63** | 0.48 | 0.31 | 0.84 | 0.60 |
| gmm | 0.27 | 0.26 | 0.82 | 0.37 | 0.43 | 0.29 | 0.91 | 0.64 |
| llpr_frame | 0.26 | 0.00 | 0.21 | 0.40 | 0.09 | 0.00 | 0.60 | 0.49 |
| lpr_atom | 0.08 | 0.03 | 0.28 | 0.01 | 0.05 | 0.04 | 0.54 | 0.52 |
| ll_mahal | 0.28 | 0.29 | 0.79 | **0.63** | 0.45 | 0.31 | 0.83 | 0.57 |
| committee | **0.43** | **0.41** | **0.91** | 0.37 | **0.54** | **0.44** | **0.92** | **0.65** |

Per element atom ρ (H / O / Au): committee 0.22 / 0.18 / 0.49; mahal 0.18 / 0.13 / 0.48; lpr_atom 0.09 / −0.01 / −0.28.

**Bootstrap 95% intervals** (2000 frame resamples, seed 0):

| split | committee | mahal | ll_mahal | mahal − committee | ll_mahal − committee |
|---|---|---|---|---|---|
| plateau | 0.37 [0.12, 0.58] | 0.63 [0.48, 0.74] | 0.63 [0.48, 0.73] | [0.01, 0.51] | [0.01, 0.51] |
| H_transfer | 0.91 [0.79, 0.97] | 0.68 [0.40, 0.84] | 0.79 [0.56, 0.91] | [−0.49, −0.06] | [−0.29, −0.02] |
| test | 0.41 [0.31, 0.51] | 0.32 [0.22, 0.42] | 0.29 [0.19, 0.39] | [−0.17, 0.00] | [−0.21, −0.02] |

**Block bootstrap on plateau** (frames sorted by time within each of the two source trajectories,
`Htransfer_continue100` 28 frames and `close_contact_continue200` 30 frames; whole blocks resampled, 2000 draws):

| block length | committee | mahal | ll_mahal | mahal − committee | P(mahal ≤ committee) |
|---|---|---|---|---|---|
| 5 frames (12 blocks) | [0.03, 0.61] | [0.34, 0.79] | [0.36, 0.79] | [−0.14, 0.58] | 0.09 |
| 10 frames (6 blocks) | [−0.11, 0.60] | [0.28, 0.78] | [0.30, 0.75] | [−0.17, 0.64] | 0.13 |

Baseline frame max-atom force error: plateau median 461 meV/Å (IQR 273–741), test median 253 (IQR 215–302).

Hyperparameters chosen (no candidate labels used): GMM K = 16 (H), 8 (O), 8 (Au) by BIC;
LLPR regulariser = 1 × mean eigenvalue (largest on the grid) by valid-frame energy NLL.

## Interpretation
1. **No single score wins everywhere.** The committee is best in distribution and on proton
   transfer (H_transfer). Mahalanobis distances (raw descriptors or last-layer features) are
   best on the plateau frames, which is where the committee is "confidently wrong".
2. The plateau gain is **suggestive, not proven**. With frames resampled one by one the difference
   interval only just excludes 0; once correlated neighbouring frames are resampled together
   (block bootstrap), it includes 0 (P(mahal ≤ committee) ≈ 0.09–0.13). Mahalanobis is ahead in
   about 9 out of 10 resamples, but 58 frames from 2 trajectories cannot settle it.
3. **Why Mahalanobis helps on plateau, plausibly:** plateau environments are shifted as a whole
   (high dipole, close contact), a global change that a covariance-aware distance sees, while
   nearest-neighbour distance and the committee both look locally and find similar atoms.
   This is a hypothesis; not tested.
4. **Last-layer Bayesian (LLPR/LPR) failed here.** Likely reasons: (a) its features describe
   *energies*, but we score *force* errors; the force version needs the gradients of the
   features with respect to positions; (b) the chosen regulariser sits at the edge of the grid,
   where LLPR reduces to a feature-norm score. lpr_atom on Au is even anti-correlated (−0.28).
5. **No method detects plateau frames as unusual** (AUROC ≤ 0.65 vs test), even though their
   errors are about twice as large. For data selection this means plateau-type frames would be
   missed by thresholding any of these scores; ranking within a pool works better than detection.

## Thesis relevance
The baseline comparison should not use the committee alone: on the hardest category the
cheapest distance method ranks errors better. A method that values candidates before DFT has
to beat *both* the committee (H_transfer) and Mahalanobis (plateau).

## Caveats
- Single baseline model; scores and errors share the same model (seed 0).
- Frame target is the max-atom force error; other targets (mean error, energy) may rank differently.
- Plateau and H_transfer sets are small (58, 42) and internally correlated.
- GMM K for H is at the edge of its grid (16); LLPR regulariser at the edge of its grid.

## Open questions
- Force-based LLPR (gradient features), ~1 PBS job: does it recover the Bayesian method?
- ~~Does the Mahalanobis advantage on plateau survive a block bootstrap?~~ Not at 95% (see table). More plateau-type frames would be needed to settle it.
- Does better ranking actually give a better model after retraining? → `06al_benchmark/` (step 7).
