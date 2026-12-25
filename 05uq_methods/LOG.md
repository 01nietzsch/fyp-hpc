# 05uq_methods log

## 2026-12-13 – Descriptor extraction written and tested; full run not submitted
- **Goal:** save per-atom invariant MACE descriptors for the four pools. No uncertainty scores yet.
- `score_frames.py`: baseline model (`02MACE_training/baseline/models/baseline.model`, sha256 675c02ce49f7…), env `au_water_mace`, CPU, float64, `get_descriptors(atoms, invariants_only=True)`. Reads the `_residual.xyz` files that `evaluate.py` uses. Writes `descriptors/<pool>.npz`; refuses to overwrite.
- The model was trained in float32; its weights are converted to float64, so calculations are float64 but the weights keep float32 precision.
- Arrays: `descriptors` (n_atoms_total × 64), `atomic_numbers`, `frame_index` (per atom), `frame_source_index` (per frame, 0-based position in the source file = `frame` in `04committee/results/per_frame.csv`), `n_atoms`, and source/model provenance.
- **Test (login node, 1 thread, first 2 frames of H_transfer_pool):** (260, 64) per frame, 520 × 64 float64 in total, 0.76 and 0.65 s/frame, peak RAM 0.89 GB. Output in scratch, not in `descriptors/`.
- **D = 64** = 2 interaction layers × 32 scalar channels (layer irreps 32x0e+32x1o, then 32x0e).
- **Checks:** rotating frame 0 and its cell changes descriptors by at most 3e-9 (values span −0.78 to 1.38); no constant columns; frame counts (475/333/42/58) and atoms per frame match the committee results for every pool.
- `score_frames.pbs`: 1 CPU, 8 GB, 1 h. Expected about 11 min for 908 frames, and about 125 MB of output. Waiting for OK to submit.
- Reminder for later scoring: `original_pool` includes the 47 validation frames. Training indices are in `02MACE_training/split_manifest.json`.

## 2026-12-13 (cont.) – Full descriptor run done
- Job **176222**: exit 0, 13 min walltime, 1.0 GB RAM, 0.70–0.81 s/frame. Output in `descriptors/` (125 MB, ignored by Git).
  | File | Frames | descriptors shape |
  |---|---|---|
  | original_pool.npz | 475 | 123 500 × 64 |
  | original_test.npz | 333 | 86 580 × 64 |
  | H_transfer_pool.npz | 42 | 10 920 × 64 |
  | plateau_pool.npz | 58 | 15 080 × 64 |
- Checks on every file: float64, all values finite, atoms per frame and `frame_index` agree with `04committee/results/per_frame.csv`, `frame_source_index` = 0…n−1.
- Every frame has 120 H, 60 O, 64 Au and 16 Ne. `atomic_numbers` allows selecting by element.
- No uncertainty scores computed.

## 2026-12-25 – UQ methods built (families 1–4, 6, 7); benchmark submitted
- Shared code `uq_common.py`: all scores rate the baseline (seed 0) against its own per-atom force error; fitted on the 428 training frames only; Ne excluded. Note: `04committee/results/predictions.npz` energies/forces are residual + LR totals.
- **Step 1** (`uq_step1.py`, job **316924**, 6 min): kNN, Mahalanobis, GMM, LLPR (frame energy), LPR (atom), last-layer Mahalanobis. Last-layer features checked: rebuild baseline energy exactly. Results in `findings/2026-12-25_uq-step1-distance-llpr.md`.
- **Step 1b** (`uq_step1b_llpr_forces.py`, job **316962**): LLPR with force gradient features; check: −G·θ reproduces model forces to 3e-15; ~6 s/frame.
- **Step 3** (`uq_step3_gp.py`): job 316928 failed (Cholesky on Au, absolute jitter too small for S); fixed with relative jitter; rerun job **316960** OK (7 min). gp_var plateau ρ 0.40, gp_err 0.47. Length-scale factor chosen 2 (grid edge).
- **Step 4** bootstrap ensemble: `prepare_bootstrap.py` → `02MACE_training/bootstrap/baseline_b1..b4` (263–279 unique of 428 frames); jobs **316930–316933**; score with `uq_step4_bootstrap.py` afterwards.
- **Step 6** `uq_step6_calibration.py` written; run once all scores exist.
- **Step 7** `uq_step7_select.py` run on login node: 16 strategies, B = 20 from 87 candidates. Most score methods pick ≥ 19 H_transfer frames; overlaps 17–19/20 among committee/knn/gmm/mahal/gp. `eig_frame` = `top_llpr_frame` exactly (not trained).
- **Family 5** not trained (needs Jing): `FAMILY5_PLAN.md`.

## 2026-12-25 (cont.) – Step 1b analysed
- Job **316962** done (exit 0, 2 h 28 min). `llpr_force`: ρ all 0.50, test 0.39, H_transfer 0.71, plateau 0.55. Energy LLPR was 0.09 overall.
- New `uq_step1b_compare.py` → `results/step1b/bootstrap.csv`: worse than committee on H_transfer (interval excludes 0); plateau gain over committee not significant.
- Write-up: `findings/2026-12-25_uq-step1b-force-llpr.md`. Not in the running benchmark. Bootstrap and benchmark trainings still running.
