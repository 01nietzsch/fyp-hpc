# UQ family 5: methods that change how the model is trained (needs Jing's agreement)

Written 25 Dec 2026. Nothing here has been trained. Every method below changes the MACE
architecture, the loss or the training schedule, which the project rules say must be agreed
with Jing first. Families 1–4 and 6–7 (`uq_step*.py`, bootstrap ensemble, `06al_benchmark/`)
use the existing baseline settings and were run without such changes.

| Method | What changes | Extra cost | Why it might help here |
|---|---|---|---|
| **Shallow ensemble / last-layer ensemble with NLL loss** (Kellner & Ceriotti 2024) | Readout gets *k* heads (e.g. 8); loss becomes Gaussian negative log-likelihood of energies (and forces) using the head spread | ~1 baseline training (6 h, 4 CPU); evaluation as cheap as one model | Gives force uncertainties from one model, trained to be calibrated; tests whether calibration on plateau improves over the committee (ρ 0.35) |
| **Mean–variance estimation** (model predicts its own σ per atom) | Second readout output per atom (log σ²) + NLL loss | 1 training | Direct per-atom error bar; known to be over-confident out of distribution, which is exactly what the plateau frames test |
| **Evidential regression** (Amini et al. 2020; for MLIPs Soleimany et al.) | Readout predicts Normal-Inverse-Gamma parameters; evidential loss with a regulariser weight | 1 training + a sweep of the regulariser (2–3 trainings) | Splits aleatoric/epistemic; mixed reports for MLIPs, useful as a negative or positive control |
| **MC dropout** | Dropout layers inserted in MACE (none exist in `mace-torch` 0.3.16 → code change) | 1 training + T≈20 stochastic passes per frame at evaluation | Cheap Bayesian approximation; usually under-estimates spread for GNN potentials |
| **SWAG** (Maddox et al. 2019) | Keep training past convergence at constant LR, store first/second weight moments, sample weights | +20–50 epochs on top of baseline; 20 samples at evaluation | Closest to full Bayesian weights without changing the architecture; only the schedule changes. `swa: false` in config_base.yaml today |

## What I need from Jing
1. Which (if any) of these are wanted as baselines for the thesis comparison.
2. For shallow ensembles / mean–variance: agreement to add an NLL term to the loss (changes `loss: ef`).
3. For SWAG: agreement to continue training the baseline with a constant learning rate.
4. Whether models trained this way may be used in LAMMPS MD (the `pair_style mace` export expects
   a single energy head; multi-head or variance heads may need export changes).

## How they would plug in
Each would write per-atom scores in the same format (`results/stepN/atom_scores.npz`, keys
`score_<name>`), so `uq_step6_calibration.py` picks them up automatically and `uq_step7_select.py`
can add `top_<name>` to the benchmark.
