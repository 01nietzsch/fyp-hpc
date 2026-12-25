# Retrospective active-learning benchmark

Does a better uncertainty ranking give a better model after retraining? Every strategy picks
20 of the 87 already-labelled candidate frames (H_transfer + plateau training frames), the
baseline is fine-tuned on its 428 frames + those 20 (100 epochs, all other settings as the
H_transfer stage), and the models are compared on frames no run has seen.

1. `05uq_methods/uq_step7_select.py` → `05uq_methods/results/step7/selections.json`
2. `python 06al_benchmark/prepare_runs.py` → `runs/<strategy>/` (ignored by Git)
3. per run: `qsub -v CONDA_BASE=$HOME/miniforge3,DIR=06al_benchmark/runs/<strategy> 02MACE_training/train_dir.pbs`
4. `qsub -v CONDA_BASE=$HOME/miniforge3 06al_benchmark/evaluate_runs.pbs` → `results/summary.csv`

Controls: `random_s0..2` (selection noise), `top_committee_seed1` (training-seed noise),
`all87` (all candidates), references `ref_baseline`, `ref_baseline_more_epochs`, `ref_H_transfer_stage`.
