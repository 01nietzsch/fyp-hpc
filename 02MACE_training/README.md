# 02. Train the residual MACE models yourself

Train a geometry-only MACE on residual E/F, using the same frozen response model
for every category and stage. There are no supplied trained MACE weights.

| Stage | Data | Train / validation | Epoch budget | Start |
|---|---|---|---:|---|
| baseline | Original only | 428 / 47 | 100 | Random seed 0 |
| H_transfer | Original + H-transfer | 463 / 54 | 200 | Best exported baseline |
| plateau | Original + H-transfer + plateau | 515 / 60 | 100 | Best exported H_transfer |
| baseline_more_epochs (optional) | Original only | 428 / 47 | 300 | Best exported baseline |

The original test set has 333 frames and never enters training/validation.
No repetition/oversampling is used. Original validation indices are fixed for all
stages. H-transfer validation holds out all seven structures from source frame
1420. Plateau validation is the last three selected timesteps from each source
trajectory. This reduces scan leakage but adjacent MD frames are still correlated;
AL validation is not an independent-trajectory generalization test. All indices
are in `split_manifest.json`. These explicit splits are deliberately different
from historical random MACE splits. Changing stage composition changes validation
composition too: compare common-set errors, not only aggregate training logs.

Architecture/settings: 32 channels, 2 interactions, lmax 2, correlation 3,
5 Angstrom cutoff, float32, batch size 1, Adam lr=1e-3, weight decay=1e-8,
ReduceLROnPlateau factor 0.6/patience 10, gradient clipping 0.5,
energy and force weights both 1, no EMA/SWA. Epoch budgets mirror the broad earlier
schedule (100 baseline, 200 H-transfer, 100 plateau), without claiming exact replay.

`foundation_model` starts each added-data stage from the preceding exported best
model, not the final optimizer state. Learning rate and optimizer reset. Atomwise
energy references are estimated with E0s=average. Inspect logs for transfer of
the custom checkpoint and matching species; no internet foundation model is used.

```bash
conda activate au_water_mace
# Already prepared; safe to regenerate only BEFORE any training starts:
python 02MACE_training/prepare_training.py
python 02MACE_training/validate_mace_data.py
bash 02MACE_training/train_all.sh
# Or run the three train_stage.sh commands separately between MD experiments.
python 02MACE_training/evaluate.py baseline
python 02MACE_training/evaluate.py H_transfer
python 02MACE_training/evaluate.py plateau
```

Inspect `STAGE/train.log`, `STAGE/logs/`, and `STAGE/results/`. Use
`STAGE/models/STAGE.model` for deployment; the installed MACE's normal final
export reloads the best validation-loss checkpoint. No SWA ambiguity is enabled.
The wrappers reject existing outputs to avoid accidental fresh restarts or two
simultaneous trainings in one folder.

The evaluator adds the cached LR back, saves predicted total E/F XYZ, and reports
energy MAE in meV/atom, Cartesian-component force MAE in meV/Angstrom and Fz MAE.
`*_pool` evaluations contain training frames: they are diagnostics, not held-out
tests. `original_test` is the independent original split. The residual E/F error
equals total E/F error when exactly the same LR term is added back.

For a fair extra-epochs control run `baseline_more_epochs` too. For a same-data
from-scratch control, copy the plateau configuration to a new directory, remove
`foundation_model`, and record your changed epoch budget; do not overwrite stages.
Upstream training reference:
https://mace-docs.readthedocs.io/en/latest/guide/training.html
