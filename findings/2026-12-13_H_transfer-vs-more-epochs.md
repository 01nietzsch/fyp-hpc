# Does the H-transfer data help, or just the extra training?

**Date:** 2026-12-13. Three models from the same architecture and frozen charge-response model:

| Model | Data (train / valid) | Started from | Epochs | Gradient updates in this stage | Best epoch | Jobs |
|---|---|---|---|---|---|---|
| baseline | original only (428 / 47) | random, seed 0 | 100 | 42 800 | – | 3058291 |
| H_transfer | original + H-transfer (463 / 54) | baseline | 200 | 92 600 | 190 | 151407, resumed as 157020 |
| baseline_more_epochs (control) | original only (428 / 47) | baseline | 300 | 128 400 | 290 | 151408, resumed as 157021 |

The control answers: how much improvement comes from training longer, with no new data?

## Results
MAE with the long-range part added back. Energy in meV/atom, force in meV/Å.

| Set | Frames | Metric | baseline | H_transfer | more_epochs |
|---|---|---|---|---|---|
| original_pool (mostly training data for all) | 475 | E | 0.60 | 0.80 | 0.53 |
| | | F | 33.4 | 28.1 | 27.3 |
| | | Fz | 43.7 | 37.0 | 35.9 |
| **original_test** (unseen by all) | 333 | E | 0.96 | 1.01 | **0.69** |
| | | F | 36.2 | 31.2 | **30.5** |
| | | Fz | 49.7 | 42.7 | **41.7** |
| H_transfer_pool (training data for H_transfer) | 42 | E | 2.25 | 0.96 | 2.17 |
| | | F | 53.2 | 26.3 | 44.0 |
| | | Fz | 59.8 | 34.4 | 49.3 |
| **plateau_pool** (unseen by all) | 58 | E | 2.70 | **1.70** | 2.87 |
| | | F | 53.9 | 50.7 | **50.5** |
| | | Fz | 70.3 | 67.6 | **67.4** |

Change from baseline: original_test force −14 % (H_transfer) vs −16 % (control); plateau force −6 % for both; plateau energy −37 % (H_transfer) vs +6 % (control).

## Interpretation
1. **Test forces:** the control matches or slightly beats H_transfer, so this gain cannot be credited to the H-transfer data.
2. **Plateau forces:** the two are equal (50.7 vs 50.5). The small gain is also matched by extra training, and neither model closes the plateau gap.
3. **Plateau energy:** the exception. It improves only with the H-transfer data, and the control is slightly worse than baseline. This is the one sign of transfer to configurations unseen by all three.
4. **H_transfer pool:** extra training alone lowers force error from 53.2 to 44.0. H_transfer reaches 26.3, but that is mostly its own training data, so it shows fitting, not generalisation.
5. The right test of the H-transfer data is MD stability, above all the time to first dissociation, because that is the failure it targets (see [dissociation before contact](2026-12-13_dissociation-before-contact.md)).

## What it means for the thesis
- Every "new data helps" claim needs an extra-training control; without it, the 14 % test-force gain would have been wrongly credited to the data.
- Average force error on the original test set does not separate the two models. Use category errors and MD failure times as well.

## Caveats
- **Unequal training:** the control had about 39 % more gradient updates than H_transfer. With equal updates its advantage could shrink or disappear.
- One seed per stage. For scale, the five baseline seeds span 35.8–37.5 meV/Å in test force and 0.9–2.1 meV/atom in test energy (training logs, log entry of 9 Dec). Differences below about 1–2 meV/Å are not meaningful, and energy differences are especially seed-sensitive, **including the plateau energy result**.
- Plateau has only 58 frames from two failing runs, so they are correlated. Pools called "training data" also include each stage's validation frames.
- Both long runs were interrupted by a node failure and resumed from checkpoints with optimiser state restored.

## Sources
- `02MACE_training/{baseline,H_transfer,baseline_more_epochs}/evaluation/MAE.csv`, from `02MACE_training/evaluate.py` (login node; control evaluated 13 Dec, 12:00).
- Training logs: `02MACE_training/<stage>/train.log` and `train_part1.log`. Split: `02MACE_training/split_manifest.json`.
- Updates = training frames × epochs (batch size 1).

## Open questions
- Is the H_transfer model more stable in MD than the control? Only H_transfer MD is prepared so far: parity passed (job 176214: 0.67 meV, 1.6e-5 eV/Å), MD not submitted.
- Does the plateau energy gain survive other seeds?
- Would a control stopped at 92 600 updates change the comparison?
