# Au/water active-learning HPC handoff

This is a self-contained **zero-field** reproduction/ablation kit. Copy the entire
folder to the HPC. It includes DFT labels, a frozen trained NequIP charge-response
model, cached residual labels, custom LAMMPS source, and scripts. **No trained MACE
models are included and no training or production MD has been started.**

The sibling `Au_water_AL_HPC.tar.gz` is the transfer archive. Extract with
`tar -xzf Au_water_AL_HPC.tar.gz`. `checksums.json` records the packaged files;
the archive excludes generated Python bytecode and contains no external symlinks.

The experiment is to compare an original-AIMD-only residual MACE with successive
models trained with H-transfer scans and high-dipole plateau frames. Improvement
is to be measured, not assumed: historical AL improved some trajectories but did
not eliminate failures, and breakdown times depend on the initial structure.

## Contents

| Folder | Purpose |
|---|---|
| `00setup_conda` | Separate response/MACE environments; PBS job examples |
| `01charge_response_model` | Frozen checkpoint, source, TorchScript export, residual-label regeneration |
| `02MACE_training` | Fixed splits; baseline, H-transfer and plateau stages; common-set evaluation |
| `03lammps_MD` | Custom fix source/build; export student MACE; five matched starts; diagnostics |
| `data/original_AIMD` | 475 filtered original one-third training-pool frames and 333 test frames |
| `data/H_transfer` | 42 DFT-labeled manually distorted H-transfer structures plus metadata |
| `data/active_learning` | 58 DFT-labeled MD plateau/onset structures plus provenance |
| `data/optional_distortions` | Optional fourth group: 160 compressed, 159 tensile and 100 close-contact frames |

Every category includes `*_total.xyz` and `*_residual.xyz`. These have the same
geometry/order; only the training E/F target differs. Residual files retain DFT
and LR E/F for checking/reconstruction. Use `total_energy` and `forces` as MACE
target keys. Energies: eV; forces: eV/Angstrom; geometry: Angstrom. All labels are
zero-field static DFT **without D3**. No finite-field AIMD data are included.

## Important historical distinction

The frozen response model is exactly
`learn_EF/add_tensile/response_model/lightning_logs/version_0/checkpoints/best.ckpt`
(saved epoch 98, zero-based), **not** `response_model_xy` or the later
`learn_field/response_model_field`. It predates the positive/negative-field AIMD
augmentation. Its training included original finite-field *response labels* on
zero-field geometries, compressed and tensile geometries. Thus "before field
frames" does not mean "never trained on a finite-field response target".

The historical H-transfer/plateau residual models also used compressed, tensile,
and close-contact structures and different splits/training lengths. Those extra
categories are bundled separately but **excluded from all default training stages**.
Previous trainings included them, but whether they are necessary remains uncertain.
Start with **original AIMD -> H transfer -> plateau active learning** first; keep
the optional group for a later controlled comparison.
This is a controlled new comparison, not a claim to reproduce identical old MAEs
or exact failure timesteps. Response weights stay fixed throughout, including for
the original-only residual model. See `HISTORICAL_CONTEXT.md`.

## Quick start

Run commands from the package root on a suitable compute node. Environment
installation/build can require internet access; runtime data/model files are local.

```bash
conda env create -f 00setup_conda/environment_response.yml
conda env create -f 00setup_conda/environment_mace.yml
conda activate au_water_response
python verify_bundle.py
python 01charge_response_model/prepare_residual.py --check-cache
bash 01charge_response_model/export.sh
export RESPONSE_PYTHON="$(command -v python)"

conda activate au_water_mace
export MACE_PYTHON="$(command -v python)"
# Data/configs are already prepared; rerunning this before training is optional.
python 02MACE_training/prepare_training.py
python 02MACE_training/validate_mace_data.py
bash 02MACE_training/train_stage.sh baseline
# Inspect baseline validation and run baseline MD before adding data:
python 02MACE_training/evaluate.py baseline
python 03lammps_MD/prepare_md.py baseline
```

Compile the dedicated LAMMPS as described in `03lammps_MD/README.md`. Validate a
static frame before production; then `LMP=/path/to/lmp bash 03lammps_MD/run_all.sh
baseline` runs five starts sequentially. After baseline analysis:

```bash
bash 02MACE_training/train_stage.sh H_transfer
python 03lammps_MD/prepare_md.py H_transfer
LMP=/path/to/lmp bash 03lammps_MD/run_all.sh H_transfer
bash 02MACE_training/train_stage.sh plateau
python 03lammps_MD/prepare_md.py plateau
LMP=/path/to/lmp bash 03lammps_MD/run_all.sh plateau
```

`bash 02MACE_training/train_all.sh` runs all three training stages sequentially
when intermediate MD is not wanted. Do not run it together with individual stage
jobs. Each stage refuses to overwrite existing run outputs. Use the PBS templates
for queued work; production jobs should not run on login nodes.

## Assess improvement fairly

Compare all stages on the same original test frames, category diagnostics and
five identical MD initial structures/velocity seeds. Record H-nearest-O switching,
persistent H-sharing, short H-Au/O-Au contacts, temperature and geometric dipole
runaway, not just a scalar force MAE. A scheduler timeout is right-censored MD,
not a physical failure. Use **pre-plateau** trajectory portions for equilibrium
density/dipole statistics, and report each window instead of hiding exclusions.

Continue original-only training for the same cumulative budget with
`bash 02MACE_training/train_stage.sh baseline_more_epochs` as an optional control.
This separates data addition from additional optimization time. Compare multiple
seeds later; a single seed's failure time is not a statistically established trend.

`VALIDATION.md` records local checks and HPC checks still required. `provenance.json`
records source hashes. `assemble_from_project.py` is maintainer-only packaging
provenance; the student should **not** run it. Nothing else requires the old project.
`bundle_optional_frames.py` is also maintainer-only; the optional data are already bundled.
