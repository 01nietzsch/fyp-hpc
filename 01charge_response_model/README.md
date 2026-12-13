# 01. Frozen charge response and residual labels

The included `checkpoints/response_best.ckpt` is the original add_tensile response
checkpoint (epoch 98), before adding field-AIMD positive/negative configurations.
`modules/` is its model source. `provenance/original_training_config.yaml` is for
reference only: its dataset paths are historical and response retraining is not
part of this exercise. `export.sh` exports the matching differentiable charge
heads to `response.nequip.pth`; that trained response artifact is also included.

At zero field, using the original code's charge sign convention:

    P0_unscreened = sum_i q_i z_i
    q_i_zero = q_i + gamma_i P0_unscreened
    mu_i_zero = alpha_i P0_unscreened
    rho0(z) = Gaussian electronic monopoles/dipoles + nuclear-core Gaussians
    rho_corrected = slab_dipole_correction(rho0)
    U_LR = 1/2 integral rho_corrected phi_reciprocal dz
    F_LR = - dU_LR/dR
    E_residual = E_DFT - U_LR
    F_residual = F_DFT - F_LR

This is a **1D planar-density FFT**, not a general 3D PME solver. Reciprocal modes
are damped by exp[-k^2/(4 alpha_Ewald^2)] with alpha_Ewald = 0.35 /Angstrom.
The real-space complement is learned by MACE. No second Coulomb/kspace term may
be added in MD. Derivatives include q/gamma/alpha dependence on atomic positions;
freezing the network weights must not detach its geometry-dependent outputs.

Locked parameters: type order Au O H Ne; cutoff 5 Angstrom; grid 540, roll 76;
dipole-correction grid index 471, separation 8 grid points. Electron widths are
0.668/0.441/0.543/0.384 Angstrom; core widths
0.4415/0.2565/0.2268/0.2416; valences 11/6/1/8. The learned atomic alpha_i is
**not** the reciprocal splitting parameter. Do not change any of these between
label subtraction and MD. Soft neutrality errors are retained, not projected away.

## Validate or regenerate

```bash
conda activate au_water_response
python 01charge_response_model/prepare_residual.py --check-cache
# Optional: include compressed/tensile/close-contact cache checks too:
python 01charge_response_model/prepare_residual.py --check-cache --include-optional
bash 01charge_response_model/export.sh
```

The first command recalculates first/middle/last frames in all four files and
checks against cached LR labels. The export is checked on six geometries for
values **and positional derivatives**. Neither command trains a model.

To recompute every residual from the packaged total DFT files:

```bash
python 01charge_response_model/prepare_residual.py --output-dir regenerated_data
python 02MACE_training/prepare_training.py --data-dir regenerated_data
```

The latter uses regenerated residuals and packaged category metadata. Original
caches remain unchanged. Computation is CPU, float32, one frame at a time; the
provided full caches save time and are checked locally before handoff.

ASE often stores `forces` in `atoms.calc.results`, not `atoms.arrays`. Always
read `atoms.get_forces()` and fail on absent forces. Never substitute zeros. This
was a real error in an earlier AL round and is guarded against here by round-trip
and DFT = residual + LR checks. Checkpoint files are trusted pickle artifacts;
do not load untrusted checkpoints with `weights_only=False`.
