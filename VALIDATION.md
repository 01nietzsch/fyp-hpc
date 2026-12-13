# Validation record

Prepared 2026-10-14. No MACE training and no production MD were launched.

## Optional fourth group added

- Added 160 compressed, 159 tensile and 100 close-contact frames, each with DFT
  and matched cached residual labels. All source geometries, cells, atom order
  and cache source indices were checked before packaging.
- Full bundle verification passes for 2654 total/residual frame records
  (1327 distinct structures): finite labels, reconstruction identities, hashes
  and script syntax.
- Recomputed first/middle/last frames of all seven data files, including nine
  optional-group frames. Optional-group energy discrepancies were zero and the
  maximum force discrepancy was below 1.3e-7 eV/Angstrom. See
  `01charge_response_model/cache_validation_with_optional.json`.
- Compared all 22 existing `02MACE_training` files against their previous release
  hashes: unchanged. Optional data are not included in the default training.

## Completed locally

- Read and round-trip checked all 908 DFT frames and 908 matched residual frames.
  Forces were read with ASE get_forces(), not assumed to live in atoms.arrays.
  All have finite E/F, 260 atoms, and 3 force components per atom.
- Verified source/copy hashes, E_DFT = E_residual + E_LR and the analogous force
  identity. Source model checkpoint is add_tensile/response_model epoch 98.
- Recomputed first/middle/last frames of four files: 12 independent LR checks.
  Maximum absolute energy difference from the historical caches was 1.53e-5 eV;
  maximum force-component difference was 3.90e-5 eV/Angstrom (H-transfer cache).
  Original/plateau force differences were below 3.1e-7 eV/Angstrom.
  See `01charge_response_model/cache_validation.json`.
- Exported response heads and compared eager/TorchScript values and positional
  force derivatives on first/last frames of three categories. Maximum force
  difference 2.39e-7 eV/Angstrom; energies identical to printed precision.
  See `01charge_response_model/export_validation.json`.
- Ran an unconstrained LR-only static geometry through the current local
  LAMMPS-MACE binary using the packaged export and matching C++ source.
  Python E_LR = 22.96659851 eV, LAMMPS E_LR = 22.96656418 eV;
  max force difference 2.45e-5 eV/Angstrom. No atoms were time-integrated.
  See `03lammps_MD/lr_static_validation.json`.
- Parsed all four generated configs with the installed MACE argument parser.
  MACE's own XYZ loader sees every energy and force label with nonzero label
  weight in all nine prepared training/validation/test files. See
  `02MACE_training/mace_data_validation.json`. This explicitly guards against the
  earlier active-learning missing-force bug.
- Python syntax, shell/PBS syntax and runtime-config path checks pass. All five
  initial structures contain 64 Au, 60 O, 120 H, 16 Ne; the historical freeze rule
  selects 32 bottom-layer Au and 16 Ne (48 frozen, 212 mobile).
- H-transfer metadata O/H IDs and achieved scan coordinates agree with the DFT
  geometries. Original training/test pools have no identical geometry at 1e-6
  Angstrom rounding precision.
- Copied the complete package to a temporary location and repeated data/syntax
  validation without the original project paths. Five-start MD folder generation
  passed a layout test with a **mocked MACE export**, including the exact freeze
  groups and substituted control files. This is not a real MACE deployment test;
  see `portability_validation.json` for that distinction.

The local binary is MPI-enabled and required the previously established macOS
TCP/scalable-endpoint workaround plus socket permission for startup. The student
build is deliberately MPI-free; do not copy the macOS workaround to a Linux HPC
unless the site's administrators independently require it.

## Still required on the student's HPC

- Fresh environment installation, package/ABI checks and compilation with the
  site's compiler. Recipes are not claimed to be clean-installed Linux locks.
- Repeat response cache/export validation and LR-only static parity after build.
- Train the student's MACE; deploy it; run `validate_static.py` for combined
  MACE + LR E/F parity. This cannot be certified for a not-yet-trained model.
- Short MD smoke test before 200k-step production, then matched five-start runs.
  Record walltime interruptions separately from physical or software failures.
- Check convergence, sampling dependence, and independent-seed performance before
  concluding that this deliberately simplified three-category experiment has
  reproduced the historical active-learning improvement.
