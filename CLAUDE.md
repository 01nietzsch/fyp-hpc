# Au/water active-learning project (Vladimir's MEng FYP) – CX3

## Who and what
- User: Vladimir Jurien de la Gravière, MEng student, CX3 username `vj923`. **New to HPC, Linux and ML tooling.** Explain each command in plain language before running it, and teach as you go.
- Thesis: *Information-Guided Dataset Construction for Reliable MLIPs*, estimating the value of candidate configurations before DFT. This folder is the **conventional active-learning baseline** (Au/water, MACE) that the thesis method will be compared against.
- Package from Jing Yang (group member). Full history and results: `docs/FYP_setup_log.md`. Read it when you need detail.
- Package instructions: `README.md`, `00setup_conda/README.md`, `01charge_response_model/README.md`, `02MACE_training/README.md`, `03lammps_MD/README.md`, `HISTORICAL_CONTEXT.md`, `VALIDATION.md`.

## Hard rules
- **Login nodes are shared.** Only light work runs here: reading, editing, installs, quick checks, `evaluate.py`. Training, LAMMPS builds and MD **must** go through PBS (`qsub`). Never start long or heavy processes directly.
- Never install into conda `base`. Never mix NequIP into `au_water_mace` or MACE into `au_water_response`.
- Do not change pinned package versions or model/physics settings without telling the user to agree it with Jing.
- Training stages refuse to overwrite outputs. Never delete `02MACE_training/<stage>/` or `03lammps_MD/runs/` without the user's explicit OK.
- Do not run `assemble_from_project.py` or `bundle_optional_frames.py` (maintainer-only).
- LAMMPS: **one MPI process only** (threads allowed). No Kokkos/GPU flags. Run the parity check (`validate_static.py`) before any production MD.
- Ask before deleting anything, before submitting jobs, and before changing environments.
- After meaningful progress, append a dated entry to `docs/FYP_setup_log.md`.
- Git repo (since 13 Dec, branch `main`), pushed to GitHub: `origin` = `git@github.com:01nietzsch/fyp-hpc.git`. Rules agreed with Jing (written in `.gitignore`): scripts, configs, notes and small results only; **no DFT data** (structures with energy/force labels, caches); models, descriptors and MD runs stay on CX3. Commit log/status/findings updates as you go; ask before each push; never `git add -f` ignored files; no `git clean` / `git reset --hard` / force-push.

## Working rules
- Whenever you interpret results (tables, conclusions, caveats, what it means for the thesis, next steps), also save that **full write-up, not a summary**, as a markdown file in `findings/`, named `YYYY-MM-DD_<topic>.md`. Include the numbers, the files and job IDs they came from, the caveats, and the open questions. Then add a one-line entry linking to it in `findings/INDEX.md`. Tell the user the file name at the end of the answer. Do this **before** asking about the next step.

## Environment
- Conda: `~/miniforge3` (conda-forge only). If `conda` isn't found: `source ~/miniforge3/etc/profile.d/conda.sh`.
- `au_water_response`: Python 3.12, torch 2.10.0 (cu128), e3nn 0.6.0, NequIP 0.17.1.
- `au_water_mace`: Python 3.12, **torch 2.13.0+cpu** (swapped from the CUDA 13 build on 27 Nov; CX3 has CUDA ≤ 12.9.1), e3nn 0.4.4, mace-torch 0.3.16, CMake 4.
- Session variables, needed by some scripts and lost at logout:
  `RESPONSE_PYTHON=~/miniforge3/envs/au_water_response/bin/python`, `MACE_PYTHON=~/miniforge3/envs/au_water_mace/bin/python`.
- Compiler for LAMMPS: `module load tools/prod; module load GCC/13.3.0` (the system GCC 8.5 is too old). Needed at **runtime** too.
- Jobs: PBS Pro, queue chosen automatically. Templates are `00setup_conda/training.pbs` and `md.pbs`. Submit with `qsub -m abe ...` for email notifications.

## Status (update as things change)
- [x] Conda configured; both envs built; `verify_bundle.py` PASS; residual cache check OK; response export parity OK; MACE data valid.
- [x] **baseline** trained (job 3058291, CPU, 100 epochs, ~6 h). Test MAE: E 0.96 meV/atom, F 36.2 meV/Å, Fz 49.7. H_transfer pool: E 2.25 / F 53.2. Plateau pool: E 2.70 / F 53.9. Still improving at epoch 99.
- [x] **LAMMPS build** done 30 Nov (job 61914): `lammps-au-water/build-au-water/lmp` lists `mace` and `nequip/electrostatic`. Fixes needed: `CMAKE_POLICY_VERSION_MINIMUM=3.5`, CPU torch swap, `MKL_INCLUDE_DIR` via `EXTRA_CMAKE_ARGS` in `build_lammps.pbs`, and an `#ifdef MPI_STUBS` patch in `src/ML-MACE/pair_mace.cpp` (backups `*.orig`).
- [x] **Committee** (decided 1 Dec, before MD): seeds 1–4 trained ✅ (jobs 68987–68990, `02MACE_training/committee/`); eval ✅ (job 143398; see log 9 Dec: ρ 0.89 on H_transfer, 0.35 on plateau).
- [ ] `prepare_md.py baseline --steps 100` ✅ → parity ✅ (job 143242) → smoke test ✅ (job 143397, archived `runs/baseline_smoke100`, 1.66 steps/s ≈ 33.5 h/start) → production prepared + parity ✅ (143426) → 5 × 100 ps MD (jobs 143484–143488) ✅ ran, but **all 5 crashed** (model hole). Real failure is earlier: O sinks into Au (O–Au < 2.0 Å; DFT min 2.25) at 1.6/2.3/6.8/6.8/6.3 ps (see log 13 Dec) → pre-contact analysis ✅ → **water dissociates first in all 5 starts** (0.3/0.2/1.4/5.7/3.5 ps), then the H-deficient O sinks → `select_candidates.py` proposed 63 AL frames (`03lammps_MD/candidates/baseline/`); confirm choice/cutoffs with Jing.
- [ ] Train H_transfer ✅ (job 157020, test E 1.0 / F 31.2; evaluated) → MD prepared ✅ (`runs/H_transfer`) → parity ✅ (job 176214) → 5 MD jobs submitted 25 Dec (316847–316851, `md_Htr_00..04`) → starts 00/02/04 **crashed by folded water** (H–O–H collapse at 7.6/6.2/3.1 ps, no earlier dissociation; `baseline_more_epochs` has the same energy hole), 01/03 still running; see `findings/2026-12-25_H_transfer-MD-folded-water.md`; ask Jing about DFT on bent waters; train plateau → MD; `baseline_more_epochs` control ✅ trained and evaluated (test E 0.7 / F 30.5; plateau F 50.5 ≈ H_transfer 50.7, so force gains there are from extra epochs) → control MD prepared (`runs/baseline_more_epochs`), parity submitted (318772), MD not submitted. Resume script: `02MACE_training/resume_stage.pbs`.
- [ ] **UQ comparison** (25 Dec): step 1 ✅ (316924), GP ✅ (316960), force-LLPR ✅ (316962, ρ 0.50, not better than committee), bootstrap ensemble (316930–316933), benchmark fine-tunes (317019–317034, `06al_benchmark/`), then `uq_step4_bootstrap.py`, `uq_step6_calibration.py`, `06al_benchmark/evaluate_runs.pbs`. Family 5 needs Jing (`05uq_methods/FAMILY5_PLAN.md`). Log: `05uq_methods/LOG.md`.
- [ ] Tell Jing: the CPU torch swap, the CMake fix, the MKL and `pair_mace.cpp` build edits, the `forces_key` warning, the committee seeds, and whether CPU-only training is intended.
