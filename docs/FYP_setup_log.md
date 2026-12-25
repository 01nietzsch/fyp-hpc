# FYP setup log: CX3, conda and the Au/water active-learning baseline

**Student:** Vladimir Jurien de la Gravière (CX3 username `vj923`)
**Period covered:** Mon 23 – Mon 30 November 2026
**Purpose of this document:** a complete record of what was done, why, and what each concept means, so it can be used for revision (e.g. with a Socratic tutor) and as a lab notebook.

---

## 1. The big picture

### 1.1 What the thesis is about
From the project proposal, *Information-Guided Dataset Construction for Reliable Machine Learning Interatomic Potentials*:

- **MLIPs** (machine-learning interatomic potentials) are ML models that predict the **energy** of a group of atoms and the **forces** on each atom. They are trained on accurate but expensive quantum-mechanical calculations (**DFT**, density functional theory).
- The usual way to build their training data is **active learning (AL)**:
  1. **Train** a model.
  2. **Run a simulation** (molecular dynamics, MD) with it.
  3. **Find where it goes wrong or is uncertain.**
  4. **Compute those configurations with DFT**, add them to the training data, and go back to step 1.
- This is slow and *reactive*: you only discover missing data when the simulation breaks.
- **The goal of the thesis** is a mathematical framework that estimates *in advance* how valuable a candidate configuration would be, so that small, informative datasets can be built on purpose.
- **Test system:** a gold (Au) surface in contact with water. **Model:** MACE.
- **Known issue (preliminary result):** models trained only on ordinary equilibrium snapshots (AIMD) underestimate **proton-transfer** barriers and predict too much **water dissociation**. Adding "hydrogen-sharing" configurations fixes this. The thesis asks: could such configurations be identified *proactively*?

### 1.2 What we are doing right now
Jing Yang (group member) shared a package, `Au_water_AL_HPC.tar.gz` (Teams, 14 Oct), that reproduces the **conventional** AL loop for Au/water. Running it:

1. Teaches the tools: HPC, conda, MACE training, LAMMPS simulations, job submission.
2. Produces the **baseline** that the thesis method must beat or match with fewer DFT calculations.
3. Shows the problem first-hand: the baseline model fails exactly where data is missing.

It is **not** the whole thesis. It is the foundation and comparison point for it.

### 1.3 The experiment in the package
Three MACE models, each trained with more data than the previous one, all compared fairly:

| Stage | Training data | Snapshots (train + valid) | Epochs | Starts from |
|---|---|---|---|---|
| `baseline` | original AIMD only | 428 + 47 = 475 | 100 | random (seed 0) |
| `H_transfer` | + 42 proton-transfer structures | 463 + 54 = 517 | 200 | trained baseline |
| `plateau` | + 58 structures from failing MD ("dipole plateau") | 515 + 60 = 575 | 100 | trained H_transfer |
| `baseline_more_epochs` (optional control) | original only | 428 + 47 | 300 | trained baseline |

- **Test set:** the same 333 original snapshots for every stage, never used in training.
- **Simulations:** the same 5 starting structures and random seeds for every stage.
- **The optional control** separates "the improvement came from new data" from "the improvement came from training longer".
- **README principle:** *improvement is to be measured, not assumed.*

---

## 2. Key concepts and vocabulary

### Computing
| Term | Meaning |
|---|---|
| **HPC / CX3** | Imperial's supercomputer (High-Performance Computing). Runs **Linux** (Red Hat). Your Mac runs **macOS**. Similar commands, but software built for one does not run on the other. |
| **Login node** | The "reception desk" computer you land on after `ssh` (e.g. `login-c`, `login-ai`). For light work only: editing, installing, submitting. Shared by everyone. |
| **Compute node** | The machines that do the heavy work. You reach them only by submitting a **job**. |
| **Job / PBS / qsub** | A job is a script plus a request for resources (cores, memory, time). **PBS Pro** is CX3's scheduler, which queues jobs and runs them when resources are free. `qsub` submits a job. |
| **SSH** | Secure Shell: an encrypted remote login. Your Terminal becomes a window into CX3. |
| **SCP** | Secure copy: copies files between computers over SSH. Run it **from your Mac**, because the Mac can reach CX3 but not the other way round. |
| **Prompt** | Tells you where you are: `vlad@Vladimirs-MacBook-Pro ~ %` means the Mac; `[vj923@login-c ~]$` means CX3. |
| **Home directory (`~`)** | Your personal folder. On CX3 it is `/rds/general/user/vj923/home`. |
| **Module** | A piece of pre-installed HPC software you switch on, e.g. `module load GCC/13.3.0`. |
| **Unified Access (Zscaler)** | Imperial's remote-access service, needed to reach CX3 from off campus. Students must **request** it from the ICT Service Desk. |

### Python environments
| Term | Meaning |
|---|---|
| **Conda** | A software/environment manager. Keeps each project's packages in a separate **environment** with exact versions. |
| **Miniforge** | A free conda distribution that uses **conda-forge** by default. Installed at `~/miniforge3`. |
| **Channel** | Where conda downloads packages from. Imperial forbids the Anaconda `defaults` channel (licensing), so we use **conda-forge** only. |
| **`base` environment** | Conda's own environment. **Never install project packages into it.** |
| **pip / PyPI** | Python's own package installer and index. The ML packages here (torch, mace, nequip) are installed with pip inside the conda environments. |
| **`.bashrc` / `.bash_profile`** | Scripts that run automatically at login. We add the conda start-up line to them so conda is always available. |
| **Environment variable** | A named setting in the current shell session, e.g. `export MACE_PYTHON=...`. **Lost when you log out.** |

### Science and ML
| Term | Meaning |
|---|---|
| **DFT** | Accurate quantum calculation of energies and forces. Expensive. Provides the "true" labels. |
| **AIMD** | Ab initio molecular dynamics: MD where forces come from DFT. The source of the original snapshots. |
| **MD** | Molecular dynamics: move atoms step by step using forces. |
| **MACE** | The ML model (an equivariant graph neural network) trained to predict energies and forces. Looks only 5 Å around each atom (short-range). |
| **NequIP charge-response model** | A second, already-trained, **frozen** model that predicts atomic charges and the **long-range electrostatic** (LR) energy and forces. |
| **Residual learning** | MACE learns only what the charge model misses: `E_residual = E_DFT − E_LR` and `F_residual = F_DFT − F_LR`. In simulation, both are added back. That's why every dataset has `_total.xyz` and `_residual.xyz` versions. |
| **e3nn** | Library both models use. They need **different versions** (MACE 0.4.4, NequIP 0.6.0), hence **two conda environments**. |
| **Epoch** | One full pass through the training data. |
| **Train / validation / test** | Train: what the model learns from. Validation: held back to monitor training. Test: never seen, used for the final grade. |
| **MAE** | Mean absolute error: the average size of the model's mistakes. Energy in meV/atom, forces in meV/Å. |
| **Fz** | The force component perpendicular to the gold surface (the slab is layered along z). |
| **Overfitting** | When a model memorises its training data. A sign is training error much lower than validation error (not the case here). |
| **LAMMPS** | Widely used MD program. Here a special version with MACE support plus a custom add-on (`fix nequip/electrostatic`) for the charge model. Must be **compiled** on CX3. |
| **Compiling** | Turning source code (C++) into a runnable program. Needs a **compiler** (GCC). |
| **TorchScript export / trace** | Converting a PyTorch model into a form other programs (LAMMPS) can run without Python. |
| **Dipole plateau** | A sustained high water dipole near the surface seen in failing simulations. Precedes "runaway" and collapse. The `plateau` dataset comes from these moments. |

---

## 3. What was done, step by step

### Day 1: Monday 23 November

**1. Connected to CX3**
```bash
ssh vj923@login.cx3.hpc.ic.ac.uk
```
- Must be on the Imperial network (campus Wi-Fi Imperial-WPA, or Unified Access from home).
- An earlier typo `ssh vj923>@...` failed with "Could not resolve hostname" because of the stray `>`.

**2. Found and configured conda**
```bash
ls -d ~/miniforge3 ~/anaconda3 ~/miniconda3 2>/dev/null; which conda
# -> ~/miniforge3 exists (installed earlier), but conda not loaded
eval "$(~/miniforge3/bin/conda shell.bash hook)"   # switch conda on for this session
conda --version                                    # conda 26.7.2
conda config --set auto_activate_base false        # don't auto-enter base
conda config --remove channels defaults            # (wasn't there: harmless error)
conda config --add channels conda-forge            # (already there)
conda config --show-sources                        # verified: only conda-forge
```
This follows the Imperial RCS conda guide, which is what the supervisor asked for.

**3. Brought the project package to CX3**
```bash
# On the Mac (NOT inside ssh):
scp ~/Downloads/Au_water_AL_HPC.tar.gz vj923@login.cx3.hpc.ic.ac.uk:~/
# On CX3:
tar -xzvf Au_water_AL_HPC.tar.gz     # x=extract z=gzip v=verbose f=file
```
Package layout:

| Folder | Purpose |
|---|---|
| `00setup_conda/` | environment recipes (`.yml`) and job templates (`.pbs`) |
| `01charge_response_model/` | the frozen NequIP charge model, its export and checks |
| `02MACE_training/` | datasets, configs and scripts to train and evaluate MACE |
| `03lammps_MD/` | custom LAMMPS source, MD setup, run and analysis scripts |
| `data/` | DFT-labelled snapshots: `original_AIMD`, `H_transfer`, `active_learning` (plateau), `optional_distortions` |
| `README.md`, `HISTORICAL_CONTEXT.md`, `VALIDATION.md` | instructions and background |

Do **not** run `assemble_from_project.py` or `bundle_optional_frames.py`; they are for whoever made the package.

**4. Created the two conda environments** (from inside `~/Au_water_AL_HPC`)
```bash
conda env create -f 00setup_conda/environment_response.yml   # au_water_response
conda env create -f 00setup_conda/environment_mace.yml       # au_water_mace
```

| Environment | Python | PyTorch | e3nn | Model library |
|---|---|---|---|---|
| `au_water_response` | 3.12 | 2.10.0 (CUDA 12.8 build) | 0.6.0 | NequIP 0.17.1 |
| `au_water_mace` | 3.12 | 2.13.0 (CUDA 13.0 build, `+cu130`) | 0.4.4 | MACE 0.3.16 |

- Long silences during "Installing pip dependencies" are normal: PyTorch plus its NVIDIA libraries are about 3 GB.
- Checks: `python -m pip check` gave "No broken requirements found". `torch.cuda.is_available()` printed `False`, which is expected on the login node (no GPU).

**5. Verified the package and the charge model** (in `au_water_response`)
```bash
python verify_bundle.py
# PASS: 2654 total/residual frame records; finite force labels, reconstruction, hashes and syntax.
python 01charge_response_model/prepare_residual.py --check-cache
# cache dE and max dF all ~1e-5 – 6e-5: CX3 reproduces the stored LR labels
bash 01charge_response_model/export.sh
# wrote response.nequip.pth; 6 parity checks: energy error 0.0, force error ~1e-7 eV/Å
```
- The many `TracerWarning`s during export are normal. Tracing records one run of the model, and PyTorch warns about any `if` or loop.
- **Why it matters:** the charge model defines MACE's training target (the residual) and is reused in MD, so it must be identical everywhere.

**6. Validated the MACE training data** (in `au_water_mace`)
```bash
export RESPONSE_PYTHON=...; export MACE_PYTHON=...   # session-only variables
python 02MACE_training/validate_mace_data.py
```
- All 9 dataset files had complete energy and force labels.
- Split sizes 475 → 517 → 575, test 333: consistent with the design.
- The repeated warning about `forces_key 'forces'` is known to the authors. A past AL round lost forces this way, which is why this validator exists. **Worth confirming with Jing.**

**7. Submitted the baseline training job**
```bash
qsub -v CONDA_BASE=$HOME/miniforge3,STAGE=baseline 00setup_conda/training.pbs
# job 3058291.pbs-8
```
`training.pbs` requests 1 node, 4 CPUs, 16 GB and 48 h, then activates `au_water_mace` and runs `train_stage.sh baseline` on CPU. CX3 picks the queue automatically (`v1_small72`).

### Day 2: Tuesday 24 November
- Tried to check the job from home. Learned that CX3 needs the Imperial network, so **Unified Access** must be requested from the ICT Service Desk (students aren't enabled by default).

### Day 3: Wednesday 25 November

**8. Confirmed the baseline training succeeded**
```bash
qstat -x 3058291.pbs-8         # S = F (finished), 26:56 CPU-time across 4 cores
tail -n 30 au_water_AL_train.o3058291
ls 02MACE_training/baseline/models/   # baseline.model, baseline_compiled.model
```
- 100 epochs at about 3.5 min each, roughly 6 h. Finished 24 Nov 00:15.

MACE's own results table:

| Set | Energy MAE (meV/atom) | Force MAE (meV/Å) | Relative F MAE |
|---|---|---|---|
| train | 0.6 | 33.3 | 6.30 % |
| valid | 0.6 | 34.2 | 6.44 % |
| test | 1.0 | 36.2 | 6.96 % |

- Train ≈ valid, so no overfitting. Test is slightly worse, as expected.
- **Still improving at epoch 99** (loss 0.00263 → 0.00241, and epoch 99 was reloaded as best). The model probably hadn't converged, which is relevant to the `baseline_more_epochs` control.

**9. Official evaluation of the baseline**
```bash
python 02MACE_training/evaluate.py baseline
```
These are total E/F errors, with the LR part added back:

| Dataset | Frames | Energy MAE (meV/atom) | Force MAE (meV/Å) | Fz MAE (meV/Å) |
|---|---|---|---|---|
| original_pool (trained on) | 475 | 0.60 | 33.4 | 43.7 |
| **original_test** | 333 | **0.96** | **36.2** | **49.7** |
| H_transfer_pool (unseen) | 42 | 2.25 | 53.2 | 59.8 |
| plateau_pool (unseen) | 58 | 2.70 | 53.9 | 70.3 |

**Interpretation:** the baseline is accurate on ordinary configurations but about **2.5–3× worse in energy and 1.5× worse in forces** on proton-transfer and plateau configurations it never saw. The error is largest exactly where the training data has a gap. This is the thesis problem in miniature: here we only know because those 100 DFT calculations were already done, and the thesis method should flag such gaps *before* paying for DFT. **Fz** (perpendicular to the surface) is consistently the hardest direction.

- In later stages, the `H_transfer` and `plateau` pools become training data, so their errors will drop automatically and are **diagnostics only**. The fair comparison is `original_test` plus the MD behaviour.

**10. Started building LAMMPS**
```bash
git clone https://github.com/ACEsuit/lammps.git lammps-au-water
git -C lammps-au-water checkout 4d222cb3ee2a6b14083c778968497bf9e0efc4b4
# "detached HEAD" = pinned to an exact past version (expected)
```
- The default compiler on the login node is **GCC 8.5 (2018)**, too old for PyTorch 2.13's C++ library.
- `login-ai` runs **RHEL 8.10**.
- Available compilers: GCC 7.3 → 15.2. Chose **GCC/13.3.0**.

Created `build_lammps.pbs` (8 cores, 32 GB, 2 h) and submitted it with `qsub -m abe build_lammps.pbs`. It:
- Loads `tools/prod` and `GCC/13.3.0`, then activates `au_water_mace`.
- Sets `CC=gcc CXX=g++`, `LAMMPS_SOURCE`, `BUILD_JOBS=8`.
- Runs `03lammps_MD/build_lammps.sh`. That copies the two custom `fix_nequip_electrostatic` files in, configures CMake with ML-MACE on, MPI off and C++17, links the environment's LibTorch, compiles, then runs `lmp -h`.

### Days 4–6: Thursday 26 – Monday 30 November: fixing the LAMMPS build

**11. First build attempt (job 25424) failed at configuration**
- The conda env installed **CMake 4**, which no longer accepts the old `cmake_minimum_required` in LAMMPS's `ML-MACE.cmake`.
- **Fix:** added `export CMAKE_POLICY_VERSION_MINIMUM=3.5` to `build_lammps.pbs`, just before the build line:
  ```bash
  sed -i '/^export BUILD_JOBS=8/a export CMAKE_POLICY_VERSION_MINIMUM=3.5' build_lammps.pbs
  rm -rf lammps-au-water/build-au-water     # clear the failed configure
  ```
- The compute node found GCC 13.3.0 correctly. The "mpi-cxx not found" and "FFMPEG not found" messages are harmless.

**12. Second build attempt (job 33378) failed: PyTorch wanted CUDA**
- The PyPI `torch==2.13.0` is a **CUDA 13.0 build** (`+cu130`). Linking LAMMPS against it requires a CUDA toolkit, and **CX3's newest CUDA module is 12.9.1** (no CUDA 13).
- **Fix:** swapped `au_water_mace` to the **CPU-only build of the same version**:
  ```bash
  pip install --force-reinstall --no-deps torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
  # -> torch 2.13.0+cpu ; pip check clean
  python 02MACE_training/evaluate.py baseline   # bit-identical to before
  ```
- Reasoning: the README says CPU is the reference setup, the custom LAMMPS fix is CPU-only, and the baseline was trained on CPU. **This is reversible.** Tell Jing.
- Also added the conda auto-load lines to `~/.bashrc` / `~/.bash_profile` (27 Nov).

**13. Build resubmission**
- Planned: `rm -rf lammps-au-water/build-au-water && qsub -m abe build_lammps.pbs`.
- **Status on 30 Nov: unclear whether it was resubmitted.** `qstat -x` no longer shows old jobs, and no `lmp` binary exists yet. Check with `ls -lt build_lammps.o*`: if the newest log is still `o33378`, resubmit.
- To read a job's log, use its real number, e.g. `tail -n 40 build_lammps.o33378`.

**14. Setting up Claude Code on CX3** (30 Nov, suggested by Jing). See the project's `CLAUDE.md`.

---

## 4. Command cheat-sheet

| Command | Where | What it does |
|---|---|---|
| `ssh vj923@login.cx3.hpc.ic.ac.uk` | Mac | log in to CX3 |
| `exit` | CX3 | log out |
| `scp <local> vj923@login.cx3.hpc.ic.ac.uk:~/` | Mac | copy a file to CX3 |
| `ls`, `cd`, `cat`, `tail -n 20 file`, `grep word file` | anywhere | list, move, show, last lines, search |
| `tar -xzvf file.tar.gz` | anywhere | unpack an archive |
| `eval "$(~/miniforge3/bin/conda shell.bash hook)"` | CX3 | switch conda on |
| `conda env list` / `conda activate NAME` | CX3 | list / enter an environment |
| `conda env create -f recipe.yml` | CX3 | build an environment from a recipe |
| `module load tools/prod` then `module load GCC/13.3.0` | CX3 | load the newer compiler |
| `qsub [-m abe] [-v VAR=val,...] script.pbs` | CX3 | submit a job (`-m abe` emails you) |
| `qstat -u vj923` | CX3 | your queued/running jobs (`Q` waiting, `R` running) |
| `qstat -x JOBID` | CX3 | include finished jobs (`F`) |
| `uname` | anywhere | `Linux` (CX3) or `Darwin` (Mac) |

**Every new CX3 session** (until `.bashrc` is fixed):
```bash
eval "$(~/miniforge3/bin/conda shell.bash hook)"
cd ~/Au_water_AL_HPC
```

---

## 5. Open issues and to-dos

1. **Conda auto-loading:** lines added on 27 Nov. Confirm `conda --version` works right after login. If not, run `source ~/miniforge3/etc/profile.d/conda.sh`.
2. **Request Unified Access** from the ICT Service Desk, for working from home.
3. **Check the LAMMPS build:**
   ```bash
   tail -n 40 build_lammps.o*
   lammps-au-water/build-au-water/lmp -h | grep -E "mace|nequip"
   ```
   Success means both `mace` and `nequip/electrostatic` are listed. Also note which OS the compute node reports.
4. **Running LAMMPS later** will also need `module load tools/prod; module load GCC/13.3.0`.
5. **CUDA note:** the MACE environment now uses **torch 2.13.0+cpu** (swapped 27 Nov). GPU training would need a CUDA build matching an available CX3 CUDA module (max 12.9.1), agreed with Jing first.
6. **Send Jing a progress update** (her 14 Oct message asked to discuss progress). Points to raise:
   - environments built and versions pinned, all checks passed
   - baseline trained (job 3058291), with the results above
   - the `forces_key` warning
   - the CUDA 13 build
   - whether CPU-only training is expected
   - whether this run is a learning exercise or the official thesis baseline

## 6. Next steps (from the package READMEs)

1. LAMMPS build succeeds and `lmp -h` lists both styles.
2. `python 03lammps_MD/prepare_md.py baseline` creates `runs/baseline/start_00..04`.
3. **Parity check:** `validate_static.py`. LAMMPS and Python must give the same total E/F. **Do not proceed if it fails.**
4. A 100-step smoke test, then the production MD: 400 K, 0.5 fs, 200,000 steps = 100 ps, **one process only**, 1–4 threads, via `md.pbs`.
5. `analyze_trajectory.py`: proton hopping, H-sharing, short contacts, temperature, dipole runaway. A scheduler timeout is *censored*, not a failure.
6. Train `H_transfer`, then MD; train `plateau`, then MD; optionally `baseline_more_epochs`. Compare on `original_test` plus the five MD runs.

---

## 7. Suggested questions for revision

1. Why can't `scp` be run from inside an SSH session to fetch a file from the Mac?
2. What is the difference between the login node and a compute node, and why does it matter?
3. Why are there two conda environments instead of one?
4. What is a residual model, and why does MACE learn `E_DFT − E_LR` instead of `E_DFT`?
5. Why must the charge-response model be *frozen* and identical between training and MD?
6. What do train, validation and test errors each tell you? What would overfitting look like?
7. The baseline's H-transfer error is about 2.5× its test error. What does that suggest, and why is it not a fair test after the H_transfer stage?
8. Why is `baseline_more_epochs` an important control?
9. Why might a model with a low average force error still produce an unstable simulation?
10. Why did LAMMPS need a newer compiler than the system default?
11. How does this conventional AL loop differ from the "information-guided" approach in the thesis proposal?

---

## 30 Nov 2026 — LAMMPS build attempt 4

- Build job 44985 (27 Nov) failed at the CMake generate step: torch's CMake config (CPU wheel, built with MKL) references `MKL_INCLUDE_DIR-NOTFOUND`. This is a side effect of the CPU torch swap.
- Fix (option 2, no environment change): `03lammps_MD/build_lammps.sh` now appends an optional `${EXTRA_CMAKE_ARGS:-}` to the cmake call (original kept as `build_lammps.sh.orig`). `build_lammps.pbs` sets `EXTRA_CMAKE_ARGS="-D MKL_INCLUDE_DIR=$CONDA_PREFIX/include"`.
- Fallback if the compile then needs real MKL headers: `conda install -c conda-forge mkl-include` into `au_water_mace` (agree first).
- Also seen: a CMake warning that `libgomp.so.1` exists in both GCC 13.3 and torch/lib. Watch for it at runtime.
- Submitted as job **60972** (`qsub -m abe`). Tell Jing about the script edit.

### 30 Nov 2026 — build attempt 5

- Job 60972: the MKL workaround worked (configure OK, ~98% compiled). It failed in `src/ML-MACE/pair_mace.cpp:301`: `MPI_Comm_split_type`, `MPI_COMM_TYPE_SHARED` and `MPI_INFO_NULL` are missing from LAMMPS's STUBS (serial, `BUILD_MPI=OFF`) MPI. That code only runs on the CUDA branch, to pick a GPU.
- Patch: wrapped it in `#ifdef MPI_STUBS` → `localrank = 0`, otherwise the original code. No effect on CPU runs. Backup: `pair_mace.cpp.orig`. Checked that no other plug-in MPI calls are missing from STUBS (including `fix_nequip_electrostatic`).
- Resubmitted as job **61914**. Tell Jing about this patch too.

### 30 Nov 2026 — LAMMPS build SUCCEEDED (job 61914)

- `lammps-au-water/build-au-water/lmp` built (LAMMPS 10 Sep 2025) on cx3-7-8, RHEL 8.10. `lmp -h` lists pair style `mace` and fix `nequip/electrostatic`.
- At runtime, load `module load tools/prod; module load GCC/13.3.0` first.
- Next: `prepare_md.py baseline` → `validate_static.py` parity → 100-step smoke test.

### 1 Dec 2026 — Committee (query-by-committee) set up; MD postponed

- Order changed: build the committee uncertainty baseline before baseline MD.
- 5 members = `baseline` (seed 0) + `02MACE_training/committee/baseline_s1..s4/`. Configs are baseline copies; only `seed`, `name` and the dataset paths (`../../datasets/`) differ. Same data, split and hyperparameters.
- Job script: `02MACE_training/committee/train_member.pbs` (4 CPU, 16 GB, 24 h; refuses to overwrite). Submitted jobs **68987–68990** (seeds 1–4); running.
- Scorer: `04committee/committee_eval.py` (+ `committee_eval.pbs`). It scores original train pool, test, H_transfer pool and plateau pool. Uncertainty = per-atom force std across members (frame max and mean) and energy std. Error = committee-mean vs DFT. It reports Spearman correlation, a ranked candidate list (`topk.csv`) and raw predictions (`predictions.npz`). Smoke test (2 frames, duplicated seed-0 model) OK.
- Caveat: the members share the fixed response model, so this measures residual-MACE disagreement only. Seed-only diversity may understate error. Tell Jing about the extra seeds.

## 2026-12-09 – Baseline MD prepared; static parity PASS
- `python 03lammps_MD/prepare_md.py baseline --steps 100` (smoke-test bundle, per README) → `03lammps_MD/runs/baseline/start_00..04`, `assets/residual.model-lammps.pt` (float32 export). Seed start_00 = 62000.
- New reusable job script `03lammps_MD/validate_static.pbs` (loads GCC/13.3.0; `-v CONDA_BASE=...,STAGE=...`; writes `runs/$STAGE/static_validation.json`).
- Job 143242 (1 CPU, LAMMPS part 6 s): **PASS**. Python E −1066.76779 eV vs LAMMPS −1066.76716 eV → |ΔE| 0.64 meV (tol 20 meV); max |ΔF| 1.6e-5 eV/Å (tol 5e-4). ~30× margin on both; residual consistent with float32 export.
- Next: 100-step smoke test on start_00, inspect, archive `runs/baseline` (ask first), re-prepare with default 200,000 steps for production.

## 2026-12-09 (cont.) – Smoke test PASS; production bundle prepared; committee eval running
- Committee seeds 1–4 (jobs 68987–68990) all finished ("Done"), `baseline_sN.model` present. Test MAE E/F (meV/atom, meV/Å): s1 2.1/35.8, s2 1.3/36.3, s3 1.8/37.2, s4 0.9/37.5 (baseline 1.0/36.2).
- `committee_eval.pbs` submitted from `04committee/` → job 143398.
- New `03lammps_MD/md_one.pbs` (one start per job; loads GCC/13.3.0, 4 OpenMP threads, 1 MPI rank). `00setup_conda/md.pbs` lacks the GCC module load.
- Smoke test job 143397 (start_00, 100 steps): completed, 260 atoms kept, 0 dangerous builds. Only warning: "Temperature for thermo pressure is not for group all" (expected: thermo uses mobile temp; pressure unused). T 400.0 → 414/399/394/402/410 K (every 20 steps); PE −1066.767 → −1066.701 eV; f_elec 22.97 → 22.17 eV; drift correction ~1e-16 eV/Å; min distance ≥0.90 Å; frozen atoms moved 0. Etotal not a conserved quantity here (NVT + addforce). **Speed 1.66 steps/s → ~33.5 h per 200k-step start.**
- Archived (moved) to `03lammps_MD/runs/baseline_smoke100/`. Re-ran `prepare_md.py baseline` (200,000 steps); export byte-identical (sha256 d3162b00…). Parity job 143426: PASS, same numbers as before.

## 2026-12-09 (cont.) – Production MD submitted; committee evaluation done
- Production MD: jobs 143484–143488 = `md_base_00..04` (`03lammps_MD/md_one.pbs`, 60 h walltime, 200k steps each, expected ~33.5 h).
- Committee eval job 143398 done (5 members, 908 frames) → `04committee/results/`. Force MAE (meV/Å), committee mean vs baseline_s0: train pool 30.9 vs 33.4; test 33.7 vs 36.2; H_transfer 44.5 vs 53.2; plateau 52.1 vs 53.9.
- Uncertainty vs error (Spearman, max-atom F std vs max-atom F error): pool 0.29, test 0.34, **H_transfer 0.89**, **plateau 0.35**; all 0.45. Mean max-atom F std: H_transfer 901 meV/Å vs ~100–120 elsewhere. Energy std is not informative (ρ −0.26 to 0.47).
- topk.csv: top 20 all H_transfer; first plateau frame at rank 31. Committee flags H-transfer configs strongly but barely distinguishes plateau frames from in-distribution ones despite ~50 % higher force error ("confidently wrong"). All members share the frozen LR response model, so LR-branch error is invisible to this committee. Relevant to the thesis comparison.

## 2026-12-10 – Production MD: all 5 baseline starts crashed ("Lost atoms")
- Jobs 143484–143488 all finished with Exit_status 1. All five stopped with `ERROR: Lost atoms: original 260 current 258/259` (src/thermo.cpp:527), so this was a physical collapse of the simulation, not a timeout or software abort. None reached 200k steps.
  | start | job | last thermo step | ≈ ps (0.5 fs) | walltime | atoms lost |
  |---|---|---|---|---|---|
  | 00 | 143484 | 114 000 | 57 | 17:33 | 2 |
  | 01 | 143485 | 155 600 | 78 | 26:05 | 2 |
  | 02 | 143486 | 53 000 | 26.5 | 11:04 | 1 |
  | 03 | 143487 | 113 300 | 57 | 22:27 | 1 |
  | 04 | 143488 | 24 300 | 12 | 04:42 | 1 |
- Pattern (start_04 checked in detail): stable ~400 K, PE ≈ −1074 eV up to step ~21 100. Then within ~200 steps PE drops to −1348 eV, T spikes to 7 000–31 000 K, then the mobile temperature collapses to ~1e-18 K while PE keeps wandering (−1000 to −2400 eV), until atoms leave the box. Start_00/03 show T spikes (17 000 K, 105 000 K) shortly before the end. This is a model "hole": the potential has spurious low-energy regions outside its training distribution. It is the expected behaviour of the original-only baseline (cf. HISTORICAL_CONTEXT.md; do not over-interpret the crash times).
- Only warnings: "Pair style restartinfo set but has no restart support" (restart files are written; they can't be resumed directly, see README) and the known thermo-pressure warning.
- Trajectories (`dump.out`, every 20 steps) and restart files every 10k steps are kept up to the crash. Time-to-failure (12–78 ps, 5 starts) is now a baseline metric.
- Next: `analyze_trajectory.py` on each start, find the pre-collapse window (sustained dipole plateau / H-transfer / close contacts), and pick AL candidates before the runaway. Show Jing the crash steps.
- Analysis: new `03lammps_MD/analyze_all.pbs` (all starts in parallel, 1 CPU each; optional LAST_STEP). Test on 100 frames: ~0.1 s/frame → ~40 CPU-min total, too heavy for login node. Submitted job **151400** (`analyze_baseline`).
- Job 151400 (4.5 min) exited 1. In every start `analyze_trajectory.py` crashed with `IndexError` on the **final dump frame**, which already has 258/259 atoms (the lost atoms). The script does not catch this. `frame_diagnostics.csv` is complete for every frame before it (00: 5702 frames to step 114020; 01: 7784/155660; 02: 2653/53040; 03: 5668/113340; 04: 1219/24360). `summary.json` and `OH_number_density.csv` were NOT written. **start_04's summary.json is stale** (the 100-frame timing test, last_step 2000). Fix: rerun with per-start `--last-step` at or before the last full frame (planned anyway for pre-collapse windows). Script left unedited; tell Jing.
- First look (pandas on the CSVs): Pz in the first 5 ps is about −0.2 to −0.8 e·Å (std ~0.6). Over the final 2 ps: 00 −34, 01 −14, 02 −34, 03 −1.5, 04 −3.7 (strongly NEGATIVE in 00/02, not the historical positive plateau; check the sign convention/geometry before interpreting). First H within 1.8 Å of Au: 00 79 760, 01 48 320, 02 14 000, 03 13 700, 04 21 300 (04 collapses at ~21 100). Early "H changed / shared H" flags appear within <1 ps in most starts, so they are mostly transient recrossings, as the script warns. Cutoffs still need to be chosen from the plotted traces.
- Training submitted (both from baseline.model, `00setup_conda/training.pbs`): **151407** H_transfer (200 epochs), **151408** baseline_more_epochs (300 epochs, extra-epoch control).

## 2026-12-11 – Training jobs 151407/151408 killed by node failure; resume script written
- Both ran from 21:50 (10 Dec) until ~10:00 (11 Dec), then PBS requeued them with Exit_status -4 (execution-host failure, not our error). Reached: H_transfer epoch 143/200 (last checkpoint epoch 139), baseline_more_epochs epoch 171/300 (checkpoint 166). ~5 min/epoch; train MAE_F ~29 meV/Å.
- A plain requeue would do nothing: `train_stage.sh` refuses to run when `train.log`/`checkpoints/` exist. Cancelled both with `qdel` (no files touched).
- New `02MACE_training/resume_stage.pbs`: same resources/env/config, adds MACE `--restart_latest` (restores model + optimizer + scheduler), copies the first log to `train_part1.log`, appends to `train.log`. 24 h walltime. Not yet submitted.
- Submitted resume jobs: **157020** (resume_Htr, H_transfer) and **157021** (resume_more, baseline_more_epochs).

## 2026-12-11 (cont.) – Committee analysis report (LaTeX)
- New `04committee/report/`: `make_report_data.py` (reads existing results only; ~30 s; writes `figs/*.pdf` + `numbers.tex`), `committee_report.tex` → `committee_report.pdf` (8 pp, compiled with `module load tools/prod texlive/20230313-GCC-13.2.0`). Bundle: `04committee/committee_report.zip`.
- New numbers beyond 9 Dec: thresholds = test 95th pct (σ_max 179, ε_max 429 meV/Å). H_transfer: 79 % flagged, recall 30/30, precision 91 %, AUC vs test 0.92. **Plateau: 52 % "bad" but only 3 % flagged (recall 1/30), AUC 0.65 (true-error AUC 0.77–0.81).** First plateau frame at rank 31/100; committee top-k overlaps max-error oracle 80–87 %. Member force-MAE spread on plateau only 0.3 meV/Å (same error in all seeds). Atom level: error ≈ 2× std everywhere (median ratio 1.9–2.0), plateau 2.6 (42 % of atoms > 3σ). H_transfer worst-σ atom is H in 74 % of frames, same atom as worst error in 57 %.

## 2026-12-11 (cont.) – H_transfer training finished
- Job **157020** (resume_Htr) finished OK (exit 0, 3 h 26 min, epochs 143→199). Best checkpoint epoch 190 → `02MACE_training/H_transfer/models/H_transfer.model` + `H_transfer_compiled.model`.
- H_transfer MAE: train E 0.8 / F 27.9; valid E 0.8 / F 28.7; **test E 1.0 meV/atom, F 31.2 meV/Å** (baseline test: 0.96 / 36.2).
- Job **157021** (resume_more, baseline_more_epochs) still running: epoch 292/300 at 18:21, ~3.3 min/epoch, so it should finish around 18:50.
- `python 02MACE_training/evaluate.py H_transfer` (login node, 5.5 min) → `02MACE_training/H_transfer/evaluation/MAE.csv`. Total E/F (LR added back), baseline → H_transfer:

| Dataset | E MAE (meV/atom) | F MAE (meV/Å) | Fz MAE (meV/Å) |
|---|---|---|---|
| original_pool | 0.60 → 0.80 | 33.4 → 28.1 | 43.7 → 37.0 |
| **original_test** | **0.96 → 1.01** | **36.2 → 31.2** | **49.7 → 42.7** |
| H_transfer_pool (now training data, diagnostic only) | 2.25 → 0.96 | 53.2 → 26.3 | 59.8 → 34.4 |
| plateau_pool (still unseen) | 2.70 → 1.70 | 53.9 → 50.7 | 70.3 → 67.6 |

- Test forces −14 %, Fz −14 %, energy unchanged. Plateau forces barely move (−6 %): H_transfer data does not cover the plateau gap. Wait for `baseline_more_epochs` to separate the data effect from the extra-epochs effect.

## 2026-12-13 – baseline_more_epochs training finished (checked)
- Job **157021** (resume_more) finished OK on 11 Dec 18:48 (exit 0, 7 h 45 min, reached final epoch 299). Best checkpoint epoch 290 → `02MACE_training/baseline_more_epochs/models/baseline_more_epochs.model` + `_compiled.model`.
- MAE from the training log: train E 0.5 / F 27.2; valid E 0.5 / F 28.2; **test E 0.7 meV/atom, F 30.5 meV/Å** (H_transfer test: 1.0 / 31.2; baseline: 0.96 / 36.2).
- So the control matches or beats H_transfer on the original test set: the test-force gain there cannot be credited to the H-transfer data. Pool errors for the control are still needed: `evaluate.py baseline_more_epochs` not yet run.
- No PBS jobs queued or running as of 13 Dec 11:32.
- Caveats on H_transfer vs control: (1) not equal training: the control got 128 400 gradient updates (428 frames, 300 epochs) vs 92 600 for H_transfer (463 frames, 200 epochs), ~39 % more; (2) original_test is not where H-transfer data should help most. The deciding comparison is H_transfer_pool / plateau_pool errors. Note H_transfer_pool is training data for the H_transfer model, so only plateau_pool is unseen by both.
- Lesson from the node failure (jobs 151407/151408, Exit_status -4): always check exit status AND "Training complete"/"Done" in `train.log`; if interrupted, use `02MACE_training/resume_stage.pbs` (a plain requeue does nothing, because `train_stage.sh` refuses to overwrite).
- Next: `evaluate.py baseline_more_epochs`; rerun the baseline MD analysis with per-start `--last-step`.

## 2026-12-13 (cont.) – Local Git repository set up
- `git init` in the project root (branch `main`, no remote: nothing is uploaded). Tracks scripts, configs, notes and small results. `.gitignore` leaves out data, models/checkpoints, MD runs, raw logs, PBS output and `lammps-au-water/` (it has its own repository).
- Our `pair_mace.cpp` edit is saved as `docs/patches/lammps_source_edits.patch`.
- Git is NOT a backup of the ignored files (datasets, trained models, trajectories).

## 2026-12-13 (cont.) – Baseline MD: real failure times (corrects the 10 Dec entry)
- **Correction:** the 10 Dec "12–78 ps" values are when LAMMPS stopped, not when the physics failed. Use the table below as the baseline failure metric instead.
- DFT reference (all 908 frames): O–Au never below 2.25 Å. In every start one O sinks into a surface Au, below 2.0 Å and on to ~1.3 Å, and stays there (fraction of the next 5 ps below 1.8 Å: 1.00 in four starts, 0.80 in start_02, which collapses within that window). T stays ~400 K and PE drifts down slowly, so thermo output alone does not reveal it.
  | start | O–Au < 2.0 Å (ps) | T/PE collapse (ps) | LAMMPS stopped (ps) |
  |---|---|---|---|
  | 00 | 1.58 | 56.1 | 57 |
  | 01 | 2.33 | 23.9 | 78 |
  | 02 | 6.82 | 9.5 | 26.5 |
  | 03 | 6.76 | 56.6 | 57 |
  | 04 | 6.29 | 10.6 | 12 |
- In 00, 01 and 04 the O has no H within 1.25 Å in the sampled frames around contact; in 02 and 03 it still has one. start_02 also has an H > 1.4 Å from any O from 1.7 ps. Dissociation may come first, but this has not been tested.
- New `03lammps_MD/find_collapse.py` → `03lammps_MD/baseline_collapse.csv` (thresholds are screening choices).
- `analyze_trajectory.py` rerun on the login node (~4 min) with `--last-step` = last dump before O–Au < 2.0 Å: 3140 / 4640 / 13620 / 13500 / 12560. All OK, `summary.json` + density written. Full-length CSVs kept as `analysis/frame_diagnostics_full.csv`; old start_04 summary kept as `summary_stale_100frames.json`.
- Pre-contact mean Pz −0.25 to −0.46 e·Å (std 0.5–0.6): no high positive dipole plateau in the baseline before failure.
- AL candidates should come from the approach to contact (O–Au 2.25 → ~2.0 Å), not from near the crash. Cutoff choice to be confirmed with Jing.

## 2026-12-13 (cont.) – Extra-epochs control evaluated
- `evaluate.py baseline_more_epochs` (login node) → `02MACE_training/baseline_more_epochs/evaluation/MAE.csv`. Energy (meV/atom) / force (meV/Å) MAE:
  | Dataset | baseline | H_transfer | more_epochs (control) |
  |---|---|---|---|
  | original_test | 0.96 / 36.2 | 1.01 / 31.2 | **0.69 / 30.5** |
  | H_transfer_pool | 2.25 / 53.2 | 0.96 / 26.3 (mostly its own training data) | 2.17 / 44.0 |
  | plateau_pool (unseen by all three) | 2.70 / 53.9 | **1.70** / 50.7 | 2.87 / **50.5** |
- Force gains on original_test and plateau are matched by extra epochs alone, so they cannot be credited to the H-transfer data. Plateau *energy* is the exception: it improves only with the H-transfer data. The control got ~39 % more gradient updates (see above), and there is one seed per stage, so small differences mean little.

## 2026-12-13 (cont.) – Baseline MD: water dissociates BEFORE the O–Au contact, in all 5 starts
- New `03lammps_MD/select_candidates.py` → `03lammps_MD/candidates/baseline/`. Each H is assigned to its nearest O; onset = first frame of an ionised stretch (any O without exactly 2 H) lasting ≥ 20 dumps (0.2 ps). Same onsets with 10 or 50 dumps. After onset, no start has a fully neutral frame again before contact.
  | start | dissociation (ps) | O–Au of the H-losing O at onset (Å) | sinking O loses its H (ps) | O–Au < 2.0 Å (ps) | H on sinking O at contact |
  |---|---|---|---|---|---|
  | 00 | 0.34 | 3.4 | 0.34 | 1.58 | 0 |
  | 01 | 0.23 | 2.7 | 0.23 | 2.33 | 0 |
  | 02 | 1.38 | 11.0 | 6.75 | 6.82 | 1 |
  | 03 | 5.74 | 3.4 | 6.28 | 6.76 | 1 |
  | 04 | 3.52 | 12.4 | 3.84 | 6.29 | 0 |
- So the order is: H transfer → H-deficient O (OH or O) near Au → O sinks into Au → T/PE collapse. This answers the "not tested" note in the previous MD entry. It shows order in 5/5 runs, not proof of cause. Use dissociation onset as an additional, earlier failure metric.
- DFT coverage by the same definition: ionised frames 2/475 train pool, 0/333 test, 23/42 H_transfer, 0/58 plateau. In H_transfer the H-deficient O is never closer than 5.8 Å to Au (3.19 Å in the 2 train-pool frames). **So the H_transfer stage targets the first step, but nothing covers OH/O close to Au.** Expectation to test in H_transfer MD: later onset; if dissociation still happens, the O–Au sink may remain.
- Committee force spread (max atom, meV/Å): 71–204 over 60 frames before onset (per-start means 89–121) vs ≥ 624 in every candidate from onset on. It flags dissociation clearly, but gives no warning in the frames 20–100 fs before it (77–151).
- 63 proposed candidates (35 around onset, 28 on approach; source, step, atom IDs and reason recorded). Frames within a start are only 10–50 fs apart in places, hence correlated: thin them before DFT. No DFT run. Jing to confirm choice and cutoffs.
- `prepare_md.py H_transfer` run (200k steps, same starts and seeds): `structure.lmp`, `frozen.inc`, `control.inp` and the response model are byte-identical to baseline; only the MACE model differs. Parity check and MD NOT yet submitted.

## 2026-12-13 (cont.) – H_transfer parity PASS; findings/ started; descriptor extraction ready
- Parity job **176214** (H_transfer, exit 0, 2 min 50 s): **PASS**. |ΔE| 0.67 meV (tol 20), max |ΔF| 1.6e-5 eV/Å (tol 5e-4). MD not submitted.
- **Refines the dissociation entry above:** the order holds relative to O–Au < 2.0 Å. Before onset, O–Au had already dipped briefly below the DFT minimum of 2.25 Å in starts 00 (2.247), 04 (2.249) and 03 (2.146 at 5.54 ps, by the still-intact O that later sinks).
- New rule in `CLAUDE.md` ("Working rules"): interpreted results are saved in full in `findings/`, listed in `findings/INDEX.md`. Three write-ups added for today.
- New `05uq_methods/` (`score_frames.py`, `score_frames.pbs`): per-atom baseline descriptors for the four pools. Tested on 2 frames; details in `05uq_methods/LOG.md`. Full run not submitted.
- Descriptor job **176222** done (exit 0, 13 min): all 908 frames, 64 descriptors per atom, checks passed. See `05uq_methods/LOG.md`.

## 2026-12-25 – H_transfer production MD submitted
- Checked first: `runs/H_transfer/start_00..04` clean (no outputs); `control.inp` identical to baseline (200,000 steps, dt 0.5 fs, same starts); only the MACE model differs (provenance mace_sha256 4e400dae…). Parity PASS earlier (job 176214).
- Submitted from the handoff root: `qsub -m abe -l walltime=60:00:00 -v CONDA_BASE=$HOME/miniforge3,STAGE=H_transfer,INDEX=NN -N md_Htr_NN 03lammps_MD/md_one.pbs`.
- Jobs **316847–316851** = `md_Htr_00..04` (queue v1_small, 4 cores, 16 GB). Expected ~33.5 h each if speed matches baseline.
- To compare against baseline: O–Au < 2.0 Å times 1.6/2.3/6.8/6.8/6.3 ps and dissociation onset 0.3/0.2/1.4/5.7/3.5 ps (starts 00–04); reuse the 13 Dec analysis scripts once runs finish.

## 2026-12-25 (cont.) – Uncertainty-method comparison built and running
- Vladimir asked to build and run all UQ method families (permission to continue through all steps). Families 1–4, 6, 7 built in `05uq_methods/`; family 5 (changes architecture/loss) written up for Jing in `05uq_methods/FAMILY5_PLAN.md`, not trained. Details: `05uq_methods/LOG.md`.
- No new conda packages: GMM and GP written in numpy/torch (scikit-learn is not in `au_water_mace`).
- Step 1 result (job 316924): committee best overall (all-frame ρ 0.54) and on H_transfer (0.91); Mahalanobis best on plateau (0.63 vs 0.37), not significant once correlated frames are block-resampled; energy LLPR fails. See `findings/2026-12-25_uq-step1-distance-llpr.md`.
- Jobs: step 1b force-LLPR 316962; GP 316960 (done); bootstrap 316930–316933; benchmark fine-tunes **317019–317034** (16 runs, `06al_benchmark/runs/`, submitted with `-m a`, emails only on abort); reference evaluation 317036.

## 2026-12-25 (cont.) – H_transfer MD: 3 of 5 crashed by a new failure, folded water
- Jobs 316847/316849/316851 (starts 00/02/04) ended with `Lost atoms` at about 8.2/6.7/3.4 ps. Starts 01 and 03 (316848, 316850) still running, intact at 9.25 and 10.0 ps when analysed.
- No dissociation before the failure in any H_transfer start (baseline: 0.2–5.7 ps in all five). Instead H–O–H closes (H–H < 1.0 Å at 7.57/6.17/3.14 ps; DFT minimum 1.288 Å), then everything breaks within about 0.1 ps.
- Angle scan (residual + LR): folded water is 0.7–0.9 eV too stable in 2 of 3 cases for H_transfer, 0.4–0.6 eV for `baseline_more_epochs`, so extra training is the suspected cause, not the H-transfer data. No DFT check yet.
- New scripts in `03lammps_MD/`: `md_events.py`, `md_closeup.py`, `dft_hh_check.py`, `angle_scan.py`. Write-up: `findings/2026-12-25_H_transfer-MD-folded-water.md`.
- UQ step 1b (316962) and reference evaluation (317036) finished; see `05uq_methods/LOG.md`.

## 2026-12-25 (cont.) – Extra-epochs control MD prepared, parity submitted
- `prepare_md.py baseline_more_epochs` → `runs/baseline_more_epochs` (5 starts, 200,000 steps). Structures, frozen atoms, control files and response model byte-identical to H_transfer; only the MACE model differs (sha256 124cd914…).
- Purpose: test whether longer training alone causes the folded-water crash.
- Parity job **318772** submitted (a first `qsub` timed out on a slow PBS server and never reached the queue). Result pending; MD not submitted.
- Parity job **318772**: **PASS**. |ΔE| 0.62 meV (tol 20), max |ΔF| 1.7e-5 eV/Å (tol 5e-4). MD still not submitted (waiting for Vladimir's OK).
