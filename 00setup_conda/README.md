# 00. Set up environments and HPC jobs

Conda should already be installed on the HPC. If Miniforge is installed at
`~/miniforge3`, initialize conda in the current Bash shell before running the
commands below:

```bash
eval "$(~/miniforge3/bin/conda shell.bash hook)"
```

Adjust the path if Miniforge is installed elsewhere. Repeat this in a new shell
when conda has not been initialized automatically.

Use two environments because the pinned NequIP and MACE need different e3nn
versions. No need to train the response network. Both deployed models run through
LibTorch in LAMMPS, so the incompatible Python packages never need to coexist.

```bash
conda env create -f 00setup_conda/environment_response.yml
conda env create -f 00setup_conda/environment_mace.yml
```

Only `conda-forge` and `nodefaults` are configured. The Python ML packages install
via pip, so PyPI access or a cluster wheel mirror is still needed. To update an
existing environment instead: `conda env update -n YOUR_ENV -f PATH_TO_YAML`.
Do not install NequIP into the MACE environment or vice versa.

Core local versions copied from the functioning environments:

| Component | Response | MACE / LAMMPS build |
|---|---|---|
| Python | 3.12 | 3.12 |
| PyTorch | 2.10.0 | 2.13.0 |
| e3nn | 0.6.0 | 0.4.4 |
| NequIP / MACE | 0.17.1 | 0.3.16 |

These recipes have **not** been clean-installed on your Linux HPC. Wheel
availability, CUDA build and compiler/runtime ABI must be checked there. If a
pinned wheel is unavailable, obtain the compatible wheel from your administrator
or agree on a version migration and rerun export/static parity; do not silently
downgrade. Do not copy the macOS conda directory or a macOS lmp binary to Linux.

CPU is the reference configuration; training can use `DEVICE=cuda` on a GPU
compute node with a matching PyTorch installation. This does not turn the custom
CPU electrostatic fix into a distributed or GPU fix. Run LAMMPS as **one process**;
request 1-4 CPU threads initially, benchmark, then adjust. Never use `mpirun -np
$PBS_NP` for this fix. The provided build is MPI-free and avoids the earlier
macOS OFI/MPICH startup workarounds entirely.

PBS examples (submit from the package root; edit queue/account/resources for site):

```bash
qsub -v CONDA_BASE=/path/to/miniforge3,STAGE=baseline 00setup_conda/training.pbs
qsub -v CONDA_BASE=/path/to/miniforge3,LMP=/path/to/lmp,STAGE=baseline 00setup_conda/md.pbs
```

For SLURM use one task, `--cpus-per-task=4`, and the same activation/commands.
Memory/time limits are examples, not measured HPC requirements. Training on CPU
may take much longer than a single queue walltime. Keep checkpoints and follow
the installed MACE checkpoint-resume interface when extending interrupted jobs;
do not confuse `foundation_model` (new optimizer) with resuming optimizer state.
Run `python -m pip check` after installation and record versions in your report.
