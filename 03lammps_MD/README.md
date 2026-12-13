# 03. Residual MACE + frozen response electrostatics in LAMMPS

## Compile on the HPC

The included `src/fix_nequip_electrostatic.cpp` and `.h` match the current locally
compiled lammps-mace source. They supply the NequIP LR energy/autograd force via
LibTorch. A MACE-compatible LAMMPS fork supplies the residual pair style. Its
license is copied in `src/LAMMPS_LICENSE`. No architecture-specific lmp binary is
included; compile on the cluster using the same MACE environment as deployment.

```bash
conda activate au_water_mace
git clone https://github.com/ACEsuit/lammps.git lammps-au-water
git -C lammps-au-water checkout 4d222cb3ee2a6b14083c778968497bf9e0efc4b4
export LAMMPS_SOURCE="$PWD/lammps-au-water"
bash 03lammps_MD/build_lammps.sh
export LMP="$LAMMPS_SOURCE/build-au-water/lmp"
```

Run from the handoff root. Load the site's C++17 compiler and CMake first.
The build enables ML-MACE, installs our two source files, links the active Python
PyTorch's LibTorch, and disables MPI. Check `lmp -h` contains both `mace` and
`nequip/electrostatic`. For offline clusters, download this upstream source commit
and wheels on a networked machine first. The handoff bundles the customization,
not the entire upstream LAMMPS distribution or conda package cache.

Do not use Kokkos/GPU flags with this CPU setup, or another arbitrary lmp from
PATH. **One process only**: the custom fix errors for multiple MPI ranks. Threading
via OMP_NUM_THREADS/MKL_NUM_THREADS is allowed. No NequIP Python import occurs at
runtime: both models are exported TorchScript. Re-export and revalidate if PyTorch
or the compiler ABI changes. The source supports other finite-field options, but
they are deliberately disabled in this zero-field reproduction.

Upstream reference (its generic MPI advice does not override our single-rank fix):
https://mace-docs.readthedocs.io/en/latest/guide/lammps.html

## Deploy a student-trained model and check parity

```bash
conda activate au_water_mace
python 03lammps_MD/prepare_md.py baseline
python 03lammps_MD/validate_static.py \
  --response-python /path/to/au_water_response/bin/python \
  --mace-python /path/to/au_water_mace/bin/python \
  --checkpoint "$PWD/01charge_response_model/checkpoints/response_best.ckpt" \
  --model "$PWD/02MACE_training/baseline/models/baseline.model" \
  --assets "$PWD/03lammps_MD/runs/baseline/start_00" --lmp "$LMP"
```

This compares an unconstrained static-frame **total** E/F (MACE + LR) in ASE/Python
and LAMMPS. It excludes drift/frozen/thermostat operations. Do not proceed if parity
fails. The packaged LR-only check can be run even before MACE training using
`python 03lammps_MD/validate_lr_only.py --lmp "$LMP"` in the response environment.

`prepare_md.py` makes five self-contained `runs/STAGE/start_00..04` folders, each
with `control.inp`, initial XYZ, LAMMPS data, frozen groups and both deployed models.
No absolute original-project paths or external symlinks are required. It refuses
to overwrite a previous folder. Repeat for H_transfer and plateau after training.

## Settings and launches

All three stages use identical initial structures and velocity seeds:
the earlier run00 start and original frame labels 274, 651, 871, 1308. Run00's
historical source label is `subset489`, not an index into the packaged 475 pool.
Initial structures and source hashes are explicitly included, so no index lookup
is necessary. Other settings match the earlier production protocol:

- 400 K Nose-Hoover NVT, damping 0.05 ps; dt = 0.5 fs.
- 200,000 steps = 100 ps by default; dumps every 20 steps = 10 fs.
- Bottom two Au layers and all Ne frozen; temperature computed on mobile atoms.
- Mobile-z force drift removed **after adding SR+LR forces**.
- Ewald alpha 0.35 /Angstrom, no applied field, no D3.
- `newton on`, Au/O/H/Ne order, normal H mass 1.008, orthorhombic PBC.

Drift removal is a historical nonconservative force adjustment, not part of the
energy subtraction. Incomplete LR virial means pressure must not drive a barostat.
Do not use NPT or change geometry/charge sign conventions casually.

```bash
LMP=/absolute/path/to/lmp bash 03lammps_MD/run_one.sh baseline 00
LMP=/absolute/path/to/lmp bash 03lammps_MD/run_all.sh baseline
```

The second command runs all starts; don't run both on start00. Use `--steps 100`
when preparing an initial smoke-test bundle, inspect, and archive that run folder
before preparing production. Old logs are never silently overwritten. Multi-start
launcher keeps failure logs and proceeds to the next start, returning nonzero if
any failed. For queue-limited jobs, run starts separately. A binary restart alone
does not serialize model pair/fix state; explicitly re-specify the models and fixes
in a vetted continuation input rather than assuming automatic restart support.

## Analysis and next active-learning round

```bash
python 03lammps_MD/analyze_trajectory.py 03lammps_MD/runs/baseline/start_00/dump.out
# After selecting a pre-plateau cutoff from the dipole trace:
python 03lammps_MD/analyze_trajectory.py 03lammps_MD/runs/baseline/start_00/dump.out --last-step 8000
```

Outputs: frame diagnostics, summary and O/H number density. Geometric dipole uses
O=+0.834 e and H=-0.417 e (the historical reversed TIP3P convention), Au/Ne=0.
It assumes no water crossing the cell's vacuum z boundary. The script reports
nearest-O changes and three-dump persistence, not a chemically rigorous reaction
rate. A partial final dump is reported; inspect log files to distinguish physical
collapse, software abort and scheduler timeout. Statistics without `--last-step`
include all readable frames, so do not interpret runaway distributions as equilibrium.

Select new DFT points near a **sustained** high-positive-dipole plateau and its
approach, before runaway/collapse. Contrast with transient high-dipole spikes
that recover. Examine near-Au H-down waters, contacts and restoring forces;
whole-frame dipole alone is not a sufficient failure classifier. Separate nearby
selected frames to reduce redundancy and record timestep, molecule/atom IDs,
source model/start and selection rationale. Avoid catastrophic unphysical frames.
Do consistent static DFT (no D3 for these targets), then use the SAME response
model/alpha to subtract LR. Always retain old data when appending a new AL round.
