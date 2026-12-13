"""Single-frame Python/LAMMPS total-energy and force parity, no MD or constraints."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--response-python")
    parser.add_argument("--mace-python")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--lmp")
    parser.add_argument("--worker", choices=("response", "mace"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--assets", type=Path, default=HERE)
    args = parser.parse_args()
    import numpy as np
    from ase.io import read
    args.assets = args.assets.resolve()
    atoms = read(args.assets / "initial.xyz")
    if args.worker == "response":
        import torch
        torch.set_num_threads(1)
        sys.path.insert(0, str(HERE.parent / "01charge_response_model"))
        from electrostatic_zero_field import load_combined_model, electrostatic_energy_force
        device = torch.device("cpu")
        e, f, _ = electrostatic_energy_force(load_combined_model(args.checkpoint, device), atoms, device, ewald_alpha=0.35)
        np.savez(args.output, energy=e, forces=f)
        return
    if args.worker == "mace":
        import torch
        torch.set_num_threads(1)
        from mace.calculators import MACECalculator
        atoms.calc = MACECalculator(model_paths=str(args.model), device="cpu", default_dtype="float32")
        np.savez(args.output, energy=atoms.get_potential_energy(), forces=atoms.get_forces())
        return
    if not all((args.response_python, args.mace_python, args.checkpoint, args.model, args.lmp)):
        parser.error("Specify both Python executables, checkpoint, model and lmp")
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    with tempfile.TemporaryDirectory(prefix="au_water_lammps_parity_") as tmp:
        tmp = Path(tmp)
        for worker, python in (("response", args.response_python), ("mace", args.mace_python)):
            subprocess.run([python, str(Path(__file__).resolve()), "--worker", worker,
                "--checkpoint", str(args.checkpoint.resolve()), "--model", str(args.model.resolve()),
                "--assets", str(args.assets), "--output", str(tmp / f"{worker}.npz")], check=True, env=env)
        for name in ("structure.lmp", "response.nequip.pth", "residual.model-lammps.pt"):
            shutil.copy2(args.assets/name, tmp/name)
        (tmp / "control.inp").write_text("""units metal
atom_style atomic
atom_modify map array sort 0 0.0
newton on
boundary p p p
read_data structure.lmp
pair_style mace no_domain_decomposition
pair_coeff * * residual.model-lammps.pt Au O H Ne
fix elec all nequip/electrostatic response.nequip.pth Au O H Ne alpha 0.35
fix_modify elec energy yes
thermo 1
thermo_style custom step pe f_elec
run 0
print "$(pe:%.12g)" file energy.txt screen no
write_dump all custom forces.dump id type x y z fx fy fz modify sort id format float %.12g
""")
        subprocess.run([args.lmp, "-in", "control.inp"], cwd=tmp, env=env, check=True)
        e_lmp = float((tmp/"energy.txt").read_text().strip())
        dumped = read(tmp/"forces.dump", format="lammps-dump-text", specorder=["Au", "O", "H", "Ne"])
        with np.load(tmp/"response.npz") as lr, np.load(tmp/"mace.npz") as sr:
            e_py = float(lr["energy"]+sr["energy"])
            f_py = lr["forces"]+sr["forces"]
        f_lmp = dumped.get_forces()
        result = dict(python_energy_eV=e_py, lammps_energy_eV=e_lmp,
                      energy_abs_error_eV=abs(e_py-e_lmp),
                      max_force_abs_error_eV_A=float(np.abs(f_py-f_lmp).max()))
        np.testing.assert_allclose(e_lmp, e_py, atol=0.02, rtol=0)
        np.testing.assert_allclose(f_lmp, f_py, atol=5e-4, rtol=2e-4)
    destination = args.output or HERE / "static_validation.json"
    destination.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
