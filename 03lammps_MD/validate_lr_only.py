"""One-frame LR-only Python/LAMMPS parity; no MACE model or MD required."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch
from ase.io import read, write

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"01charge_response_model"))
from electrostatic_zero_field import load_combined_model, electrostatic_energy_force


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lmp",required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    a=read(HERE/"starts/start_00.xyz")
    response=HERE.parent/"01charge_response_model"
    model=load_combined_model(response/"checkpoints/response_best.ckpt",torch.device("cpu"))
    e,f,_=electrostatic_energy_force(model,a,torch.device("cpu"),ewald_alpha=.35)
    with tempfile.TemporaryDirectory(prefix="au_water_LR_parity_") as directory:
        tmp=Path(directory)
        write(tmp/"structure.lmp",a,format="lammps-data",atom_style="atomic",masses=True,specorder=["Au","O","H","Ne"])
        shutil.copy2(response/"response.nequip.pth",tmp/"response.nequip.pth")
        (tmp/"control.inp").write_text("""units metal
atom_style atomic
atom_modify map array sort 0 0.0
newton on
boundary p p p
read_data structure.lmp
pair_style zero 5.0
pair_coeff * *
fix elec all nequip/electrostatic response.nequip.pth Au O H Ne alpha 0.35
fix_modify elec energy yes
thermo 1
thermo_style custom step pe f_elec
run 0
print "$(pe:%.12g)" file energy.txt screen no
write_dump all custom forces.dump id type x y z fx fy fz modify sort id format float %.12g
""")
        env=os.environ.copy()
        env.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        subprocess.run([str(Path(args.lmp).resolve()),"-in","control.inp"],cwd=tmp,env=env,check=True)
        elmp=float((tmp/"energy.txt").read_text())
        flmp=read(tmp/"forces.dump",format="lammps-dump-text",specorder=["Au","O","H","Ne"]).get_forces()
        np.testing.assert_allclose(elmp,e,atol=5e-4,rtol=2e-5)
        np.testing.assert_allclose(flmp,f,atol=5e-4,rtol=2e-4)
    report=dict(python_LR_energy_eV=e,lammps_LR_energy_eV=elmp,energy_abs_error_eV=abs(e-elmp),
                max_force_abs_error_eV_A=float(np.abs(f-flmp).max()))
    (HERE/"lr_static_validation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
