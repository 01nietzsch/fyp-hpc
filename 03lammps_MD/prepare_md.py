"""Export a student-trained MACE and prepare five matched, self-contained starts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from ase.io import read, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["baseline","H_transfer","plateau","baseline_more_epochs"])
    p.add_argument("--steps", type=int, default=200000)
    args = p.parse_args()
    if args.steps < 0:
        p.error("steps must be nonnegative")
    model = ROOT/"02MACE_training"/args.stage/"models"/f"{args.stage}.model"
    response = ROOT/"01charge_response_model/response.nequip.pth"
    for path in (model,response):
        if not path.is_file():
            raise FileNotFoundError(path)
    provenance=json.loads((response.parent/"response_provenance.json").read_text())
    source_manifest=json.loads((ROOT/"provenance.json").read_text())
    expected=next(e["source_sha256"] for e in source_manifest["copied_assets"]
                  if e["destination"].endswith("response_best.ckpt"))
    if provenance["export_sha256"]!=digest(response) or provenance["checkpoint_sha256"]!=expected or provenance["alpha"]!=.35:
        raise ValueError("Response export/checkpoint/alpha differs from packaged residual provenance.")
    destination = HERE/"runs"/args.stage
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    assets = destination/"assets"
    assets.mkdir()
    shutil.copy2(model,assets/"residual.model")
    env = os.environ.copy()
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"]="1"
    subprocess.run([sys.executable,"-m","mace.cli.create_lammps_model",str(assets/"residual.model"),
                    "--dtype","float32","--head","Default"],check=True,env=env)
    deployed = assets/"residual.model-lammps.pt"
    if not deployed.is_file():
        raise FileNotFoundError(deployed)
    for i in range(5):
        run = destination/f"start_{i:02d}"
        run.mkdir()
        a = read(HERE/"starts"/f"start_{i:02d}.xyz")
        seed = int(a.info["velocity_seed"])
        symbols = np.array(a.get_chemical_symbols())
        # Same slab region as the historical 400 K production runs.
        frozen = np.where((symbols=="Ne") | ((symbols=="Au") & (a.positions[:,2]>=-.1) & (a.positions[:,2]<=3.5)))[0]
        if len(frozen)!=48:
            raise ValueError(f"Expected 32 bottom-layer Au + 16 Ne, found {len(frozen)}")
        write(run/"initial.xyz",a)
        write(run/"structure.lmp",a,format="lammps-data",atom_style="atomic",masses=True,specorder=["Au","O","H","Ne"])
        (run/"frozen.inc").write_text("group frozen id "+" ".join(str(n+1) for n in frozen)+"\ngroup mobile subtract all frozen\n")
        control = (HERE/"control.inp").read_text().replace("@VELOCITY_SEED@",str(seed)).replace("@N_STEPS@",str(args.steps))
        (run/"control.inp").write_text(control)
        shutil.copy2(deployed,run/"residual.model-lammps.pt")
        shutil.copy2(response,run/"response.nequip.pth")
        (run/"provenance.json").write_text(json.dumps(dict(stage=args.stage,steps=args.steps,dt_ps=.0005,
            velocity_seed=seed,response_sha256=digest(response),mace_sha256=digest(model),
            start_sha256=digest(HERE/"starts"/f"start_{i:02d}.xyz"),alpha=.35),indent=2)+"\n")
    print(destination)


if __name__ == "__main__":
    main()
