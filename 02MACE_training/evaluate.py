"""Evaluate totals on common category pools; flag that pools contain training frames."""
import argparse
import csv
import os
from pathlib import Path
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np
import torch
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
from mace.calculators import MACECalculator

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["baseline","H_transfer","plateau","baseline_more_epochs"])
    args = p.parse_args()
    torch.set_num_threads(1)
    calc = MACECalculator(model_paths=str(HERE/args.stage/"models"/f"{args.stage}.model"),
                          device="cpu", default_dtype="float32")
    out = HERE/args.stage/"evaluation"
    out.mkdir(exist_ok=True)
    rows = []
    for tag, source in [("original_pool","original_AIMD/train_pool"), ("original_test","original_AIMD/test"),
                        ("H_transfer_pool","H_transfer/pool"),("plateau_pool","active_learning/pool")]:
        frames = read(HERE.parent/"data"/(source+"_residual.xyz"), ":")
        de, df, predictions = [], [], []
        for a in frames:
            b = a.copy()
            b.calc = calc
            ep = b.get_potential_energy()+a.info["LR_energy"]
            fp = b.get_forces()+a.arrays["LR_forces"]
            de.append((ep-a.info["DFT_energy"])/len(a))
            df.append(fp-a.arrays["DFT_forces"])
            b.info.update(predicted_total_energy=float(ep))
            b.calc = SinglePointCalculator(b, energy=ep, forces=fp)
            predictions.append(b)
        write(out/f"{tag}_predictions.xyz",predictions)
        error = np.concatenate(df)
        rows.append(dict(model=args.stage,dataset=tag,frames=len(frames),
            energy_MAE_meV_atom=float(np.mean(np.abs(de))*1000),
            force_MAE_meV_A=float(np.mean(np.abs(error))*1000),
            Fz_MAE_meV_A=float(np.mean(np.abs(error[:,2]))*1000)))
    with (out/"MAE.csv").open("w",newline="") as handle:
        w=csv.DictWriter(handle,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(rows)


if __name__ == "__main__":
    main()
