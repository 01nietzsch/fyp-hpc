"""Fold one water shut (H-O-H angle, fixed O-H lengths) in a real MD frame and compare models.

Run once per MACE model (env au_water_mace: residual energy) and once with label LR (env
au_water_response: the long-range term shared by all models). Total = residual + LR.
Usage: angle_scan.py LABEL OUT.csv ; combined results are in angle_scan.csv.
Frame: 0.15 ps before the first folding in each crashed H_transfer run, same water that folds.
"""
import csv
import os
import sys
import warnings
from itertools import islice
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
warnings.filterwarnings("ignore")
import numpy as np
import torch
from ase.io import read

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
T = HERE.parent / "02MACE_training"
CASES = (("start_00", 7.42, 179, 180), ("start_02", 6.02, 179, 180), ("start_04", 2.99, 99, 100))
ANG = (104, 90, 80, 70, 60, 50, 40, 30)
label = sys.argv[1]
if label == "LR":
    sys.path.insert(0, str(HERE.parent / "01charge_response_model"))
    from electrostatic_zero_field import electrostatic_energy_force, load_combined_model
    dev = torch.device("cpu")
    lr = load_combined_model(HERE.parent / "01charge_response_model/checkpoints/response_best.ckpt", dev)
    energy = lambda x: float(electrostatic_energy_force(lr, x, dev, ewald_alpha=0.35)[0])
else:
    from mace.calculators import MACECalculator
path = {"baseline": T / "baseline/models/baseline.model", "H_transfer": T / "H_transfer/models/H_transfer.model",
        "more_epochs": T / "baseline_more_epochs/models/baseline_more_epochs.model"}.get(label, T / f"committee/{label}/models/{label}.model")
if label != "LR":
    calc = MACECalculator(model_paths=str(path), device="cpu", default_dtype="float64")

    def energy(x):
        x.calc = calc
        return x.get_potential_energy()
rows = []
for start, t, h1, h2 in CASES:
    d = HERE / "runs/H_transfer" / start
    a = read(d / "initial.xyz")
    n = len(a)
    with (d / "dump.out").open() as f:
        b = list(islice(f, round(t / .01) * (n + 9), (round(t / .01) + 1) * (n + 9)))
    a.positions = np.array([x.split()[2:5] for x in b[9:]], float)
    L = a.cell.lengths()
    mic = lambda v: v - L * np.round(v / L)
    s = np.array(a.get_chemical_symbols())
    o = min(np.where(s == "O")[0], key=lambda k: np.linalg.norm(mic(a.positions[h1 - 1] - a.positions[k])))
    u, v = mic(a.positions[h1 - 1] - a.positions[o]), mic(a.positions[h2 - 1] - a.positions[o])
    ru, rv = np.linalg.norm(u), np.linalg.norm(v)
    assert rv < 1.4, "H atoms are not in the same water"
    bis = u / ru + v / rv
    bis /= np.linalg.norm(bis)
    perp = u / ru - v / rv
    perp /= np.linalg.norm(perp)
    for ang in ANG:
        c, w = np.cos(np.radians(ang / 2)), np.sin(np.radians(ang / 2))
        x = a.copy()
        x.positions[h1 - 1] = a.positions[o] + ru * (c * bis + w * perp)
        x.positions[h2 - 1] = a.positions[o] + rv * (c * bis - w * perp)
        rows.append(dict(model=label, case=f"{start}@{t}ps", O=int(o) + 1, angle=ang,
                         HH=round(float(np.linalg.norm(mic(x.positions[h1 - 1] - x.positions[h2 - 1]))), 3), E=energy(x)))
e0 = {r["case"]: r["E"] for r in rows if r["angle"] == ANG[0]}
for r in rows:
    r["dE_eV"] = round(r["E"] - e0[r["case"]], 3)
with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
