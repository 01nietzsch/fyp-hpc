"""Evaluate fine-tuned benchmark models (and reference models) on held-out frames.

Same recipe as 02MACE_training/evaluate.py: MACE residual prediction + fixed LR part vs DFT,
float32, CPU. Groups (never in any benchmark run's training or checkpoint choice):
  Htr_heldout      H_transfer_pool valid_indices (7, one whole scan)
  plateau_heldout  plateau_pool valid_indices (6, last 3 per trajectory)
  test             original_test (333)
Also, for information:
  unselected       the run's own unpicked candidates (of the 87); differs between runs
Metrics: energy MAE (meV/atom), force-component MAE (meV/A), mean over frames of the max-atom
force error norm (meV/A).
Writes results/<model>.csv (skips models already done) and, with --combine, results/summary.csv.
"""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
T = ROOT / "02MACE_training"
POOL_FILE = {"H_transfer_pool": "data/H_transfer/pool_residual.xyz",
             "plateau_pool": "data/active_learning/pool_residual.xyz",
             "original_test": "data/original_AIMD/test_residual.xyz"}
REFERENCES = {"ref_baseline": T / "baseline/models/baseline.model",
              "ref_baseline_more_epochs": T / "baseline_more_epochs/models/baseline_more_epochs.model",
              "ref_H_transfer_stage": T / "H_transfer/models/H_transfer.model"}


def model_list():
    out = dict(REFERENCES)
    for d in sorted((HERE / "runs").glob("*")):
        m = d / "models" / f"{d.name}.model"
        if m.is_file():
            out[d.name] = m
    return out


def evaluate(name, path, frames, groups):
    from mace.calculators import MACECalculator
    calc = MACECalculator(model_paths=str(path), device="cpu", default_dtype="float32")
    cache = {}
    rows = []
    for g, keys in groups.items():
        de, df, fmax = [], [], []
        for k in keys:
            if k not in cache:
                a = frames[k[0]][k[1]]
                b = a.copy()
                b.calc = calc
                ep = b.get_potential_energy() + a.info["LR_energy"]
                fp = b.get_forces() + a.arrays["LR_forces"]
                cache[k] = ((ep - a.info["DFT_energy"]) / len(a), fp - a.arrays["DFT_forces"])
            e, f = cache[k]
            de.append(e)
            df.append(f)
            fmax.append(np.linalg.norm(f, axis=1).max())
        if not keys:
            continue
        rows.append(dict(model=name, group=g, frames=len(keys),
                         energy_MAE_meV_atom=1000 * np.mean(np.abs(de)),
                         force_MAE_meV_A=1000 * np.mean(np.abs(np.concatenate(df))),
                         Fmax_mean_meV_A=1000 * np.mean(fmax)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--combine", action="store_true", help="only write results/summary.csv")
    args = ap.parse_args()
    res = HERE / "results"
    res.mkdir(exist_ok=True)
    if not args.combine:
        from ase.io import read
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
        frames = {p: read(ROOT / f, ":") for p, f in POOL_FILE.items()}
        man = json.loads((T / "split_manifest.json").read_text())
        base_groups = {
            "Htr_heldout": [("H_transfer_pool", i) for i in man["H_transfer"]["valid_indices"]],
            "plateau_heldout": [("plateau_pool", i) for i in man["active_learning"]["valid_indices"]],
            "test": [("original_test", i) for i in range(len(frames["original_test"]))]}
        cands = [("H_transfer_pool", i) for i in man["H_transfer"]["train_indices"]] + \
                [("plateau_pool", i) for i in man["active_learning"]["train_indices"]]
        for name, path in model_list().items():
            if (res / f"{name}.csv").exists():
                continue
            groups = dict(base_groups)
            sel_file = HERE / "runs" / name / "selection.json"
            if sel_file.exists():
                picked = {tuple(x) for x in json.loads(sel_file.read_text())}
                groups["unselected"] = [k for k in cands if k not in picked]
            rows = evaluate(name, path, frames, groups)
            with open(res / f"{name}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            print(name, [(r["group"], round(r["force_MAE_meV_A"], 2)) for r in rows], flush=True)
    rows = []
    for f in sorted(res.glob("*.csv")):
        if f.name != "summary.csv":
            rows += list(csv.DictReader(open(f)))
    if rows:
        with open(res / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
