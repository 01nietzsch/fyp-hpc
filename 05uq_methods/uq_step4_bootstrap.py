"""Step 4: bootstrap-ensemble uncertainty, compared like-for-like with a seed-only ensemble.

bootstrap   per-atom force spread sqrt(sum_xyz var) across the 4 bootstrap members
            (02MACE_training/bootstrap/baseline_b1..b4: resampled training data + seed)
seeds4      the same spread across the 4 seed-only committee members s1..s4 (same data, other
            seeds; forces taken from 04committee/results/predictions.npz, baseline_s0 left out)
Both are 4-member ensembles, so the only difference is resampling the training data.
Scores are judged against the same target as every other step (baseline seed-0 error).
Outputs (results/step4/, refuses to overwrite): atom_scores.npz, metrics.csv, member_mae.csv
"""
import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch

from uq_common import HERE, POOLS, ROOT, Data, evaluate

MEMBERS = [ROOT / f"02MACE_training/bootstrap/baseline_b{b}/models/baseline_b{b}.model" for b in range(1, 5)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "results/step4"))
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; refusing to overwrite.")
    missing = [str(m) for m in MEMBERS if not m.is_file()]
    if missing:
        raise SystemExit(f"missing bootstrap models: {missing}")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    from ase.io import read
    from mace.calculators import MACECalculator
    calcs = [MACECalculator(model_paths=str(m), device="cpu", default_dtype="float32") for m in MEMBERS]
    data = Data(max_frames=args.max_frames)
    pred = np.load(ROOT / "04committee/results/predictions.npz", allow_pickle=True)
    members = [str(m) for m in pred["members"]]
    seed_idx = [members.index(f"baseline_s{s}") for s in range(1, 5)]

    boot, seeds, mae = [], [], []
    for pool, (src, _) in POOLS.items():
        frames = read(ROOT / src, ":")
        n = len(frames) if args.max_frames is None else min(args.max_frames, len(frames))
        Fc = np.asarray(pred[f"{pool}_F"], dtype=float)
        err = np.zeros(len(calcs))
        for i in range(n):
            a = frames[i]
            F = []
            for c in calcs:
                b = a.copy()
                b.calc = c
                F.append(b.get_forces() + a.arrays["LR_forces"])
            F = np.array(F)
            err += np.abs(F - a.arrays["DFT_forces"]).mean((1, 2))
            boot.append(np.sqrt(F.var(0, ddof=1).sum(1)))
            seeds.append(np.sqrt(Fc[i, seed_idx].var(0, ddof=1).sum(1)))
        for m in range(len(calcs)):
            mae.append(dict(member=f"baseline_b{m + 1}", pool=pool, force_MAE_meV_A=1000 * err[m] / n))
        print(f"[{time.time() - t0:6.0f}s] {pool}: {n} frames", flush=True)
    scores = {"bootstrap": np.concatenate(boot), "seeds4": np.concatenate(seeds)}
    assert len(scores["bootstrap"]) == len(data.Z)
    for k in scores:
        scores[k][~data.mobile] = np.nan
    rows = [evaluate(data, s, k) for k, s in scores.items()]
    for name, rr in [("metrics.csv", rows), ("member_mae.csv", mae)]:
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
    np.savez_compressed(out / "atom_scores.npz", **{f"score_{k}": v for k, v in scores.items()})
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
