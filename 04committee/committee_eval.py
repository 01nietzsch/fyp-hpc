"""Score frames with a committee of residual MACE models (query-by-committee).

Members: 02MACE_training/baseline (seed 0) + 02MACE_training/committee/baseline_s*/.
For each frame: every member predicts residual E/F; the fixed LR term is added back.
Uncertainty = spread of the member predictions. True error = committee-mean vs DFT.

Caveat: all members share the same fixed charge-response (LR) model, so this only
measures disagreement in the residual MACE part, not in the response branch.

Outputs (04committee/results/):
  per_frame.csv   one row per frame: uncertainty metrics and true errors
  summary.csv     per dataset: member/committee MAE, Spearman(uncertainty, error)
  topk.csv        candidate frames (H_transfer + plateau pools) ranked by uncertainty
  predictions.npz raw member predictions, for re-analysis without re-running models
"""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np
import torch
from ase.io import read
from mace.calculators import MACECalculator
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "02MACE_training"
DATASETS = [  # tag, source, is_candidate (not in baseline training)
    ("original_pool", "original_AIMD/train_pool", False),  # baseline train+valid
    ("original_test", "original_AIMD/test", False),
    ("H_transfer_pool", "H_transfer/pool", True),
    ("plateau_pool", "active_learning/pool", True),
]


def find_members():
    members = [("baseline_s0", TRAIN / "baseline/models/baseline.model")]
    for d in sorted((TRAIN / "committee").glob("baseline_s*")):
        members.append((d.name, d / "models" / f"{d.name}.model"))
    found = [(n, p) for n, p in members if p.is_file()]
    for n, p in members:
        if not p.is_file():
            print(f"WARNING: member {n} missing ({p}); skipped")
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-members", type=int, default=5)
    ap.add_argument("--max-frames", type=int, default=None, help="testing only: limit frames per dataset")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))

    members = find_members()
    if len(members) == 1 and args.min_members <= 1:  # smoke test: duplicate the single member
        members = members * 2
    if len(members) < args.min_members:
        raise SystemExit(f"Only {len(members)} members found; need {args.min_members}.")
    print("Members:", [n for n, _ in members])
    calcs = [MACECalculator(model_paths=str(p), device="cpu", default_dtype="float32") for _, p in members]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, summary, raw = [], [], {}
    for tag, source, candidate in DATASETS:
        frames = read(ROOT / "data" / (source + "_residual.xyz"), f":{args.max_frames or ''}")
        E = np.zeros((len(calcs), len(frames)))              # total energy per member
        F = [np.zeros((len(calcs), len(a), 3)) for a in frames]  # total forces per member
        for i, a in enumerate(frames):
            for m, calc in enumerate(calcs):
                b = a.copy()
                b.calc = calc
                E[m, i] = b.get_potential_energy() + a.info["LR_energy"]
                F[i][m] = b.get_forces() + a.arrays["LR_forces"]
        print(f"{tag}: {len(frames)} frames done", flush=True)

        member_F_err, comm_F_err = [[] for _ in calcs], []
        member_E_err, comm_E_err = [[] for _ in calcs], []
        for i, a in enumerate(frames):
            n = len(a)
            fd, ed = a.arrays["DFT_forces"], a.info["DFT_energy"]
            Fi = F[i]
            f_mean = Fi.mean(0)
            # per-atom force spread: sqrt(sum over xyz of variance across members)
            f_std = np.sqrt(Fi.var(0, ddof=1).sum(1))
            err = f_mean - fd
            err_norm = np.linalg.norm(err, axis=1)
            e_mean = E[:, i].mean()
            for m in range(len(calcs)):
                member_F_err[m].append(Fi[m] - fd)
                member_E_err[m].append((E[m, i] - ed) / n)
            comm_F_err.append(err)
            comm_E_err.append((e_mean - ed) / n)
            rows.append(dict(
                dataset=tag, frame=i, candidate=candidate, n_atoms=n,
                F_std_max_meV_A=1000 * f_std.max(),
                F_std_mean_meV_A=1000 * f_std.mean(),
                E_std_meV_atom=1000 * E[:, i].std(ddof=1) / n,
                F_err_max_meV_A=1000 * err_norm.max(),
                F_MAE_meV_A=1000 * np.abs(err).mean(),
                E_err_meV_atom=1000 * abs(e_mean - ed) / n,
                worst_atom_std=int(f_std.argmax()), worst_atom_err=int(err_norm.argmax()),
                worst_atom_species=a[int(f_std.argmax())].symbol,
            ))
        R = [r for r in rows if r["dataset"] == tag]
        s = dict(dataset=tag, frames=len(frames),
                 committee_E_MAE_meV_atom=1000 * np.mean(np.abs(comm_E_err)),
                 committee_F_MAE_meV_A=1000 * np.mean(np.abs(np.concatenate(comm_F_err))))
        for m, (name, _) in enumerate(members):
            s[f"{name}_F_MAE_meV_A"] = 1000 * np.mean(np.abs(np.concatenate(member_F_err[m])))
            s[f"{name}_E_MAE_meV_atom"] = 1000 * np.mean(np.abs(member_E_err[m]))
        s["mean_F_std_max_meV_A"] = np.mean([r["F_std_max_meV_A"] for r in R])
        s["spearman_Fstdmax_vs_Ferrmax"] = spearmanr([r["F_std_max_meV_A"] for r in R], [r["F_err_max_meV_A"] for r in R])[0]
        s["spearman_Fstdmean_vs_FMAE"] = spearmanr([r["F_std_mean_meV_A"] for r in R], [r["F_MAE_meV_A"] for r in R])[0]
        s["spearman_Estd_vs_Eerr"] = spearmanr([r["E_std_meV_atom"] for r in R], [r["E_err_meV_atom"] for r in R])[0]
        summary.append(s)
        raw[f"{tag}_E"] = E
        raw[f"{tag}_F"] = np.array(F, dtype=object)

    # pooled correlation over all frames (spans in- and out-of-distribution)
    pooled = dict(dataset="ALL", frames=len(rows),
                  spearman_Fstdmax_vs_Ferrmax=spearmanr([r["F_std_max_meV_A"] for r in rows], [r["F_err_max_meV_A"] for r in rows])[0],
                  spearman_Fstdmean_vs_FMAE=spearmanr([r["F_std_mean_meV_A"] for r in rows], [r["F_MAE_meV_A"] for r in rows])[0],
                  spearman_Estd_vs_Eerr=spearmanr([r["E_std_meV_atom"] for r in rows], [r["E_err_meV_atom"] for r in rows])[0])
    summary.append(pooled)

    def dump(name, data):
        keys = list(dict.fromkeys(k for d in data for k in d))
        with (out / name).open("w", newline="") as h:
            w = csv.DictWriter(h, fieldnames=keys)
            w.writeheader()
            w.writerows(data)

    dump("per_frame.csv", rows)
    dump("summary.csv", summary)
    cand = sorted((r for r in rows if r["candidate"]), key=lambda r: -r["F_std_max_meV_A"])
    dump("topk.csv", [dict(rank=k + 1, **r) for k, r in enumerate(cand)])
    np.savez_compressed(out / "predictions.npz", members=[n for n, _ in members], allow_pickle=True, **raw)
    for s in summary:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})


if __name__ == "__main__":
    main()
