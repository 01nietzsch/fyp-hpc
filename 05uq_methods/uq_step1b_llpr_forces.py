"""Step 1b: last-layer prediction rigidity (LLPR) for FORCES (Bigi et al. 2024, with force terms).

The baseline's energy is linear in the summed last-layer features Phi (48 per frame; see
uq_common.last_layer_features), E = theta . Phi + E0. So the force on atom i, direction a, is
  F_ia = -theta . g_ia,  g_ia = dPhi / dr_ia   (48-vector per atom and direction).
Bayesian linear model on theta, trained on energies AND forces of the 428 training frames:
  C = sum_frames [ Phi Phi^T / N^2  +  sum_ia g_ia g_ia^T / (3N) ]  +  lam * mean_eig * I
(energy and force terms weighted per atom / per component as in MACE's 'ef' loss with weights 1).
Per-atom force uncertainty:  sigma_i^2 = alpha^2 * sum_a g_ia^T C^-1 g_ia.
lam chosen by force-component NLL on the 47 'valid' frames (alpha^2 fitted in closed form there).

Score saved: llpr_force (sigma_i, per atom). Outputs (results/step1b/, refuses to overwrite):
atom_scores.npz, metrics.csv, sensitivity.csv, and gradient features are NOT saved (too large).
"""
import argparse
import csv
import os
import time
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import torch

from uq_common import HERE, MODEL, POOLS, ROOT, Data, evaluate

torch.set_default_dtype(torch.float64)


def frame_gradients(calc, model, atoms):
    """Return Phi (48,) and G (N, 3, 48) = dPhi/dr for one frame."""
    batch = calc._atoms_to_batch(atoms).to_dict()
    batch["positions"].requires_grad_(True)
    cap = {}
    hooks = [r.register_forward_hook(lambda m, i, o, k=k: cap.__setitem__(k, i[0]))
             for k, r in enumerate(model.readouts)]
    model(batch, training=False, compute_force=False)
    for h in hooks:
        h.remove()
    scale = float(model.scale_shift.scale)
    x1 = cap[0][:, :32]
    hdn = model.readouts[1].non_linearity(model.readouts[1].linear_1(cap[1]))
    phi = scale * torch.cat([x1 / np.sqrt(32), hdn / np.sqrt(16)], 1)
    Phi = phi.sum(0)
    G = torch.autograd.grad(Phi, batch["positions"], grad_outputs=torch.eye(len(Phi)),
                            is_grads_batched=True)[0]  # (48, N, 3)
    return Phi.detach().numpy(), G.permute(1, 2, 0).detach().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "results/step1b"))
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; refusing to overwrite.")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    from ase.io import read
    from mace.calculators import MACECalculator
    calc = MACECalculator(model_paths=str(MODEL), device="cpu", default_dtype="float64")
    model = calc.models[0]
    for p in model.parameters():
        p.requires_grad_(False)
    data = Data(max_frames=args.max_frames)

    Phis, Gs = [], []
    for pool, (src, _) in POOLS.items():
        frames = read(ROOT / src, ":")
        n = len(frames) if args.max_frames is None else min(args.max_frames, len(frames))
        for i in range(n):
            P, G = frame_gradients(calc, model, frames[i])
            Phis.append(P)
            Gs.append(G)
        print(f"[{time.time() - t0:7.0f}s] {pool}: {n} frames", flush=True)
    split = data.frame_split
    d = Phis[0].shape[0]
    A = np.zeros((d, d))
    for f in np.where(split == "train")[0]:
        N = Gs[f].shape[0]
        g = Gs[f].reshape(-1, d)
        A += np.outer(Phis[f], Phis[f]) / N ** 2 + g.T @ g / (3 * N)
    base = np.trace(A) / d

    # force-component residuals of the baseline on valid frames, for alpha/lam choice
    pred = np.load(ROOT / "04committee/results/predictions.npz", allow_pickle=True)
    b0 = [str(m) for m in pred["members"]].index("baseline_s0")
    resid = {}
    for pool, (src, _) in POOLS.items():
        if pool != "original_pool":
            continue
        frames = read(ROOT / src, ":")
        Fp = np.asarray(pred[f"{pool}_F"], dtype=float)
        for f in np.where((split == "valid") & (data.frame_pool == pool))[0]:
            i = data.frame_src[f]
            resid[f] = Fp[i, b0] - frames[i].arrays["DFT_forces"]  # (N, 3)
    sens, best = [], None
    for rel in [1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e0]:
        Ci = np.linalg.inv(A + rel * base * np.eye(d))
        s2, r2 = [], []
        for f, r in resid.items():
            g = Gs[f]  # (N, 3, d)
            s2.append(np.einsum("nak,kl,nal->na", g, Ci, g).ravel())
            r2.append((r ** 2).ravel())
        s2, r2 = np.concatenate(s2), np.concatenate(r2)
        a2 = np.mean(r2 / s2)
        nll = np.mean(0.5 * np.log(2 * np.pi * a2 * s2) + r2 / (2 * a2 * s2))
        sens.append(dict(rel_reg=rel, alpha2=a2, valid_force_nll=nll))
        print(f"rel_reg={rel:g}: alpha^2={a2:.3g}, valid force NLL={nll:.4f}", flush=True)
        if best is None or nll < best[1]:
            best = (rel, nll, a2)
    Ci = np.linalg.inv(A + best[0] * base * np.eye(d))
    sigma = np.concatenate([np.sqrt(best[2] * np.einsum("nak,kl,nal->n", g, Ci, g)) for g in Gs])
    assert len(sigma) == len(data.Z)
    sigma[~data.mobile] = np.nan
    sens.append(dict(rel_reg=best[0], alpha2=best[2], valid_force_nll=best[1], chosen=True))
    row = evaluate(data, sigma, "llpr_force")
    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    with open(out / "sensitivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rel_reg", "alpha2", "valid_force_nll", "chosen"])
        w.writeheader()
        w.writerows(sens)
    np.savez_compressed(out / "atom_scores.npz", score_llpr_force=sigma)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    print(f"[{time.time() - t0:7.0f}s] done")


if __name__ == "__main__":
    main()
