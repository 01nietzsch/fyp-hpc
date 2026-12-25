"""Step 1 UQ methods: descriptor-space distance/density and last-layer Bayesian (LLPR/LPR).

All scores are per atom, higher = less trustworthy, fitted ONLY on the 428 frames the baseline
was trained on ("train" split). Hyperparameters are chosen without looking at test/Htr/plateau:
  kNN k: reported for 1, 5, 20 (default 5, fixed in advance)
  GMM components K: lowest BIC on the training atoms, per element, from {1, 2, 4, 8, 16}
  LLPR regulariser: lowest energy NLL on the 47 'valid' frames, from a grid

Methods (per element = fitted separately for H, O, Au; Ne is a frozen wall and is skipped)
  knn{k}           mean Euclidean distance to the k nearest training atoms (standardised descriptors)
  mahal            Mahalanobis distance to the training atoms (Gaussian, Ledoit-Wolf-style shrinkage)
  gmm              negative log-density under a Gaussian mixture fitted to training atoms
  llpr_frame       last-layer prediction rigidity, frame energy: sqrt(Phi^T C^-1 Phi), C from
                   training frame features (Bigi et al. 2024). One value per frame (given to its atoms).
  lpr_atom         local prediction rigidity: sqrt(phi_i^T C^-1 phi_i), same C (Chong et al. 2023)
  ll_mahal         Mahalanobis distance in last-layer feature space, per element
  committee        5-member committee force spread (04committee, reference method)
Outputs (results/step1/, refuses to overwrite):
  atom_scores.npz    every per-atom score + error + identifiers
  frame_scores.csv   per frame: split, max error, max score per method
  metrics.csv        evaluate() row per method (see uq_common.evaluate)
  sensitivity.csv    hyperparameter grids
"""
import argparse
import csv
import time

import numpy as np
import torch

from uq_common import HERE, ELEMENT, MOBILE, Data, evaluate, last_layer_features

torch.set_default_dtype(torch.float64)


def standardise(X, ref):
    mu, sd = X[ref].mean(0), X[ref].std(0)
    sd[sd < 1e-12] = 1.0
    return (X - mu) / sd


def knn_dist(ref, qry, ks, block=4096):
    """Mean distance to the k nearest rows of ref, for each row of qry. Brute force in torch."""
    R = torch.tensor(ref)
    out = {k: np.empty(len(qry)) for k in ks}
    kmax = max(ks)
    for s in range(0, len(qry), block):
        Q = torch.tensor(qry[s:s + block])
        d = torch.cdist(Q, R)
        top = torch.topk(d, kmax, dim=1, largest=False).values.numpy()
        for k in ks:
            out[k][s:s + block] = top[:, :k].mean(1)
    return out


def shrunk_cov(X):
    """Covariance with a simple Ledoit-Wolf shrinkage towards a scaled identity."""
    Xc = X - X.mean(0)
    n, p = Xc.shape
    S = Xc.T @ Xc / n
    mu = np.trace(S) / p
    d2 = ((S - mu * np.eye(p)) ** 2).sum()
    # mean_k ||x_k x_k^T - S||_F^2 = mean_k ||x_k||^4 - ||S||_F^2  (exact identity)
    b2 = min(d2, (np.mean((Xc ** 2).sum(1) ** 2) - (S ** 2).sum()) / n)
    shrink = b2 / d2 if d2 > 0 else 1.0
    return (1 - shrink) * S + shrink * mu * np.eye(p), shrink


def mahal(ref, qry):
    C, shrink = shrunk_cov(ref)
    L = np.linalg.cholesky(C)
    D = np.linalg.solve(L, (qry - ref.mean(0)).T)
    return np.sqrt((D ** 2).sum(0)), shrink


class GMM:
    """Full-covariance Gaussian mixture fitted by EM (torch, float64). k-means++ start."""

    def __init__(self, K, reg=1e-4, iters=200, tol=1e-6, seed=0):
        self.K, self.reg, self.iters, self.tol, self.seed = K, reg, iters, tol, seed

    def _logp(self, X):
        out = []
        for k in range(self.K):
            L = self.chol[k]
            D = torch.linalg.solve_triangular(L, (X - self.mu[k]).T, upper=False)
            logdet = 2 * torch.log(torch.diagonal(L)).sum()
            out.append(-0.5 * (D ** 2).sum(0) - 0.5 * logdet - 0.5 * X.shape[1] * np.log(2 * np.pi))
        return torch.stack(out, 1) + torch.log(self.w)

    def fit(self, Xn):
        X = torch.tensor(Xn)
        n, p = X.shape
        g = torch.Generator().manual_seed(self.seed)
        centres = [X[torch.randint(n, (1,), generator=g)].squeeze(0)]
        for _ in range(1, self.K):
            d = torch.cdist(X, torch.stack(centres)).min(1).values ** 2
            centres.append(X[torch.multinomial(d / d.sum(), 1, generator=g)].squeeze(0))
        lab = torch.cdist(X, torch.stack(centres)).argmin(1)
        R = torch.nn.functional.one_hot(lab, self.K).double()
        prev = -np.inf
        for it in range(self.iters):
            Nk = R.sum(0) + 1e-10
            self.w = Nk / n
            self.mu = (R.T @ X) / Nk[:, None]
            covs = []
            for k in range(self.K):
                Xc = X - self.mu[k]
                covs.append((R[:, k, None] * Xc).T @ Xc / Nk[k] + self.reg * torch.eye(p))
            self.chol = [torch.linalg.cholesky(c) for c in covs]
            lp = self._logp(X)
            ll = torch.logsumexp(lp, 1)
            R = torch.exp(lp - ll[:, None])
            cur = ll.mean().item()
            if abs(cur - prev) < self.tol:
                break
            prev = cur
        self.mean_ll, self.n_iter = cur, it + 1
        npar = self.K - 1 + self.K * p + self.K * p * (p + 1) / 2
        self.bic = -2 * cur * n + npar * np.log(n)
        return self

    def nll(self, Xn, block=20000):
        X = torch.tensor(Xn)
        return np.concatenate([-torch.logsumexp(self._logp(X[s:s + block]), 1).numpy()
                               for s in range(0, len(X), block)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "results/step1"))
    ap.add_argument("--max-frames", type=int, default=None, help="test mode: first N frames per pool")
    ap.add_argument("--gmm-K", default="1,2,4,8,16")
    args = ap.parse_args()
    from pathlib import Path
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; refusing to overwrite.")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

    data = Data(max_frames=args.max_frames)
    log(f"loaded {data.n_frames} frames, {len(data.Z)} atoms; splits:",
        {s: int((data.frame_split == s).sum()) for s in np.unique(data.frame_split)})
    n = len(data.Z)
    scores, sens = {}, []
    tr = data.is_train_atom

    # ---- descriptor-space methods, per element ----
    ks = [1, 5, 20]
    for k in ks:
        scores[f"knn{k}"] = np.full(n, np.nan)
    scores["mahal"] = np.full(n, np.nan)
    scores["gmm"] = np.full(n, np.nan)
    gmm_K = [int(k) for k in args.gmm_K.split(",")]
    for z in MOBILE:
        el = data.Z == z
        X = standardise(data.desc, el & tr)
        ref, qi = X[el & tr], np.where(el & ~tr)[0]
        kd = knn_dist(ref, X[qi], ks)
        for k in ks:
            scores[f"knn{k}"][qi] = kd[k]
        md, shrink = mahal(ref, X[el])
        scores["mahal"][el] = md
        best = None
        for K in gmm_K:
            g = GMM(K).fit(ref)
            sens.append(dict(method="gmm", element=ELEMENT[z], K=K, bic=g.bic, mean_ll=g.mean_ll, iters=g.n_iter))
            log(f"GMM {ELEMENT[z]} K={K}: BIC {g.bic:.4g}, iters {g.n_iter}")
            if best is None or g.bic < best.bic:
                best = g
        scores["gmm"][el] = best.nll(X[el])
        sens.append(dict(method="gmm_chosen", element=ELEMENT[z], K=best.K, bic=best.bic))
        sens.append(dict(method="mahal", element=ELEMENT[z], shrinkage=shrink))
        log(f"{ELEMENT[z]}: kNN/Mahalanobis/GMM done (ref {len(ref)} atoms, GMM K={best.K})")

    # ---- last-layer methods ----
    phi, theta = last_layer_features(data)
    Phi = np.zeros((data.n_frames, phi.shape[1]))
    np.add.at(Phi, data.frame, phi)
    trf = data.frame_split == "train"
    A = Phi[trf].T @ Phi[trf]
    base = np.trace(A) / len(A)
    val = data.frame_split == "valid"
    eerr = data.frame_E_err
    best_lam, best_nll = None, np.inf
    for rel in [1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e0]:
        Cinv = np.linalg.inv(A + rel * base * np.eye(len(A)))
        s2 = np.einsum("fi,ij,fj->f", Phi, Cinv, Phi)
        # calibrate alpha^2 on valid frames (closed-form ML), then score valid NLL
        a2 = np.mean(eerr[val] ** 2 / s2[val])
        nll = np.mean(0.5 * np.log(2 * np.pi * a2 * s2[val]) + eerr[val] ** 2 / (2 * a2 * s2[val]))
        sens.append(dict(method="llpr", rel_reg=rel, alpha2=a2, valid_energy_nll=nll))
        log(f"LLPR rel_reg={rel:g}: alpha^2={a2:.3g}, valid NLL={nll:.4f}")
        if nll < best_nll:
            best_lam, best_nll = rel, nll
    Cinv = np.linalg.inv(A + best_lam * base * np.eye(len(A)))
    s2f = np.einsum("fi,ij,fj->f", Phi, Cinv, Phi)
    scores["llpr_frame"] = np.sqrt(s2f)[data.frame]
    scores["lpr_atom"] = np.sqrt(np.einsum("ai,ij,aj->a", phi, Cinv, phi))
    sens.append(dict(method="llpr_chosen", rel_reg=best_lam))
    scores["ll_mahal"] = np.full(n, np.nan)
    for z in MOBILE:
        el = data.Z == z
        P = standardise(phi, el & tr)
        scores["ll_mahal"][el], _ = mahal(P[el & tr], P[el])
    log("last-layer methods done")

    scores["committee"] = data.committee_std.copy()
    for k in scores:
        scores[k][~data.mobile] = np.nan

    # ---- outputs ----
    rows = [evaluate(data, s, k) for k, s in scores.items()]
    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = sorted({k for r in sens for k in r})
    with open(out / "sensitivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(sens)
    fe = data.frame_max(data.err)
    fmax = {k: data.frame_max(s) for k, s in scores.items()}
    with open(out / "frame_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pool", "frame", "split", "F_err_max_meV_A", "E_err_meV_atom"] + [f"{k}_max" for k in scores])
        for i in range(data.n_frames):
            w.writerow([data.frame_pool[i], data.frame_src[i], data.frame_split[i], f"{1000 * fe[i]:.3f}",
                        f"{1000 * data.frame_E_err[i] / 260:.4f}"] + [f"{fmax[k][i]:.6g}" for k in scores])
    np.savez_compressed(out / "atom_scores.npz", err=data.err, Z=data.Z, frame=data.frame,
                        frame_pool=data.frame_pool, frame_src=data.frame_src, frame_split=data.frame_split,
                        phi=phi, **{f"score_{k}": v for k, v in scores.items()})
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    log("done")


if __name__ == "__main__":
    main()
