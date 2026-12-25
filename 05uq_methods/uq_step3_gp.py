"""Step 3 UQ methods: Gaussian processes on the baseline's per-atom descriptors.

gp_var   Sparse GP (DTC/projected-process) posterior standard deviation, per element (H, O, Au),
         RBF kernel on standardised 64-d descriptors, fitted on ALL training atoms through
         M inducing points (farthest-point sampled). The variance depends only on where the
         training atoms are, not on any labels: high = far from what the model was trained on.
         Hyperparameters (length scale factor c, noise) chosen by frame Spearman on 'valid' only.
gp_err   Error regressor: kernel ridge / GP mean of log per-atom force error, trained on the
         47 'valid' frames (labelled, held out from baseline training, available before any
         candidate DFT). Regulariser chosen by 5-fold CV over valid frames. Its 'valid' metrics
         are in-sample, so its scores on valid atoms are set to NaN (excluded from every metric).
Outputs (results/step3/, refuses to overwrite): atom_scores.npz, metrics.csv, sensitivity.csv
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from uq_common import HERE, ELEMENT, MOBILE, Data, evaluate, rho

torch.set_default_dtype(torch.float64)


def standardise(X, ref):
    mu, sd = X[ref].mean(0), X[ref].std(0)
    sd[sd < 1e-12] = 1.0
    return (X - mu) / sd


def fps(X, M, seed=0):
    """Farthest-point sampling of M rows of X (torch)."""
    X = torch.tensor(X)
    g = torch.Generator().manual_seed(seed)
    idx = [int(torch.randint(len(X), (1,), generator=g))]
    d = torch.cdist(X, X[idx]).squeeze(1)
    for _ in range(M - 1):
        i = int(torch.argmax(d))
        idx.append(i)
        d = torch.minimum(d, torch.cdist(X, X[i:i + 1]).squeeze(1))
    return np.array(idx)


def rbf(A, B, ell):
    return torch.exp(-0.5 * torch.cdist(A, B) ** 2 / ell ** 2)


JITTER_USED = []


def safe_chol(K):
    """Cholesky with relative jitter increased x10 until it succeeds (1e-8 .. 1e-2 of mean diag)."""
    scale = float(torch.diagonal(K).mean())
    for j in [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]:
        L, info = torch.linalg.cholesky_ex(K + j * scale * torch.eye(len(K)))
        if int(info) == 0:
            JITTER_USED.append(j)
            return L
    raise RuntimeError("Cholesky failed even with 1e-2 relative jitter")


def gp_std(Xtr, Xq, Xm, ell, noise, block=8192):
    """DTC sparse-GP predictive std (signal variance 1) at Xq, training inputs Xtr, inducing Xm."""
    Xm, Xtr = torch.tensor(Xm), torch.tensor(Xtr)
    M = len(Xm)
    Kmm = rbf(Xm, Xm, ell)
    S = Kmm.clone()
    for s in range(0, len(Xtr), block):
        Kmn = rbf(Xm, Xtr[s:s + block], ell)
        S += Kmn @ Kmn.T / noise
    Lm = safe_chol(Kmm)
    Ls = safe_chol(S)
    out = []
    for s in range(0, len(Xq), block):
        Kmq = rbf(Xm, torch.tensor(Xq[s:s + block]), ell)
        a = torch.linalg.solve_triangular(Lm, Kmq, upper=False)
        b = torch.linalg.solve_triangular(Ls, Kmq, upper=False)
        var = 1.0 - (a ** 2).sum(0) + (b ** 2).sum(0)
        out.append(torch.sqrt(torch.clamp(var, min=1e-12)).numpy())
    return np.concatenate(out)


def krr_fit_predict(Xtr, y, Xq, ell, lam, Xm):
    """Nystrom kernel ridge: f(x) = k_xm alpha, alpha = (Kmn Knm + lam Kmm)^-1 Kmn y."""
    Xm, Xtr = torch.tensor(Xm), torch.tensor(Xtr)
    Kmn = rbf(Xm, Xtr, ell)
    Kmm = rbf(Xm, Xm, ell)
    A = Kmn @ Kmn.T + lam * Kmm + 1e-8 * torch.eye(len(Xm))
    alpha = torch.linalg.solve(A, Kmn @ torch.tensor(y))
    return np.concatenate([(rbf(torch.tensor(Xq[s:s + 8192]), Xm, ell) @ alpha).numpy()
                           for s in range(0, len(Xq), 8192)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "results/step3"))
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--M", type=int, default=1500, help="inducing points per element")
    ap.add_argument("--c-grid", default="0.25,0.5,1,2")
    ap.add_argument("--noise-grid", default="0.01,0.1,1")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; refusing to overwrite.")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

    data = Data(max_frames=args.max_frames)
    n, tr = len(data.Z), data.is_train_atom
    val_atoms = data.atom_split == "valid"
    cs = [float(c) for c in args.c_grid.split(",")]
    noises = [float(s) for s in args.noise_grid.split(",")]
    sens = []
    std = {(c, s): np.full(n, np.nan) for c in cs for s in noises}
    Xs, Xms, ells = {}, {}, {}
    for z in MOBILE:
        el = data.Z == z
        X = standardise(data.desc, el & tr)
        ref = X[el & tr]
        M = min(args.M, len(ref))
        sub = np.random.default_rng(0).choice(len(ref), min(len(ref), 20000), replace=False)
        Xm = ref[sub][fps(ref[sub], M)]
        med = float(torch.median(torch.pdist(torch.tensor(Xm[:1000]))))
        Xs[z], Xms[z] = X, Xm
        for c in cs:
            for s in noises:
                std[(c, s)][el] = gp_std(ref, X[el], Xm, c * med, s)
                sens.append(dict(method="gp_jitter", element=ELEMENT[z], c=c, noise=s,
                                 jitter_Kmm=JITTER_USED[-2], jitter_S=JITTER_USED[-1]))
        ells[z] = med
        log(f"{ELEMENT[z]}: GP std done for {len(cs) * len(noises)} settings (M={M}, median dist {med:.3g})")

    # choose (c, noise) on valid frames only
    fe = data.frame_max(data.err)
    v = data.frame_split == "valid"
    best, best_r = None, -np.inf
    for key, sc in std.items():
        sc2 = sc.copy()
        sc2[~data.mobile] = np.nan
        r = rho(data.frame_max(sc2)[v], fe[v])
        sens.append(dict(method="gp_var", c=key[0], noise=key[1], frame_rho_valid=r))
        log(f"gp_var c={key[0]} noise={key[1]}: valid frame rho {r:.3f}")
        if best is None or r > best_r:
            best, best_r = key, r
    scores = {"gp_var": std[best]}
    sens.append(dict(method="gp_var_chosen", c=best[0], noise=best[1], frame_rho_valid=best_r))

    # error regressor on valid atoms, per element; lambda by 5-fold CV over valid frames
    gp_err = np.full(n, np.nan)
    vframes = np.where(v)[0]
    folds = np.array_split(np.random.default_rng(0).permutation(vframes), 5)
    for z in MOBILE:
        el = data.Z == z
        X, Xm, ell = Xs[z], Xms[z], best[0] * ells[z]
        idx_v = np.where(el & val_atoms)[0]
        y = np.log(data.err[idx_v] + 1e-4)
        best_lam, best_cv = 1.0, -np.inf
        for lam in [1e-3, 1e-2, 1e-1, 1, 10, 100]:
            preds = np.empty(len(idx_v))
            for f in folds:
                te = np.isin(data.frame[idx_v], f)
                preds[te] = krr_fit_predict(X[idx_v[~te]], y[~te], X[idx_v[te]], ell, lam, Xm)
            r = rho(preds, y)
            sens.append(dict(method="gp_err", element=ELEMENT[z], lam=lam, cv_atom_rho=r))
            if r > best_cv:
                best_lam, best_cv = lam, r
        gp_err[el] = krr_fit_predict(X[idx_v], y, X[el], ell, best_lam, Xm)
        sens.append(dict(method="gp_err_chosen", element=ELEMENT[z], lam=best_lam, cv_atom_rho=best_cv))
        log(f"{ELEMENT[z]}: gp_err lambda={best_lam} (CV atom rho {best_cv:.3f})")
    gp_err[val_atoms] = np.nan  # in-sample on valid: blank so no metric can use it
    scores["gp_err"] = gp_err
    for k in scores:
        scores[k][~data.mobile] = np.nan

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
    np.savez_compressed(out / "atom_scores.npz", **{f"score_{k}": v for k, v in scores.items()})
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    log("done")


if __name__ == "__main__":
    main()
