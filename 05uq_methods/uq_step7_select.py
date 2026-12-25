"""Step 7: turn UQ scores into a batch of frames to label (selection strategies).

Retrospective active-learning set-up (no new DFT needed; all candidates are already labelled):
  start model   baseline (trained on 428 original_AIMD frames)
  candidates    the 87 frames the real H_transfer and plateau stages trained on:
                H_transfer_pool train_indices (35) + plateau_pool train_indices (52)
  held out      H_transfer valid (7, one whole scan), plateau valid (6, last 3 per trajectory),
                original_test (333). Never selectable.
  budget        B = 20 frames per strategy (one batch)

Strategies, FIXED BEFORE ANY RESULTS WERE SEEN (25 Dec 2026):
  random_s{0,1,2}   uniform random (numpy default_rng(seed)), the control
  top_<m>           20 highest frame-max scores, for m in TOP_METHODS
  div_<m>           greedy score x diversity: first the top frame, then repeatedly the frame
                    maximising norm_score(f) * d_min(f) / max(d_min), d_min = distance to the
                    already selected frames in frame-descriptor space (per-element mean of
                    standardised descriptors, H|O|Au concatenated), for m in DIV_METHODS
  eig_frame         greedy expected information gain of a Bayesian linear model on the frame
                    last-layer features Phi (energy LLPR model): gain = log(1 + Phi^T C^-1 Phi),
                    then C += Phi Phi^T. C starts from the training frames + chosen regulariser.
  eig_atom          same with per-atom features: gain = logdet(I + C^-1/2 A^T A C^-1/2), A = the
                    frame's mobile-atom features; C starts from all training atoms (+ 1e-6 rel. reg.)
  all87             every candidate (upper reference)
Outputs (results/step7/, refuses to overwrite):
  selections.json    {strategy: [[pool, frame], ...]} in pick order
  overview.csv       per strategy: how many Htr/plateau frames, and the (retrospective) mean
                     max-force error of the picked frames; this uses labels only for reporting
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from uq_common import HERE, MOBILE, ROOT

TOP_METHODS = ["committee", "knn5", "mahal", "gmm", "llpr_frame", "lpr_atom", "gp_var", "gp_err"]
DIV_METHODS = ["committee", "gp_var"]
B = 20


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "results/step7"))
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; refusing to overwrite.")
    out.mkdir(parents=True, exist_ok=True)

    s1 = np.load(HERE / "results/step1/atom_scores.npz", allow_pickle=True)
    s3 = np.load(HERE / "results/step3/atom_scores.npz", allow_pickle=True)
    Z, frame, split = s1["Z"], s1["frame"], s1["frame_split"]
    pool, src = s1["frame_pool"], s1["frame_src"]
    n = len(split)
    mobile = np.isin(Z, MOBILE)
    scores = {k[6:]: s1[k] for k in s1.files if k.startswith("score_")}
    scores.update({k[6:]: s3[k] for k in s3.files if k.startswith("score_")})

    def fmax(x):
        o = np.full(n, -np.inf)
        m = mobile & np.isfinite(x)
        np.maximum.at(o, frame[m], x[m])
        return o

    manifest = json.loads((ROOT / "02MACE_training/split_manifest.json").read_text())
    cand_set = {("H_transfer_pool", i) for i in manifest["H_transfer"]["train_indices"]} | \
               {("plateau_pool", i) for i in manifest["active_learning"]["train_indices"]}
    cand = np.array([(pool[f], int(src[f])) in cand_set for f in range(n)])
    ci = np.where(cand)[0]
    assert len(ci) == 87, len(ci)
    ferr = fmax(s1["err"])

    # frame descriptors for diversity
    from uq_common import Data
    data = Data()
    assert np.array_equal(data.Z, Z) and np.array_equal(data.frame, frame)
    feats = []
    for z in MOBILE:
        el = data.Z == z
        ref = el & data.is_train_atom
        X = (data.desc - data.desc[ref].mean(0)) / np.maximum(data.desc[ref].std(0), 1e-12)
        sums = np.zeros((n, X.shape[1]))
        np.add.at(sums, frame[el], X[el])
        feats.append(sums / np.bincount(frame[el], minlength=n)[:, None])
    Fd = np.concatenate(feats, 1)

    sel = {}
    for s in range(3):
        sel[f"random_s{s}"] = list(np.random.default_rng(s).choice(ci, B, replace=False))
    for m in TOP_METHODS:
        fs = fmax(scores[m])[ci]
        sel[f"top_{m}"] = list(ci[np.argsort(-fs, kind="stable")[:B]])
    for m in DIV_METHODS:
        fs = fmax(scores[m])[ci]
        ns = (fs - fs.min()) / (fs.max() - fs.min())
        picked = [int(np.argmax(fs))]
        while len(picked) < B:
            dmin = np.min(np.linalg.norm(Fd[ci][:, None] - Fd[ci][picked][None], axis=2), 1)
            obj = ns * dmin / dmin.max()
            obj[picked] = -np.inf
            picked.append(int(np.argmax(obj)))
        sel[f"div_{m}"] = list(ci[picked])

    # expected information gain, last-layer Bayesian linear model
    phi = s1["phi"]
    trf = split == "train"
    Phi = np.zeros((n, phi.shape[1]))
    np.add.at(Phi, frame, phi)
    with open(HERE / "results/step1/sensitivity.csv") as f:
        rel = float(next(r["rel_reg"] for r in csv.DictReader(f) if r["method"] == "llpr_chosen"))
    A = Phi[trf].T @ Phi[trf]
    C = A + rel * np.trace(A) / len(A) * np.eye(len(A))
    left, picked = list(ci), []
    for _ in range(B):
        Ci = np.linalg.inv(C)
        g = [np.log1p(Phi[f] @ Ci @ Phi[f]) for f in left]
        f = left.pop(int(np.argmax(g)))
        picked.append(f)
        C = C + np.outer(Phi[f], Phi[f])
    sel["eig_frame"] = picked
    tra = data.is_train_atom & mobile
    Ca = phi[tra].T @ phi[tra]
    Ca = Ca + 1e-6 * np.trace(Ca) / len(Ca) * np.eye(len(Ca))
    blocks = {f: phi[(frame == f) & mobile] for f in ci}
    left, picked = list(ci), []
    for _ in range(B):
        w, V = np.linalg.eigh(Ca)
        Cm12 = V @ np.diag(w ** -0.5) @ V.T
        g = [np.linalg.slogdet(np.eye(len(Ca)) + Cm12 @ blocks[f].T @ blocks[f] @ Cm12)[1] for f in left]
        f = left.pop(int(np.argmax(g)))
        picked.append(f)
        Ca = Ca + blocks[f].T @ blocks[f]
    sel["eig_atom"] = picked
    sel["all87"] = list(ci)

    js = {k: [[str(pool[f]), int(src[f])] for f in v] for k, v in sel.items()}
    (out / "selections.json").write_text(json.dumps(js, indent=1) + "\n")
    rows = []
    for k, v in sel.items():
        v = np.array(v)
        assert len(set(v.tolist())) == len(v) and cand[v].all()
        rows.append(dict(strategy=k, n=len(v), n_Htr=int((split[v] == "Htr").sum()),
                         n_plateau=int((split[v] == "plateau").sum()),
                         mean_Fmax_err_meV_A=1000 * ferr[v].mean(),
                         pool_mean_Fmax_err_meV_A=1000 * ferr[ci].mean()))
    with open(out / "overview.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
