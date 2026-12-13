"""Extra analysis + figures for the committee report (reads existing results only).

Inputs : 04committee/results/{per_frame.csv,summary.csv,predictions.npz}, data/*_residual.xyz
Outputs: 04committee/report/figs/*.pdf and 04committee/report/numbers.tex (LaTeX macros/tables)
Runtime: a few seconds; safe on a login node.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ase.io import read
from scipy.stats import mannwhitneyu, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RES = HERE.parent / "results"
FIG = HERE / "figs"
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(0)

DS = ["original_pool", "original_test", "H_transfer_pool", "plateau_pool"]
LABEL = {"original_pool": "Train pool", "original_test": "Test",
         "H_transfer_pool": "H-transfer pool", "plateau_pool": "Plateau pool"}
COLOR = {"original_pool": "#9aa5b1", "original_test": "#3b6ea8",
         "H_transfer_pool": "#d1495b", "plateau_pool": "#e8a33d"}
SRC = {"original_pool": "original_AIMD/train_pool", "original_test": "original_AIMD/test",
       "H_transfer_pool": "H_transfer/pool", "plateau_pool": "active_learning/pool"}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})

pf = pd.read_csv(RES / "per_frame.csv")
sm = pd.read_csv(RES / "summary.csv").set_index("dataset")
tex = []  # lines for numbers.tex


def macro(name, val, fmt="{:.2f}"):
    tex.append(rf"\newcommand{{\{name}}}{{{fmt.format(val)}}}")


def boot_spearman(x, y, n=2000):
    idx = rng.integers(0, len(x), (n, len(x)))
    vals = [spearmanr(x[i], y[i])[0] for i in idx]
    return np.percentile(vals, [2.5, 97.5])


def auc(pos, neg):
    """ROC AUC = P(score_pos > score_neg), via Mann-Whitney U."""
    return mannwhitneyu(pos, neg, alternative="two-sided").statistic / (len(pos) * len(neg))


# ---------------------------------------------------------------- 1. accuracy table
rows = []
for d in DS:
    s = sm.loc[d]
    mem = [s[f"baseline_s{k}_F_MAE_meV_A"] for k in range(5)]
    memE = [s[f"baseline_s{k}_E_MAE_meV_atom"] for k in range(5)]
    rows.append(rf"{LABEL[d]} & {int(s.frames)} & {np.mean(mem):.1f} $\pm$ {np.std(mem, ddof=1):.1f} & "
                rf"{s.committee_F_MAE_meV_A:.1f} & {100 * (1 - s.committee_F_MAE_meV_A / np.mean(mem)):.0f}\,\% & "
                rf"{np.mean(memE):.2f} & {s.committee_E_MAE_meV_atom:.2f} \\")
tex.append(r"\newcommand{\TabAccuracy}{" + "\n".join(rows) + "}")

# ---------------------------------------------------------------- 2. correlation table (+ bootstrap CI)
rows = []
for d in DS + ["ALL"]:
    g = pf if d == "ALL" else pf[pf.dataset == d]
    cells = []
    for u, e in [("F_std_max_meV_A", "F_err_max_meV_A"), ("F_std_mean_meV_A", "F_MAE_meV_A"),
                 ("E_std_meV_atom", "E_err_meV_atom")]:
        x, y = g[u].to_numpy(), g[e].to_numpy()
        r = spearmanr(x, y)[0]
        lo, hi = boot_spearman(x, y)
        cells.append(rf"{r:.2f} \scriptsize[{lo:.2f}, {hi:.2f}]")
    name = "All frames" if d == "ALL" else LABEL[d]
    rows.append(f"{name} & {len(g)} & " + " & ".join(cells) + r" \\")
tex.append(r"\newcommand{\TabSpearman}{" + "\n".join(rows) + "}")

# ---------------------------------------------------------------- 3. detection: thresholds from the test set
test = pf[pf.dataset == "original_test"]
thr_std = np.percentile(test.F_std_max_meV_A, 95)
thr_err = np.percentile(test.F_err_max_meV_A, 95)
macro("ThrStd", thr_std, "{:.0f}")
macro("ThrErr", thr_err, "{:.0f}")
rows = []
for d in DS:
    g = pf[pf.dataset == d]
    flag = g.F_std_max_meV_A > thr_std
    bad = g.F_err_max_meV_A > thr_err
    prec = (flag & bad).sum() / max(flag.sum(), 1)
    rec = (flag & bad).sum() / max(bad.sum(), 1)
    rows.append(rf"{LABEL[d]} & {100 * flag.mean():.0f}\,\% & {100 * bad.mean():.0f}\,\% & "
                rf"{(flag & bad).sum()}/{bad.sum()} & {'--' if flag.sum() == 0 else f'{100 * prec:.0f}\\,\\%'} & "
                rf"{'--' if bad.sum() == 0 else f'{100 * rec:.0f}\\,\\%'} \\")
    macro(f"Flag{d.replace('_', '').replace('original', 'orig')}", 100 * flag.mean(), "{:.0f}")
    macro(f"Bad{d.replace('_', '').replace('original', 'orig')}", 100 * bad.mean(), "{:.0f}")
tex.append(r"\newcommand{\TabDetect}{" + "\n".join(rows) + "}")

# AUC: can uncertainty (and, for reference, true error) tell each candidate pool apart from the test set?
rows = []
for d in ["H_transfer_pool", "plateau_pool"]:
    g = pf[pf.dataset == d]
    a_std = auc(g.F_std_max_meV_A, test.F_std_max_meV_A)
    a_stdm = auc(g.F_std_mean_meV_A, test.F_std_mean_meV_A)
    a_err = auc(g.F_err_max_meV_A, test.F_err_max_meV_A)
    a_mae = auc(g.F_MAE_meV_A, test.F_MAE_meV_A)
    rows.append(rf"{LABEL[d]} & {a_std:.2f} & {a_stdm:.2f} & {a_err:.2f} & {a_mae:.2f} \\")
    key = "H" if d.startswith("H") else "P"
    macro(f"AucStd{key}", a_std)
    macro(f"AucStdMean{key}", a_stdm)
    macro(f"AucErr{key}", a_err)
    macro(f"AucMAE{key}", a_mae)
tex.append(r"\newcommand{\TabAUC}{" + "\n".join(rows) + "}")

# ---------------------------------------------------------------- 4. top-k selection among candidates
cand = pf[pf.candidate].copy()
by_std = cand.sort_values("F_std_max_meV_A", ascending=False).reset_index(drop=True)
by_err = cand.sort_values("F_err_max_meV_A", ascending=False).reset_index(drop=True)
rows = []
for k in [10, 20, 30, 50]:
    top = by_std.head(k)
    nH = (top.dataset == "H_transfer_pool").sum()
    overlap = len(set(top.index.map(lambda i: (top.dataset[i], top.frame[i]))) &
                  set(zip(by_err.head(k).dataset, by_err.head(k).frame)))
    rows.append(rf"{k} & {nH} & {k - nH} & {top.F_err_max_meV_A.mean():.0f} & "
                rf"{by_err.head(k).F_err_max_meV_A.mean():.0f} & {overlap}/{k} \\")
tex.append(r"\newcommand{\TabTopK}{" + "\n".join(rows) + "}")
macro("CandMeanErr", cand.F_err_max_meV_A.mean(), "{:.0f}")
first_plateau = int(by_std.index[by_std.dataset == "plateau_pool"][0]) + 1
macro("FirstPlateauRank", first_plateau, "{:d}")
macro("NCand", len(cand), "{:d}")

# ---------------------------------------------------------------- 5. atom-level: species + calibration
npz = np.load(RES / "predictions.npz", allow_pickle=True)
atom = []
for d in DS:
    frames = read(ROOT / "data" / (SRC[d] + "_residual.xyz"), ":")
    F = np.asarray(npz[f"{d}_F"].tolist(), dtype=float)  # (frames, members, atoms, 3)
    for i, a in enumerate(frames):
        Fi = F[i]  # stored member forces already include the LR term
        std = np.sqrt(Fi.var(0, ddof=1).sum(1)) * 1000
        err = np.linalg.norm(Fi.mean(0) - a.arrays["DFT_forces"], axis=1) * 1000
        atom.append(pd.DataFrame(dict(dataset=d, frame=i, sp=a.get_chemical_symbols(), std=std, err=err)))
atom = pd.concat(atom, ignore_index=True)

rows = []
for d in DS:
    g = atom[atom.dataset == d]
    cells = []
    for sp in ["Au", "O", "H"]:
        h = g[g.sp == sp]
        cells.append(f"{h.err.mean():.0f} / {h['std'].mean():.0f}")
    worst = pf[pf.dataset == d].worst_atom_species.value_counts(normalize=True)
    same = (pf[pf.dataset == d].worst_atom_std == pf[pf.dataset == d].worst_atom_err).mean()
    rows.append(rf"{LABEL[d]} & " + " & ".join(cells) +
                rf" & {100 * worst.get('H', 0):.0f}\,\% & {100 * same:.0f}\,\% \\")
tex.append(r"\newcommand{\TabSpecies}{" + "\n".join(rows) + "}")

# calibration ratio (error / std) per dataset, atom level
rows = []
for d in DS:
    g = atom[atom.dataset == d]
    z = g.err / g["std"]
    rows.append(rf"{LABEL[d]} & {np.median(z):.2f} & {100 * (z > 3).mean():.0f}\,\% \\")
    macro(f"Zmed{d.replace('_', '').replace('original', 'orig')}", np.median(z))
tex.append(r"\newcommand{\TabCalib}{" + "\n".join(rows) + "}")

# ---------------------------------------------------------------- figures
# Fig 1: frame-level scatter
fig, ax = plt.subplots(figsize=(4.6, 3.8))
for d in DS:
    g = pf[pf.dataset == d]
    ax.scatter(g.F_std_max_meV_A, g.F_err_max_meV_A, s=10 if d.startswith("orig") else 18,
               alpha=0.5 if d.startswith("orig") else 0.9, c=COLOR[d], label=LABEL[d], lw=0)
lim = [30, 2e4]
ax.plot(lim, lim, "k--", lw=0.7, label="error = std")
ax.axvline(thr_std, c="grey", lw=0.6, ls=":")
ax.axhline(thr_err, c="grey", lw=0.6, ls=":")
ax.set(xscale="log", yscale="log", xlim=lim, ylim=[80, 2e4],
       xlabel=r"Committee max-atom force std (meV/$\AA$)",
       ylabel=r"Max-atom force error of committee mean (meV/$\AA$)")
ax.legend(frameon=False, fontsize=7)
fig.savefig(FIG / "scatter_frame.pdf")
plt.close(fig)

# Fig 2: ECDFs of uncertainty and error
fig, axs = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
for col, (ax, ttl) in zip(["F_std_max_meV_A", "F_err_max_meV_A"],
                          zip(axs, ["Uncertainty (max-atom std)", "True error (max-atom)"])):
    for d in DS:
        x = np.sort(pf[pf.dataset == d][col])
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", c=COLOR[d], label=LABEL[d], lw=1.3)
    ax.set(xscale="log", title=ttl, xlabel=r"meV/$\AA$")
axs[0].set_ylabel("Cumulative fraction of frames")
axs[0].legend(frameon=False, fontsize=7)
fig.savefig(FIG / "ecdf.pdf")
plt.close(fig)

# Fig 3: cumulative selection curve among candidates
fig, ax = plt.subplots(figsize=(4.6, 3.2))
k = np.arange(1, len(cand) + 1)
for order, lab, ls in [(by_std, "ranked by committee std", "-"), (by_err, "oracle (ranked by true error)", "--")]:
    for d in ["H_transfer_pool", "plateau_pool"]:
        ax.plot(k, (order.dataset == d).cumsum(), ls=ls, c=COLOR[d],
                label=f"{LABEL[d]}, {lab}")
ax.plot(k, k * 42 / len(cand), c="#d1495b", lw=0.6, ls=":", label="H-transfer, random order")
ax.set(xlabel="Number of candidates selected (k)", ylabel="Frames of that pool selected")
ax.legend(frameon=False, fontsize=6.5)
fig.savefig(FIG / "selection.pdf")
plt.close(fig)

# Fig 4: atom-level calibration (binned)
fig, ax = plt.subplots(figsize=(4.6, 3.4))
bins = np.logspace(0.5, 4, 22)
for d in DS:
    g = atom[atom.dataset == d]
    b = np.digitize(g["std"], bins)
    xs, ys = [], []
    for j in np.unique(b):
        sel = g[b == j]
        if len(sel) >= 30:
            xs.append(sel["std"].median())
            ys.append(np.sqrt((sel.err ** 2).mean()))
    ax.plot(xs, ys, "o-", ms=3, c=COLOR[d], label=LABEL[d])
ax.plot([3, 1e4], [3, 1e4], "k--", lw=0.7, label="perfect calibration")
ax.set(xscale="log", yscale="log", xlabel=r"Per-atom committee force std (meV/$\AA$), binned",
       ylabel=r"RMS per-atom force error in bin (meV/$\AA$)")
ax.legend(frameon=False, fontsize=7)
fig.savefig(FIG / "calibration_atom.pdf")
plt.close(fig)

# Fig 5: per-member vs committee MAE
fig, ax = plt.subplots(figsize=(4.6, 2.8))
xpos = np.arange(len(DS))
for m in range(5):
    ax.scatter(xpos + (m - 2) * 0.06, [sm.loc[d][f"baseline_s{m}_F_MAE_meV_A"] for d in DS],
               s=14, c="#9aa5b1", label="individual members" if m == 0 else None, zorder=2)
ax.scatter(xpos, [sm.loc[d].committee_F_MAE_meV_A for d in DS], marker="D", s=30, c="#d1495b",
           label="committee mean", zorder=3)
ax.set(xticks=xpos, xticklabels=[LABEL[d] for d in DS], ylabel=r"Force MAE (meV/$\AA$)")
ax.legend(frameon=False, fontsize=7)
fig.savefig(FIG / "member_mae.pdf")
plt.close(fig)

# top-20 table for appendix
rows = []
for i, r in by_std.head(20).iterrows():
    rows.append(rf"{i + 1} & {LABEL[r.dataset]} & {r.frame} & {r.F_std_max_meV_A:.0f} & "
                rf"{r.F_err_max_meV_A:.0f} & {r.F_MAE_meV_A:.0f} & {r.worst_atom_species} \\")
tex.append(r"\newcommand{\TabTopTwenty}{" + "\n".join(rows) + "}")

(HERE / "numbers.tex").write_text("% generated by make_report_data.py; do not edit\n" + "\n".join(tex) + "\n")
print("thr_std", thr_std, "thr_err", thr_err, "first plateau rank", first_plateau)
print("\n".join(tex))
