"""Step 6: calibration and conformal prediction for every UQ score found in results/step*/.

Question: can a score be turned into an error bar that holds, and does it still hold on
out-of-distribution (H_transfer, plateau) frames when it is fitted in-distribution?

Target (frame level): max-atom baseline force error. Score: frame max of the per-atom score.
(Also done per atom: atom error vs atom score.)
Calibration set: 'valid' (47) + even-numbered 'test' frames (167). Never Htr/plateau.
Evaluation: odd 'test' frames (166, in-distribution), 'Htr' (42), 'plateau' (58).

Two recipes, both fitted on the calibration set only:
  loglin     log(err) = a + b log(score) + N(0, s^2): gives a median prediction and a 90% interval.
             Report: 90% coverage, median(err / predicted median) (1 = unbiased; >1 = too confident)
  conformal  split-conformal ratio bound err <= q * score, q = the ceil(0.9 (n+1))-th smallest
             err/score on the calibration set. Guaranteed 90% coverage ONLY if the evaluation
             frames are exchangeable with the calibration frames (true for odd test, not for Htr/plateau).
Outputs: results/step6/calibration.csv (refuses to overwrite).
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from uq_common import HERE, MOBILE

LEVEL = 0.9
Z90 = 1.6448536269514722  # two-sided 90% normal quantile


def load_scores():
    base = np.load(HERE / "results/step1/atom_scores.npz", allow_pickle=True)
    info = {k: base[k] for k in ["err", "Z", "frame", "frame_split", "frame_src", "frame_pool"]}
    scores = {}
    for d in sorted((HERE / "results").glob("step*/atom_scores.npz")):
        z = np.load(d, allow_pickle=True)
        for k in z.files:
            if k.startswith("score_"):
                name = k[6:]
                assert name not in scores, f"duplicate score {name} in {d}"
                scores[name] = z[k]
    return info, scores


def frame_max(x, frame, mobile, n):
    out = np.full(n, -np.inf)
    m = mobile & np.isfinite(x)
    np.maximum.at(out, frame[m], x[m])
    out[~np.isfinite(out)] = np.nan
    return out


def calib_rows(name, level, err, score, groups):
    cal = groups["calibration"]
    ok = np.isfinite(score) & (score > 0) & (err > 0)
    c = cal & ok
    rows = []
    if c.sum() < 10:
        return rows
    ls, le = np.log(score[c]), np.log(err[c])
    b, a = np.polyfit(ls, le, 1)
    s = np.std(le - (a + b * ls), ddof=2)
    ratio = np.sort(err[c] / score[c])
    k = int(np.ceil(LEVEL * (len(ratio) + 1))) - 1
    q = ratio[min(k, len(ratio) - 1)]
    for g, m in groups.items():
        m = m & ok
        if m.sum() == 0:
            continue
        pred = np.exp(a + b * np.log(score[m]))
        lo, hi = pred * np.exp(-Z90 * s), pred * np.exp(Z90 * s)
        rows.append(dict(method=name, level=level, group=g, n=int(m.sum()),
                         loglin_slope=b, loglin_cov90=np.mean((err[m] >= lo) & (err[m] <= hi)),
                         loglin_median_ratio=np.median(err[m] / pred),
                         loglin_mean_width_meV=1000 * np.mean(hi - lo),
                         conformal_q=q, conformal_cov90=np.mean(err[m] <= q * score[m]),
                         conformal_mean_bound_meV=1000 * np.mean(q * score[m])))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "results/step6"))
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; refusing to overwrite.")
    out.mkdir(parents=True, exist_ok=True)
    info, scores = load_scores()
    split, frame, Z = info["frame_split"], info["frame"], info["Z"]
    n = len(split)
    mobile = np.isin(Z, MOBILE)
    src = info["frame_src"]
    is_test = split == "test"
    fgroups = {"calibration": (split == "valid") | (is_test & (src % 2 == 0)),
               "test_odd": is_test & (src % 2 == 1), "Htr": split == "Htr", "plateau": split == "plateau"}
    agroups = {g: m[frame] & mobile for g, m in fgroups.items()}
    ferr = frame_max(info["err"], frame, mobile, n)
    rows = []
    for name, s in scores.items():
        rows += calib_rows(name, "frame", ferr, frame_max(s, frame, mobile, n), fgroups)
        if name != "llpr_frame":  # frame-level score: no per-atom meaning
            rows += calib_rows(name, "atom", info["err"], s, agroups)
    with open(out / "calibration.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["level"] == "frame":
            print(f'{r["method"]:12s} {r["group"]:11s} n={r["n"]:4d} loglin cov {r["loglin_cov90"]:.2f} '
                  f'median ratio {r["loglin_median_ratio"]:.2f} | conformal cov {r["conformal_cov90"]:.2f}')


if __name__ == "__main__":
    main()
