"""Bootstrap intervals for llpr_force (step 1b) and the GP scores (step 3) vs committee and Mahalanobis.

Paired resampling of frames (2000 draws, seed 0); on plateau also whole blocks of 5 or 10
consecutive frames within each source trajectory. Writes results/step1b/bootstrap.csv.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from uq_common import HERE, ROOT, Data

d = Data()
S = {"committee": d.committee_std}
for step, keys in (("step1", ["mahal"]), ("step1b", ["llpr_force"]), ("step3", ["gp_var", "gp_err"])):
    z = np.load(HERE / f"results/{step}/atom_scores.npz")
    for k in keys:
        S[k] = z[f"score_{k}"]
fs = {k: d.frame_max(v) for k, v in S.items()}
fe = d.frame_max(d.err)
rng = np.random.default_rng(0)
rho = lambda a, b: spearmanr(a, b).statistic
rows = []


def run(label, draws):
    boot = {k: np.array([rho(v[i], fe[i]) for i in draws]) for k, v in fs.items()}
    for k in fs:
        idx = np.unique(np.concatenate(draws))
        r = dict(split=label, method=k, rho=rho(fs[k][idx], fe[idx]))
        r["lo"], r["hi"] = np.nanpercentile(boot[k], [2.5, 97.5])
        for ref in ("committee", "mahal"):
            if k != ref:
                x = boot[k] - boot[ref]
                r[f"d_{ref}_lo"], r[f"d_{ref}_hi"] = np.nanpercentile(x, [2.5, 97.5])
                r[f"P_le_{ref}"] = np.mean(x <= 0)
        rows.append(r)


for sp in ("test", "Htr", "plateau"):
    f = np.where(d.frame_split == sp)[0]
    run(sp, [rng.choice(f, len(f)) for _ in range(2000)])
ev = np.where(d.frame_split == "plateau")[0]
meta = pd.read_csv(ROOT / "data/active_learning/selection_metadata.csv")
print("metadata columns:", list(meta.columns), len(meta))
SRC = next(c for c in meta.columns if meta[c].astype(str).str.contains("close_contact_continue200").any())
TIME = "source_timestep"
print("using", SRC, TIME)
assert len(meta) == len(ev)
for L in (5, 10):
    blocks = []
    for u, m in meta.sort_values(TIME).groupby(SRC):
        g = np.array([ev[i] for i in m.index])
        blocks += [g[i:i + L] for i in range(0, len(g), L)]
    run(f"plateau_block{L}", [np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))]) for _ in range(2000)])
r = pd.DataFrame(rows).round(3)
print(r.to_string())
u = d.frame_split != "train"
print("rank corr between scores (480 frames):\n", pd.DataFrame({k: v[u] for k, v in fs.items()}).corr("spearman").round(2))
r.to_csv(HERE / "results/step1b/bootstrap.csv", index=False)
