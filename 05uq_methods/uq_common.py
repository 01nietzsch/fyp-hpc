"""Shared loading and evaluation for the uncertainty (UQ) methods in 05uq_methods/.

Every method scores the SAME baseline model (02MACE_training/baseline, seed 0) and is judged
against the SAME target: that model's per-atom force error against DFT.

Data used (nothing here is written back):
  descriptors/<pool>.npz           per-atom invariant MACE descriptors (score_frames.py, job 176222)
  data/<...>_residual.xyz          DFT forces (arrays["DFT_forces"]) and frame order
  04committee/results/predictions.npz   5-member committee forces (total = residual + LR)
  02MACE_training/split_manifest.json  which original_pool frames the baseline trained on

Splits (one label per frame):
  train    original_pool frames the baseline was trained on (428) -> reference set, never evaluated
  valid    original_pool validation frames (47) -> in-distribution, used to tune hyperparameters
  test     original_test (333) -> in-distribution, held out
  Htr      H_transfer_pool (42) -> candidates, out of distribution (proton transfer scans)
  plateau  plateau_pool (58) -> candidates, close-contact/high-dipole plateau MD frames

Ne atoms are a frozen wall (zero charge, never move in MD): they are excluded from scoring and
evaluation. Frame scores aggregate over mobile species H, O, Au.
"""
import json
import os
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DESC_DIR = HERE / "descriptors"
MODEL = ROOT / "02MACE_training/baseline/models/baseline.model"
POOLS = {  # name -> (residual xyz, split label for frames that are not in baseline training)
    "original_pool": ("data/original_AIMD/train_pool_residual.xyz", "valid"),
    "original_test": ("data/original_AIMD/test_residual.xyz", "test"),
    "H_transfer_pool": ("data/H_transfer/pool_residual.xyz", "Htr"),
    "plateau_pool": ("data/active_learning/pool_residual.xyz", "plateau"),
}
EVAL_SPLITS = ["valid", "test", "Htr", "plateau"]
MOBILE = (1, 8, 79)  # H, O, Au
ELEMENT = {1: "H", 8: "O", 10: "Ne", 79: "Au"}


class Data:
    """All pools concatenated. Per-atom arrays have length n_atoms_total, per-frame arrays n_frames."""

    def __init__(self, pools=None, max_frames=None):
        from ase.io import read
        pools = pools or list(POOLS)
        manifest = json.loads((ROOT / "02MACE_training/split_manifest.json").read_text())
        train_idx = set(manifest["original_AIMD"]["train_indices"])
        pred = np.load(ROOT / "04committee/results/predictions.npz", allow_pickle=True)
        members = [str(m) for m in pred["members"]]
        base = members.index("baseline_s0")

        desc, Z, fidx, err, cstd, eerr = [], [], [], [], [], []
        self.frame_pool, self.frame_src, self.frame_split = [], [], []
        offset = 0
        for pool in pools:
            src, label = POOLS[pool]
            d = np.load(DESC_DIR / f"{pool}.npz")
            frames = read(ROOT / src, ":")
            F = np.asarray(pred[f"{pool}_F"], dtype=float)  # (n_frames, members, n_atoms, 3), total forces
            n = len(frames) if max_frames is None else min(max_frames, len(frames))
            assert len(d["frame_source_index"]) == len(frames) == len(F)
            keep = d["frame_index"] < n
            desc.append(d["descriptors"][keep])
            Z.append(d["atomic_numbers"][keep])
            fidx.append(d["frame_index"][keep] + offset)
            for i in range(n):
                a = frames[i]
                assert np.array_equal(a.numbers, d["atomic_numbers"][d["frame_index"] == i])
                err.append(np.linalg.norm(F[i, base] - a.arrays["DFT_forces"], axis=1))
                cstd.append(np.sqrt(F[i].var(0, ddof=1).sum(1)))
                eerr.append(float(pred[f"{pool}_E"][base, i]) - a.info["DFT_energy"])
                self.frame_pool.append(pool)
                self.frame_src.append(i)
                self.frame_split.append("train" if pool == "original_pool" and i in train_idx else label)
            offset += n
        self.desc = np.concatenate(desc)
        self.Z = np.concatenate(Z)
        self.frame = np.concatenate(fidx)
        self.err = np.concatenate(err)            # baseline per-atom |dF| (eV/A)
        self.committee_std = np.concatenate(cstd)  # committee per-atom force spread (eV/A)
        self.frame_E_err = np.array(eerr)          # baseline frame energy error (eV, signed)
        self.frame_pool = np.array(self.frame_pool)
        self.frame_src = np.array(self.frame_src)
        self.frame_split = np.array(self.frame_split)
        self.n_frames = len(self.frame_split)
        self.atom_split = self.frame_split[self.frame]
        self.mobile = np.isin(self.Z, MOBILE)
        self.is_train_atom = self.atom_split == "train"

    def frame_max(self, x):
        """Max over mobile atoms in each frame (NaN-safe)."""
        out = np.full(self.n_frames, -np.inf)
        m = self.mobile & np.isfinite(x)
        np.maximum.at(out, self.frame[m], x[m])
        out[~np.isfinite(out)] = np.nan
        return out

    def frame_mean(self, x):
        m = self.mobile & np.isfinite(x)
        s = np.bincount(self.frame[m], weights=x[m], minlength=self.n_frames)
        c = np.bincount(self.frame[m], minlength=self.n_frames)
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def auroc(neg, pos):
    """Probability that a random `pos` frame scores above a random `neg` frame (ties count 1/2)."""
    neg, pos = np.asarray(neg), np.asarray(pos)
    neg, pos = neg[np.isfinite(neg)], pos[np.isfinite(pos)]
    if len(neg) == 0 or len(pos) == 0:
        return np.nan
    allv = np.concatenate([neg, pos])
    from scipy.stats import rankdata
    r = rankdata(allv)[len(neg):]
    return (r.sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def rho(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[m], b[m]).statistic if m.sum() > 2 else np.nan


def evaluate(data, atom_score, name):
    """Standard metrics for one per-atom score (higher = less trustworthy). Returns one dict row.

    frame_rho_<split>: Spearman(frame max score, frame max force error) within a split
    frame_rho_all:     same over all non-training frames (valid+test+Htr+plateau, 480 frames)
    atom_rho_all:      Spearman(atom score, atom error) over all non-training mobile atoms
    auroc_test_vs_<c>: can the frame max score tell candidate frames from test frames?
    """
    fs = data.frame_max(atom_score)
    fe = data.frame_max(data.err)
    sp = data.frame_split
    row = {"method": name}
    for s in EVAL_SPLITS:
        row[f"frame_rho_{s}"] = rho(fs[sp == s], fe[sp == s])
    ev = sp != "train"
    row["frame_rho_all"] = rho(fs[ev], fe[ev])
    am = data.mobile & ~data.is_train_atom
    row["atom_rho_all"] = rho(atom_score[am], data.err[am])
    for z in MOBILE:
        mz = am & (data.Z == z)
        row[f"atom_rho_{ELEMENT[z]}"] = rho(atom_score[mz], data.err[mz])
    row["auroc_test_vs_Htr"] = auroc(fs[sp == "test"], fs[sp == "Htr"])
    row["auroc_test_vs_plateau"] = auroc(fs[sp == "test"], fs[sp == "plateau"])
    return row


def last_layer_features(data):
    """Per-atom features phi such that the baseline's interaction energy is exactly theta . phi.

    MACE energy per atom = E0[z] + scale * (readout0(x1) + readout1(x2)), with
      readout0 = linear (32 scalars of layer 1 -> 1)
      readout1 = linear_2( silu( linear_1(x2) ) )   (32 -> 16 -> 1)
    So the energy is linear in phi = scale * [c0 * x1, c2 * h], h = silu(linear_1(x2)), with
    theta = [w0, w2] the raw readout weights and c0, c2 the e3nn path normalisations.
    Returns phi (n_atoms, 48) and theta (48,). Checked: theta . phi reproduces readout output.
    """
    import torch
    import warnings
    warnings.filterwarnings("ignore")
    torch.set_default_dtype(torch.float64)
    m = torch.load(MODEL, map_location="cpu", weights_only=False).double()
    x1 = torch.tensor(data.desc[:, :32])
    x2 = torch.tensor(data.desc[:, 32:])
    with torch.no_grad():
        pad = torch.cat([x1, torch.zeros(len(x1), 96)], 1)
        e1 = m.readouts[0](pad).squeeze(-1)
        h = m.readouts[1].non_linearity(m.readouts[1].linear_1(x2))
        e2 = m.readouts[1].linear_2(h).squeeze(-1)
        w0 = m.readouts[0].linear.weight.detach().clone()
        w2 = m.readouts[1].linear_2.weight.detach().clone()
        c0 = 1 / np.sqrt(32)
        c2 = 1 / np.sqrt(16)
        np.testing.assert_allclose((x1 @ w0 * c0).numpy(), e1.numpy(), atol=1e-10)
        np.testing.assert_allclose((h @ w2 * c2).numpy(), e2.numpy(), atol=1e-10)
        scale = float(m.scale_shift.scale)
    phi = scale * np.concatenate([c0 * x1.numpy(), c2 * h.numpy()], 1)
    theta = np.concatenate([w0.numpy(), w2.numpy()])
    return phi, theta
