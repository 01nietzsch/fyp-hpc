"""Shortest H-H and H-Au, and smallest H-O-H angle, in each DFT set (H assigned to nearest O)."""
from pathlib import Path
import numpy as np
from ase.io import read
R = Path(__file__).resolve().parent.parent / "data"
for name, f in {"original train pool": "original_AIMD/train_pool_residual.xyz", "original test": "original_AIMD/test_residual.xyz",
                "H_transfer pool": "H_transfer/pool_residual.xyz", "plateau pool": "active_learning/pool_residual.xyz"}.items():
    hh, ha, ang = [], [], []
    for a in read(R / f, ":"):
        s, L = np.array(a.get_chemical_symbols()), a.cell.lengths()
        h, o, au = (a.positions[s == e] for e in ("H", "O", "Au"))
        v = lambda p, q: (lambda d: d - L * np.round(d / L))(p[:, None] - q[None])
        d = np.linalg.norm(v(h, h), axis=-1)[np.triu_indices(len(h), 1)]
        hh.append(d.min())
        ha.append(np.linalg.norm(v(h, au), axis=-1).min())
        oh = v(h, o)
        own = np.linalg.norm(oh, axis=-1).argmin(1)
        for k in range(len(o)):
            i = np.where(own == k)[0]
            if len(i) == 2:
                p, q = oh[i[0], k], oh[i[1], k]
                ang.append(np.degrees(np.arccos(p @ q / np.linalg.norm(p) / np.linalg.norm(q))))
    print(f"{name:20s} frames {len(hh):4d}  min H-H {min(hh):.3f}  frames H-H<1.2: {(np.array(hh)<1.2).sum()}  "
          f"min H-Au {min(ha):.3f}  HOH angle min {min(ang):.1f} 0.1% {np.percentile(ang,.1):.1f} median {np.median(ang):.1f}", flush=True)
