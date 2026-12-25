"""Frame-by-frame view of one MD start around a time: which atoms move, and which contacts are too short.

For each frame: shortest distance of each element pair (Ne included) with atom ids, the largest force and
the fastest atom (velocities and forces are in dump.out). For O-H, the longest nearest-O distance.
"""
import argparse
from itertools import islice
from pathlib import Path

import numpy as np
from ase.io import read

PAIRS = ("H-Au", "O-Au", "H-H", "O-O", "Au-Au", "H-Ne", "O-Ne")
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("start", type=Path)
p.add_argument("--around-ps", type=float, required=True)
p.add_argument("--before", type=int, default=10, help="frames (10 fs each)")
p.add_argument("--after", type=int, default=3)
a = p.parse_args()
ini = read(a.start / "initial.xyz")
s = np.array(ini.get_chemical_symbols())
L, n = ini.cell.lengths(), len(ini)
mid = round(a.around_ps / 0.01)
with (a.start / "dump.out").open() as f:
    for b in iter(lambda: list(islice(f, n + 9)), []):
        k = int(b[1]) // 20
        if k < mid - a.before:
            continue
        if k > mid + a.after or len(b) < n + 9 or int(b[3]) != n:
            break
        d = np.array([x.split() for x in b[9:]], float)
        x, v, F = d[:, 2:5], d[:, 5:8], d[:, 8:11]
        D = x[:, None] - x[None]
        D = np.sqrt(((D - L * np.round(D / L)) ** 2).sum(-1))
        np.fill_diagonal(D, 99)
        out = [f"{k*.01:6.2f}ps"]
        for q in PAIRS:
            i, j = (np.where(s == e)[0] for e in q.split("-"))
            m = D[np.ix_(i, j)]
            u, w = np.unravel_index(m.argmin(), m.shape)
            out.append(f"{q} {m.min():.2f}({i[u]+1},{j[w]+1})")
        h, o = np.where(s == "H")[0], np.where(s == "O")[0]
        near = D[np.ix_(h, o)].min(1)
        fm, vm = np.linalg.norm(F, axis=1), np.linalg.norm(v, axis=1)
        out.append(f"HOmax {near.max():.2f}(H{h[near.argmax()]+1})")
        out.append(f"Fmax {fm.max():.1f}({s[fm.argmax()]}{fm.argmax()+1}) vmax {vm.max():.2f}({s[vm.argmax()]}{vm.argmax()+1})")
        print(" ".join(out))
