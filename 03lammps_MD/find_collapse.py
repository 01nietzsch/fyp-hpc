"""Locate the collapse onset of each MD start from existing thermo + geometry records.

Reads log.lammps (every 100 steps) and analysis/frame_diagnostics.csv (every 20 steps).
Read-only apart from the CSV given with --out. Thresholds are screening choices, not physics.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def thermo(path):
    rows, on = [], False
    for line in path.read_text(errors="replace").splitlines():
        f = line.split()
        if f[:2] == ["Step", "Temp"]:
            on = True
        elif on:
            try:
                rows.append([float(x) for x in f[:3]])
                assert len(f) >= 3
            except (ValueError, AssertionError):
                if f and f[0] in ("Loop", "ERROR:", "ERROR"):
                    on = False
    return pd.DataFrame([r for r in rows if len(r) == 3], columns=["step", "T", "PE"]).drop_duplicates("step")


def first(df, mask):
    s = df.loc[mask, "step"]
    return int(s.iloc[0]) if len(s) else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage_dir", type=Path)
    p.add_argument("--tmax", type=float, default=800, help="K; target is 400 K")
    p.add_argument("--dpe", type=float, default=15, help="eV from the median PE of the first 10 ps")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    rows = []
    for d in sorted(a.stage_dir.glob("start_*")):
        t = thermo(d/"log.lammps")
        full = d/"analysis/frame_diagnostics_full.csv"  # kept when the analysis is rerun with --last-step
        g = pd.read_csv(full if full.exists() else d/"analysis/frame_diagnostics.csv")
        ref = t[(t.step >= 2000) & (t.step <= 20000)].PE
        med = ref.median()
        hot = first(t, t["T"] > a.tmax)
        pe = first(t, (t.PE - med).abs() > a.dpe)
        rows.append(dict(start=d.name, last_thermo=int(t.step.iloc[-1]), last_frame=int(g.step.iloc[-1]),
            PE_med=round(med, 1), PE_std=round(ref.std(), 2), first_hot=hot, first_PE_jump=pe,
            first_HAu_lt_1d8=first(g, g.H_with_HAu_lt_1d8 > 0), first_HAu_lt_1d4=first(g, g.min_HAu_A < 1.4),
            # DFT data (908 frames) never go below 2.25 A for O-Au
            first_OAu_lt_2d25=first(g, g.min_OAu_A < 2.25), first_OAu_lt_2d0=first(g, g.min_OAu_A < 2.0),
            first_OAu_lt_1d8=first(g, g.min_OAu_A < 1.8), first_HO_gt_1d4=first(g, g.max_nearest_HO_A > 1.4),
            first_Hswitch_3dumps=first(g, g.H_changed_for_3_dumps > 0)))
    r = pd.DataFrame(rows)
    print(r.T.to_string())
    if a.out:
        r.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
