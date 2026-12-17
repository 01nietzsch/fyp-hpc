"""Find where water dissociates before O-Au contact, and propose AL candidate frames.

For each start, reads dump.out up to the first O-Au < --contact (A) and nothing after it.
Every H is assigned to its nearest O. An O with a number of H other than 2 is "ionised".
Dissociation onset = start of the first run of ionised frames lasting >= --persist dumps,
so brief proton recrossings are ignored. Both are screening choices, not reaction rates.

Candidates per start (DFT is NOT run here; this only proposes frames):
  onset     frames at fixed offsets around the dissociation onset
  approach  last frame before contact in which the sinking O is still above each O-Au level

Outputs in --out: events.csv, candidates.csv, candidates.xyz
With --score, adds the force spread of the 5-member baseline committee, for candidates and for
evenly spaced frames from before the onset (reference.csv). The LR term is the same for every
member, so it cancels in the spread and is not needed.
"""
import argparse
import os
from itertools import islice
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np
import pandas as pd
from ase import Atoms
from ase.geometry import get_distances
from ase.io import read, write

HERE = Path(__file__).resolve().parent
FS = 0.5  # fs per MD step
OFFSETS = (-100, -50, -20, 0, 20, 50, 100)       # fs around the dissociation onset
LEVELS = (2.5, 2.4, 2.3, 2.2, 2.1, 2.0)          # A, sinking O to nearest Au


def frames(path, n):
    """Yield (step, positions) for complete frames; the dump is sorted by atom id."""
    with path.open() as f:
        while len(block := list(islice(f, n + 9))) == n + 9:
            a = np.array([line.split()[:5] for line in block[9:]], float)
            assert int(block[3]) == n and (a[:, 0] == np.arange(1, n + 1)).all()
            yield int(block[1]), a[:, 2:5]


def scan(d, contact):
    ini = read(d / "initial.xyz")
    s = np.array(ini.get_chemical_symbols())
    o, h, au = (np.where(s == x)[0] for x in ("O", "H", "Au"))
    steps, pos, oau, nh = [], [], [], []
    for step, x in frames(d / "dump.out", len(ini)):
        doh = get_distances(x[h], x[o], cell=ini.cell, pbc=True)[1]
        steps.append(step)
        pos.append(x)
        oau.append(get_distances(x[o], x[au], cell=ini.cell, pbc=True)[1].min(1))
        nh.append(np.bincount(doh.argmin(1), minlength=len(o)))
        if oau[-1].min() < contact:
            return ini, o, np.array(steps), pos, np.array(oau), np.array(nh)
    raise SystemExit(f"{d.name}: no O-Au contact below {contact} A; nothing to select")


def first_run(mask, length):
    count = 0
    for i, m in enumerate(mask):
        count = count + 1 if m else 0
        if count == length:
            return i - length + 1
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", nargs="?", default="baseline")
    p.add_argument("--contact", type=float, default=2.0)
    p.add_argument("--persist", type=int, default=20, help="dumps (10 fs each)")
    p.add_argument("--score", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    out = a.out or HERE / "candidates" / a.stage
    out.mkdir(parents=True, exist_ok=True)
    events, cand, atoms, ref, ref_atoms = [], [], [], [], []
    for d in sorted((HERE / "runs" / a.stage).glob("start_*")):
        ini, o, steps, pos, oau, nh = scan(d, a.contact)
        end = len(steps) - 1
        sink = int(oau[end].argmin())
        ion = (nh != 2).any(1)
        on = first_run(ion, a.persist)
        below = np.where(nh[:, sink] < 2)[0]
        # start of the last unbroken stretch in which the sinking O lacks an H
        intact = np.where(nh[:, sink] >= 2)[0]
        dep = None if nh[end, sink] >= 2 else (intact[-1] + 1 if len(intact) else 0)
        ps = lambda i: None if i is None else round(steps[i] * FS / 1000, 3)
        events.append(dict(start=d.name, ionised_at_step0=bool(ion[0]), first_ionised_ps=ps(int(ion.argmax())) if ion.any() else None,
            persistent_onset_ps=ps(on), sinking_O_id=int(o[sink]) + 1, sinking_O_loses_H_ps=ps(dep), contact_ps=ps(end),
            sinking_O_nH_at_contact=int(nh[end, sink]), ionised_frac_onset_to_contact=None if on is None else round(ion[on:].mean(), 2),
            sinking_O_ever_deprotonated=bool(len(below))))

        picks = {}
        if on is not None:
            for off in OFFSETS:
                i = on + round(off / FS / 20)
                if 0 <= i < end:
                    picks.setdefault(i, f"onset{off:+d}fs")
        for lev in LEVELS:
            ok = np.where(oau[:end, sink] >= lev)[0]
            if len(ok):
                picks.setdefault(int(ok[-1]), f"approach>={lev}A")
        early = [] if on is None else [int(i) for i in np.linspace(0, max(on - 11, 0), 12).round()]
        for rows, ats, items in ((cand, atoms, sorted(picks.items())),
                                 (ref, ref_atoms, [(i, "before_onset") for i in dict.fromkeys(early)])):
            for i, why in items:
                rows.append(dict(source=f"{a.stage}_MD", start=d.name, step=int(steps[i]), time_ps=ps(i), reason=why,
                    min_OAu_A=round(oau[i].min(), 3), sinking_O_id=int(o[sink]) + 1, sinking_OAu_A=round(oau[i, sink], 3),
                    ionised_O_ids=" ".join(f"{o[j]+1}:H{nh[i, j]}" for j in np.where(nh[i] != 2)[0])))
                x = Atoms(ini.get_chemical_symbols(), positions=pos[i], cell=ini.cell, pbc=True)
                x.info = {k: v for k, v in rows[-1].items() if v != ""}
                ats.append(x)

    ev, cand, ref = pd.DataFrame(events), pd.DataFrame(cand), pd.DataFrame(ref)
    if a.score:
        import torch
        from mace.calculators import MACECalculator
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
        T = HERE.parent / "02MACE_training"
        models = [T / "baseline/models/baseline.model"] + [T / f"committee/baseline_s{k}/models/baseline_s{k}.model" for k in range(1, 5)]
        calcs = [MACECalculator(model_paths=str(m), device="cpu", default_dtype="float32") for m in models]
        for df, ats in ((cand, atoms), (ref, ref_atoms)):
            spread = []
            for x in ats:
                F = []
                for c in calcs:
                    y = x.copy()
                    y.calc = c
                    F.append(y.get_forces())
                spread.append(1000 * np.sqrt(np.var(F, axis=0, ddof=1).sum(1)))
            df["F_std_max_meV_A"] = [round(float(v.max()), 1) for v in spread]
            df["worst_atom"] = [f"{x[int(v.argmax())].symbol}{int(v.argmax())+1}" for x, v in zip(ats, spread)]
        ref.to_csv(out / "reference.csv", index=False)
    ev.to_csv(out / "events.csv", index=False)
    cand.to_csv(out / "candidates.csv", index=False)
    write(out / "candidates.xyz", atoms, format="extxyz")
    print(ev.T.to_string(), "\n\n", cand.drop(columns="source").to_string(), sep="")
    if a.score:
        print("\nBefore onset:\n", ref.groupby("start").F_std_max_meV_A.describe().round(0).to_string(), sep="")


if __name__ == "__main__":
    main()
