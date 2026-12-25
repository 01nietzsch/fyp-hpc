"""Failure events per MD start: dissociation onset, O-Au contact, T/PE collapse.

Same definitions as select_candidates.py (nearest-O assignment; onset = first run of >= --persist
dumps in which some O has a number of H other than 2; contact = O-Au < --contact A) and
find_collapse.py (T > 800 K, or PE more than 15 eV from a reference). Differences: works on runs
that are still going or have no contact, and the PE reference is the median up to dissociation
onset (at least the first 1000 steps), because short runs have no clean 10 ps window.
Reads only the first --max-step steps. Writes one CSV row per start. Read-only otherwise.
"""
import argparse
import re
from itertools import islice
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read

from find_collapse import thermo
from select_candidates import first_run

HERE = Path(__file__).resolve().parent


def frames(path, n):
    """Yield (step, positions); stop at a half-written last frame or once atoms are lost."""
    with path.open() as f:
        while len(b := list(islice(f, n + 9))) == n + 9 and b[-1].endswith("\n") and int(b[3]) == n:
            a = np.array([x.split()[:5] for x in b[9:]], float)
            assert (a[:, 0] == np.arange(1, n + 1)).all()
            yield int(b[1]), a[:, 2:5]


def one(job):
    d, contact, persist, max_step = job
    ini = read(d / "initial.xyz")
    s = np.array(ini.get_chemical_symbols())
    o, h, au = (np.where(s == x)[0] for x in ("O", "H", "Au"))
    assert ini.cell.orthorhombic, "minimum image below is only valid for a rectangular cell"
    L = ini.cell.lengths()

    def dist(a, b):
        v = a[:, None] - b[None]
        return np.sqrt(((v - L * np.round(v / L)) ** 2).sum(-1))

    step, nh, oau, hau, ho, hh, nhh = [], [], [], [], [], [], []
    iu = np.triu_indices(len(h), 1)
    pair0 = dist(ini.positions[h], ini.positions[o]).argmin(1)  # molecule of each H at step 0
    for st, x in frames(d / "dump.out", len(ini)):
        if st > max_step:
            break
        if not np.isfinite(x).all():
            break
        doh = dist(x[h], x[o])
        step.append(st)
        nh.append(np.bincount(doh.argmin(1), minlength=len(o)))
        ho.append(doh.min(1).max())
        oau.append(dist(x[o], x[au]).min(1))
        hau.append(dist(x[h], x[au]).min())
        w = dist(x[h], x[h])[iu]
        hh.append((w.min(), pair0[iu[0][w.argmin()]] == pair0[iu[1][w.argmin()]]))
        nhh.append((w < 1.0).sum())
    hh, same = np.array(hh).T
    nhh = np.array(nhh)
    step, nh, oau, hau, ho = map(np.array, (step, nh, oau, hau, ho))
    ps = lambda i: None if i is None else round(step[i] * 0.0005, 3)
    first = lambda m: int(np.argmax(m)) if m.any() else None
    ion = (nh != 2).any(1)
    on = first_run(ion, persist)
    c = first(oau.min(1) < contact)
    pre = slice(0, on if on is not None else len(step))
    r = dict(stage=d.parent.name, start=d.name, last_frame_read_ps=ps(len(step) - 1),
             ionised_at_step0=bool(ion[0]), onset_ps=ps(on), frames_before_onset=pre.stop,
             ionised_before_onset=int(ion[pre].sum()))
    if on is not None:
        low = np.where(nh[on] < 2)[0]
        r["onset_H_poor_O"] = " ".join(f"{o[j]+1}({oau[on, j]:.2f}A)" for j in low)
        end = c if c is not None and c > on else len(step)
        r["ionised_frac_after_onset"] = round(ion[on:end].mean(), 2)
    r.update(contact_ps=ps(c), min_OAu_before_onset_A=round(oau[pre].min(), 3) if pre.stop else None,
             min_OAu_so_far_A=round(oau.min(), 3), first_OAu_lt_2d25_ps=ps(first(oau.min(1) < 2.25)),
             first_HAu_lt_1d4_ps=ps(first(hau < 1.4)), first_HO_gt_1d4_ps=ps(first(ho > 1.4)))
    # H-H below 1.0 A: folded water (DFT minimum is reported by dft_hh_check.py)
    f = first(hh < 1.0)
    stop = c if c is not None else len(step)
    r.update(first_HH_lt_1d0_ps=ps(f), HH_pair_in_one_molecule=None if f is None else bool(same[f]),
             min_HH_before_contact_A=round(hh[:stop].min(), 3) if stop else None,
             frames_HH_lt_1d0_before_contact=int((hh[:stop] < 1.0).sum()), max_folded_waters=int(nhh.max()))
    if c is not None:
        k = int(oau[c].argmin())
        intact = np.where(nh[: c + 1, k] >= 2)[0]
        dep = None if nh[c, k] >= 2 else (int(intact[-1]) + 1 if len(intact) else 0)
        r.update(sinking_O=int(o[k]) + 1, sinking_O_nH=int(nh[c, k]), sinking_O_loses_H_ps=ps(dep))
    t = thermo(d / "log.lammps")
    ref = t[t.step <= max(step[on] if on is not None else step[-1], 1000)].PE.median()
    hot, jump = t[t["T"] > 800], t[(t.PE - ref).abs() > 15]
    r.update(PE_ref_eV=round(ref, 1), T_gt_800K_ps=hot.step.iloc[0] * .0005 if len(hot) else None,
             PE_jump_ps=jump.step.iloc[0] * .0005 if len(jump) else None,
             last_thermo_ps=t.step.iloc[-1] * .0005,
             lammps_error=bool(re.search(r"^ERROR", (d / "log.lammps").read_text(errors="replace"), re.M)))
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stages", nargs="+")
    p.add_argument("--contact", type=float, default=2.0)
    p.add_argument("--persist", type=int, default=20)
    p.add_argument("--max-step", type=int, default=20000)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    jobs = [(d, a.contact, a.persist, a.max_step) for s in a.stages for d in sorted((HERE / "runs" / s).glob("start_*"))]
    with ProcessPoolExecutor(a.workers) as ex:
        r = pd.DataFrame(ex.map(one, jobs))
    print(r.T.to_string())
    if a.out:
        r.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
