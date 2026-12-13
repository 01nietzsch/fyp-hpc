"""Stream a trajectory and save dipole, proton-switch and contact diagnostics."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from ase.geometry import get_distances
from ase.io import iread, read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dump", type=Path)
    p.add_argument("--last-step", type=int, help="Explicit pre-plateau window for density/statistics.")
    p.add_argument("--dump-stride", type=int, default=20)
    p.add_argument("--start-step", type=int, default=0)
    args = p.parse_args()
    out = args.dump.parent/"analysis"
    out.mkdir(exist_ok=True)
    # Initial nearest O assignment distinguishes a persistent switch from recrossing.
    initial = read(args.dump.parent/"initial.xyz")
    symbols = np.array(initial.get_chemical_symbols())
    h, o, au = [np.where(symbols==s)[0] for s in ("H","O","Au")]
    _, dist = get_distances(initial.positions[h],initial.positions[o],cell=initial.cell,pbc=initial.pbc)
    assignment0 = dist.argmin(axis=1)
    previous = assignment0.copy()
    switches = np.zeros(h.size,dtype=int)
    consecutive = np.zeros(h.size,dtype=int)
    pz_values, density = [], []
    edges = np.linspace(0,float(initial.cell[2,2]),183)
    n, error, last_step = 0, None, None
    stream = iread(args.dump, index=":", format="lammps-dump-text", specorder=["Au","O","H","Ne"])
    with (out/"frame_diagnostics.csv").open("w",newline="") as handle:
        writer = None
        while True:
            try:
                a = next(stream)
            except StopIteration:
                break
            except (ValueError, IndexError, StopIteration, EOFError) as exc:
                error = str(exc)
                break
            step = int(a.info.get("timestep",args.start_step+n*args.dump_stride))
            if args.last_step is not None and step>args.last_step:
                break
            _, ho = get_distances(a.positions[h],a.positions[o],cell=a.cell,pbc=a.pbc)
            order = np.argsort(ho,axis=1)
            nearest = order[:,0]
            distances = np.take_along_axis(ho,order[:,:2],axis=1)
            switches += nearest!=previous
            consecutive = np.where(nearest!=assignment0,consecutive+1,0)
            _, hau = get_distances(a.positions[h],a.positions[au],cell=a.cell,pbc=a.pbc)
            _, oau = get_distances(a.positions[o],a.positions[au],cell=a.cell,pbc=a.pbc)
            # Historical sign: O +0.834 e, H -0.417 e; no Au/Ne charge.
            pz = float(.834*a.positions[o,2].sum()-.417*a.positions[h,2].sum())
            row=dict(frame=n,step=step,time_ps=step*.0005,geometric_Pz_eA=pz,
                changed_H_since_initial=int(np.sum(nearest!=assignment0)),
                H_changed_for_3_dumps=int(np.sum(consecutive>=3)),
                nearest_O_switches_this_frame=int(np.sum(nearest!=previous)),
                shared_H_dHO_both_lt_1d3=int(np.sum(distances[:,1]<1.3)),
                max_nearest_HO_A=float(distances[:,0].max()),min_HAu_A=float(hau.min()),
                H_with_HAu_lt_1d8=int(np.sum(hau.min(axis=1)<1.8)),min_OAu_A=float(oau.min()))
            if writer is None:
                writer=csv.DictWriter(handle,fieldnames=list(row)); writer.writeheader()
            writer.writerow(row)
            area=float(np.linalg.norm(np.cross(a.cell[0],a.cell[1])))
            density.append([np.histogram(a.positions[ids,2],edges)[0]/(area*np.diff(edges)) for ids in (o,h)])
            pz_values.append(pz)
            previous=nearest
            last_step=step
            n+=1
    if n==0:
        raise ValueError(f"No readable complete frames: {error}")
    mean=np.mean(density,axis=0)
    np.savetxt(out/"OH_number_density.csv",np.column_stack([(edges[1:]+edges[:-1])/2,mean.T]),delimiter=",",
               header="z_A,O_number_density_A-3,H_number_density_A-3",comments="")
    report=dict(frames=n,last_step=last_step,analyzed_window_ps=(last_step-args.start_step)*.0005,
        geometric_Pz_mean_eA=float(np.mean(pz_values)),geometric_Pz_std_eA=float(np.std(pz_values)),
        nearest_O_switch_events=int(switches.sum()),switching_H_ids_1based=(h[switches>0]+1).tolist(),
        last_step_requested=args.last_step,parse_error=error,
        warning="Nearest-O changes include transient recrossings; they are not all dissociation. No automatic plateau exclusion.")
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
