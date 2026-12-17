"""Extract per-atom invariant MACE descriptors for every frame of the four pools.

Model: 02MACE_training/baseline/models/baseline.model (trained in float32, run here in float64).
Frames: the *_residual.xyz files read by 02MACE_training/evaluate.py, in file order.
No uncertainty scores are computed here.

One file per pool, <out>/<pool>.npz. Arrays:
  descriptors         (n_atoms_total, D) float64, invariant node features, interaction layers concatenated
  atomic_numbers      (n_atoms_total,)
  frame_index         (n_atoms_total,)  row of frame_source_index that each atom belongs to
  frame_source_index  (n_frames,)  0-based position in the source xyz; equals `frame` in
                      04committee/results/per_frame.csv (same `dataset` name)
  n_atoms             (n_frames,)
  source_file, model_file, model_sha256  provenance strings
Atoms keep their order within a frame. Existing files are never overwritten.
"""
import argparse
import hashlib
import os
import time
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np
import torch
from ase.io import read
from mace.calculators import MACECalculator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL = ROOT / "02MACE_training/baseline/models/baseline.model"
POOLS = {  # same names and files as evaluate.py and committee_eval.py
    "original_pool": "data/original_AIMD/train_pool_residual.xyz",
    "original_test": "data/original_AIMD/test_residual.xyz",
    "H_transfer_pool": "data/H_transfer/pool_residual.xyz",
    "plateau_pool": "data/active_learning/pool_residual.xyz",
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pools", nargs="+", choices=list(POOLS), default=list(POOLS))
    p.add_argument("--max-frames", type=int, help="testing only: first N frames of each pool")
    p.add_argument("--out", type=Path, default=HERE / "descriptors")
    a = p.parse_args()
    if a.max_frames is not None and a.out.resolve() == (HERE / "descriptors").resolve():
        p.error("--max-frames is for tests: give a different --out")
    a.out.mkdir(parents=True, exist_ok=True)
    existing = [str(a.out / f"{t}.npz") for t in a.pools if (a.out / f"{t}.npz").exists()]
    if existing:
        raise SystemExit(f"Refusing to overwrite: {existing}")

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    calc = MACECalculator(model_paths=str(MODEL), device="cpu", default_dtype="float64")
    sha = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    print(f"model {MODEL.relative_to(ROOT)} sha256 {sha[:12]} threads {torch.get_num_threads()}", flush=True)

    for tag in a.pools:
        frames = read(ROOT / POOLS[tag], ":" if a.max_frames is None else f":{a.max_frames}")
        desc, t0 = [], time.perf_counter()
        for i, atoms in enumerate(frames):
            t = time.perf_counter()
            d = calc.get_descriptors(atoms, invariants_only=True)
            if d.dtype != np.float64 or d.shape[0] != len(atoms) or not np.isfinite(d).all():
                raise ValueError(f"{tag} frame {i}: bad descriptors {d.shape} {d.dtype}")
            desc.append(d)
            if a.max_frames is not None:
                print(f"  {tag} frame {i}: shape {d.shape}, {time.perf_counter() - t:.2f} s", flush=True)
        seconds = time.perf_counter() - t0
        n = np.array([len(x) for x in frames])
        x = np.concatenate(desc)
        tmp = a.out / f"{tag}.partial.npz"  # renamed only once complete
        np.savez(tmp, descriptors=x, atomic_numbers=np.concatenate([f.numbers for f in frames]),
                 frame_index=np.repeat(np.arange(len(frames)), n), frame_source_index=np.arange(len(frames)),
                 n_atoms=n, source_file=POOLS[tag], model_file=str(MODEL.relative_to(ROOT)), model_sha256=sha)
        tmp.rename(a.out / f"{tag}.npz")
        print(f"{tag}: {len(frames)} frames, descriptors {x.shape} {x.dtype}, {seconds / len(frames):.2f} s/frame", flush=True)


if __name__ == "__main__":
    main()
