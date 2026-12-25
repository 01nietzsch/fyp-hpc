"""Build one fine-tuning run per selection strategy (retrospective active-learning benchmark).

Reads 05uq_methods/results/step7/selections.json. For each strategy writes runs/<strategy>/:
  train.xyz    02MACE_training/datasets/baseline_train.xyz (428) + the selected candidate frames,
               taken from the same *_residual.xyz pools that prepare_training.py used
  config.yaml  the H_transfer stage config (fine-tune from baseline via foundation_model, all
               baseline hyperparameters) with ONLY these changes:
                 name = <strategy>, max_num_epochs = 100 (same for every strategy),
                 train_file = train.xyz, valid_file = baseline_valid.xyz (47 original frames, used
                 only for checkpoint choice), test_file = test.xyz.
               The H_transfer/plateau held-out frames are therefore never seen in training or in
               checkpoint choice; they are used only in evaluate_runs.py.
Strategies whose selection is identical to an earlier one are not trained (listed in
skipped_duplicates.json): same frames + same seed would only repeat that run.
Extra run: top_committee_seed1 = top_committee with seed 1, to measure training-seed noise.
Refuses to touch an existing run directory. Train with 02MACE_training/train_dir.pbs.
"""
import json
from pathlib import Path

import yaml
from ase.io import read, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
T = ROOT / "02MACE_training"
POOL_FILE = {"H_transfer_pool": "data/H_transfer/pool_residual.xyz",
             "plateau_pool": "data/active_learning/pool_residual.xyz"}


def main():
    sel = json.loads((ROOT / "05uq_methods/results/step7/selections.json").read_text())
    runs, seen, skipped = {}, {}, {}
    for name, picks in sel.items():  # skip strategies that picked exactly the same frames
        key = frozenset(map(tuple, picks))
        if key in seen:
            skipped[name] = seen[key]
            continue
        seen[key] = name
        runs[name] = picks
    runs["top_committee_seed1"] = sel["top_committee"]
    (HERE / "skipped_duplicates.json").write_text(json.dumps(skipped, indent=1) + "\n")
    print("skipped (identical selection):", skipped)
    for name in runs:
        if (HERE / "runs" / name).exists():
            raise SystemExit(f"runs/{name} exists; nothing changed.")
    base = read(T / "datasets/baseline_train.xyz", ":")
    assert len(base) == 428
    pools = {p: read(ROOT / f, ":") for p, f in POOL_FILE.items()}
    cfg0 = yaml.safe_load((T / "H_transfer/config.yaml").read_text())
    for name, picks in runs.items():
        d = HERE / "runs" / name
        d.mkdir(parents=True)
        frames = base + [pools[p][i] for p, i in picks]
        write(d / "train.xyz", frames)
        cfg = dict(cfg0, name=name, max_num_epochs=100, seed=1 if name.endswith("seed1") else 0,
                   train_file="train.xyz",
                   valid_file="../../../02MACE_training/datasets/baseline_valid.xyz",
                   test_file="../../../02MACE_training/datasets/test.xyz",
                   foundation_model="../../../02MACE_training/baseline/models/baseline.model")
        (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        (d / "selection.json").write_text(json.dumps(picks) + "\n")
        print(f"{name}: {len(frames)} training frames ({len(picks)} selected)")


if __name__ == "__main__":
    main()
