"""Set up a 4-member BOOTSTRAP ensemble of the baseline (UQ family 4).

Each member b = 1..4 uses the baseline config unchanged except:
  seed = b, name = baseline_b<b>, and a training file that is a bootstrap resample (428 frames
  drawn WITH replacement, numpy default_rng(1000 + b)) of datasets/baseline_train.xyz.
Validation and test files are the baseline's own. So the only difference from the seed-only
committee members (committee/baseline_s1..s4) is the resampled training data.

Writes 02MACE_training/bootstrap/baseline_b<b>/{config.yaml, train.xyz, bootstrap_indices.json}.
Refuses to touch an existing member directory. Train with 02MACE_training/train_dir.pbs.
"""
import json
from pathlib import Path

import numpy as np
import yaml
from ase.io import read, write

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "02MACE_training"


def main():
    base_cfg = yaml.safe_load((TRAIN / "baseline/config.yaml").read_text())
    frames = read(TRAIN / "datasets/baseline_train.xyz", ":")
    assert len(frames) == 428, len(frames)
    for b in range(1, 5):
        d = TRAIN / f"bootstrap/baseline_b{b}"
        if d.exists():
            raise SystemExit(f"{d} exists; nothing changed.")
    for b in range(1, 5):
        d = TRAIN / f"bootstrap/baseline_b{b}"
        d.mkdir(parents=True)
        idx = np.random.default_rng(1000 + b).integers(0, len(frames), len(frames))
        write(d / "train.xyz", [frames[i] for i in idx])
        (d / "bootstrap_indices.json").write_text(json.dumps(
            dict(source="02MACE_training/datasets/baseline_train.xyz", rng="default_rng(1000+b)",
                 indices=idx.tolist(), n_unique=int(len(set(idx.tolist())))), indent=1) + "\n")
        cfg = dict(base_cfg, seed=b, name=f"baseline_b{b}", train_file="train.xyz",
                   valid_file="../../datasets/baseline_valid.xyz", test_file="../../datasets/test.xyz")
        (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f"baseline_b{b}: {len(set(idx.tolist()))} unique of {len(idx)} frames")


if __name__ == "__main__":
    main()
