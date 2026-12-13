"""Build fixed splits and portable configs for the three-category AL comparison."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import yaml
from ase.io import read, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STAGES = {"baseline": (["original_AIMD"], 100, None),
          "H_transfer": (["original_AIMD", "H_transfer"], 200, "baseline"),
          "plateau": (["original_AIMD", "H_transfer", "active_learning"], 100, "H_transfer"),
          "baseline_more_epochs": (["original_AIMD"], 300, "baseline")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT/"data")
    args = parser.parse_args()
    if any((HERE/stage/"models").exists() or (HERE/stage/"logs").exists() for stage in STAGES):
        raise FileExistsError("Training outputs exist; do not silently change splits after training.")
    rng = np.random.default_rng(0)
    split, report = {}, {}
    for category, stem in [("original_AIMD","train_pool"), ("H_transfer","pool"), ("active_learning","pool")]:
        source = args.data_dir/category/f"{stem}_residual.xyz"
        frames = read(source, ":")
        if category == "original_AIMD":
            valid = set(rng.permutation(len(frames))[:47].tolist())
        elif category == "H_transfer":
            with (ROOT/"data/H_transfer/generation_metadata.csv").open() as handle:
                metadata = list(csv.DictReader(handle))
            assert len(metadata) == len(frames)
            # Hold out a whole seven-point scan instead of mixing the same environment.
            heldout = max(int(r["source_frame"]) for r in metadata)
            valid = {i for i,r in enumerate(metadata) if int(r["source_frame"]) == heldout}
        else:
            with (ROOT/"data/active_learning/selection_metadata.csv").open() as handle:
                metadata = list(csv.DictReader(handle))
            assert len(metadata) == len(frames)
            valid = set()
            for trajectory in sorted({r["source"] for r in metadata}):
                group = sorted((i for i,r in enumerate(metadata) if r["source"]==trajectory),
                               key=lambda i: float(metadata[i]["source_timestep"]))
                valid.update(group[-3:])
        train = set(range(len(frames)))-valid
        assert not train & valid and train | valid == set(range(len(frames)))
        for a in frames:
            f = a.get_forces()
            np.testing.assert_allclose(f+a.arrays["LR_forces"], a.arrays["DFT_forces"], atol=3e-7)
            np.testing.assert_allclose(a.info["total_energy"]+a.info["LR_energy"], a.info["DFT_energy"], atol=1e-8)
            assert f.shape==(len(a),3) and np.isfinite(f).all()
        split[category] = {name:[frames[i] for i in sorted(ids)] for name,ids in [("train",train),("valid",valid)]}
        report[category] = dict(source=str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
                                train_indices=sorted(train),valid_indices=sorted(valid))
    test = read(args.data_dir/"original_AIMD/test_residual.xyz", ":")
    datasets = HERE/"datasets"
    datasets.mkdir(exist_ok=True)
    write(datasets/"test.xyz", test)
    base = yaml.safe_load((HERE/"config_base.yaml").read_text())
    for stage, (categories, epochs, parent) in STAGES.items():
        for part in ("train", "valid"):
            write(datasets/f"{stage}_{part}.xyz", [a for c in categories for a in split[c][part]])
        directory = HERE/stage
        directory.mkdir(exist_ok=True)
        cfg = dict(base, name=stage, max_num_epochs=epochs, work_dir=".", log_dir="logs", model_dir="models",
                   checkpoints_dir="checkpoints", results_dir="results",
                   train_file=f"../datasets/{stage}_train.xyz", valid_file=f"../datasets/{stage}_valid.xyz",
                   test_file="../datasets/test.xyz")
        if parent:
            cfg["foundation_model"] = f"../{parent}/models/{parent}.model"
        (directory/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    (HERE/"split_manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    print({k:{p:len(v[p]) for p in ("train","valid")} for k,v in split.items()})


if __name__ == "__main__":
    main()
