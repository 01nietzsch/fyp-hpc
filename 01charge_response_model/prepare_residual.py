"""Regenerate residual files, or smoke-check their cached LR labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
from electrostatic_zero_field import load_combined_model, electrostatic_energy_force

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FILES = ["original_AIMD/train_pool", "original_AIMD/test", "H_transfer/pool", "active_learning/pool"]
OPTIONAL_FILES = ["optional_distortions/" + name for name in ("compressed", "tensile", "close_contact")]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-cache", action="store_true", help="Recalculate first/middle/last frame of each category.")
    p.add_argument("--output-dir", type=Path, default=ROOT/"regenerated_data")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--include-optional", action="store_true", help="Also process the optional distortion/contact group.")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    checkpoint = HERE/"checkpoints/response_best.ckpt"
    model = load_combined_model(checkpoint, torch.device("cpu"))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    report = {"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "alpha": 0.35, "check_cache": args.check_cache, "files": {}}
    for prefix in FILES + (OPTIONAL_FILES if args.include_optional else []):
        total = read(ROOT/"data"/(prefix+"_total.xyz"), ":")
        cached = read(ROOT/"data"/(prefix+"_residual.xyz"), ":")
        indices = sorted(set([0, len(total)//2, len(total)-1])) if args.check_cache else range(len(total))
        output, checks = [], []
        for i in indices:
            a = total[i]
            e, f, p0 = electrostatic_energy_force(model, a, torch.device("cpu"), ewald_alpha=0.35)
            if not np.isfinite(e) or not np.isfinite(f).all():
                raise ValueError(f"Nonfinite electrostatics: {prefix}:{i}")
            energy, force = float(a.info["total_energy"]), a.get_forces()
            b = a.copy()
            b.info.update(total_energy=energy-e, DFT_energy=energy, LR_energy=e,
                          ewald_alpha=0.35, P_unscreened=p0)
            b.arrays.update(DFT_forces=force, LR_forces=f)
            b.calc = SinglePointCalculator(b, forces=force-f)
            output.append(b)
            de = abs(e-cached[i].info["LR_energy"])
            df = float(np.abs(f-cached[i].arrays["LR_forces"]).max())
            checks.append(dict(frame=int(i), energy_error_eV=de, max_force_error_eV_A=df))
            if args.check_cache:
                np.testing.assert_allclose(e, cached[i].info["LR_energy"], atol=3e-4, rtol=2e-5)
                np.testing.assert_allclose(f, cached[i].arrays["LR_forces"], atol=3e-4, rtol=2e-5)
            print(f"{prefix} {i+1}/{len(total)}: cache dE={de:.3g}, max dF={df:.3g}", flush=True)
        if not args.check_cache:
            dest = args.output_dir/(prefix+"_residual.xyz")
            if dest.exists():
                raise FileExistsError(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            write(dest, output)
            for b in read(dest, ":"):
                np.testing.assert_allclose(b.get_forces()+b.arrays["LR_forces"], b.arrays["DFT_forces"], atol=3e-7)
        report["files"][prefix] = checks
    check_name = "cache_validation_with_optional.json" if args.include_optional else "cache_validation.json"
    dest = HERE/check_name if args.check_cache else args.output_dir/"residual_manifest.json"
    dest.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
