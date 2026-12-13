"""Maintainer-only packaging step. Recipients do NOT need the original project."""
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESPONSE = HERE / "01charge_response_model"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    copies = {
        "learn_EF/add_tensile/response_model/lightning_logs/version_0/checkpoints/best.ckpt": "01charge_response_model/checkpoints/response_best.ckpt",
        "learn_EF/add_tensile/response_model/config_response_model.yaml": "01charge_response_model/provenance/original_training_config.yaml",
        "learn_EF/add_tensile/electrostatic_zero_field.py": "01charge_response_model/electrostatic_zero_field.py",
        "learn_EF/combined_compress/export_electrostatic_torchscript.py": "01charge_response_model/export_response.py",
        "Au_water_LR/environment_response.yml": "00setup_conda/environment_response.yml",
        "Au_water_LR/environment_mace.yml": "00setup_conda/environment_mace.yml",
        "Au_water_LR/03lammps_MD/build_lammps.sh": "03lammps_MD/build_lammps.sh",
        "Au_water_LR/03lammps_MD/validate_static.py": "03lammps_MD/validate_static.py",
        "learn_EF/lammps_fix_nequip_electrostatic/fix_nequip_electrostatic.cpp": "03lammps_MD/src/fix_nequip_electrostatic.cpp",
        "learn_EF/lammps_fix_nequip_electrostatic/fix_nequip_electrostatic.h": "03lammps_MD/src/fix_nequip_electrostatic.h",
        "active_learning/H_transfer/H_transfer_xi_scan_metadata.csv": "data/H_transfer/generation_metadata.csv",
        "active_learning/H_transfer/selected_base_environments.csv": "data/H_transfer/base_environments.csv",
        "active_learning/water_orientation/md_plateau_onset_combined_58frames_metadata.csv": "data/active_learning/selection_metadata.csv",
    }
    for name in ("__init__.py", "combined_model.py", "combined_head.py"):
        copies[f"learn_EF/add_tensile/modules/{name}"] = f"01charge_response_model/modules/{name}"
    manifest = {"copied_assets": [], "datasets": []}
    for src, dst in copies.items():
        destination = HERE / dst
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(f"Packaging is not a runtime step: {destination}")
        shutil.copy2(ROOT/src, destination)
        manifest["copied_assets"].append(dict(source=src, destination=dst, source_sha256=digest(ROOT/src)))
    shutil.copy2(ROOT.parent/"lammps-mace/LICENSE", HERE/"03lammps_MD/src/LAMMPS_LICENSE")
    sources = [
        ("original_AIMD", "train_pool", "learn_EF/EF_data/train_0field_1of3.xyz",
         "learn_EF/add_tensile/datasets/train_original_residual_alpha_0d35.xyz", 475),
        ("original_AIMD", "test", "learn_EF/EF_data/test_0field_1of3.xyz",
         "learn_EF/add_tensile/datasets/test_residual_alpha_0d35.xyz", 333),
        ("H_transfer", "pool", "active_learning/H_transfer/proton_transfer.xyz",
         "active_learning/H_transfer/H_transfer_residual_alpha_0d35.xyz", 42),
        ("active_learning", "pool", "active_learning/water_orientation/plateau.xyz",
         "active_learning/water_orientation/plateau_residual_alpha_0d35.xyz", 58),
    ]
    for category, name, total_src, residual_src, expected in sources:
        total, residual = read(ROOT/total_src, ":"), read(ROOT/residual_src, ":")
        assert len(total) == len(residual) == expected
        clean_total, clean_residual = [], []
        for i, (a, b) in enumerate(zip(total, residual)):
            np.testing.assert_array_equal(a.numbers, b.numbers)
            np.testing.assert_allclose(a.positions, b.positions, atol=1e-7, rtol=0)
            np.testing.assert_allclose(a.cell, b.cell, atol=1e-7, rtol=0)
            energy, forces = float(a.info["total_energy"]), a.get_forces()
            er, fr = float(b.info["total_energy"]), b.get_forces()
            assert np.isfinite(energy) and np.isfinite(er) and np.isfinite(forces).all() and np.isfinite(fr).all()
            for targets, e, f in [(clean_total, energy, forces), (clean_residual, er, fr)]:
                c = Atoms(numbers=a.numbers, positions=a.positions, cell=a.cell, pbc=a.pbc)
                c.info.update(total_energy=e, category=category, category_index=i)
                if "subset_source_index" in a.info:
                    c.info["original_file_index"] = int(a.info["subset_source_index"])
                c.calc = SinglePointCalculator(c, forces=f)
                targets.append(c)
            clean_residual[-1].info.update(DFT_energy=energy, LR_energy=energy-er, ewald_alpha=0.35)
            clean_residual[-1].arrays.update(DFT_forces=forces, LR_forces=forces-fr)
        dest = HERE/"data"/category
        dest.mkdir(parents=True, exist_ok=True)
        write(dest/f"{name}_total.xyz", clean_total)
        write(dest/f"{name}_residual.xyz", clean_residual)
        for stem, objects in [("total", clean_total), ("residual", clean_residual)]:
            path = dest/f"{name}_{stem}.xyz"
            restored = read(path, ":")
            for a, b in zip(objects, restored):
                np.testing.assert_allclose(a.get_forces(), b.get_forces(), atol=1e-7, rtol=0)
            manifest["datasets"].append(dict(path=str(path.relative_to(HERE)), frames=expected,
                kind=stem, source=total_src if stem=="total" else residual_src,
                source_sha256=digest(ROOT/(total_src if stem=="total" else residual_src)), sha256=digest(path)))

    # Keep precisely the five historical start structures, without trained SR models.
    root = ROOT/"learn_EF/add_tensile/residual_alpha_0d35_Htransfer_close_contact_plateau_continue100/MD_continue100_5starts"
    starts = ["run_00_previous_single_start", "run_01_frame_0274", "run_02_frame_0651", "run_03_frame_0871", "run_04_frame_1308"]
    out = HERE/"03lammps_MD/starts"
    out.mkdir(parents=True, exist_ok=True)
    for i, start in enumerate(starts):
        src = root/start/"initial_frame.xyz"
        a = read(src)
        clean = Atoms(numbers=a.numbers, positions=a.positions, cell=a.cell, pbc=a.pbc)
        clean.info.update(start_id=i, historical_start=start, velocity_seed=[62000,53274,54651,55871,57308][i])
        write(out/f"start_{i:02d}.xyz", clean)
        manifest["copied_assets"].append(dict(source=str(src.relative_to(ROOT)),
            destination=f"03lammps_MD/starts/start_{i:02d}.xyz", source_sha256=digest(src)))
    (HERE/"provenance.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print("Copied response weights/source, total/residual categories and five initial structures; no MACE weights.")


if __name__ == "__main__":
    main()
