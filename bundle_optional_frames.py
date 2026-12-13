"""Maintainer-only: bundle optional distortions without changing training splits."""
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


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest_path = HERE / "provenance.json"
    manifest = json.loads(manifest_path.read_text())
    destination = HERE / "data/optional_distortions"
    destination.mkdir(parents=True, exist_ok=True)
    cache = "learn_EF/add_tensile/datasets/train_augmented_residual_alpha_0d35.xyz"
    sources = [
        ("compressed", "compressed_EF.xyz", cache, "compressed_static", 160),
        ("tensile", "tensile_EF.xyz", cache, "tensile_static", 159),
        ("close_contact", "active_learning/close_contact/close_contact.xyz",
         "active_learning/close_contact/close_contact_residual_alpha_0d35.xyz", "close_contact", 100),
    ]
    for name, raw_path, cache_path, selector, count in sources:
        paths = [destination / f"{name}_{kind}.xyz" for kind in ("total", "residual")]
        if any(path.exists() for path in paths):
            raise FileExistsError(f"Optional group already packaged: {name}")
        total = read(ROOT / raw_path, ":")
        selected = [(i, a) for i, a in enumerate(read(ROOT / cache_path, ":"))
                    if a.info.get("dataset_source") == selector]
        assert len(total) == len(selected) == count
        clean = {"total": [], "residual": []}
        for index, (a, (cache_row, b)) in enumerate(zip(total, selected)):
            assert int(b.info["dataset_source_index"]) == index
            np.testing.assert_array_equal(a.numbers, b.numbers)
            np.testing.assert_array_equal(a.pbc, b.pbc)
            np.testing.assert_allclose(a.positions, b.positions, atol=1e-7, rtol=0)
            np.testing.assert_allclose(a.cell, b.cell, atol=1e-7, rtol=0)
            assert np.isclose(b.info["ewald_alpha"], 0.35)
            energy, forces = float(a.info["total_energy"]), a.get_forces()
            residual_energy, residual_forces = float(b.info["total_energy"]), b.get_forces()
            assert np.isfinite([energy, residual_energy]).all()
            assert np.isfinite(forces).all() and np.isfinite(residual_forces).all()
            for kind, e, f in (("total", energy, forces), ("residual", residual_energy, residual_forces)):
                c = Atoms(numbers=a.numbers, positions=a.positions, cell=a.cell, pbc=a.pbc)
                c.info.update(total_energy=e, category="optional_distortions", subtype=name,
                              category_index=index, source_cache_row=cache_row)
                c.calc = SinglePointCalculator(c, forces=f)
                clean[kind].append(c)
            clean["residual"][-1].info.update(DFT_energy=energy, LR_energy=energy-residual_energy,
                                              ewald_alpha=0.35)
            clean["residual"][-1].arrays.update(DFT_forces=forces, LR_forces=forces-residual_forces)
        for kind, frames in clean.items():
            path = destination / f"{name}_{kind}.xyz"
            write(path, frames)
            for original, restored in zip(frames, read(path, ":")):
                np.testing.assert_allclose(original.get_forces(), restored.get_forces(), atol=1e-7, rtol=0)
            source = raw_path if kind == "total" else cache_path
            manifest["datasets"].append(dict(path=str(path.relative_to(HERE)), frames=count, kind=kind,
                source=source, source_sha256=digest(ROOT / source), sha256=digest(path),
                optional=True, included_in_default_training=False,
                source_rows=list(range(count)) if kind == "total" else [i for i, _ in selected]))
        print(f"Bundled {name}: {count} paired total/residual frames", flush=True)
    source = ROOT / "active_learning/close_contact/close_H_Au_rigid_water_metadata.csv"
    target = destination / "close_contact_metadata.csv"
    shutil.copy2(source, target)
    manifest["copied_assets"].append(dict(source=str(source.relative_to(ROOT)),
        destination=str(target.relative_to(HERE)), source_sha256=digest(source)))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
