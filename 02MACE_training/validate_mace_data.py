"""Verify MACE itself sees nonmissing E/F labels; does not train a model."""
import json
from pathlib import Path
import numpy as np
from ase.io import read
from mace.data.utils import KeySpecification, load_from_xyz

HERE = Path(__file__).resolve().parent


def main():
    report=[]
    for path in sorted((HERE/"datasets").glob("*.xyz")):
        spec=KeySpecification.from_defaults().update(info_keys={"energy":"total_energy"},arrays_keys={"forces":"forces"})
        _, configs=load_from_xyz(str(path),spec)
        frames=read(path,":")
        assert len(configs)==len(frames)
        for c,a in zip(configs,frames):
            assert c.property_weights["forces"]>0 and c.property_weights["energy"]>0
            np.testing.assert_allclose(c.properties["forces"],a.get_forces(),atol=1e-12)
            np.testing.assert_allclose(c.properties["energy"],a.info["total_energy"],atol=1e-12)
        report.append(dict(file=path.name,frames=len(frames),all_force_and_energy_labels_present=True))
    (HERE/"mace_data_validation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
