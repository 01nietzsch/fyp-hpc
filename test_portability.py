"""Relocate the package and test MD folder generation WITHOUT MACE training."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE=Path(__file__).resolve().parent


def main():
    with tempfile.TemporaryDirectory(prefix="au_water_portability_") as directory:
        relocated=Path(directory)/HERE.name
        shutil.copytree(HERE,relocated,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        subprocess.run([sys.executable,str(relocated/"verify_bundle.py")],cwd=directory,check=True)
        path=relocated/"03lammps_MD/prepare_md.py"
        spec=importlib.util.spec_from_file_location("relocated_md",path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fake_model=relocated/"02MACE_training/baseline/models/baseline.model"
        fake_model.parent.mkdir()
        fake_model.write_bytes(b"Test placeholder, never used for inference")

        def fake_export(command, **kwargs):
            target=Path(command[3]).with_name("residual.model-lammps.pt")
            target.write_bytes(b"Mocked export for folder-layout test only")

        with patch.object(sys,"argv",[str(path),"baseline","--steps","0"]), patch.object(module.subprocess,"run",fake_export):
            module.main()
        for i in range(5):
            run=relocated/"03lammps_MD/runs/baseline"/f"start_{i:02d}"
            control=(run/"control.inp").read_text()
            assert "@" not in control and "run 0" in control and "/Users/" not in control
            assert len((run/"frozen.inc").read_text().splitlines()[0].split()[3:])==48
            for name in ("initial.xyz","structure.lmp","residual.model-lammps.pt","response.nequip.pth"):
                assert (run/name).is_file() and not (run/name).is_symlink()
    report=dict(relocated_data_and_syntax_checks="passed",five_start_MD_layout="passed",
                caveat="MACE export mocked for layout test; actual student model requires deploy and static parity after training.")
    (HERE/"portability_validation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
