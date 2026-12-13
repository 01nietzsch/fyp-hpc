"""Check source-category labels, cached subtraction, portability and exclusions."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from ase.io import read

HERE = Path(__file__).resolve().parent


def main():
    manifest=json.loads((HERE/"provenance.json").read_text())
    count=0
    for entry in manifest["datasets"]:
        path=HERE/entry["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==entry["sha256"],path
        frames=read(path,":")
        assert len(frames)==entry["frames"]
        for a in frames:
            f=a.get_forces()
            assert len(a)==260 and f.shape==(260,3) and np.isfinite(f).all()
            assert np.isfinite(a.info["total_energy"])
            if entry["kind"]=="residual":
                np.testing.assert_allclose(f+a.arrays["LR_forces"],a.arrays["DFT_forces"],atol=3e-7)
                np.testing.assert_allclose(a.info["total_energy"]+a.info["LR_energy"],a.info["DFT_energy"],atol=1e-8)
        count+=len(frames)
    checkpoint=HERE/"01charge_response_model/checkpoints/response_best.ckpt"
    expected=next(e["source_sha256"] for e in manifest["copied_assets"] if e["destination"].endswith("response_best.ckpt"))
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==expected
    with (HERE/"data/H_transfer/generation_metadata.csv").open() as handle:
        metadata=list(csv.DictReader(handle))
    for a,row in zip(read(HERE/"data/H_transfer/pool_total.xyz",":"),metadata):
        o1,o2,h=[int(row[key])-1 for key in ("O1_id","O2_id","moved_H_id")]
        assert [a[i].symbol for i in (o1,o2,h)]==["O","O","H"]
        xi=a.get_distance(h,o2,mic=True)-a.get_distance(h,o1,mic=True)
        np.testing.assert_allclose(xi,float(row["achieved_xi_A"]),atol=1e-6,rtol=0)
    fingerprints={}
    for tag in ("train_pool","test"):
        fingerprints[tag]={hashlib.sha256(np.round(a.positions,6).tobytes()).hexdigest()
                           for a in read(HERE/f"data/original_AIMD/{tag}_total.xyz",":")}
    assert not fingerprints["train_pool"] & fingerprints["test"], "Original train/test geometries overlap"
    for path in HERE.rglob("*.py"):
        ast.parse(path.read_text(),filename=str(path))
    for path in HERE.rglob("*.sh"):
        subprocess.run(["bash","-n",str(path)],check=True)
    for path in HERE.rglob("*.pbs"):
        subprocess.run(["bash","-n",str(path)],check=True)
    for path in HERE.rglob("*.yaml"):
        if "provenance" not in path.parts:
            assert "/Users/" not in path.read_text(),path
    print(f"PASS: {count} total/residual frame records; finite force labels, reconstruction, hashes and syntax.")


if __name__ == "__main__":
    main()
