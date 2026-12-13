"""Check deployed response predictions AND their positional derivatives."""
import json
import hashlib
from pathlib import Path
import torch
import numpy as np
from ase.io import read
from export_response import load_combined_model, make_example_data, CombinedElectrostaticWrapper
from electrostatic_zero_field import electrostatic_energy

HERE = Path(__file__).resolve().parent


def energy(model, data, out):
    scalars = dict(out, pos=data["pos"], batch=data["batch"], n_frames=1,
                   cell=data["cell"].view(1,3,3))
    for key in ("sigma_el", "sigma_core", "z_val"):
        scalars[key] = scalars[key].view(-1)
    return electrostatic_energy(model, scalars, ewald_alpha=0.35).sum()


def main():
    torch.set_num_threads(1)
    model, cfg = load_combined_model(HERE/"checkpoints/response_best.ckpt")
    wrapper = CombinedElectrostaticWrapper(model).eval()
    scripted = torch.jit.load(str(HERE/"response.nequip.pth"))
    rows = []
    for category in ("original_AIMD/train_pool", "H_transfer/pool", "active_learning/pool"):
        path = HERE.parent/"data"/(category+"_total.xyz")
        for idx in (0, -1):
            data = make_example_data(path, idx, model, float(cfg["r_max"]))
            data["pos"].requires_grad_(True)
            a, b = wrapper(data.copy()), scripted(data.copy())
            for key in a:
                torch.testing.assert_close(a[key], b[key], atol=2e-5, rtol=2e-5)
            e0, e1 = energy(model,data,a), energy(model,data,b)
            f0 = -torch.autograd.grad(e0,data["pos"],retain_graph=True)[0]
            f1 = -torch.autograd.grad(e1,data["pos"])[0]
            torch.testing.assert_close(f0,f1,atol=3e-4,rtol=2e-5)
            torch.testing.assert_close(e0,e1,atol=3e-4,rtol=2e-5)
            rows.append(dict(category=category, frame=idx, energy_abs_error_eV=float(abs(e0-e1).detach()),
                             max_force_error_eV_A=float((f0-f1).abs().max().detach())))
    (HERE/"export_validation.json").write_text(json.dumps(rows,indent=2)+"\n")
    provenance = dict(checkpoint_sha256=hashlib.sha256((HERE/"checkpoints/response_best.ckpt").read_bytes()).hexdigest(),
        export_sha256=hashlib.sha256((HERE/"response.nequip.pth").read_bytes()).hexdigest(), alpha=0.35)
    (HERE/"response_provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    print(json.dumps(rows,indent=2))


if __name__ == "__main__":
    main()
