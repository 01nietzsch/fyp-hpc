#!/usr/bin/env python
"""Export the frozen add_tensile response model's charge heads for LAMMPS.

The exported TorchScript module accepts the same dictionary layout used by the
LAMMPS NequIP pair style and returns only the electrostatic quantities needed by
``fix nequip/electrostatic``:

    q_zero_potential, mu_zero, sigma_el, sigma_core, z_val, P_z,
    P_unscreened, Gamma_z, A

This mirrors the reciprocal-only zero-field path used by
the packaged ``electrostatic_zero_field.py``.
The LAMMPS fix computes reciprocal energy, reciprocal forces, and ``Z_zz`` from
these differentiable outputs with LibTorch autograd at each MD step.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict

import torch
from ase.io import read
from nequip.data import AtomicDataDict, from_ase
from nequip.data.transforms import ChemicalSpeciesToAtomTypeMapper, NeighborListTransform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from modules.combined_model import CombinedModel  # noqa: E402


def _strip_state_key(key: str) -> str:
    for prefix in ("model.ema_model.", "model.sole_model.", "model.", "sole_model."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _version_number(path: Path) -> int:
    for parent in path.parents:
        if parent.name.startswith("version_"):
            return int(parent.name.split("_")[-1])
    return -1


def find_checkpoint(version_dir: Path | None, ckpt: Path | None) -> Path:
    if ckpt is not None:
        return ckpt.expanduser().resolve()
    root = version_dir if version_dir is not None else HERE / "lightning_logs"
    root = root.expanduser().resolve()
    if root.name.startswith("version_"):
        candidates = list((root / "checkpoints").glob("best.ckpt"))
        if not candidates:
            candidates = sorted((root / "checkpoints").glob("last*.ckpt"))
    else:
        candidates = sorted(
            root.glob("version_*/checkpoints/best.ckpt"),
            key=_version_number,
        )
        if not candidates:
            candidates = sorted(
                root.glob("version_*/checkpoints/last*.ckpt"),
                key=_version_number,
            )
    if not candidates:
        raise FileNotFoundError(f"No checkpoint found under {root}")
    return candidates[-1].resolve()


def load_combined_model(ckpt_path: Path) -> tuple[CombinedModel, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_kwargs = dict(ckpt["hyper_parameters"]["model"])
    model_kwargs.pop("_target_", None)
    model_kwargs["pretrained_chg_pot_ckpt"] = None
    model = CombinedModel(**model_kwargs)

    current = model.state_dict()
    state = {}
    for key, value in ckpt["state_dict"].items():
        clean = _strip_state_key(key)
        if clean in current and tuple(current[clean].shape) == tuple(value.shape):
            state[clean] = value.to(dtype=current[clean].dtype)

    missing, unexpected = model.load_state_dict(state, strict=False)
    critical_missing = [
        key
        for key in missing
        if key.startswith(("net.", "head.", "log_sigma", "log_sigma_core", "z_valence"))
    ]
    if critical_missing or unexpected:
        raise RuntimeError(
            "Could not load combined checkpoint cleanly: "
            f"critical_missing={critical_missing[:10]}, unexpected={unexpected[:10]}"
        )
    model.eval()
    model.float()
    return model, model_kwargs


def make_example_data(xyz_path: Path, frame: int, model: CombinedModel, r_max: float) -> Dict[str, torch.Tensor]:
    atoms = read(str(xyz_path), index=frame)
    data = from_ase(atoms)
    data = NeighborListTransform(r_max=float(r_max))(data)
    data = ChemicalSpeciesToAtomTypeMapper(
        model_type_names=model.type_names,
        chemical_species_to_atom_type_map={name: name for name in model.type_names},
    )(data)
    data = AtomicDataDict.batched_from_list([data])
    data = AtomicDataDict.to_(data, torch.device("cpu"))
    for key, value in list(data.items()):
        if torch.is_tensor(value) and value.is_floating_point():
            data[key] = value.float()
    data["ewald_alpha"] = torch.tensor([0.35], dtype=torch.float32)
    return data


class CombinedElectrostaticWrapper(torch.nn.Module):
    def __init__(self, model: CombinedModel):
        super().__init__()
        self.model = model
        self.v_nz = int(model.v_nz)
        self.v_grid_roll = int(model.v_grid_roll)
        self.v_eps0 = float(model.v_eps0)
        self.v_dx_corr = int(model.v_dx_corr)
        self.v_dipcorr_grid = -1 if model.v_dipcorr_grid is None else int(model.v_dipcorr_grid)

    @staticmethod
    def _gaussian(diff: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        inv_sig = 1.0 / sigma.unsqueeze(1)
        norm = 0.3989422804014327
        return torch.exp(-0.5 * (diff * inv_sig) ** 2) * inv_sig * norm

    def _build_zero_field_rho(
        self,
        pos_z: torch.Tensor,
        q: torch.Tensor,
        mu: torch.Tensor,
        sigma_el: torch.Tensor,
        sigma_core: torch.Tensor,
        z_val: torch.Tensor,
        Lz: torch.Tensor,
        z_grid: torch.Tensor,
    ) -> torch.Tensor:
        diff = z_grid.unsqueeze(0) - pos_z.unsqueeze(1)
        diff = diff - Lz * torch.round(diff / Lz)
        g_el = self._gaussian(diff, sigma_el)
        g_core = self._gaussian(diff, sigma_core)
        inv_sig_el = 1.0 / sigma_el.unsqueeze(1)
        rho_core = ((-z_val).unsqueeze(1) * g_core).sum(dim=0)
        rho_el = ((z_val + q).unsqueeze(1) * g_el).sum(dim=0)
        rho_mu = (mu.unsqueeze(1) * diff * inv_sig_el**2 * g_el).sum(dim=0)
        return rho_core + rho_el + rho_mu

    def _apply_dipole_correction_grid(
        self,
        rho_z: torch.Tensor,
        z_grid: torch.Tensor,
        dz: torch.Tensor,
        grid: int,
        dx_corr: int,
    ) -> torch.Tensor:
        dipole = (rho_z * z_grid).sum() * dz
        gp = (int(grid) + self.v_grid_roll) % self.v_nz
        q_corr = dipole / (float(dx_corr) * dz)
        idx = torch.tensor([gp, (gp + int(dx_corr)) % self.v_nz], device=rho_z.device)
        val = torch.stack([q_corr / dz, -q_corr / dz])
        return rho_z.index_add(0, idx, val)

    def _reciprocal_energy_from_rho(
        self,
        rho_z: torch.Tensor,
        area_xy: torch.Tensor,
        dz: torch.Tensor,
        ewald_alpha: torch.Tensor,
    ) -> torch.Tensor:
        rho_k = torch.fft.fft(rho_z)
        k = (2.0 * torch.pi) * torch.fft.fftfreq(self.v_nz, d=dz).to(
            rho_z.device, rho_z.dtype
        )
        mask = k != 0
        phi_k = torch.zeros_like(rho_k)
        damping = torch.exp(-(k[mask] ** 2) / (4.0 * ewald_alpha**2))
        phi_k[mask] = (rho_k[mask] / area_xy) * damping / (self.v_eps0 * k[mask] ** 2)
        return 0.5 * dz / float(self.v_nz) * torch.real(
            torch.sum(rho_k[mask] * torch.conj(phi_k[mask]))
        )

    def _run_heads(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        data = self.model.net(data)
        data = self.model.head(data)

        pos = data["pos"]
        atom_type = data["atom_types"].view(-1).long()
        z = pos[:, 2:3]

        q = data["q_atom"].view(-1, 1)
        raw_gamma = data["gamma_atom"].view(-1, 1)
        raw_alpha = data["alpha_atom"].view(-1, 1)

        keep = self.model.head._keep_mask[atom_type].view(-1, 1)
        n_free = keep.sum(dim=0, keepdim=True).clamp_min(1.0)
        gamma_sum_raw = raw_gamma.sum(dim=0, keepdim=True)
        gamma = (raw_gamma - gamma_sum_raw / n_free) * keep
        alpha = raw_alpha * keep

        P_unscreened = (q * z).sum(dim=0, keepdim=True)
        Gamma_z = (gamma * z).sum(dim=0, keepdim=True)
        A = alpha.sum(dim=0, keepdim=True)
        P_z = P_unscreened * (1.0 + Gamma_z + A)

        q_zero = q + gamma * P_unscreened
        mu_zero = alpha * P_unscreened

        data["q_zero_potential"] = q_zero
        data["mu_zero"] = mu_zero
        data["P_unscreened"] = P_unscreened
        data["Gamma_z"] = Gamma_z
        data["A"] = A
        data["P_z"] = P_z
        data["gamma_atom"] = gamma
        data["alpha_atom"] = alpha
        return data

    def forward(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        pos = data["pos"]
        data = self._run_heads(data)

        atom_type = data["atom_types"].view(-1).long()
        sigma_el = torch.exp(self.model.log_sigma)[atom_type]
        sigma_core = torch.exp(self.model.log_sigma_core)[atom_type]
        z_val = self.model.z_valence[atom_type]

        out = torch.jit.annotate(Dict[str, torch.Tensor], {})
        out["P_z"] = data["P_z"]
        out["P_unscreened"] = data["P_unscreened"]
        out["Gamma_z"] = data["Gamma_z"]
        out["A"] = data["A"]
        out["q_zero_potential"] = data["q_zero_potential"]
        out["mu_zero"] = data["mu_zero"]
        out["sigma_el"] = sigma_el.view(-1, 1)
        out["sigma_core"] = sigma_core.view(-1, 1)
        out["z_val"] = z_val.view(-1, 1)
        out["gamma_atom"] = data["gamma_atom"]
        out["alpha_atom"] = data["alpha_atom"]
        return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--version-dir", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "response.nequip.pth",
    )
    parser.add_argument(
        "--method",
        choices=("auto", "script", "trace"),
        default="auto",
        help="TorchScript export method. auto tries script, then falls back to trace.",
    )
    parser.add_argument(
        "--example-xyz",
        type=Path,
        default=HERE.parent / "data/original_AIMD/train_pool_total.xyz",
        help="Structure used only when tracing is required.",
    )
    parser.add_argument("--example-frame", type=int, default=0)
    args = parser.parse_args()

    ckpt = find_checkpoint(args.version_dir, args.ckpt)
    model, model_kwargs = load_combined_model(ckpt)
    wrapper = CombinedElectrostaticWrapper(model).eval()

    method_used = args.method
    if args.method in ("auto", "script"):
        try:
            scripted = torch.jit.script(wrapper)
            method_used = "script"
        except Exception:
            if args.method == "script":
                raise
            example = make_example_data(
                args.example_xyz.expanduser().resolve(),
                args.example_frame,
                model,
                float(model_kwargs["r_max"]),
            )
            scripted = torch.jit.trace(wrapper, (example,), strict=False, check_trace=False)
            method_used = "trace"
    else:
        example = make_example_data(
            args.example_xyz.expanduser().resolve(),
            args.example_frame,
            model,
            float(model_kwargs["r_max"]),
        )
        scripted = torch.jit.trace(wrapper, (example,), strict=False, check_trace=False)

    extra_files = {
        "r_max": str(float(model_kwargs["r_max"])),
        "type_names": " ".join(model.type_names),
        "num_types": str(len(model.type_names)),
        "allow_tf32": "0",
        "electrostatic_metadata.json": json.dumps(
            {
                "checkpoint": "checkpoints/response_best.ckpt",
                "export_method": method_used,
                "v_nz": model.v_nz,
                "v_grid_roll": model.v_grid_roll,
                "v_dipcorr_grid": model.v_dipcorr_grid,
                "v_dx_corr": model.v_dx_corr,
                "v_eps0": model.v_eps0,
                "default_ewald_alpha": 0.35,
                "outputs": [
                    "q_zero_potential",
                    "mu_zero",
                    "sigma_el",
                    "sigma_core",
                    "z_val",
                    "P_z",
                    "P_unscreened",
                    "Gamma_z",
                    "A",
                ],
            },
            indent=2,
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(scripted, str(args.output), _extra_files=extra_files)
    print(f"checkpoint: {ckpt}")
    print(f"method: {method_used}")
    print(f"wrote: {args.output}")


if __name__ == "__main__":
    main()
