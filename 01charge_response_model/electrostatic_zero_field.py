"""Reciprocal-only zero-field energy/force with the frozen add_tensile response model.

The combined model predicts zero-field q, gamma, and alpha. For the EF residual
workflow we freeze the model parameters, not their geometry dependence, and reconstruct the same zero-field charge
density used for V_DFT. In this branch, the electrostatic subtraction keeps only
the smooth long-range reciprocal/Ewald contribution:

    phi_k = rho_k / (eps0 * A_xy * k^2) * exp(-k^2 / (4 * alpha^2))
    E_elec = 0.5 * dz / Nz * sum_{k != 0} rho_k conj(phi_k)
    F_elec = -dE_elec/dR

No real-space short-range Ewald correction is added.
"""
from __future__ import annotations

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nequip.data import AtomicDataDict, from_ase  # noqa: E402
from nequip.data.transforms import (  # noqa: E402
    ChemicalSpeciesToAtomTypeMapper,
    NeighborListTransform,
)
from nequip.nn.utils import scatter  # noqa: E402

from modules.combined_model import CombinedModel  # noqa: E402


def find_latest_best_checkpoint(root: Path) -> Path:
    def version_number(path: Path) -> int:
        name = path.parents[1].name
        return int(name.split("_")[-1]) if name.startswith("version_") else -1

    ckpts = sorted(
        root.glob("lightning_logs/version_*/checkpoints/best.ckpt"),
        key=version_number,
    )
    if not ckpts:
        ckpts = sorted(
            root.glob("lightning_logs/version_*/checkpoints/last*.ckpt"),
            key=version_number,
        )
    if not ckpts:
        raise FileNotFoundError(f"No combined checkpoint found under {root}")
    return ckpts[-1]


def _strip_state_key(key: str) -> str:
    for prefix in ("model.ema_model.", "model.sole_model.", "model.", "sole_model."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def load_combined_model(ckpt_path: Path, device: torch.device) -> CombinedModel:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_kwargs = dict(ckpt["hyper_parameters"]["model"])
    model_kwargs.pop("_target_", None)
    model_kwargs["pretrained_chg_pot_ckpt"] = None
    model = CombinedModel(**model_kwargs).to(device)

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
            f"Could not load combined checkpoint cleanly; "
            f"critical_missing={critical_missing[:10]}, unexpected={unexpected[:10]}"
        )
    model.to(device=device, dtype=torch.float32)
    model.eval()
    return model


def make_atomic_data(atoms, model: CombinedModel, device: torch.device):
    data = from_ase(atoms)
    data = NeighborListTransform(r_max=5.0)(data)
    data = ChemicalSpeciesToAtomTypeMapper(
        model_type_names=model.type_names,
        chemical_species_to_atom_type_map={s: s for s in model.type_names},
    )(data)
    data = AtomicDataDict.batched_from_list([data])
    data = AtomicDataDict.to_(data, device)
    for key, value in list(data.items()):
        if torch.is_tensor(value) and value.is_floating_point():
            data[key] = value.to(dtype=torch.float32)
    return data


def predict_zero_field_scalars(model: CombinedModel, data: dict):
    data = model.net(data)
    data = model.head(data)

    pos = data[AtomicDataDict.POSITIONS_KEY]
    q = data["q_atom"].view(-1, 1)
    raw_gamma = data["gamma_atom"].view(-1, 1)
    raw_alpha = data["alpha_atom"].view(-1, 1)
    z = pos[:, 2:3]

    if AtomicDataDict.BATCH_KEY in data:
        batch = data[AtomicDataDict.BATCH_KEY]
        n_frames = AtomicDataDict.num_frames(data)
    else:
        batch = torch.zeros(q.shape[0], dtype=torch.long, device=q.device)
        n_frames = 1

    atom_type = data[AtomicDataDict.ATOM_TYPE_KEY].view(-1).long()
    keep = model.head._keep_mask[atom_type].view(-1, 1)
    n_free = scatter(keep, batch, dim=0, dim_size=n_frames, reduce="sum").clamp_min(1.0)

    gamma_sum_raw = scatter(raw_gamma, batch, dim=0, dim_size=n_frames, reduce="sum")
    gamma = (raw_gamma - gamma_sum_raw[batch] / n_free[batch]) * keep
    alpha = raw_alpha * keep

    p_unscreened = scatter(q * z, batch, dim=0, dim_size=n_frames, reduce="sum")
    q_screen_zero = gamma * p_unscreened[batch]
    q_zero_potential = q + q_screen_zero
    mu_zero = alpha * p_unscreened[batch]

    sigma_el = torch.exp(model.log_sigma)[atom_type]
    sigma_core = torch.exp(model.log_sigma_core)[atom_type]
    z_val = model.z_valence[atom_type]
    cell = data[AtomicDataDict.CELL_KEY].view(n_frames, 3, 3)

    return {
        "pos": pos,
        "q_zero_potential": q_zero_potential,
        "mu_zero": mu_zero,
        "sigma_el": sigma_el,
        "sigma_core": sigma_core,
        "z_val": z_val,
        "batch": batch,
        "n_frames": n_frames,
        "cell": cell,
        "p_unscreened": p_unscreened,
    }


def reciprocal_energy_from_rho(
    model: CombinedModel,
    rho_z: torch.Tensor,
    A_xy: torch.Tensor,
    dz: torch.Tensor,
    ewald_alpha: float = 0.25,
    mode_cutoff: int | None = None,
) -> torch.Tensor:
    if ewald_alpha <= 0.0:
        raise ValueError(f"ewald_alpha must be positive, got {ewald_alpha}")
    rho_line_k = torch.fft.fft(rho_z)
    k = (2.0 * torch.pi) * torch.fft.fftfreq(
        rho_z.shape[0], d=dz
    ).to(rho_z.device, rho_z.dtype)
    mask = k != 0
    if mode_cutoff is not None:
        modes = torch.fft.fftfreq(rho_z.shape[0], d=1.0).to(rho_z.device, rho_z.dtype)
        integer_modes = torch.round(modes * rho_z.shape[0]).abs()
        mask = mask & (integer_modes <= int(mode_cutoff))

    phi_k = torch.zeros_like(rho_line_k)
    damping = torch.exp(-(k[mask] ** 2) / (4.0 * float(ewald_alpha) ** 2))
    phi_k[mask] = (
        (rho_line_k[mask] / A_xy)
        * damping
        / (model.v_eps0 * k[mask] ** 2)
    )
    return 0.5 * dz / rho_z.shape[0] * torch.real(
        torch.sum(rho_line_k[mask] * torch.conj(phi_k[mask]))
    )


def electrostatic_energy(
    model: CombinedModel,
    scalars: dict,
    ewald_alpha: float = 0.25,
    reciprocal_mode_cutoff: int | None = None,
) -> torch.Tensor:
    pos = scalars["pos"]
    batch = scalars["batch"]
    cell = scalars["cell"]
    energies = []
    for frame in range(scalars["n_frames"]):
        sel = batch == frame
        Lx = cell[frame, 0, 0]
        Ly = cell[frame, 1, 1]
        Lz = cell[frame, 2, 2]
        dz = Lz / model.v_nz
        z_grid = torch.arange(model.v_nz, device=pos.device, dtype=pos.dtype) * dz
        roll_dz = model.v_grid_roll * dz
        pos_z_shifted = (pos[sel, 2] + roll_dz) % Lz
        rho = model._build_zero_field_rho(
            pos_z_shifted,
            scalars["q_zero_potential"][sel, 0],
            scalars["mu_zero"][sel, 0],
            scalars["sigma_el"][sel],
            scalars["sigma_core"][sel],
            scalars["z_val"][sel],
            Lz,
            z_grid,
        )
        if model.v_dipcorr_grid is not None:
            rho = model._apply_dipole_correction_grid(
                rho, z_grid, dz, model.v_dipcorr_grid, model.v_dx_corr
            )
        energies.append(
            reciprocal_energy_from_rho(
                model,
                rho,
                Lx * Ly,
                dz,
                ewald_alpha=ewald_alpha,
                mode_cutoff=reciprocal_mode_cutoff,
            )
        )
    return torch.stack(energies).view(-1, 1)


def electrostatic_energy_force(
    model: CombinedModel,
    atoms,
    device: torch.device,
    ewald_alpha: float = 0.25,
    reciprocal_mode_cutoff: int | None = None,
):
    data = make_atomic_data(atoms, model, device)
    pos = data[AtomicDataDict.POSITIONS_KEY].detach().clone().requires_grad_(True)
    data[AtomicDataDict.POSITIONS_KEY] = pos
    scalars = predict_zero_field_scalars(model, data)
    energy = electrostatic_energy(
        model,
        scalars,
        ewald_alpha=ewald_alpha,
        reciprocal_mode_cutoff=reciprocal_mode_cutoff,
    )
    forces = -torch.autograd.grad(energy.sum(), pos, create_graph=False)[0]
    return (
        float(energy.detach().cpu().sum()),
        forces.detach().cpu().numpy(),
        float(scalars["p_unscreened"].detach().cpu().sum()),
    )
