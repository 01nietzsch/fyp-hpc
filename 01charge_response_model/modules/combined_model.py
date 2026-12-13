"""Combined zero-field and finite-field response model.

This model integrates the base tensor-alpha model and the secondary field
response model into a single network:

Zero field:
    P_unscreened = sum_i q_i z_i
    P_z = P_unscreened
        + P_unscreened * sum_i gamma_i z_i
        + P_unscreened * sum_i alpha_i
    mu_i = alpha_i P_unscreened

Finite-field response:
    delta_q_i = gamma_i P_ext
    delta_mu_i = alpha_i P_ext
    Delta P_z = P_ext + sum_i delta_q_i z_i + sum_i alpha_i P_ext

The connection is the shared ``gamma_i`` and ``alpha_i``. Both response
coefficients are lab-frame zz components of learned symmetric equivariant
rank-2 tensors plus learnable isotropic species baselines. The finite-field
``Delta_rho`` and ``Delta_V`` branch intentionally mirrors
``learn_chg_pot_tensor`` so its checkpoint can warm-start this model.
"""
import numpy as np
import torch
from pathlib import Path
from e3nn import o3

from nequip.data import AtomicDataDict
from nequip.nn import ConvNetLayer, SequentialGraphNetwork
from nequip.nn.embedding import (
    BesselEdgeLengthEncoding,
    EdgeLengthNormalizer,
    NodeTypeEmbed,
    PolynomialCutoff,
    SphericalHarmonicEdgeAttrs,
)
from nequip.nn.utils import scatter

from modules.combined_head import CombinedHead


EPS0_DEFAULT = 0.005526349358057108


class CombinedModel(torch.nn.Module):
    def __init__(
        self,
        type_names,
        r_max: float,
        num_layers: int = 2,
        l_max: int = 2,
        num_features: int = 32,
        num_bessels: int = 8,
        bessel_trainable: bool = False,
        polynomial_cutoff_p: int = 6,
        radial_mlp_depth: int = 2,
        radial_mlp_width: int = 64,
        avg_num_neighbors: float = 39.0,
        v_nz: int = 540,
        v_eps0: float = EPS0_DEFAULT,
        v_dx_corr: int = 8,
        v_dipcorr_grid: int | None = 471,
        v_sigma_init=None,
        v_freeze_sigma: bool = False,
        v_sigma_core_init=None,
        v_z_valence=None,
        v_grid_roll: int = 76,
        v_vac_pos_z=None,
        v_z_loss_window=None,
        v_dipcorr_exclude_width: int = 0,
        field_v_dx_corr: int = 8,
        field_v_dipcorr_grid: int = 471,
        field_v_z_loss_window=None,
        field_v_dipcorr_exclude_width: int = 0,
        q_bias_init=None,
        gamma_baseline_init=None,
        alpha_baseline_init=None,
        gamma_residual_scale: float = 1.0,
        alpha_residual_scale: float = 1.0,
        fix_zero_species=None,
        pretrained_chg_pot_ckpt=None,
        seed=None,
        model_dtype=None,
        **kwargs,
    ):
        super().__init__()
        self.type_names = list(type_names)
        self.is_graph_model = True

        feature_irreps = o3.Irreps(
            [(num_features, (l, (-1) ** l)) for l in range(l_max + 1)]
        )
        irreps_edge_sh = o3.Irreps.spherical_harmonics(l_max)

        type_embed = NodeTypeEmbed(type_names=self.type_names, num_features=num_features)
        spharm = SphericalHarmonicEdgeAttrs(
            irreps_edge_sh=irreps_edge_sh, irreps_in=type_embed.irreps_out
        )
        edge_norm = EdgeLengthNormalizer(
            r_max=r_max, type_names=self.type_names, irreps_in=spharm.irreps_out
        )
        bessel = BesselEdgeLengthEncoding(
            cutoff=PolynomialCutoff(p=polynomial_cutoff_p),
            num_bessels=num_bessels,
            trainable=bessel_trainable,
            irreps_in=edge_norm.irreps_out,
        )

        modules = {
            "type_embed": type_embed,
            "spharm": spharm,
            "edge_norm": edge_norm,
            "bessel": bessel,
        }
        prev = bessel.irreps_out
        for i in range(num_layers):
            layer = ConvNetLayer(
                irreps_in=prev,
                feature_irreps_hidden=feature_irreps,
                convolution_kwargs={
                    "avg_num_neighbors": avg_num_neighbors,
                    "type_names": self.type_names,
                    "radial_mlp_depth": radial_mlp_depth,
                    "radial_mlp_width": radial_mlp_width,
                },
            )
            modules[f"layer{i}_conv"] = layer
            prev = layer.irreps_out

        self.net = SequentialGraphNetwork(modules)
        self.head = CombinedHead(
            irreps_in=self.net.irreps_out,
            type_names=self.type_names,
            q_bias_init=q_bias_init,
            gamma_baseline_init=gamma_baseline_init,
            alpha_baseline_init=alpha_baseline_init,
            gamma_residual_scale=gamma_residual_scale,
            alpha_residual_scale=alpha_residual_scale,
            fix_zero_species=fix_zero_species,
        )

        self.v_nz = int(v_nz)
        self.v_eps0 = float(v_eps0)
        self.v_dx_corr = int(v_dx_corr)
        self.v_dipcorr_grid = None if v_dipcorr_grid is None else int(v_dipcorr_grid)
        self.field_v_dx_corr = int(field_v_dx_corr)
        self.field_v_dipcorr_grid = int(field_v_dipcorr_grid)
        self.v_grid_roll = int(v_grid_roll)
        self.v_vac_pos_z = None if v_vac_pos_z is None else float(v_vac_pos_z)
        assert 0 <= self.v_grid_roll < self.v_nz

        self.v_z_loss_window = self._parse_window(v_z_loss_window)
        self.field_v_z_loss_window = self._parse_window(field_v_z_loss_window)
        self.v_dipcorr_exclude_width = int(v_dipcorr_exclude_width)
        self.field_v_dipcorr_exclude_width = int(field_v_dipcorr_exclude_width)
        assert self.v_dipcorr_exclude_width >= 0
        assert self.field_v_dipcorr_exclude_width >= 0

        if v_sigma_init is None:
            defaults = {"Au": 0.6740, "O": 0.2274, "H": 0.6965, "Ne": 0.3839}
            sigma_list = [defaults.get(t, 0.5) for t in self.type_names]
        else:
            sigma_list = list(v_sigma_init)
            assert len(sigma_list) == len(self.type_names)
        log_sigma = torch.log(torch.tensor(sigma_list, dtype=torch.float32))
        self.v_freeze_sigma = bool(v_freeze_sigma)
        if self.v_freeze_sigma:
            self.register_buffer("log_sigma", log_sigma)
        else:
            self.log_sigma = torch.nn.Parameter(log_sigma)

        if v_sigma_core_init is None:
            defaults_core = {"Au": 0.4415, "O": 0.2565, "H": 0.2268, "Ne": 0.2416}
            sigma_core = [defaults_core.get(t, 0.4) for t in self.type_names]
        else:
            sigma_core = list(v_sigma_core_init)
            assert len(sigma_core) == len(self.type_names)
        self.register_buffer(
            "log_sigma_core", torch.log(torch.tensor(sigma_core, dtype=torch.float32))
        )

        if v_z_valence is None:
            defaults_z = {"Au": 11.0, "O": 6.0, "H": 1.0, "Ne": 8.0}
            z_val = [defaults_z.get(t, 0.0) for t in self.type_names]
        else:
            z_val = list(v_z_valence)
            assert len(z_val) == len(self.type_names)
        self.register_buffer("z_valence", torch.tensor(z_val, dtype=torch.float32))

        self.float()
        if pretrained_chg_pot_ckpt:
            self._load_pretrained_chg_pot_tensor(pretrained_chg_pot_ckpt)

    @staticmethod
    def _parse_window(window):
        if window is None:
            return None
        assert len(window) == 2
        z_lo, z_hi = float(window[0]), float(window[1])
        assert z_hi > z_lo
        return z_lo, z_hi

    @staticmethod
    def _strip_known_prefix(key):
        for prefix in ("model.sole_model.", "model.", "sole_model."):
            if key.startswith(prefix):
                return key[len(prefix):]
        return key

    @staticmethod
    def _resolve_pretrained_path(path):
        path = Path(path).expanduser()
        if path.is_absolute():
            return path
        here = Path(__file__).resolve()
        candidates = [
            Path.cwd() / path,
            here.parents[1] / path,
            here.parents[2] / path,
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()
        return candidates[0].resolve()

    def _load_pretrained_chg_pot_tensor(self, ckpt_path):
        ckpt_path = self._resolve_pretrained_path(ckpt_path)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_state = ckpt.get("state_dict", ckpt)
        current = self.state_dict()
        matched = {}
        skipped_shape = []
        for key, value in raw_state.items():
            clean_key = self._strip_known_prefix(key)
            if clean_key not in current:
                continue
            if tuple(current[clean_key].shape) != tuple(value.shape):
                skipped_shape.append((clean_key, tuple(value.shape), tuple(current[clean_key].shape)))
                continue
            matched[clean_key] = value.to(dtype=current[clean_key].dtype)

        required = [
            "log_sigma",
            "head.lin_gamma_tensor.weight",
            "head.lin_alpha_tensor.weight",
            "head.gamma_baseline",
            "head.alpha_baseline",
        ]
        missing_required = [key for key in required if key not in matched]
        if missing_required:
            raise RuntimeError(
                "Could not warm-start combined_model_chg_pot from "
                f"{ckpt_path}; missing required matching keys: {missing_required}. "
                "Check that num_features/l_max/type_names and tensor gamma/alpha heads match."
            )

        missing, unexpected = self.load_state_dict(matched, strict=False)
        print(
            f"warm-started combined_model_chg_pot from {ckpt_path}: "
            f"loaded {len(matched)} matching tensors, "
            f"left {len(missing)} new tensors at initialization"
        )
        if skipped_shape:
            preview = ", ".join(
                f"{name}: {src}->{dst}" for name, src, dst in skipped_shape[:5]
            )
            raise RuntimeError(
                "Shape mismatch while warm-starting combined_model_chg_pot. "
                f"Examples: {preview}"
            )
        if unexpected:
            raise RuntimeError(f"Unexpected keys while warm-starting: {unexpected}")

    @staticmethod
    def _gaussian(diff, sigma):
        inv_sig = 1.0 / sigma.unsqueeze(1)
        norm = 1.0 / np.sqrt(2.0 * np.pi)
        return torch.exp(-0.5 * (diff * inv_sig) ** 2) * inv_sig * norm

    @staticmethod
    def _build_zero_field_rho(pos_z, q, mu, sigma_el, sigma_core, z_val, Lz, z_grid):
        diff = z_grid.unsqueeze(0) - pos_z.unsqueeze(1)
        diff = diff - Lz * torch.round(diff / Lz)
        g_el = CombinedModel._gaussian(diff, sigma_el)
        g_core = CombinedModel._gaussian(diff, sigma_core)
        inv_sig_el = 1.0 / sigma_el.unsqueeze(1)
        rho_core = ((-z_val).unsqueeze(1) * g_core).sum(dim=0)
        rho_el = ((z_val + q).unsqueeze(1) * g_el).sum(dim=0)
        rho_mu = (mu.unsqueeze(1) * diff * inv_sig_el**2 * g_el).sum(dim=0)
        return rho_core + rho_el + rho_mu

    @staticmethod
    def _build_response_rho(pos_z, delta_q, mu, sigma_el, Lz, z_grid):
        diff = z_grid.unsqueeze(0) - pos_z.unsqueeze(1)
        diff = diff - Lz * torch.round(diff / Lz)
        g = CombinedModel._gaussian(diff, sigma_el)
        inv_sig = 1.0 / sigma_el.unsqueeze(1)
        rho_q = (delta_q.unsqueeze(1) * g).sum(dim=0)
        rho_mu = (mu.unsqueeze(1) * diff * inv_sig**2 * g).sum(dim=0)
        return rho_q + rho_mu

    def _apply_dipole_correction_vacuum(self, rho_z, z_grid, dz, vac_pos_z):
        nz = rho_z.shape[0]
        dipole = (rho_z * z_grid).sum() * dz
        gp = int(round(vac_pos_z / dz)) % nz
        q_corr = dipole / (self.v_dx_corr * dz)
        idx = torch.tensor([gp, (gp + self.v_dx_corr) % nz], device=rho_z.device)
        val = torch.stack([q_corr / dz, -q_corr / dz])
        return rho_z.index_add(0, idx, val)

    def _apply_dipole_correction_grid(self, rho_z, z_grid, dz, grid, dx_corr):
        nz = rho_z.shape[0]
        dipole = (rho_z * z_grid).sum() * dz
        gp = (int(grid) + self.v_grid_roll) % nz
        q_corr = dipole / (int(dx_corr) * dz)
        idx = torch.tensor([gp, (gp + int(dx_corr)) % nz], device=rho_z.device)
        val = torch.stack([q_corr / dz, -q_corr / dz])
        return rho_z.index_add(0, idx, val)

    def _apply_dipole_correction_fixed_grid(self, rho_z, z_grid, dz):
        return self._apply_dipole_correction_grid(
            rho_z, z_grid, dz, self.field_v_dipcorr_grid, self.field_v_dx_corr
        )

    def _calc_V_pot_1d(self, rho_z, A_xy, dz):
        rho_k = torch.fft.fft(rho_z / A_xy)
        k = (2.0 * np.pi) * torch.fft.fftfreq(rho_z.shape[0], d=dz).to(rho_z.device, rho_z.dtype)
        phi_k = torch.zeros_like(rho_k)
        mask = k != 0
        phi_k[mask] = rho_k[mask] / (self.v_eps0 * k[mask] ** 2)
        return torch.real(torch.fft.ifft(phi_k))

    def _compute_zero_field_V(self, pos, q, mu, sigma_el, sigma_core, z_val, batch, n_frames, cell):
        values = []
        for f in range(n_frames):
            sel = batch == f
            Lx, Ly, Lz = float(cell[f, 0, 0]), float(cell[f, 1, 1]), float(cell[f, 2, 2])
            dz = Lz / self.v_nz
            z_grid = torch.linspace(0.0, Lz, self.v_nz + 1, device=pos.device, dtype=pos.dtype)[:-1]
            roll_dz = self.v_grid_roll * dz
            pos_z = pos[sel, 2]
            pos_z_shifted = (pos_z + roll_dz) % Lz
            rho = self._build_zero_field_rho(
                pos_z_shifted,
                q[sel, 0],
                mu[sel, 0],
                sigma_el[sel],
                sigma_core[sel],
                z_val[sel],
                Lz,
                z_grid,
            )
            if self.v_dipcorr_grid is not None:
                rho = self._apply_dipole_correction_grid(
                    rho, z_grid, dz, self.v_dipcorr_grid, self.v_dx_corr
                )
            elif self.v_vac_pos_z is None:
                z_sorted, _ = torch.sort(pos_z.detach())
                gaps = torch.diff(torch.cat([z_sorted, z_sorted[:1] + Lz]))
                gi = int(torch.argmax(gaps))
                vac_pos_z = (float(z_sorted[gi]) + 0.5 * float(gaps[gi])) % Lz
                rho = self._apply_dipole_correction_vacuum(
                    rho, z_grid, dz, (vac_pos_z + roll_dz) % Lz
                )
            else:
                vac_pos_z = self.v_vac_pos_z
                rho = self._apply_dipole_correction_vacuum(
                    rho, z_grid, dz, (vac_pos_z + roll_dz) % Lz
                )
            V_shifted = self._calc_V_pot_1d(rho, Lx * Ly, dz)
            V = torch.roll(V_shifted, shifts=-self.v_grid_roll, dims=0) if self.v_grid_roll else V_shifted
            values.append(V)
        return torch.stack(values, dim=0)

    def _compute_field_response_V(
        self,
        pos,
        delta_q,
        mu,
        sigma_el,
        batch,
        n_frames,
        cell,
        return_rho: bool = False,
    ):
        values = []
        rho_values = []
        for f in range(n_frames):
            sel = batch == f
            Lx, Ly, Lz = float(cell[f, 0, 0]), float(cell[f, 1, 1]), float(cell[f, 2, 2])
            dz = Lz / self.v_nz
            z_grid = torch.linspace(0.0, Lz, self.v_nz + 1, device=pos.device, dtype=pos.dtype)[:-1]
            roll_dz = self.v_grid_roll * dz
            pos_z_shifted = (pos[sel, 2] + roll_dz) % Lz
            rho_raw = self._build_response_rho(
                pos_z_shifted,
                delta_q[sel, 0],
                mu[sel, 0],
                sigma_el[sel],
                Lz,
                z_grid,
            )
            rho = self._apply_dipole_correction_fixed_grid(rho_raw, z_grid, dz)
            V_shifted = self._calc_V_pot_1d(rho, Lx * Ly, dz)
            V = torch.roll(V_shifted, shifts=-self.v_grid_roll, dims=0) if self.v_grid_roll else V_shifted
            values.append(V)
            if return_rho:
                rho_out = torch.roll(rho_raw, shifts=-self.v_grid_roll, dims=0) if self.v_grid_roll else rho_raw
                rho_values.append(rho_out)
        V_stack = torch.stack(values, dim=0)
        if return_rho:
            return V_stack, torch.stack(rho_values, dim=0)
        return V_stack

    def _apply_v_loss_mask(self, pred, target, cell, window, pos, exclude_grid, exclude_width):
        if window is None and int(exclude_width) <= 0:
            return pred

        keep = torch.ones((self.v_nz,), device=pos.device, dtype=torch.bool)
        if window is not None:
            z_lo, z_hi = window
            Lz = cell[0, 2, 2].detach()
            dz = Lz / self.v_nz
            z_grid = torch.arange(self.v_nz, device=pos.device, dtype=pos.dtype) * dz
            keep = keep & (z_grid >= z_lo) & (z_grid <= z_hi)

        exclude_width = int(exclude_width)
        if exclude_grid is not None and exclude_width > 0:
            start = int(exclude_grid) - exclude_width // 2
            exclude_idx = (torch.arange(exclude_width, device=pos.device) + start) % self.v_nz
            keep[exclude_idx.long()] = False

        return torch.where(keep.view(1, -1), pred, target)

    def forward(self, data):
        pos = data[AtomicDataDict.POSITIONS_KEY]
        had_grad = pos.requires_grad
        if not had_grad:
            pos = pos.detach().requires_grad_(True)
            data[AtomicDataDict.POSITIONS_KEY] = pos

        data = self.net(data)
        data = self.head(data)

        q = data["q_atom"]
        raw_gamma = data["gamma_atom"].view(-1, 1)
        gamma_residual = data["gamma_residual_atom"].view(-1, 1)
        raw_alpha = data["alpha_atom"].view(-1, 1)
        alpha_residual = data["alpha_residual_atom"].view(-1, 1)
        z = pos[:, 2:3]

        if AtomicDataDict.BATCH_KEY in data:
            batch = data[AtomicDataDict.BATCH_KEY]
            n_frames = AtomicDataDict.num_frames(data)
        else:
            batch = torch.zeros(q.shape[0], dtype=torch.long, device=q.device)
            n_frames = 1

        atom_type = data[AtomicDataDict.ATOM_TYPE_KEY].view(-1).long()
        keep = self.head._keep_mask[atom_type].view(-1, 1)
        n_free = scatter(keep, batch, dim=0, dim_size=n_frames, reduce="sum")

        gamma_sum_raw = scatter(raw_gamma, batch, dim=0, dim_size=n_frames, reduce="sum")
        gamma = (raw_gamma - gamma_sum_raw[batch] / n_free[batch]) * keep
        data["gamma_atom"] = gamma
        if "gamma_tensor" in data:
            gamma_tensor = data["gamma_tensor"].clone()
            gamma_tensor[:, 2, 2:3] = gamma
            data["gamma_tensor"] = gamma_tensor

        alpha = raw_alpha * keep
        data["alpha_atom"] = alpha

        P_unscreened = scatter(q * z, batch, dim=0, dim_size=n_frames, reduce="sum")
        Gamma_z = scatter(gamma * z, batch, dim=0, dim_size=n_frames, reduce="sum")
        A = scatter(alpha, batch, dim=0, dim_size=n_frames, reduce="sum")
        S = 1.0 + Gamma_z + A
        P_z = P_unscreened * S
        q_screen_zero = gamma * P_unscreened[batch]
        q_zero_potential = q + q_screen_zero
        mu_zero = alpha * P_unscreened[batch]
        Q_total = scatter(q, batch, dim=0, dim_size=n_frames, reduce="sum")

        dP_dpos = torch.autograd.grad(
            [P_z.sum()], [pos], create_graph=self.training, retain_graph=True
        )[0]
        if dP_dpos is None:
            raise RuntimeError("autograd.grad returned None for dP_z/dpos")
        Z_zz = dP_dpos[:, 2:3]

        P_ext = data["P_ext"].view(n_frames, 1)
        delta_q = gamma * P_ext[batch]
        data["delta_q_atom"] = delta_q
        Delta_P_q = scatter(delta_q * z, batch, dim=0, dim_size=n_frames, reduce="sum")
        mu_field = alpha * P_ext[batch]
        Delta_P_alpha = scatter(mu_field, batch, dim=0, dim_size=n_frames, reduce="sum")
        Delta_P_z = P_ext + Delta_P_q + Delta_P_alpha
        Q_delta = scatter(delta_q, batch, dim=0, dim_size=n_frames, reduce="sum")
        Delta_q_l2 = scatter(delta_q**2, batch, dim=0, dim_size=n_frames, reduce="sum")
        Gamma_l2 = scatter(gamma**2, batch, dim=0, dim_size=n_frames, reduce="sum")
        Gamma_residual_l2 = scatter(gamma_residual**2, batch, dim=0, dim_size=n_frames, reduce="sum")
        Alpha_l2 = scatter(alpha**2, batch, dim=0, dim_size=n_frames, reduce="sum")
        Alpha_residual_l2 = scatter(alpha_residual**2, batch, dim=0, dim_size=n_frames, reduce="sum")

        sigma_el = torch.exp(self.log_sigma)[atom_type]
        sigma_core = torch.exp(self.log_sigma_core)[atom_type]
        z_val = self.z_valence[atom_type]
        cell = data[AtomicDataDict.CELL_KEY].view(n_frames, 3, 3)

        V_zero = self._compute_zero_field_V(
            pos, q_zero_potential, mu_zero, sigma_el, sigma_core, z_val, batch, n_frames, cell
        )
        V_zero = V_zero - V_zero.mean(dim=1, keepdim=True)
        V_zero = self._apply_v_loss_mask(
            V_zero,
            data["V_DFT"].view(n_frames, self.v_nz),
            cell,
            self.v_z_loss_window,
            pos,
            self.v_dipcorr_grid,
            self.v_dipcorr_exclude_width,
        )

        V_field_induced, rho_field_induced = self._compute_field_response_V(
            pos, delta_q, mu_field, sigma_el, batch, n_frames, cell, return_rho=True
        )
        V_field = data["V_ext"].view(n_frames, self.v_nz) + V_field_induced
        V_field = V_field - V_field.mean(dim=1, keepdim=True)
        V_field = self._apply_v_loss_mask(
            V_field,
            data["Delta_V_DFT"].view(n_frames, self.v_nz),
            cell,
            self.field_v_z_loss_window,
            pos,
            self.field_v_dipcorr_grid,
            self.field_v_dipcorr_exclude_width,
        )

        data["P_unscreened"] = P_unscreened
        data["N_field"] = P_unscreened
        data["Gamma_z_field"] = Gamma_z
        data["A_field"] = A
        data["S"] = S
        data["Gamma_z_field_pos_target"] = torch.relu(Gamma_z)
        data["A_field_pos_target"] = torch.relu(A)
        data["P_z"] = P_z
        data["Z_zz"] = Z_zz
        data["Q_target"] = Q_total
        data["V_DFT"] = V_zero
        data["Delta_P_z"] = Delta_P_z
        data["P_ext"] = P_ext
        data["Delta_P_q"] = Delta_P_q
        data["Delta_P_alpha"] = Delta_P_alpha
        data["Q_delta_target"] = Q_delta
        data["Delta_q_l2_target"] = Delta_q_l2
        data["Alpha_l2_target"] = Alpha_l2
        data["Delta_V_DFT"] = V_field
        data["Delta_rho_DFT"] = rho_field_induced
        data["Delta_rho_model"] = rho_field_induced
        data["V_induced_field"] = V_field_induced - V_field_induced.mean(dim=1, keepdim=True)
        data["Q_delta"] = Q_delta
        data["Delta_q_l2"] = Delta_q_l2
        data["Gamma_l2"] = Gamma_l2
        data["Gamma_residual_l2"] = Gamma_residual_l2
        data["Alpha_l2"] = Alpha_l2
        data["Alpha_residual_l2"] = Alpha_residual_l2

        if not had_grad:
            pos.requires_grad_(False)
        return data
