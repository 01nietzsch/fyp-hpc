"""Heads for q_i plus tensor-derived gamma_zz,i and alpha_zz,i.

The finite-field response part intentionally mirrors
``learn_chg_pot_tensor.modules.tensor_response_head.TensorResponseHead`` so the
trained ``learn_chg_pot_tensor`` trunk and gamma/alpha head weights can be used
as a warm start for the combined model.
"""
import torch
from e3nn import o3
from e3nn.io import CartesianTensor
from nequip.data import AtomicDataDict
from nequip.nn import GraphModuleMixin


class CombinedHead(GraphModuleMixin, torch.nn.Module):
    def __init__(
        self,
        irreps_in,
        type_names,
        q_field: str = "q_atom",
        gamma_field: str = "gamma_atom",
        alpha_field: str = "alpha_atom",
        gamma_tensor_field: str = "gamma_tensor",
        alpha_tensor_field: str = "alpha_tensor",
        gamma_residual_field: str = "gamma_residual_atom",
        alpha_residual_field: str = "alpha_residual_atom",
        gamma_tensor_residual_field: str = "gamma_tensor_residual",
        alpha_tensor_residual_field: str = "alpha_tensor_residual",
        q_bias_init=None,
        gamma_baseline_init=None,
        alpha_baseline_init=None,
        gamma_residual_scale: float = 1.0,
        alpha_residual_scale: float = 1.0,
        fix_zero_species=None,
    ):
        super().__init__()
        self.q_field = q_field
        self.gamma_field = gamma_field
        self.alpha_field = alpha_field
        self.gamma_tensor_field = gamma_tensor_field
        self.alpha_tensor_field = alpha_tensor_field
        self.gamma_residual_field = gamma_residual_field
        self.alpha_residual_field = alpha_residual_field
        self.gamma_tensor_residual_field = gamma_tensor_residual_field
        self.alpha_tensor_residual_field = alpha_tensor_residual_field
        self.type_names = list(type_names)
        self.gamma_residual_scale = float(gamma_residual_scale)
        self.alpha_residual_scale = float(alpha_residual_scale)

        node_irreps = irreps_in[AtomicDataDict.NODE_FEATURES_KEY]
        idx_0e = []
        idx_even = []
        offset = 0
        for mul, ir in node_irreps:
            chunk = mul * ir.dim
            if ir.l == 0 and ir.p == 1:
                idx_0e.extend(range(offset, offset + chunk))
            if ir.p == 1:
                idx_even.extend(range(offset, offset + chunk))
            offset += chunk
        self.register_buffer("_idx_0e", torch.tensor(idx_0e, dtype=torch.long))
        self.register_buffer("_idx_even", torch.tensor(idx_even, dtype=torch.long))

        irreps_0e = o3.Irreps(
            [(mul, ir) for mul, ir in node_irreps if ir.l == 0 and ir.p == 1]
        )
        irreps_even = o3.Irreps([(mul, ir) for mul, ir in node_irreps if ir.p == 1])
        self.tensor_spec = CartesianTensor("ij=ji")
        irreps_tensor = o3.Irreps(str(self.tensor_spec))

        self.lin_q = o3.Linear(irreps_0e, o3.Irreps("1x0e"))
        self.lin_gamma_tensor = o3.Linear(irreps_even, irreps_tensor)
        self.lin_alpha_tensor = o3.Linear(irreps_even, irreps_tensor)
        torch.nn.init.zeros_(self.lin_q.weight)
        torch.nn.init.zeros_(self.lin_gamma_tensor.weight)
        torch.nn.init.zeros_(self.lin_alpha_tensor.weight)

        if q_bias_init is None:
            bias_list = [0.0] * len(self.type_names)
        else:
            bias_list = list(q_bias_init)
            assert len(bias_list) == len(self.type_names)
        self.q_bias = torch.nn.Parameter(torch.tensor(bias_list, dtype=torch.float32))

        if gamma_baseline_init is None:
            gamma_baseline = [0.0] * len(self.type_names)
        else:
            gamma_baseline = list(gamma_baseline_init)
            assert len(gamma_baseline) == len(self.type_names)
        if alpha_baseline_init is None:
            alpha_baseline = [0.0] * len(self.type_names)
        else:
            alpha_baseline = list(alpha_baseline_init)
            assert len(alpha_baseline) == len(self.type_names)
        self.gamma_baseline = torch.nn.Parameter(
            torch.tensor(gamma_baseline, dtype=torch.float32)
        )
        self.alpha_baseline = torch.nn.Parameter(
            torch.tensor(alpha_baseline, dtype=torch.float32)
        )

        keep = [1.0] * len(self.type_names)
        if fix_zero_species is not None:
            for symbol in fix_zero_species:
                assert symbol in self.type_names, f"{symbol!r} not in {self.type_names}"
                keep[self.type_names.index(symbol)] = 0.0
        self.register_buffer("_keep_mask", torch.tensor(keep, dtype=torch.float32))
        self.fix_zero_species = list(fix_zero_species) if fix_zero_species else []

        irreps_out = dict(irreps_in)
        irreps_out[self.q_field] = o3.Irreps("1x0e")
        irreps_out[self.gamma_field] = o3.Irreps("1x0e")
        irreps_out[self.alpha_field] = o3.Irreps("1x0e")
        irreps_out[self.gamma_residual_field] = o3.Irreps("1x0e")
        irreps_out[self.alpha_residual_field] = o3.Irreps("1x0e")
        irreps_out[self.gamma_tensor_field] = irreps_tensor
        irreps_out[self.alpha_tensor_field] = irreps_tensor
        irreps_out[self.gamma_tensor_residual_field] = irreps_tensor
        irreps_out[self.alpha_tensor_residual_field] = irreps_tensor
        self._init_irreps(irreps_in=irreps_in, irreps_out=irreps_out)

    def forward(self, data):
        x = data[AtomicDataDict.NODE_FEATURES_KEY]
        x_0e = x[:, self._idx_0e]
        x_even = x[:, self._idx_even]
        atom_type = data[AtomicDataDict.ATOM_TYPE_KEY].view(-1).long()
        keep = self._keep_mask[atom_type].view(-1, 1)

        q_lin = self.lin_q(x_0e)
        q_bias = self.q_bias[atom_type].view(-1, 1)

        gamma_ir = self.gamma_residual_scale * self.lin_gamma_tensor(x_even)
        alpha_ir = self.alpha_residual_scale * self.lin_alpha_tensor(x_even)
        gamma_tensor_residual = self.tensor_spec.to_cartesian(gamma_ir)
        alpha_tensor_residual = self.tensor_spec.to_cartesian(alpha_ir)

        eye = torch.eye(3, device=x.device, dtype=x.dtype).view(1, 3, 3)
        gamma_baseline = self.gamma_baseline[atom_type].view(-1, 1, 1)
        alpha_baseline = self.alpha_baseline[atom_type].view(-1, 1, 1)
        gamma_tensor = gamma_tensor_residual + gamma_baseline * eye
        alpha_tensor = alpha_tensor_residual + alpha_baseline * eye

        gamma_zz = gamma_tensor[:, 2, 2:3]
        alpha_zz = alpha_tensor[:, 2, 2:3]
        gamma_residual_zz = gamma_tensor_residual[:, 2, 2:3]
        alpha_residual_zz = alpha_tensor_residual[:, 2, 2:3]

        data[self.q_field] = (q_lin + q_bias) * keep
        data[self.gamma_field] = gamma_zz * keep
        data[self.alpha_field] = alpha_zz * keep
        data[self.gamma_residual_field] = gamma_residual_zz * keep
        data[self.alpha_residual_field] = alpha_residual_zz * keep
        data[self.gamma_tensor_field] = gamma_tensor * keep.view(-1, 1, 1)
        data[self.alpha_tensor_field] = alpha_tensor * keep.view(-1, 1, 1)
        data[self.gamma_tensor_residual_field] = gamma_tensor_residual * keep.view(-1, 1, 1)
        data[self.alpha_tensor_residual_field] = alpha_tensor_residual * keep.view(-1, 1, 1)
        return data
