"""Field registration for the combined zero-field + finite-field model."""
from nequip.data import register_fields

register_fields(
    node_fields=[
        "q_atom",
        "gamma_atom",
        "gamma_tensor",
        "gamma_tensor_residual",
        "gamma_residual_atom",
        "delta_q_atom",
        "alpha_atom",
        "alpha_residual_atom",
        "alpha_tensor",
        "alpha_tensor_residual",
        "Z_zz",
    ],
    graph_fields=[
        "P_z",
        "P_unscreened",
        "Q_target",
        "V_DFT",
        "N_field",
        "Gamma_z_field",
        "A_field",
        "Gamma_z_field_pos_target",
        "A_field_pos_target",
        "S",
        "Delta_P_z",
        "P_ext",
        "Delta_P_q",
        "Delta_P_alpha",
        "Q_delta_target",
        "Delta_q_l2_target",
        "Alpha_l2_target",
        "Delta_V_DFT",
        "Delta_rho_DFT",
        "Delta_rho_model",
        "V_ext",
        "V_resp_DFT",
        "Q_delta",
        "Delta_q_l2",
        "Gamma_l2",
        "Gamma_residual_l2",
        "Alpha_l2",
        "Alpha_residual_l2",
        "V_induced_field",
    ],
)

import torch

torch.set_default_dtype(torch.float32)

import nequip.data.stats as _nequip_stats

_nequip_stats._GLOBAL_DTYPE = torch.float32
