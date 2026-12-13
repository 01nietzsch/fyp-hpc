/* ----------------------------------------------------------------------
   fix_nequip_electrostatic.h

   Model-based reciprocal electrostatic correction for pair_style nequip.

   Syntax:
     fix ID group nequip/electrostatic <model.nequip.pth> <t1> ... <tn> \
         [alpha 0.25] [efield Ex Ey Ez] [field_force yes|no] \
         [field_density yes|no] [field_reciprocal zero|induced] [stride N]

   The TorchScript model returns differentiable q/mu/P outputs. This fix builds
   the reciprocal-only zero-field electrostatic energy in LibTorch and adds its
   force in post_force. With field_force yes and Ez, it also adds
   Fx += Z_zx * Ez, Fy += Z_zy * Ez, and Fz += Z_zz * Ez.
   With field_density yes and Ez, it instead builds the finite-field
   induced density from gamma_i * P_ext and alpha_i * P_ext, then differentiates
   E_recip[rho_zero] + integral rho_total(z) V_ext(z) dz, where V_ext is the
   dipole-corrected external potential and rho_total = rho_zero + rho_response.
   field_reciprocal induced selects E_recip[rho_total] instead, with dipole
   correction applied after adding the response density. Default: zero.
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(nequip/electrostatic, FixNequIPElectrostatic);
// clang-format on
#else

#ifndef LMP_FIX_NEQUIP_ELECTROSTATIC_H
#define LMP_FIX_NEQUIP_ELECTROSTATIC_H

#include "fix.h"

#include <torch/script.h>

#include <string>
#include <vector>

namespace LAMMPS_NS {

class FixNequIPElectrostatic : public Fix {
 public:
  FixNequIPElectrostatic(class LAMMPS *, int, char **);
  ~FixNequIPElectrostatic() override;

  int setmask() override;
  void init() override;
  void setup(int) override;
  void init_list(int, class NeighList *) override;
  void post_force(int) override;
  double compute_scalar() override;
  double compute_vector(int) override;
  double memory_usage() override;

 private:
  torch::jit::Module model;
  c10::Device device = torch::kCPU;

  std::string model_path;
  std::vector<int> type_mapper;
  double cutoff;
  double cutoff_sq;
  double ewald_alpha;
  double efield[3];
  bool field_force;
  bool field_density;
  bool field_reciprocal_induced;
  int stride;
  bigint elec_step;

  int v_nz;
  int v_grid_roll;
  int v_dx_corr;
  int v_dipcorr_grid;
  double v_eps0;

  double electrostatic_energy;
  double field_energy;
  double total_energy;
  double debug_values[6];

  std::vector<double> cached_force;
  std::vector<double> cached_bec_zrow;
  double **array_atom_local = nullptr;
  int array_nmax = 0;

  class NeighList *list = nullptr;

  torch::Tensor get_cell();
  void get_tag2i(std::vector<int> &tag2i);
  c10::Dict<std::string, torch::Tensor> preprocess();
  c10::Dict<std::string, torch::Tensor> call_model(c10::Dict<std::string, torch::Tensor> input);
  torch::Tensor build_zero_field_rho(
      const torch::Tensor &pos,
      const c10::Dict<std::string, torch::Tensor> &output,
      const torch::Tensor &z_grid,
      double Lz,
      double dz);
  torch::Tensor build_response_field_rho(
      const torch::Tensor &pos,
      const c10::Dict<std::string, torch::Tensor> &output,
      const torch::Tensor &z_grid,
      double Lz,
      double dz,
      double p_ext);
  torch::Tensor apply_dipole_correction_grid(
      const torch::Tensor &rho_z,
      const torch::Tensor &z_grid,
      double dz);
  torch::Tensor reciprocal_energy_from_rho(
      const torch::Tensor &rho_z,
      double area_xy,
      double dz);
  torch::Tensor potential_from_rho(
      const torch::Tensor &rho_z,
      double area_xy,
      double dz);
  torch::Tensor poisson_potential_from_rho(
      const torch::Tensor &rho_z,
      double area_xy,
      double dz);
  torch::Tensor external_potential_from_field(
      double area_xy,
      double Lz,
      double dz,
      double Ez);
  torch::Tensor external_energy_from_rho(
      const torch::Tensor &rho_z,
      const torch::Tensor &v_ext,
      double dz);
  void grow_arrays();
};

}  // namespace LAMMPS_NS

#endif
#endif
