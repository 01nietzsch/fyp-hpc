/* ----------------------------------------------------------------------
   fix_nequip_electrostatic.cpp

   See fix_nequip_electrostatic.h for usage.
------------------------------------------------------------------------- */

#include "fix_nequip_electrostatic.h"

#include <mpi.h>

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "memory.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "update.h"
#include "utils.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <torch/script.h>
#include <torch/torch.h>

using namespace LAMMPS_NS;
using namespace FixConst;
using namespace torch::indexing;

namespace {
bool is_option(const char *arg)
{
  return std::strcmp(arg, "alpha") == 0 ||
         std::strcmp(arg, "efield") == 0 ||
         std::strcmp(arg, "field_force") == 0 ||
         std::strcmp(arg, "field_density") == 0 ||
         std::strcmp(arg, "field_reciprocal") == 0 ||
         std::strcmp(arg, "stride") == 0;
}

bool parse_bool(const char *arg)
{
  if (std::strcmp(arg, "yes") == 0 || std::strcmp(arg, "on") == 0 || std::strcmp(arg, "true") == 0)
    return true;
  if (std::strcmp(arg, "no") == 0 || std::strcmp(arg, "off") == 0 || std::strcmp(arg, "false") == 0)
    return false;
  throw std::runtime_error("expected yes/no boolean");
}
}  // namespace

/* ---------------------------------------------------------------------- */

FixNequIPElectrostatic::FixNequIPElectrostatic(LAMMPS *lmp, int narg, char **arg)
    : Fix(lmp, narg, arg),
      cutoff(0.0),
      cutoff_sq(0.0),
      ewald_alpha(0.25),
      field_force(false),
      field_density(false),
      field_reciprocal_induced(false),
      stride(1),
      elec_step(0),
      v_nz(540),
      v_grid_roll(0),
      v_dx_corr(8),
      v_dipcorr_grid(-1),
      v_eps0(0.005526349358057108),
      electrostatic_energy(0.0),
      field_energy(0.0),
      total_energy(0.0)
{
  if (narg < 5)
    error->all(FLERR, "Illegal fix nequip/electrostatic: too few arguments");

  if (comm->nprocs > 1)
    error->all(FLERR, "fix nequip/electrostatic currently supports only one MPI rank");

  scalar_flag = 1;
  vector_flag = 1;
  size_vector = 6;
  peratom_flag = 1;
  size_peratom_cols = 3;
  global_freq = 1;
  peratom_freq = 1;
  extscalar = 1;
  extvector = 1;
  energy_global_flag = 1;

  model_path = std::string(arg[3]);
  efield[0] = efield[1] = efield[2] = 0.0;
  for (double &value : debug_values) value = 0.0;

  int option_start = narg;
  for (int k = 4; k < narg; k++) {
    if (is_option(arg[k])) {
      option_start = k;
      break;
    }
  }
  if (option_start == 4)
    error->all(FLERR, "fix nequip/electrostatic requires LAMMPS type names after the model path");

  std::vector<std::string> type_names_spec;
  for (int k = 4; k < option_start; k++) type_names_spec.emplace_back(arg[k]);

  int k = option_start;
  while (k < narg) {
    if (std::strcmp(arg[k], "alpha") == 0) {
      if (k + 1 >= narg) error->all(FLERR, "fix nequip/electrostatic alpha requires a value");
      ewald_alpha = std::stod(arg[k + 1]);
      if (ewald_alpha <= 0.0) error->all(FLERR, "fix nequip/electrostatic alpha must be positive");
      k += 2;
    } else if (std::strcmp(arg[k], "efield") == 0) {
      if (k + 3 >= narg) error->all(FLERR, "fix nequip/electrostatic efield requires Ex Ey Ez");
      efield[0] = std::stod(arg[k + 1]);
      efield[1] = std::stod(arg[k + 2]);
      efield[2] = std::stod(arg[k + 3]);
      k += 4;
    } else if (std::strcmp(arg[k], "field_force") == 0) {
      if (k + 1 >= narg) error->all(FLERR, "fix nequip/electrostatic field_force requires yes/no");
      try {
        field_force = parse_bool(arg[k + 1]);
      } catch (const std::exception &) {
        error->all(FLERR, "fix nequip/electrostatic field_force expects yes/no");
      }
      k += 2;
    } else if (std::strcmp(arg[k], "field_density") == 0) {
      if (k + 1 >= narg) error->all(FLERR, "fix nequip/electrostatic field_density requires yes/no");
      try {
        field_density = parse_bool(arg[k + 1]);
      } catch (const std::exception &) {
        error->all(FLERR, "fix nequip/electrostatic field_density expects yes/no");
      }
      k += 2;
    } else if (std::strcmp(arg[k], "field_reciprocal") == 0) {
      if (k + 1 >= narg) error->all(FLERR, "fix nequip/electrostatic field_reciprocal requires zero/induced");
      if (std::strcmp(arg[k + 1], "induced") == 0) field_reciprocal_induced = true;
      else if (std::strcmp(arg[k + 1], "zero") == 0) field_reciprocal_induced = false;
      else error->all(FLERR, "fix nequip/electrostatic field_reciprocal expects zero/induced");
      k += 2;
    } else if (std::strcmp(arg[k], "stride") == 0) {
      if (k + 1 >= narg) error->all(FLERR, "fix nequip/electrostatic stride requires a value");
      stride = std::stoi(arg[k + 1]);
      if (stride < 1) error->all(FLERR, "fix nequip/electrostatic stride must be >= 1");
      k += 2;
    } else {
      error->all(FLERR, "Unknown fix nequip/electrostatic option {}", arg[k]);
    }
  }

  if (field_force && (std::abs(efield[0]) > 1.0e-15 || std::abs(efield[1]) > 1.0e-15))
    error->all(FLERR, "fix nequip/electrostatic field_force yes currently supports only a z-directed electric field");
  if (field_density && (std::abs(efield[0]) > 1.0e-15 || std::abs(efield[1]) > 1.0e-15))
    error->all(FLERR, "fix nequip/electrostatic field_density yes currently supports only a z-directed electric field");
  if (field_force && field_density)
    error->all(FLERR, "fix nequip/electrostatic: use either field_force yes or field_density yes, not both");
  if (field_reciprocal_induced && !field_density)
    error->all(FLERR, "fix nequip/electrostatic field_reciprocal induced requires field_density yes");

  std::unordered_map<std::string, std::string> metadata = {
      {"r_max", ""},
      {"type_names", ""},
      {"num_types", ""},
      {"allow_tf32", ""},
      {"electrostatic_metadata.json", ""},
  };

  if (comm->me == 0)
    utils::logmesg(lmp, "fix nequip/electrostatic: loading model from {}\n", model_path);

  model = torch::jit::load(model_path, device, metadata);
  model.eval();
  if (model.hasattr("training")) model = torch::jit::freeze(model);

  if (!metadata["allow_tf32"].empty()) {
    bool allow_tf32 = std::stoi(metadata["allow_tf32"]);
    at::globalContext().setAllowTF32CuBLAS(allow_tf32);
    at::globalContext().setAllowTF32CuDNN(allow_tf32);
  }

  if (metadata["r_max"].empty())
    error->all(FLERR, "fix nequip/electrostatic: model missing r_max metadata");
  cutoff = std::stod(metadata["r_max"]);
  cutoff_sq = cutoff * cutoff;

  if (!metadata["electrostatic_metadata.json"].empty()) {
    const std::string meta = metadata["electrostatic_metadata.json"];
    auto find_number = [&](const std::string &key, double fallback) {
      const std::string token = "\"" + key + "\":";
      std::size_t p = meta.find(token);
      if (p == std::string::npos) return fallback;
      p += token.size();
      std::size_t q = meta.find_first_of(",\n}", p);
      return std::stod(meta.substr(p, q - p));
    };
    v_nz = static_cast<int>(std::llround(find_number("v_nz", v_nz)));
    v_grid_roll = static_cast<int>(std::llround(find_number("v_grid_roll", v_grid_roll)));
    v_dx_corr = static_cast<int>(std::llround(find_number("v_dx_corr", v_dx_corr)));
    v_eps0 = find_number("v_eps0", v_eps0);

    const std::string key = "\"v_dipcorr_grid\":";
    std::size_t p = meta.find(key);
    if (p != std::string::npos) {
      p += key.size();
      std::size_t q = meta.find_first_of(",\n}", p);
      std::string value = meta.substr(p, q - p);
      if (value.find("null") != std::string::npos)
        v_dipcorr_grid = -1;
      else
        v_dipcorr_grid = static_cast<int>(std::llround(std::stod(value)));
    }
  }

  const int ntypes = atom->ntypes;
  if ((int)type_names_spec.size() != ntypes)
    error->all(FLERR, "fix nequip/electrostatic requires exactly one type name for each LAMMPS atom type");

  type_mapper.assign(ntypes, -1);
  int num_model_types = std::stoi(metadata["num_types"]);
  std::stringstream ss(metadata["type_names"]);

  if (comm->me == 0) utils::logmesg(lmp, "fix nequip/electrostatic type mapping:\n");
  for (int i = 0; i < num_model_types; i++) {
    std::string ele;
    ss >> ele;
    for (int t = 0; t < ntypes; t++) {
      if (ele == type_names_spec[t]) {
        type_mapper[t] = i;
        if (comm->me == 0)
          utils::logmesg(lmp, "  LAMMPS type {} ({}) -> model type {}\n", t + 1, ele, i);
      }
    }
  }

  for (int t = 0; t < ntypes; t++) {
    if (type_mapper[t] < 0)
      error->all(FLERR, "fix nequip/electrostatic: LAMMPS type {} ({}) not found in model",
                 t + 1, type_names_spec[t].c_str());
  }

  if (comm->me == 0) {
    utils::logmesg(
        lmp,
        "fix nequip/electrostatic: cutoff={:.4g}, alpha={:.4g}, stride={}, "
        "v_nz={}, roll={}, dipcorr_grid={}, dx_corr={}, field_force={}, field_density={}, "
        "field_reciprocal={}, efield=({:.4g}, {:.4g}, {:.4g})\n",
        cutoff, ewald_alpha, stride, v_nz, v_grid_roll, v_dipcorr_grid, v_dx_corr,
        field_force ? "yes" : "no", field_density ? "yes" : "no",
        field_reciprocal_induced ? "induced" : "zero",
        efield[0], efield[1], efield[2]);
  }
}

/* ---------------------------------------------------------------------- */

FixNequIPElectrostatic::~FixNequIPElectrostatic()
{
  if (array_atom_local) memory->destroy(array_atom_local);
}

/* ---------------------------------------------------------------------- */

int FixNequIPElectrostatic::setmask()
{
  return POST_FORCE;
}

/* ---------------------------------------------------------------------- */

void FixNequIPElectrostatic::init()
{
  if (atom->tag_enable == 0)
    error->all(FLERR, "fix nequip/electrostatic requires atom IDs (atom_modify map array)");

  // Single-rank preprocessing maps periodic ghost neighbors back to local IDs;
  // it never uses ghost-center lists. Keep D3's long cutoff out of this graph.
  auto request = neighbor->add_request(this, NeighConst::REQ_FULL);
  // LAMMPS adds the skin automatically for this perpetual list.
  request->set_cutoff(cutoff);
  grow_arrays();
}

/* ---------------------------------------------------------------------- */

void FixNequIPElectrostatic::init_list(int, NeighList *ptr)
{
  list = ptr;
}

/* ---------------------------------------------------------------------- */

void FixNequIPElectrostatic::setup(int vflag)
{
  // Initialize LR forces before the first half-kick, including run 0.
  elec_step = stride - 1;
  post_force(vflag);
  elec_step = 0;
}

/* ---------------------------------------------------------------------- */

void FixNequIPElectrostatic::grow_arrays()
{
  if ((int)cached_force.size() < 3 * atom->nmax) cached_force.assign(3 * atom->nmax, 0.0);
  if ((int)cached_bec_zrow.size() < 3 * atom->nmax) cached_bec_zrow.assign(3 * atom->nmax, 0.0);
  if (!array_atom_local) {
    memory->create(array_atom_local, atom->nmax, 3, "nequip/electrostatic:array_atom");
    array_atom = array_atom_local;
    array_nmax = atom->nmax;
  } else if (atom->nmax > array_nmax) {
    memory->grow(array_atom_local, atom->nmax, 3, "nequip/electrostatic:array_atom");
    array_atom = array_atom_local;
    array_nmax = atom->nmax;
  }
}

/* ---------------------------------------------------------------------- */

void FixNequIPElectrostatic::post_force(int)
{
  elec_step++;
  grow_arrays();

  if (elec_step % stride == 0) {
    auto input = preprocess();
    auto pos = input.at("pos").detach().clone();
    pos.set_requires_grad(true);
    (void) input.erase("pos");
    input.insert("pos", pos);
    input.insert("ewald_alpha", torch::tensor({static_cast<float>(ewald_alpha)}));

    auto output = call_model(input);

    auto cell = input.at("cell").view({1, 3, 3})[0];
    double Lx = cell.index({0, 0}).item<double>();
    double Ly = cell.index({1, 1}).item<double>();
    double Lz = cell.index({2, 2}).item<double>();
    double dz = Lz / static_cast<double>(v_nz);
    auto z_grid = torch::arange(v_nz, torch::TensorOptions().dtype(torch::kFloat32)) * static_cast<float>(dz);

    auto rho_zero = build_zero_field_rho(pos, output, z_grid, Lz, dz);
    auto rho_physical = rho_zero;
    if (field_density) {
      // Match the response-model training convention:
      // P_ext is the negative of the dipole-correction target dipole.
      double p_ext = -v_eps0 * Lx * Ly * Lz * efield[2];
      rho_physical = rho_physical + build_response_field_rho(pos, output, z_grid, Lz, dz, p_ext);
    }
    auto rho_zero_corr = rho_zero;
    if (v_dipcorr_grid >= 0) rho_zero_corr = apply_dipole_correction_grid(rho_zero_corr, z_grid, dz);

    auto zero_energy_t = reciprocal_energy_from_rho(rho_zero_corr, Lx * Ly, dz).view({1, 1});
    auto energy_t = zero_energy_t;
    if (field_density) {
      // Keep the historical default; explicitly select the induced reciprocal
      // term when matching residual labels trained with that decomposition.
      if (field_reciprocal_induced) {
        auto rho_field_corr = rho_physical;
        if (v_dipcorr_grid >= 0)
          rho_field_corr = apply_dipole_correction_grid(rho_field_corr, z_grid, dz);
        energy_t = reciprocal_energy_from_rho(rho_field_corr, Lx * Ly, dz).view({1, 1});
      }
      auto v_ext = external_potential_from_field(Lx * Ly, Lz, dz, efield[2]);
      auto external_energy_t = external_energy_from_rho(rho_physical, v_ext, dz).view({1, 1});
      energy_t = energy_t + external_energy_t;
    }
    auto P_z = output.at("P_z").sum();
    auto bec_zrow_t = torch::autograd::grad({P_z}, {pos}, {}, true, false)[0];
    auto force_grad = torch::autograd::grad({energy_t.sum()}, {pos}, {}, false, false)[0];
    auto forces_t = -force_grad;

    electrostatic_energy = zero_energy_t.item<double>();
    field_energy = field_force ? -efield[2] * P_z.item<double>() : 0.0;
    if (field_density) field_energy = energy_t.item<double>() - electrostatic_energy;
    total_energy = electrostatic_energy + field_energy;

    debug_values[0] = electrostatic_energy;
    debug_values[1] = field_energy;
    debug_values[2] = P_z.item<double>();
    debug_values[3] = output.at("P_unscreened").sum().item<double>();
    debug_values[4] = output.at("Gamma_z").sum().item<double>();
    debug_values[5] = output.at("A").sum().item<double>();

    auto forces_cpu = forces_t.detach().cpu().to(torch::kFloat32).contiguous();
    auto bec_zrow_cpu = bec_zrow_t.detach().cpu().to(torch::kFloat32).contiguous();
    auto forces = forces_cpu.accessor<float, 2>();
    auto bec_zrow = bec_zrow_cpu.accessor<float, 2>();

    int nlocal = atom->nlocal;
    for (int i = 0; i < nlocal; i++) {
      cached_force[3 * i + 0] = static_cast<double>(forces[i][0]);
      cached_force[3 * i + 1] = static_cast<double>(forces[i][1]);
      cached_force[3 * i + 2] = static_cast<double>(forces[i][2]);
      cached_bec_zrow[3 * i + 0] = static_cast<double>(bec_zrow[i][0]);
      cached_bec_zrow[3 * i + 1] = static_cast<double>(bec_zrow[i][1]);
      cached_bec_zrow[3 * i + 2] = static_cast<double>(bec_zrow[i][2]);
      if (field_force) {
        cached_force[3 * i + 0] += cached_bec_zrow[3 * i + 0] * efield[2];
        cached_force[3 * i + 1] += cached_bec_zrow[3 * i + 1] * efield[2];
        cached_force[3 * i + 2] += cached_bec_zrow[3 * i + 2] * efield[2];
      }
      array_atom[i][0] = cached_bec_zrow[3 * i + 0];
      array_atom[i][1] = cached_bec_zrow[3 * i + 1];
      array_atom[i][2] = cached_bec_zrow[3 * i + 2];
    }
  }

  double **f = atom->f;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;
  for (int i = 0; i < nlocal; i++) {
    if (mask[i] & groupbit) {
      f[i][0] += cached_force[3 * i + 0];
      f[i][1] += cached_force[3 * i + 1];
      f[i][2] += cached_force[3 * i + 2];
    }
  }
}

/* ---------------------------------------------------------------------- */

torch::Tensor FixNequIPElectrostatic::build_zero_field_rho(
    const torch::Tensor &pos,
    const c10::Dict<std::string, torch::Tensor> &output,
    const torch::Tensor &z_grid,
    double Lz,
    double dz)
{
  auto pos_z = torch::remainder(pos.index({Slice(), 2}) + static_cast<float>(v_grid_roll * dz), static_cast<float>(Lz));
  auto diff = z_grid.unsqueeze(0) - pos_z.unsqueeze(1);
  diff = diff - static_cast<float>(Lz) * torch::round(diff / static_cast<float>(Lz));

  auto q = output.at("q_zero_potential").view({-1});
  auto mu = output.at("mu_zero").view({-1});
  auto sigma_el = output.at("sigma_el").view({-1});
  auto sigma_core = output.at("sigma_core").view({-1});
  auto z_val = output.at("z_val").view({-1});

  auto inv_sig_el = 1.0 / sigma_el.unsqueeze(1);
  auto inv_sig_core = 1.0 / sigma_core.unsqueeze(1);
  constexpr double norm = 0.3989422804014327;
  auto g_el = torch::exp(-0.5 * torch::pow(diff * inv_sig_el, 2)) * inv_sig_el * norm;
  auto g_core = torch::exp(-0.5 * torch::pow(diff * inv_sig_core, 2)) * inv_sig_core * norm;

  auto rho_core = ((-z_val).unsqueeze(1) * g_core).sum(0);
  auto rho_el = ((z_val + q).unsqueeze(1) * g_el).sum(0);
  auto rho_mu = (mu.unsqueeze(1) * diff * torch::pow(inv_sig_el, 2) * g_el).sum(0);
  return rho_core + rho_el + rho_mu;
}

/* ---------------------------------------------------------------------- */

torch::Tensor FixNequIPElectrostatic::build_response_field_rho(
    const torch::Tensor &pos,
    const c10::Dict<std::string, torch::Tensor> &output,
    const torch::Tensor &z_grid,
    double Lz,
    double dz,
    double p_ext)
{
  auto pos_z = torch::remainder(pos.index({Slice(), 2}) + static_cast<float>(v_grid_roll * dz), static_cast<float>(Lz));
  auto diff = z_grid.unsqueeze(0) - pos_z.unsqueeze(1);
  diff = diff - static_cast<float>(Lz) * torch::round(diff / static_cast<float>(Lz));

  auto gamma = output.at("gamma_atom").view({-1});
  auto alpha = output.at("alpha_atom").view({-1});
  auto sigma_el = output.at("sigma_el").view({-1});
  auto delta_q = gamma * static_cast<float>(p_ext);
  auto mu = alpha * static_cast<float>(p_ext);

  auto inv_sig_el = 1.0 / sigma_el.unsqueeze(1);
  constexpr double norm = 0.3989422804014327;
  auto g_el = torch::exp(-0.5 * torch::pow(diff * inv_sig_el, 2)) * inv_sig_el * norm;

  auto rho_q = (delta_q.unsqueeze(1) * g_el).sum(0);
  auto rho_mu = (mu.unsqueeze(1) * diff * torch::pow(inv_sig_el, 2) * g_el).sum(0);
  return rho_q + rho_mu;
}

/* ---------------------------------------------------------------------- */

torch::Tensor FixNequIPElectrostatic::apply_dipole_correction_grid(
    const torch::Tensor &rho_z,
    const torch::Tensor &z_grid,
    double dz)
{
  auto dipole = (rho_z * z_grid).sum() * static_cast<float>(dz);
  int gp = (v_dipcorr_grid + v_grid_roll) % v_nz;
  auto q_corr = dipole / static_cast<float>(v_dx_corr * dz);
  auto idx = torch::tensor({gp, (gp + v_dx_corr) % v_nz}, torch::TensorOptions().dtype(torch::kInt64));
  auto val = torch::stack({q_corr / static_cast<float>(dz), -q_corr / static_cast<float>(dz)});
  return rho_z.index_add(0, idx, val);
}

/* ---------------------------------------------------------------------- */

torch::Tensor FixNequIPElectrostatic::reciprocal_energy_from_rho(
    const torch::Tensor &rho_z,
    double area_xy,
    double dz)
{
  auto phi = potential_from_rho(rho_z, area_xy, dz);
  return 0.5 * static_cast<float>(dz) * torch::sum(rho_z * phi);
}

/* ---------------------------------------------------------------------- */

torch::Tensor FixNequIPElectrostatic::potential_from_rho(
    const torch::Tensor &rho_z,
    double area_xy,
    double dz)
{
  auto rho_k = torch::fft::fft(rho_z);

  std::vector<float> kvals(v_nz);
  constexpr double pi = 3.141592653589793238462643383279502884;
  for (int i = 0; i < v_nz; i++) {
    int m = (i <= v_nz / 2) ? i : i - v_nz;
    kvals[i] = static_cast<float>(2.0 * pi * m / (v_nz * dz));
  }
  auto k = torch::from_blob(kvals.data(), {v_nz}, torch::TensorOptions().dtype(torch::kFloat32)).clone();
  auto mask = k.ne(0.0);
  auto k_m = k.index({mask});
  auto rho_m = rho_k.index({mask});
  auto damping = torch::exp(-torch::pow(k_m, 2) / static_cast<float>(4.0 * ewald_alpha * ewald_alpha));
  auto phi_m = (rho_m / static_cast<float>(area_xy)) * damping /
               (static_cast<float>(v_eps0) * torch::pow(k_m, 2));
  auto phi_k = torch::zeros_like(rho_k);
  phi_k.index_put_({mask}, phi_m);
  return torch::real(torch::fft::ifft(phi_k));
}

/* ---------------------------------------------------------------------- */

torch::Tensor FixNequIPElectrostatic::poisson_potential_from_rho(
    const torch::Tensor &rho_z,
    double area_xy,
    double dz)
{
  auto rho_k = torch::fft::fft(rho_z);

  std::vector<float> kvals(v_nz);
  constexpr double pi = 3.141592653589793238462643383279502884;
  for (int i = 0; i < v_nz; i++) {
    int m = (i <= v_nz / 2) ? i : i - v_nz;
    kvals[i] = static_cast<float>(2.0 * pi * m / (v_nz * dz));
  }
  auto k = torch::from_blob(kvals.data(), {v_nz}, torch::TensorOptions().dtype(torch::kFloat32)).clone();
  auto mask = k.ne(0.0);
  auto k_m = k.index({mask});
  auto rho_m = rho_k.index({mask});
  auto phi_m = (rho_m / static_cast<float>(area_xy)) /
               (static_cast<float>(v_eps0) * torch::pow(k_m, 2));
  auto phi_k = torch::zeros_like(rho_k);
  phi_k.index_put_({mask}, phi_m);
  return torch::real(torch::fft::ifft(phi_k));
}

/* ---------------------------------------------------------------------- */

torch::Tensor FixNequIPElectrostatic::external_potential_from_field(
    double area_xy,
    double Lz,
    double dz,
    double Ez)
{
  auto rho_ext = torch::zeros({v_nz}, torch::TensorOptions().dtype(torch::kFloat32));
  if (std::abs(Ez) < 1.0e-30 || v_dipcorr_grid < 0) return rho_ext;

  int gp = (v_dipcorr_grid + v_grid_roll) % v_nz;
  double target_dipole = v_eps0 * area_xy * Lz * Ez;
  double q_sheet = -target_dipole / static_cast<double>(v_dx_corr * dz);
  auto idx = torch::tensor({gp, (gp + v_dx_corr) % v_nz}, torch::TensorOptions().dtype(torch::kInt64));
  auto val = torch::tensor(
      {static_cast<float>(q_sheet / dz), static_cast<float>(-q_sheet / dz)},
      torch::TensorOptions().dtype(torch::kFloat32));
  rho_ext = rho_ext.index_add(0, idx, val);
  auto v_ext = poisson_potential_from_rho(rho_ext, area_xy, dz);
  return v_ext - v_ext.mean();
}

/* ---------------------------------------------------------------------- */

torch::Tensor FixNequIPElectrostatic::external_energy_from_rho(
    const torch::Tensor &rho_z,
    const torch::Tensor &v_ext,
    double dz)
{
  return static_cast<float>(dz) * torch::sum(rho_z * v_ext);
}

/* ---------------------------------------------------------------------- */

c10::Dict<std::string, torch::Tensor> FixNequIPElectrostatic::preprocess()
{
  double **x = atom->x;
  tagint *tag = atom->tag;
  int *type = atom->type;
  int nlocal = atom->nlocal;
  int inum = list->inum;
  int nghost = list->gnum;
  int ntotal = inum + nghost;
  int *ilist = list->ilist;
  int *numneigh = list->numneigh;
  int **firstneigh = list->firstneigh;

  (void)ntotal;

  int nedges = 0;
  std::vector<int> neigh_per_atom(nlocal, 0);
  for (int ii = 0; ii < nlocal; ii++) {
    int i = ilist[ii];
    int jnum = numneigh[i];
    int *jlist = firstneigh[i];
    for (int jj = 0; jj < jnum; jj++) {
      int j = jlist[jj] & NEIGHMASK;
      double dx = x[i][0] - x[j][0];
      double dy = x[i][1] - x[j][1];
      double dz = x[i][2] - x[j][2];
      if (dx * dx + dy * dy + dz * dz <= cutoff_sq) {
        neigh_per_atom[ii]++;
        nedges++;
      }
    }
  }

  std::vector<int> cumsum(nlocal, 0);
  for (int ii = 1; ii < nlocal; ii++) cumsum[ii] = cumsum[ii - 1] + neigh_per_atom[ii - 1];

  auto fopts = torch::TensorOptions().dtype(torch::kFloat32);
  torch::Tensor pos_tensor = torch::zeros({inum, 3}, fopts);
  torch::Tensor edges_tensor = torch::zeros({2, nedges}, torch::TensorOptions().dtype(torch::kInt64));
  torch::Tensor type_tensor = torch::zeros({inum}, torch::TensorOptions().dtype(torch::kInt64));
  torch::Tensor batch_tensor = torch::zeros({inum}, torch::TensorOptions().dtype(torch::kInt64));
  torch::Tensor cell_tensor = get_cell();
  torch::Tensor cell_inv_tensor = cell_tensor.inverse().transpose(0, 1);
  torch::Tensor edge_shifts_tensor = torch::zeros({nedges, 3}, fopts);

  auto pos = pos_tensor.accessor<float, 2>();
  auto edges = edges_tensor.accessor<int64_t, 2>();
  auto types = type_tensor.accessor<int64_t, 1>();
  float *cell_inv = cell_inv_tensor.data_ptr<float>();
  float *eshifts = edge_shifts_tensor.data_ptr<float>();

  std::vector<int> tag2i(inum + 1);
  get_tag2i(tag2i);

  for (int ii = 0; ii < inum; ii++) {
    int i = ilist[ii];
    pos[i][0] = static_cast<float>(x[i][0]);
    pos[i][1] = static_cast<float>(x[i][1]);
    pos[i][2] = static_cast<float>(x[i][2]);
    types[i] = type_mapper[type[i] - 1];
  }

  for (int ii = 0; ii < nlocal; ii++) {
    int i = ilist[ii];
    int jnum = numneigh[i];
    int *jlist = firstneigh[i];
    int edge_counter = cumsum[ii];
    for (int jj = 0; jj < jnum; jj++) {
      int j = jlist[jj] & NEIGHMASK;
      int jtag = tag[j];
      double dx = x[i][0] - x[j][0];
      double dy = x[i][1] - x[j][1];
      double dz = x[i][2] - x[j][2];
      if (dx * dx + dy * dy + dz * dz > cutoff_sq) continue;

      edges[0][edge_counter] = i;
      edges[1][edge_counter] = tag2i[jtag];

      float ps[3] = {
          static_cast<float>(x[j][0] - x[tag2i[jtag]][0]),
          static_cast<float>(x[j][1] - x[tag2i[jtag]][1]),
          static_cast<float>(x[j][2] - x[tag2i[jtag]][2]),
      };
      float *ev = &eshifts[3 * edge_counter];
      for (int d = 0; d < 3; d++) {
        float tmp = 0.0f;
        for (int kk = 0; kk < 3; kk++) tmp += cell_inv[3 * d + kk] * ps[kk];
        ev[d] = std::round(tmp);
      }
      edge_counter++;
    }
  }

  c10::Dict<std::string, torch::Tensor> input;
  input.insert("pos", pos_tensor);
  input.insert("edge_index", edges_tensor);
  input.insert("atom_types", type_tensor);
  input.insert("batch", batch_tensor);
  input.insert("edge_cell_shift", edge_shifts_tensor);
  input.insert("cell", cell_tensor.unsqueeze(0));
  return input;
}

/* ---------------------------------------------------------------------- */

c10::Dict<std::string, torch::Tensor>
FixNequIPElectrostatic::call_model(c10::Dict<std::string, torch::Tensor> input)
{
  std::vector<torch::IValue> iv(1, input);
  auto generic = model.forward(iv).toGenericDict();

  c10::Dict<std::string, torch::Tensor> output;
  for (const auto &item : generic)
    output.insert(item.key().toStringRef(), item.value().toTensor());
  return output;
}

/* ---------------------------------------------------------------------- */

torch::Tensor FixNequIPElectrostatic::get_cell()
{
  auto cell = torch::zeros({3, 3}, torch::TensorOptions().dtype(torch::kFloat32));
  auto c = cell.accessor<float, 2>();
  c[0][0] = static_cast<float>(domain->boxhi[0] - domain->boxlo[0]);
  c[1][0] = static_cast<float>(domain->xy);
  c[1][1] = static_cast<float>(domain->boxhi[1] - domain->boxlo[1]);
  c[2][0] = static_cast<float>(domain->xz);
  c[2][1] = static_cast<float>(domain->yz);
  c[2][2] = static_cast<float>(domain->boxhi[2] - domain->boxlo[2]);
  return cell;
}

/* ---------------------------------------------------------------------- */

void FixNequIPElectrostatic::get_tag2i(std::vector<int> &tag2i)
{
  int inum = list->inum;
  int *ilist = list->ilist;
  tagint *tag = atom->tag;
  for (int ii = 0; ii < inum; ii++) {
    int i = ilist[ii];
    tag2i[tag[i]] = i;
  }
}

/* ---------------------------------------------------------------------- */

double FixNequIPElectrostatic::compute_scalar()
{
  return total_energy;
}

/* ---------------------------------------------------------------------- */

double FixNequIPElectrostatic::compute_vector(int n)
{
  if (n < 0 || n >= 6) return 0.0;
  return debug_values[n];
}

/* ---------------------------------------------------------------------- */

double FixNequIPElectrostatic::memory_usage()
{
  double bytes = 0.0;
  bytes += static_cast<double>(cached_force.size()) * sizeof(double);
  bytes += static_cast<double>(cached_bec_zrow.size()) * sizeof(double);
  if (array_atom_local) bytes += static_cast<double>(atom->nmax) * 3.0 * sizeof(double);
  return bytes;
}
