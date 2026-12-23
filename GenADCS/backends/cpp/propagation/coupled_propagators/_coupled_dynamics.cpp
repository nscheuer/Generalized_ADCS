#include "../../hardware/ADCS_subsystem/state_layout.hpp"

#include "../../dynamics/body_fixed_force_model/body_fixed.hpp"
#include "../../dynamics/constant_torque_model/constant.hpp"
#include "../../dynamics/drag_model/projected_area.hpp"
#include "../../dynamics/drag_model/sentman.hpp"
#include "../../dynamics/gravity_gradient_model/static.hpp"
#include "../../dynamics/residual_dipole_model/static.hpp"
#include "../../dynamics/srp_model/projected_area.hpp"
#include "../../dynamics/third_body_model/lunisolar.hpp"
#include "../../environment/atmosphere/atmospheric_model.hpp"
#include "../../environment/gravity/j_gravity_model.hpp"
#include "../../helpers/math/time/conversions.hpp"
#include "_coupled_dynamics.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
namespace omni::propagation {
namespace layout = omni::hardware::layout;
using V = Eigen::Vector3d;
using QuatVector = Eigen::Vector4d;
using M = Eigen::Matrix3d;
std::shared_ptr<const omni::environment::DE421>
EphemerisCache::get(const std::filesystem::path &path) {
  const auto found = models_.find(path);
  if (found != models_.end())
    return found->second;
  auto model = std::make_shared<const omni::environment::DE421>(path);
  models_.emplace(path, model);
  return model;
}

std::shared_ptr<const omni::environment::DE421> Runtime::load_ephemeris() const {
  if (ephemeris)
    return ephemeris;
  if (constellation_ephemeris)
    return constellation_ephemeris->get(ephemeris_path);
  return std::make_shared<const omni::environment::DE421>(ephemeris_path);
}

void Runtime::initialize_models() {
  if (srp_force || srp_torque || third_body) {
    ephemeris = load_ephemeris();
  }
  if (residual_dipole || requested_dipole().size() > 0) {
    if (magnetic_kind == hardware::MAGNETIC_IGRF14) {
      igrf = std::make_unique<omni::environment::IGRF14>();
    } else if (magnetic_kind == hardware::MAGNETIC_CHAOS8) {
      chaos = std::make_unique<omni::environment::CHAOS8>(magnetic_include_static);
    } else if (magnetic_kind == hardware::MAGNETIC_WMM) {
      wmm = std::make_unique<omni::environment::WMM>();
    } else {
      throw std::invalid_argument("unsupported magnetic model");
    }
  }
}
void project(Vector &y, const Runtime &r) {
  // Momentum clipped from a wheel goes to the body rate, so J w + sum a h is
  // unchanged.
  V clipped = V::Zero();
  for (Eigen::Index i = 0; i < r.wheel_max_momentum.size(); ++i) {
    const double momentum = y[layout::BASE_SIZE + i];
    y[layout::BASE_SIZE + i] =
        std::clamp(y[layout::BASE_SIZE + i], -r.wheel_max_momentum[i], r.wheel_max_momentum[i]);
    clipped += r.wheel_axes.row(i).transpose() * (momentum - y[layout::BASE_SIZE + i]);
  }
  y.segment<3>(layout::RATES) += r.inverse_inertia * clipped;
}
void refresh_body_disturbances(const Runtime &r, std::uint64_t tick) {
  if (r.disturbance_factors.empty()) {
    return;
  }
  V torque = r.disturbance_torque_nominal, force = r.disturbance_force_nominal;
  for (std::size_t k = 0; k < r.disturbance_factors.size(); ++k) {
    // Shift and clip only the noise. The nominal loads are already in the sums.
    const M *profile = r.disturbance_profiles.empty() ? nullptr : &r.disturbance_profiles.at(k);
    if (r.disturbance_is_force[k]) {
      const V draw = omni::dynamics::body_fixed_force_body(V::Zero(), r.disturbance_factors[k],
                                                           r.disturbance_seed, tick,
                                                           r.disturbance_streams[k], profile);
      force += draw;
      torque += r.disturbance_arms[k].cross(draw);
    } else {
      torque +=
          omni::dynamics::constant_torque(V::Zero(), r.disturbance_factors[k], r.disturbance_seed,
                                          tick, r.disturbance_streams[k], profile);
    }
  }
  r.disturbance_torque_b = torque;
  r.disturbance_force_b = force;
}
Vector derivative(const Vector &y, double jd, const Runtime &r) {
  Vector dy;
  derivative(y, jd, r, dy);
  return dy;
}
void derivative(const Vector &y, double jd, const Runtime &r, Vector &dy, const Vector *step_start,
                bool ignore_thruster_force) {
  QuatVector q = y.segment<4>(0);
  q.normalize();
  const V omega = y.segment<3>(layout::RATES), pos = y.segment<3>(layout::POSITION),
          vel = y.segment<3>(layout::VELOCITY);
  double density = 0, illumination = 0;
  V relative = vel, sun = V::Zero(), moon = V::Zero(), field = V::Zero();
  if (r.drag_force || r.drag_torque) {
    if (r.atmosphere_kind == hardware::ATMOSPHERE_SMAD && r.smad) {
      density = r.smad->density(pos, jd);
    } else if (r.atmosphere_kind == hardware::ATMOSPHERE_NRLMSISE00) {
      std::array<double, 7> history;
      history.fill(-1.);
      const auto indices = r.space_weather.at(jd);
      density = omni::environment::nrlmsise_density(pos, jd, indices.f107, indices.f107a,
                                                    indices.ap, true, history);
    } else {
      throw std::invalid_argument("drag requires NRLMSISE00 or SMADAtmosphere");
    }
    relative -= omni::environment::co_rotating_atmosphere_velocity(pos, jd);
  }
  if (r.srp_force || r.srp_torque || r.third_body) {
    const double tdb = omni::time::utc_jd_to_tdb_jd(jd);
    sun = 1000. * r.ephemeris->position(0, tdb);
    if (r.third_body) {
      moon = 1000. * r.ephemeris->position(2, tdb);
    }
    if (r.srp_force || r.srp_torque) {
      illumination = std::get<0>(
          omni::environment::eclipse_state(pos, sun, r.radius, omni::environment::kSunRadiusM));
    }
  }
  if (r.residual_dipole || r.requested_dipole().size() > 0) {
    if (r.igrf) {
      field = r.igrf->field_inertial_tesla(pos, jd);
    } else if (r.chaos) {
      field = r.chaos->field_inertial_tesla(pos, jd);
    } else if (r.wmm) {
      field = r.wmm->field_inertial_tesla(pos, jd);
    } else {
      throw std::invalid_argument("unknown magnetic field kind");
    }
  }
  const auto rot = omni::dynamics::rotation(q);
  const auto rot_t = rot.transpose();
  V accel =
        omni::environment::gravity_acceleration_inertial_m_s2(pos, jd, r.mu, r.radius, r.zonals),
    force = V::Zero(), torque = V::Zero();
  const bool sentman_f = r.drag_force && r.sentman_force;
  const bool sentman_t = r.drag_torque && r.sentman_torque;
  if (sentman_f || sentman_t) {
    const auto [df, dt] = omni::dynamics::sentman_drag_with_rot(
        relative, rot, density, r.normals, r.areas, r.arms, r.sentman, sentman_f, sentman_t);
    force += df;
    torque += dt;
  }
  const bool proj_f = r.drag_force && !r.sentman_force;
  const bool proj_t = r.drag_torque && !r.sentman_torque;
  if (proj_f || proj_t) {
    const auto [df, dt] = omni::dynamics::drag_with_rot(
        relative, rot, density, r.normals, r.areas, r.drag_coefficients, r.arms, proj_f, proj_t);
    force += df;
    torque += dt;
  }
  if (r.srp_force || r.srp_torque) {
    const auto [sf, st] =
        omni::dynamics::srp_with_rot(pos, sun, rot, r.normals, r.areas, r.optical_coefficients,
                                     r.arms, illumination, r.srp_force, r.srp_torque);
    force += sf;
    torque += st;
  }
  if (r.third_body) {
    // GM of the Sun (DE405) and of the Moon (DE421: Folkner, Williams and
    // Boggs, IPN Progress Report 42-178, 2009, Table 1), in m^3/s^2.
    accel += omni::dynamics::lunisolar(pos, sun, moon, 1.32712440018e20, 4.902800076e12);
  }
  if (r.gravity_gradient) {
    torque += omni::dynamics::gravity_gradient_with_rot(pos, rot, r.inertia, r.mu);
  }
  const auto &applied_wheel = r.applied_wheel.size() ? r.applied_wheel : r.requested_wheel();
  const auto &applied_dipole = r.applied_dipole.size() ? r.applied_dipole : r.requested_dipole();
  if (r.residual_dipole || applied_dipole.size() > 0) {
    V total_dipole = r.residual_dipole ? r.dipole : V::Zero();
    for (Eigen::Index i = 0; i < applied_dipole.size(); ++i) {
      total_dipole += r.mtq_axes.row(i).transpose() * applied_dipole[i];
    }
    torque += total_dipole.cross(rot * field);
  }
  for (Eigen::Index i = 0; i < applied_wheel.size(); ++i) {
    torque += r.wheel_axes.row(i).transpose() * applied_wheel[i];
  }
  torque += r.disturbance_torque_b;
  if (r.body_fixed_force) {
    force += rot_t * r.disturbance_force_b;
  }
  if (r.thruster_thrust.size() > 0) {
    V force_body = V::Zero();
    for (Eigen::Index i = 0; i < r.thruster_thrust.size(); ++i) {
      if (static_cast<std::size_t>(i) < r.thruster_enabled.size() &&
          !r.thruster_enabled[static_cast<std::size_t>(i)]) {
        continue;
      }
      const double mag = r.thruster_thrust[i];
      if (mag <= 0.0) {
        continue;
      }
      const V f_i = mag * r.thruster_axes.row(i).transpose();
      const V arm_i = r.thruster_arms.row(i).transpose();
      force_body += f_i;
      torque += arm_i.cross(f_i);
    }
    if (!ignore_thruster_force && !force_body.isZero(0.0)) {
      force += rot_t * force_body;
    }
  }
  V h = r.inertia * omega;
  for (Eigen::Index i = 0; i < applied_wheel.size(); ++i) {
    h += r.wheel_axes.row(i).transpose() * y[layout::BASE_SIZE + i];
  }
  V omegadot = (applied_wheel.size() ? r.inverse_bus_inertia : r.inverse_inertia) *
               (torque - omega.cross(h));
  dy.setZero(y.size());
  dy[0] = 0.5 * q.tail<3>().dot(omega);
  dy[1] = -0.5 * (q[0] * omega[0] + omega[1] * q[3] - omega[2] * q[2]);
  dy[2] = -0.5 * (q[0] * omega[1] + omega[2] * q[1] - omega[0] * q[3]);
  dy[3] = -0.5 * (q[0] * omega[2] + omega[0] * q[2] - omega[1] * q[1]);
  dy.segment<3>(layout::RATES) = omegadot;
  dy.segment<3>(layout::POSITION) = vel;
  dy.segment<3>(layout::VELOCITY) = accel + force / r.mass;
  // An RK4 trial can reach a stop before the accepted state does. Only
  // enforce a stop already reached at the start of this substep. The gyro
  // term above still uses the actual stage momenta.
  const Vector &start = step_start ? *step_start : y;
  bool any_at_limit = false;
  for (Eigen::Index i = 0; i < applied_wheel.size(); ++i) {
    if (std::abs(start[layout::BASE_SIZE + i]) >= r.wheel_max_momentum[i]) {
      any_at_limit = true;
      break;
    }
  }
  if (!any_at_limit) {
    for (Eigen::Index i = 0; i < applied_wheel.size(); ++i) {
      dy[layout::BASE_SIZE + i] =
          -applied_wheel[i] - r.wheel_inertias[i] * r.wheel_axes.row(i).dot(omegadot);
    }
    return;
  }
  const Eigen::Index n_wheels = applied_wheel.size();
  // Use dy as scratch: a negative entry marks a held wheel. Otherwise it
  // stores the current feasible inward rate, initially zero at every stop.
  auto inward = dy.segment(layout::BASE_SIZE, n_wheels);
  inward.setZero();
  const V gyro = omega.cross(h);
  auto trial_rate = [&](Eigen::Index i) {
    return -applied_wheel[i] - r.wheel_inertias[i] * r.wheel_axes.row(i).dot(omegadot);
  };
  // Bound repeated pivots in degenerate or ill-conditioned configurations.
  for (Eigen::Index pass = 0; pass <= 8 * n_wheels * n_wheels; ++pass) {
    double fraction = 1.0, largest = 0.0;
    Eigen::Index block = -1, release = -1;
    for (Eigen::Index i = 0; i < n_wheels; ++i) {
      const double limit = r.wheel_max_momentum[i];
      const bool upper = start[layout::BASE_SIZE + i] >= limit && y[layout::BASE_SIZE + i] >= limit;
      const bool lower =
          start[layout::BASE_SIZE + i] <= -limit && y[layout::BASE_SIZE + i] <= -limit;
      if (!upper && !lower) {
        continue;
      }
      const double trial = upper ? -trial_rate(i) : trial_rate(i);
      if (inward[i] >= 0.0 && trial < 0.0) {
        const double hit = inward[i] / (inward[i] - trial);
        if (block < 0 || hit < fraction) {
          fraction = hit;
          block = i;
        }
      } else if (inward[i] < 0.0 && trial > largest) {
        largest = trial;
        release = i;
      }
    }
    if (block < 0 && release < 0) {
      dy.segment<3>(layout::RATES) = omegadot;
      for (Eigen::Index i = 0; i < n_wheels; ++i) {
        inward[i] = inward[i] < 0.0 ? 0.0 : trial_rate(i);
      }
      return;
    }
    // Advance to the first blocking stop, or release a held wheel if
    // all free wheels have feasible rates under this acceleration.
    for (Eigen::Index i = 0; i < n_wheels; ++i) {
      if (inward[i] >= 0.0 && std::abs(y[layout::BASE_SIZE + i]) >= r.wheel_max_momentum[i]) {
        const double trial = y[layout::BASE_SIZE + i] > 0.0 ? -trial_rate(i) : trial_rate(i);
        inward[i] = std::max(0.0, inward[i] + fraction * (trial - inward[i]));
      }
    }
    if (block >= 0) {
      inward[block] = -1.0;
    } else {
      inward[release] = 0.0;
    }
    M eff_inertia = r.inertia;
    V eff_torque = torque;
    for (Eigen::Index i = 0; i < n_wheels; ++i) {
      const V axis = r.wheel_axes.row(i).transpose();
      if (inward[i] >= 0.0) {
        eff_inertia -= r.wheel_inertias[i] * (axis * axis.transpose());
      } else {
        eff_torque -= axis * applied_wheel[i];
      }
    }
    omegadot = eff_inertia.ldlt().solve(eff_torque - gyro);
  }
  throw std::runtime_error("reaction wheel stop solve did not converge");
}
} // namespace omni::propagation
