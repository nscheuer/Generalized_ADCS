// Sentman (1961, doi:10.21236/AD0265409) one-sided flat-plate coefficients
// with diffuse re-emission, in the form of Moe & Moe (2005,
// doi:10.1016/j.pss.2005.03.005) and Doornbos (2012, ch. 3,
// doi:10.1007/978-3-642-25129-0_3).
#include "sentman.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace omni::dynamics {
namespace {
constexpr double kBoltzmann = 1.380649e-23;       // J/K
constexpr double kAtomicMass = 1.66053906660e-27; // kg
const double kSqrtPi = std::sqrt(3.141592653589793);
} // namespace

void validate_sentman_parameters(const SentmanParameters &p) {
  // Written so that NaN fails every test.
  if (!(p.gas_temperature > 0.0 && p.wall_temperature >= 0.0 && p.accommodation >= 0.0 &&
        p.accommodation <= 1.0 && p.molecular_mass_amu > 0.0 && std::isfinite(p.gas_temperature) &&
        std::isfinite(p.wall_temperature) && std::isfinite(p.molecular_mass_amu))) {
    throw std::invalid_argument("invalid Sentman gas-surface parameters");
  }
}

double sentman_speed_ratio(double speed, double gas_temperature, double molecular_mass_amu) {
  const double mass = molecular_mass_amu * kAtomicMass;
  return speed / std::sqrt(2.0 * kBoltzmann * gas_temperature / mass);
}

namespace {
double reemission_ratio_unchecked(double speed, double wall_temperature, double accommodation,
                                  double molecular_mass_amu) {
  const double mass = molecular_mass_amu * kAtomicMass;
  const double thermal = 4.0 * kBoltzmann * wall_temperature / (mass * speed * speed);
  return std::sqrt(0.5 * (1.0 + accommodation * (thermal - 1.0)));
}
} // namespace

double sentman_reemission_ratio(double speed, double wall_temperature, double accommodation,
                                double molecular_mass_amu) {
  if (!(speed > 0.0) || !std::isfinite(speed)) {
    throw std::invalid_argument("speed must be positive and finite");
  }
  return reemission_ratio_unchecked(speed, wall_temperature, accommodation, molecular_mass_amu);
}

std::pair<Eigen::VectorXd, Eigen::VectorXd> sentman_coefficients(const V &velocity_b,
                                                                 const Eigen::MatrixXd &normals,
                                                                 const SentmanParameters &p) {
  validate_sentman_parameters(p);
  const Eigen::Index count = normals.rows();
  Eigen::VectorXd drag = Eigen::VectorXd::Zero(count);
  Eigen::VectorXd lift = Eigen::VectorXd::Zero(count);
  const double speed = std::sqrt(velocity_b[0] * velocity_b[0] + velocity_b[1] * velocity_b[1] +
                                 velocity_b[2] * velocity_b[2]);
  if (speed == 0.0) {
    return {drag, lift};
  }
  const double s = sentman_speed_ratio(speed, p.gas_temperature, p.molecular_mass_amu);
  const double reemission =
      reemission_ratio_unchecked(speed, p.wall_temperature, p.accommodation, p.molecular_mass_amu);
  const double g = 1.0 / (2.0 * s * s);
  const double q = 1.0 + g;
  for (Eigen::Index k = 0; k < count; ++k) {
    const double gamma = (normals(k, 0) * velocity_b[0] + normals(k, 1) * velocity_b[1] +
                          normals(k, 2) * velocity_b[2]) /
                         speed;
    const double ell = std::sqrt(std::max(0.0, 1.0 - gamma * gamma));
    const double pk = std::exp(-(gamma * s) * (gamma * s)) / s;
    // erfc(-x) = 1 + erf(x) without cancellation on back faces.
    const double z = std::erfc(-gamma * s);
    const double reemit = 0.5 * reemission * (kSqrtPi * gamma * z + pk);
    drag[k] = pk / kSqrtPi + gamma * q * z + gamma * reemit;
    lift[k] = ell * g * z + ell * reemit;
  }
  return {drag, lift};
}

Eigen::MatrixXd sentman_face_forces(const V &velocity_b, double density,
                                    const Eigen::MatrixXd &normals, const Eigen::VectorXd &areas,
                                    const SentmanParameters &p) {
  if (normals.rows() != areas.size()) {
    throw std::invalid_argument("panel arrays must have matching row counts");
  }
  validate_sentman_parameters(p);
  const Eigen::Index count = areas.size();
  Eigen::MatrixXd forces = Eigen::MatrixXd::Zero(count, 3);
  const double speed = std::sqrt(velocity_b[0] * velocity_b[0] + velocity_b[1] * velocity_b[1] +
                                 velocity_b[2] * velocity_b[2]);
  if (density <= 0.0 || speed == 0.0) {
    return forces;
  }
  const auto [drag, lift] = sentman_coefficients(velocity_b, normals, p);
  const V vhat = velocity_b / speed;
  for (Eigen::Index k = 0; k < count; ++k) {
    const double gamma =
        normals(k, 0) * vhat[0] + normals(k, 1) * vhat[1] + normals(k, 2) * vhat[2];
    const double ell = std::sqrt(std::max(0.0, 1.0 - gamma * gamma));
    // Where ell == 0 the lift coefficient is zero too; any direction will do.
    const double safe_ell = ell > 0.0 ? ell : 1.0;
    const double pressure = 0.5 * density * speed * speed * areas[k];
    for (int j = 0; j < 3; ++j) {
      const double lift_direction = (gamma * vhat[j] - normals(k, j)) / safe_ell;
      forces(k, j) = pressure * (-drag[k] * vhat[j] + lift[k] * lift_direction);
    }
  }
  return forces;
}

std::pair<V, V> sentman_drag_with_rot(const V &velocity, const M &rot, double density,
                                      const Eigen::MatrixXd &normals, const Eigen::VectorXd &areas,
                                      const Eigen::MatrixXd &arms, const SentmanParameters &p,
                                      bool compute_force, bool compute_torque) {
  if (compute_torque && arms.rows() != areas.size()) {
    throw std::invalid_argument("panel arrays must have matching row counts");
  }
  const V velocity_b = rot * velocity;
  const Eigen::MatrixXd forces = sentman_face_forces(velocity_b, density, normals, areas, p);
  V force_b = V::Zero();
  V torque_b = V::Zero();
  for (Eigen::Index k = 0; k < forces.rows(); ++k) {
    const V force = forces.row(k).transpose();
    if (compute_force) {
      force_b += force;
    }
    if (compute_torque) {
      torque_b += V(arms.row(k).transpose()).cross(force);
    }
  }
  return {compute_force ? V(rot.transpose() * force_b) : V::Zero(), torque_b};
}

V sentman_drag(const V &velocity, const QuatVector &q, double density,
               const Eigen::MatrixXd &normals, const Eigen::VectorXd &areas,
               const Eigen::MatrixXd &arms, const SentmanParameters &p, bool torque) {
  const auto [force_i, torque_b] = sentman_drag_with_rot(velocity, rotation(q), density, normals,
                                                         areas, arms, p, !torque, torque);
  return torque ? torque_b : force_i;
}
} // namespace omni::dynamics
