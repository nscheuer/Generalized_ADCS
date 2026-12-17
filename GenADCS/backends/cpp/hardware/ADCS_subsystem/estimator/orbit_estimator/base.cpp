#include "base.hpp"
#include "../../../../helpers/math/frames/conversions.hpp"
#include <Eigen/Eigenvalues>
#include <cmath>
#include <stdexcept>

namespace omni::hardware::estimator::orbit {
namespace {
void validate_matrix(const Matrix6 &value, const char *name) {
  if (!value.allFinite() || !value.isApprox(value.transpose(), 1e-8)) {
    throw std::invalid_argument(std::string(name) +
                                " must be a finite symmetric 6x6 matrix");
  }
  const Matrix6 sym = 0.5 * (value + value.transpose());
  const double scale = std::max(1.0, value.cwiseAbs().maxCoeff());
  if (Eigen::SelfAdjointEigenSolver<Matrix6>(sym).eigenvalues().minCoeff() <
      -1e-12 * scale) {
    throw std::invalid_argument(std::string(name) +
                                " must be positive semidefinite");
  }
}
std::set<std::string> validate_record(std::set<std::string> record) {
  static const std::set<std::string> allowed = {
      "estimated_position", "estimated_velocity",
      "estimated_orbit_covariance"};
  for (const auto &field : record) {
    if (!allowed.count(field)) {
      throw std::invalid_argument(
          "unknown orbit estimator diagnostic field: " + field);
    }
  }
  return record;
}
Eigen::Matrix<double, 6, 6> dynamics_jacobian(const Vector6 &x,
                                              int gravity_degree) {
  Matrix6 a = Matrix6::Zero();
  a.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity();
  a.block<3, 3>(3, 0) = two_body_gradient(x.head<3>(), gravity_degree);
  return a;
}
} // namespace

Vector6 OrbitEstimate::state() const {
  Vector6 x;
  x << position, velocity;
  return x;
}

Vector6 two_body_derivative(const Vector6 &x, int gravity_degree) {
  Vector6 out;
  out.head<3>() = x.tail<3>();
  const Eigen::Vector3d r = x.head<3>();
  const double r2 = r.squaredNorm();
  const double rn = std::sqrt(r2);
  out.tail<3>() = -kEarthMu / (r2 * rn) * r;
  if (gravity_degree >= 2) {
    const double k = 1.5 * kEarthJ2 * kEarthMu * kEarthRadius * kEarthRadius /
                     (r2 * r2 * rn);
    const double u = 5.0 * r[2] * r[2] / r2;
    out[3] += k * r[0] * (u - 1.0);
    out[4] += k * r[1] * (u - 1.0);
    out[5] += k * r[2] * (u - 3.0);
  }
  return out;
}

Eigen::Matrix3d two_body_gradient(const Eigen::Vector3d &r,
                                  int gravity_degree) {
  const double r2 = r.squaredNorm();
  const double rn = std::sqrt(r2);
  const double mu_r3 = kEarthMu / (r2 * rn);
  Eigen::Matrix3d g =
      3.0 * mu_r3 / r2 * (r * r.transpose()) -
      mu_r3 * Eigen::Matrix3d::Identity();
  if (gravity_degree >= 2) {
    const double k = 1.5 * kEarthJ2 * kEarthMu * kEarthRadius * kEarthRadius /
                     (r2 * r2 * rn);
    const double u = 5.0 * r[2] * r[2] / r2;
    const double c[3] = {1.0, 1.0, 3.0};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        double value = -5.0 / r2 * (u - c[i]) * r[i] * r[j];
        value -= 10.0 * r[2] * r[2] / (r2 * r2) * r[i] * r[j];
        if (j == 2)
          value += 10.0 * r[2] / r2 * r[i];
        if (i == j)
          value += u - c[i];
        g(i, j) += k * value;
      }
    }
  }
  return g;
}

std::pair<Vector6, Matrix6> rk4_state_and_stm(const Vector6 &x, double dt,
                                              int gravity_degree) {
  const Matrix6 eye = Matrix6::Identity();
  const Vector6 k1 = two_body_derivative(x, gravity_degree);
  const Vector6 x2 = x + 0.5 * dt * k1;
  const Vector6 k2 = two_body_derivative(x2, gravity_degree);
  const Vector6 x3 = x + 0.5 * dt * k2;
  const Vector6 k3 = two_body_derivative(x3, gravity_degree);
  const Vector6 x4 = x + dt * k3;
  const Vector6 k4 = two_body_derivative(x4, gravity_degree);
  const Matrix6 d1 = dynamics_jacobian(x, gravity_degree);
  const Matrix6 d2 = dynamics_jacobian(x2, gravity_degree) * (eye + 0.5 * dt * d1);
  const Matrix6 d3 = dynamics_jacobian(x3, gravity_degree) * (eye + 0.5 * dt * d2);
  const Matrix6 d4 = dynamics_jacobian(x4, gravity_degree) * (eye + dt * d3);
  return {x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4),
          eye + (dt / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)};
}

Matrix6 measurement_covariance(const Matrix6 &noise, bool ecef_axes,
                               double julian_date) {
  if (!ecef_axes)
    return noise;
  const Eigen::Matrix3d c =
      omni::frames::ecef_to_gcrf_matrix(julian_date, julian_date);
  Matrix6 result = Matrix6::Zero();
  for (int start : {0, 3}) {
    const Eigen::Matrix3d block =
        noise.block<3, 3>(start, start).diagonal().asDiagonal();
    const Eigen::Matrix3d rotated = c * block * c.transpose();
    result.block<3, 3>(start, start) = 0.5 * (rotated + rotated.transpose());
  }
  return result;
}

void orbit_update(int kind, OrbitEstimate &estimate,
                  const Matrix6 &process_noise, int gravity_degree,
                  bool ecef_axes, double dt,
                  const std::vector<OrbitMeasurement> &measurements,
                  double julian_date) {
  estimate.julian_date = julian_date;
  if (kind == kOrbitGNSS) {
    for (const auto &m : measurements) {
      if (m.value.allFinite()) {
        estimate.position = m.value.head<3>();
        estimate.velocity = m.value.tail<3>();
        estimate.covariance = measurement_covariance(m.noise, ecef_axes, julian_date);
        estimate.valid = true;
        break;
      }
    }
    estimate.predicted = true;
    return;
  }
  if (kind != kOrbitEKF)
    return;
  Vector6 x = estimate.state();
  Matrix6 p = estimate.covariance;
  if (estimate.predicted && dt > 0.0) {
    const auto [x_next, phi] = rk4_state_and_stm(x, dt, gravity_degree);
    x = x_next;
    const Matrix6 predicted = phi * p * phi.transpose() + process_noise;
    p = 0.5 * (predicted + predicted.transpose());
  }
  estimate.predicted = true;
  const Matrix6 eye = Matrix6::Identity();
  for (const auto &m : measurements) {
    if (!m.value.allFinite())
      continue;
    const Matrix6 r = measurement_covariance(m.noise, ecef_axes, julian_date);
    const Matrix6 s = p + r;
    // Partial-pivot LU assumes invertibility. Match the Rust solve's exact
    // pivot check without imposing a cutoff across position and velocity units.
    const auto lu = s.partialPivLu();
    const auto pivots = lu.matrixLU().diagonal();
    if (!pivots.allFinite() || (pivots.array() == 0.0).any()) {
      throw std::invalid_argument("singular innovation covariance");
    }
    // K = P S^-1 with S and P symmetric.
    const Matrix6 gain = lu.solve(p).transpose();
    x += gain * (m.value - x);
    const Matrix6 joseph = eye - gain;
    const Matrix6 updated =
        joseph * p * joseph.transpose() + gain * r * gain.transpose();
    p = 0.5 * (updated + updated.transpose());
  }
  estimate.position = x.head<3>();
  estimate.velocity = x.tail<3>();
  estimate.covariance = p;
}

OrbitEstimator::OrbitEstimator(Eigen::Vector3d position_value,
                               Eigen::Vector3d velocity_value,
                               Matrix6 covariance_value,
                               Matrix6 process_noise_value,
                               int gravity_degree_value,
                               std::string frame_value,
                               std::set<std::string> record_value,
                               bool require_finite)
    : position(std::move(position_value)), velocity(std::move(velocity_value)),
      covariance(std::move(covariance_value)),
      process_noise(std::move(process_noise_value)),
      gravity_degree(gravity_degree_value),
      measurement_noise_frame(std::move(frame_value)),
      record(validate_record(std::move(record_value))) {
  if (require_finite) {
    if (!position.allFinite() || !velocity.allFinite())
      throw std::invalid_argument("position and velocity must be finite");
    if (position.norm() == 0.0)
      throw std::invalid_argument("position must be nonzero");
    validate_matrix(covariance, "covariance");
  }
  validate_matrix(process_noise, "process_noise");
  if (gravity_degree != 0 && gravity_degree != 2)
    throw std::invalid_argument(
        "gravity_degree must be 0 (point mass) or 2 (with J2)");
  if (measurement_noise_frame != "sensor" && measurement_noise_frame != "ecef")
    throw std::invalid_argument(
        "measurement_noise_frame must be 'sensor' or 'ecef'");
}

OrbitEstimate OrbitEstimator::prepare() const {
  OrbitEstimate estimate;
  estimate.position = position;
  estimate.velocity = velocity;
  estimate.covariance = covariance;
  estimate.valid = position.allFinite() && velocity.allFinite();
  estimate.predicted = false;
  return estimate;
}

OrbitEstimate OrbitEstimator::update(
    const OrbitEstimate &estimate,
    const std::vector<OrbitMeasurement> &measurements, double dt,
    double julian_date) const {
  if (!std::isfinite(dt) || dt < 0.0)
    throw std::invalid_argument("dt must be finite and nonnegative seconds");
  OrbitEstimate result = estimate;
  orbit_update(kind(), result, process_noise, gravity_degree, ecef_axes(), dt,
               measurements, julian_date);
  return result;
}
} // namespace omni::hardware::estimator::orbit
