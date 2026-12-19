// Analytic measurement Jacobians of the attitude filters (issue #882, S3,
// S10, S11, the MEKF star tracker and the augmented MEKF bias columns)
// against Richardson-extrapolated central differences.
//
// The reference differences the native prediction with steps h, h/2, h/4
// (h = 1e-2) and removes the h^2 and h^4 error terms: about 12 correct
// digits on these smooth functions, against about 8 for the single 1e-7
// step the filters used before. Tolerance: 1e-9 of the largest entry.
#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_ekf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_mekf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/direction_correction.hpp"
#include "helpers/math/rotations/attitude_math.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <random>

using namespace omni::hardware::estimator;

namespace {
constexpr double kTolerance = 1e-9;

// Richardson-extrapolated central difference of f along one direction.
Eigen::VectorXd richardson(const std::function<Eigen::VectorXd(double)> &f) {
  auto central = [&](double h) { return ((f(h) - f(-h)) / (2.0 * h)).eval(); };
  const double h = 1e-2;
  const Eigen::VectorXd d1 = central(h), d2 = central(h / 2), d3 = central(h / 4);
  const Eigen::VectorXd r1 = (4.0 * d2 - d1) / 3.0;
  const Eigen::VectorXd r2 = (4.0 * d3 - d2) / 3.0;
  return (16.0 * r2 - r1) / 15.0;
}

Eigen::Vector4d left(const Eigen::Vector4d &q, const Eigen::Vector3d &e) {
  return omni::math::vec(omni::math::expmap(e) * omni::math::quat(q));
}

// Numerical Jacobian of f(Exp(e) q) in e (full false) or of f(x / |x|) in
// the four components x (full true).
Eigen::MatrixXd numerical(const std::function<Eigen::VectorXd(Eigen::Vector4d)> &f,
                          const Eigen::Vector4d &q, bool full) {
  const int cols = full ? 4 : 3;
  Eigen::MatrixXd result(f(q).size(), cols);
  for (int j = 0; j < cols; ++j) {
    result.col(j) = richardson([&](double step) {
      if (full) {
        Eigen::Vector4d x = q;
        x[j] += step;
        return f(x.normalized());
      }
      return f(left(q, step * Eigen::Vector3d::Unit(j)));
    });
  }
  return result;
}

double relative_error(const Eigen::MatrixXd &actual, const Eigen::MatrixXd &expected) {
  return (actual - expected).cwiseAbs().maxCoeff() / expected.cwiseAbs().maxCoeff();
}

Eigen::Vector4d random_quaternion(std::mt19937 &rng) {
  std::normal_distribution<double> normal;
  Eigen::Vector4d q(normal(rng), normal(rng), normal(rng), normal(rng));
  return q.normalized();
}

Sensor random_sensor(int code, std::mt19937 &rng) {
  std::normal_distribution<double> normal;
  Sensor sensor;
  sensor.code = code;
  sensor.orientation = random_quaternion(rng);
  sensor.misalignment = random_quaternion(rng);
  sensor.reference = Eigen::Vector3d(normal(rng), normal(rng), normal(rng));
  sensor.bias = 0.01 * Eigen::Vector3d(normal(rng), normal(rng), normal(rng));
  sensor.normal = Eigen::Vector3d(normal(rng), normal(rng), normal(rng)).normalized();
  sensor.fov = Eigen::Vector2d(1.4, 1.4);
  sensor.sensitivity = 1.3;
  sensor.saturation = 100.0;
  if (code == 1)
    sensor.reference *= 3e-5;
  return sensor;
}

// The direction predictions are smooth away from the field of view edge and
// the coarse Sun cut-off: keep 0.1 rad from both.
bool readable(const Sensor &sensor, const Eigen::Vector4d &q, bool clipped) {
  const Eigen::Vector3d s =
      (omni::math::quat(sensor.misalignment) * omni::math::quat(sensor.orientation))
          .normalized()
          .toRotationMatrix() *
      omni::math::quat(q).normalized().toRotationMatrix() * sensor.reference.normalized();
  if (sensor.code == 3) {
    const double cosine = sensor.normal.dot(s);
    // Keep the finite-difference stencil on one side of the optical edge.
    return std::abs(cosine - std::cos(sensor.fov[0])) > 0.1 && (!clipped || cosine > 0.1);
  }
  if (sensor.code == 4 || sensor.code == 5)
    return std::abs(std::atan2(s[0], s[2])) < sensor.fov[0] - 0.1 &&
           std::abs(std::atan2(s[1], s[2])) < sensor.fov[1] - 0.1;
  return true;
}

void check_direction_jacobians() {
  std::mt19937 rng(11);
  for (int code : {1, 3, 4, 5}) {
    for (bool clipped : {false, true}) {
      for (bool full : {false, true}) {
        for (int trial = 0; trial < 20; ++trial) {
          const Sensor sensor = random_sensor(code, rng);
          Eigen::Vector4d q = random_quaternion(rng);
          while (!readable(sensor, q, clipped))
            q = random_quaternion(rng);
          const Eigen::VectorXd expected = direction_prediction(sensor, q, clipped);
          const Eigen::MatrixXd analytic =
              direction_attitude_jacobian(sensor, q, expected, clipped, full);
          const Eigen::MatrixXd reference = numerical(
              [&](const Eigen::Vector4d &x) { return direction_prediction(sensor, x, clipped); }, q,
              full);
          CHECK(analytic.rows() == expected.size());
          CHECK(analytic.cols() == (full ? 4 : 3));
          if (code == 3 && reference.isZero(0.0)) {
            // Blocked light has zero response. The relative error is 0/0.
            CHECK(analytic.isZero(0.0));
          } else {
            CHECK(relative_error(analytic, reference) < kTolerance);
          }
        }
      }
    }
  }
}

void check_saturated_rows_are_zero() {
  std::mt19937 rng(12);
  Sensor sensor = random_sensor(1, rng);
  const Eigen::Vector4d q = random_quaternion(rng);
  sensor.saturation = 1e9;
  const Eigen::VectorXd field = direction_prediction(sensor, q);
  Eigen::Index axis;
  field.cwiseAbs().maxCoeff(&axis);
  sensor.saturation = 0.999 * std::abs(field[axis]);
  const Eigen::MatrixXd h =
      direction_attitude_jacobian(sensor, q, direction_prediction(sensor, q), true, false);
  CHECK(h.row(axis).isZero(0.0));
  // Coarse Sun sensor with the Sun behind it: the clipped reading holds at zero.
  Sensor css = random_sensor(3, rng);
  Eigen::Vector4d dark = random_quaternion(rng);
  while (readable(css, dark, true))
    dark = random_quaternion(rng);
  const Eigen::VectorXd reading = direction_prediction(css, dark, true);
  if (reading[0] == 0.0)
    CHECK(direction_attitude_jacobian(css, dark, reading, true, true).isZero(0.0));
}

// The augmented MEKF bias columns: the clipped prediction in its bias. Random
// limits hold about half the magnetometer and coarse Sun readings; every
// reading keeps 5 % of the limit (0.02 for the coarse Sun, at least 0.8 %)
// from it, far more than the differencing steps.
void check_bias_jacobians() {
  std::mt19937 rng(15);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  int held = 0;
  int inside = 0;
  for (int code : {1, 3, 4, 5}) {
    for (int trial = 0; trial < 40;) {
      Sensor sensor = random_sensor(code, rng);
      Eigen::Vector4d q = random_quaternion(rng);
      while (!readable(sensor, q, false))
        q = random_quaternion(rng);
      if (code == 1) {
        sensor.saturation = 1e300;
        const Eigen::VectorXd u = direction_prediction(sensor, q).cwiseAbs();
        sensor.saturation = (0.3 + 1.2 * uniform(rng)) * u.maxCoeff();
        if (((u.array() - sensor.saturation).abs() < 0.05 * sensor.saturation).any())
          continue;
      } else if (code == 3) {
        sensor.bias[0] = 2.0 * uniform(rng) - 1.0;
        sensor.saturation = 0.5 + 2.0 * uniform(rng);
        const double latent = direction_prediction(sensor, q, false)[0] - sensor.bias[0];
        const double u = std::max(latent, 0.0) + sensor.bias[0];
        if (std::abs(u) < 0.02 || std::abs(u - sensor.saturation) < 0.02)
          continue;
      }
      ++trial;
      // Steps of 1e-3 of the limit at most, against a margin of 5e-2.
      const double scale = code == 4 || code == 5 ? 1.0 : 0.1 * sensor.saturation;
      const Eigen::VectorXd expected = direction_prediction(sensor, q);
      const Eigen::VectorXd analytic = direction_bias_jacobian(sensor, expected);
      CHECK(analytic.size() == expected.size());
      Eigen::MatrixXd reference(expected.size(), expected.size());
      for (Eigen::Index j = 0; j < expected.size(); ++j) {
        reference.col(j) = richardson([&](double step) {
                             Sensor moved = sensor;
                             moved.bias[j] += scale * step;
                             return direction_prediction(moved, q);
                           }) /
                           scale;
      }
      CHECK((reference - Eigen::MatrixXd(analytic.asDiagonal())).cwiseAbs().maxCoeff() <
            kTolerance);
      held += static_cast<int>((analytic.array() == 0.0).count());
      inside += static_cast<int>((analytic.array() == 1.0).count());
    }
  }
  CHECK(held > 0);
  CHECK(inside > held);
  // Exactly at the limit the reading is held: zero, like the attitude row.
  Sensor sensor = random_sensor(1, rng);
  const Eigen::Vector4d q = random_quaternion(rng);
  sensor.saturation = 1e300;
  const Eigen::VectorXd field = direction_prediction(sensor, q);
  Eigen::Index axis;
  field.cwiseAbs().maxCoeff(&axis);
  sensor.saturation = std::abs(field[axis]);
  const Eigen::VectorXd at = direction_prediction(sensor, q);
  CHECK(direction_bias_jacobian(sensor, at)[axis] == 0.0);
  CHECK(direction_attitude_jacobian(sensor, q, at, true, false).row(axis).isZero(0.0));
  sensor.saturation *= 1.0 + 1e-9;
  CHECK(direction_bias_jacobian(sensor, direction_prediction(sensor, q))[axis] == 1.0);
}

void check_tracker_jacobian() {
  std::mt19937 rng(13);
  std::uniform_real_distribution<double> uniform(0.0, 3.0);
  for (int trial = 0; trial < 40; ++trial) {
    const Eigen::Vector4d q = random_quaternion(rng) * (0.5 + uniform(rng) / 2.0);
    const Eigen::Vector4d mount = random_quaternion(rng);
    Eigen::Vector3d error = random_quaternion(rng).tail<3>().normalized();
    error *= trial < 4 ? std::pow(1e-6, trial / 3.0) : uniform(rng);
    Eigen::Vector4d measured =
        omni::math::vec(omni::math::expmap(error) * omni::math::quat(mount) * omni::math::quat(q));
    if (trial % 2)
      measured = -measured;
    const Eigen::Vector3d residual = AttitudeEKF::tracker_residual(q, measured, mount);
    const Eigen::Matrix<double, 3, 4> analytic = AttitudeEKF::tracker_jacobian(q, residual, mount);
    // Raw components at the given length: d f(x / |x|) / dx.
    Eigen::Matrix<double, 3, 4> reference;
    for (int j = 0; j < 4; ++j) {
      reference.col(j) = -richardson([&](double step) {
        Eigen::Vector4d x = q;
        x[j] += step * q.norm();
        return Eigen::VectorXd(AttitudeEKF::tracker_residual(x, measured, mount));
      }) / q.norm();
    }
    CHECK(relative_error(analytic, reference) < kTolerance);
  }
}

// MEKF and augmented MEKF: H = -d residual / d e in the left error.
void check_mekf_tracker_jacobian() {
  std::mt19937 rng(17);
  std::uniform_real_distribution<double> uniform(0.0, 3.0);
  for (int trial = 0; trial < 40; ++trial) {
    const Eigen::Vector4d q = random_quaternion(rng);
    const Eigen::Vector4d mount = random_quaternion(rng);
    Eigen::Vector3d error = random_quaternion(rng).tail<3>().normalized();
    error *= trial < 4 ? std::pow(1e-6, trial / 3.0) : uniform(rng);
    Eigen::Vector4d measured =
        omni::math::vec(omni::math::expmap(error) * omni::math::quat(mount) * omni::math::quat(q));
    if (trial % 2)
      measured = -measured;
    const Eigen::Vector3d residual = AttitudeMEKF::tracker_residual(q, measured, mount);
    const Eigen::Matrix3d analytic = AttitudeMEKF::tracker_jacobian(residual, mount);
    const Eigen::MatrixXd reference = numerical(
        [&](const Eigen::Vector4d &x) {
          return Eigen::VectorXd(-AttitudeMEKF::tracker_residual(x, measured, mount));
        },
        q, false);
    CHECK(relative_error(analytic, reference) < kTolerance);
  }
}

void check_left_jacobian_inverse() {
  std::mt19937 rng(14);
  for (double angle : {0.0, 1e-8, 1e-3, 9.9e-3, 1.01e-2, 0.5, 2.0, 3.1}) {
    const Eigen::Vector3d v = angle * random_quaternion(rng).tail<3>().normalized();
    const Eigen::Matrix3d product =
        omni::math::so3_left_jacobian(v) * omni::math::so3_left_jacobian_inverse(v);
    CHECK((product - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() < 1e-14);
  }
}
} // namespace

static void check_prepared_calibration() {
  Sensor direct;
  direct.orientation = Eigen::Vector4d(1, 0, 1, 0).normalized();
  direct.misalignment = Eigen::Vector4d(1, 0, 0, 1).normalized();
  direct.noise_cholesky << 1, 0, 0, 2, 3, 0, 0, 0, 0;
  Sensor prepared = direct;
  prepared.prepare_calibration();
  CHECK(prepared.rotation().isApprox(direct.rotation()));
  CHECK(prepared.mounting().coeffs().isApprox(direct.mounting().coeffs()));
  CHECK(prepared.noise_covariance().isApprox(direct.noise_covariance()));
  CHECK(prepared.noise_covariance(2).isApprox(direct.noise_covariance<2>()));
  CHECK(prepared.noise_covariance<2>()(1, 1) == 13.0);
  Sensor other = prepared;
  other.misalignment = Eigen::Vector4d(1, 0, 0, 0);
  other.noise_cholesky *= 2;
  other.prepare_calibration();
  CHECK(!other.rotation().isApprox(prepared.rotation()));
  CHECK(other.noise_covariance()(1, 1) == 52.0);
  CHECK(prepared.noise_covariance()(1, 1) == 13.0);
  direct.noise_cholesky.setZero();
  CHECK(direct.noise_covariance().isZero());
}

int main() {
  check_prepared_calibration();
  check_direction_jacobians();
  check_saturated_rows_are_zero();
  check_bias_jacobians();
  check_tracker_jacobian();
  check_mekf_tracker_jacobian();
  check_left_jacobian_inverse();
  return 0;
}
