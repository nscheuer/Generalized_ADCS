// Analytic measurement Jacobians of the attitude filters (issue #882, S3,
// S10, S11) against Richardson-extrapolated central differences.
//
// The reference differences the native prediction with steps h, h/2, h/4
// (h = 1e-2) and removes the h^2 and h^4 error terms: about 12 correct
// digits on these smooth functions, against about 8 for the single 1e-7
// step the filters used before. Tolerance: 1e-9 of the largest entry.
#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_ekf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/direction_correction.hpp"
#include "helpers/math/rotations/attitude_math.hpp"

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
  if (sensor.code == 3)
    return !clipped || sensor.normal.dot(s) > 0.1;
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
          CHECK(relative_error(analytic, reference) < kTolerance);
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

int main() {
  check_direction_jacobians();
  check_saturated_rows_are_zero();
  check_tracker_jacobian();
  check_left_jacobian_inverse();
  return 0;
}
