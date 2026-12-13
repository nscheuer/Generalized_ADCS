// One measurement update with a coarse Sun sensor pair (code 8), against the
// scalar Kalman update worked by hand: h = k (s x a)^T for the lit
// hemisphere's gain k, S = h P h^T + sigma^2, K = P h^T / S.
#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_mekf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_mekf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/direction_correction.hpp"
#include <cmath>
using namespace omni::hardware::estimator;

namespace {
Sensor pair_sensor(const Eigen::Vector3d &sun) {
  Sensor sensor;
  sensor.code = 8;
  sensor.normal = Eigen::Vector3d::UnitX();
  sensor.sensitivity = 0.3;
  sensor.sensitivity_negative = 0.2;
  sensor.noise_std = 1e-3;
  sensor.reference = 1.5e11 * sun; // metres; only the direction matters
  return sensor;
}

// The Sun at (+-0.6, 0, 0.8): a . s = +-0.6, s x a = (0, 0.8, 0).
void check_update(double sign, double gain) {
  const Eigen::Vector3d sun(sign * 0.6, 0.0, 0.8);
  const Sensor sensor = pair_sensor(sun);
  const double p = 1e-3, sigma = 1e-3;
  Matrix6 covariance = Matrix6::Identity() * 1e-6;
  covariance.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity() * p;
  const State prior{Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d::Zero(),
                    covariance};
  const double predicted = gain * sign * 0.6;
  CHECK(std::abs(direction_prediction(sensor, prior.quaternion)[0] -
                 predicted) < 1e-12);
  // The measured value lies 0.01 above the prediction; for the -axis Sun it
  // is negative, which a clipped coarse Sun sensor could not report.
  Eigen::VectorXd observed(1);
  observed << predicted + 0.01;
  const auto result = correct_direction(prior, sensor, observed);
  const double h = gain * 0.8;
  const double s = h * h * p + sigma * sigma;
  const double k = p * h / s;
  CHECK(std::abs(result.innovation[0] - 0.01) < 1e-12);
  // Post-update residual r (1 - h K) = r sigma^2 / S.
  CHECK(std::abs(result.residual[0] - 0.01 * sigma * sigma / s) < 1e-8);
  CHECK(std::abs(result.innovation_covariance(0, 0) - s) < 1e-6 * s);
  CHECK(std::abs(result.gain(1, 0) - k) < 1e-6 * k);
  CHECK(std::abs(result.gain(0, 0)) < 1e-6 * k &&
        std::abs(result.gain(2, 0)) < 1e-6 * k);
  // Rotation about y by k * 0.01; the y variance falls to p sigma^2 / S.
  const double angle = k * 0.01;
  CHECK(std::abs(result.state.quaternion[2] - std::sin(angle / 2)) <
        1e-6 * angle);
  CHECK(std::abs(result.state.covariance(1, 1) - p * sigma * sigma / s) <
        1e-6 * p * sigma * sigma / s);
}

// At the hemisphere boundary, hold the nominal gain even if ±1e-7
// perturbations would light opposite faces. Bias must not select the side.
void check_boundary(double x, double gain) {
  Sensor sensor = pair_sensor({x, 1.0, 0.0});
  sensor.bias[0] = 0.03;
  sensor.noise_std = 0.01;
  const double prior = 1e-3, variance = 1e-4;
  const Eigen::Vector4d q(1, 0, 0, 0);
  const Eigen::Vector3d zero = Eigen::Vector3d::Zero();
  const Eigen::VectorXd reading = Eigen::VectorXd::Constant(1, gain * x + 0.03);
  // The z slope is -k for a local rotation, -2k for the quaternion vector.
  for (int n : {6, 7}) {
    const State state{q, zero, prior * Eigen::MatrixXd::Identity(n, n)};
    const auto result = correct_direction(state, sensor, reading);
    const double slope = n == 6 ? gain : 2 * gain;
    const double expected = 1.0 / (1.0 / prior + slope * slope / variance);
    CHECK(std::abs(result.state.covariance(n - 4, n - 4) - expected) < 1e-13);
  }
  Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 2> bias_map(1, 2);
  bias_map << 0, 1;
  const auto aug = AugmentedAttitudeMEKF::step_augmented(
      q, zero, Eigen::VectorXd::Constant(1, 0.03), prior * Matrix7::Identity(),
      Eigen::Matrix3d::Zero(), Eigen::VectorXd::Zero(1),
      {1, 0, 1, 0, 1, 0, 1, 1}, bias_map, Eigen::Matrix3d::Identity(),
      zero, zero, 0.0, reading, {sensor});
  const double expected = 1.0 / (1.0 / prior + gain * gain / (variance + prior));
  CHECK(std::abs(aug.covariance(2, 2) - expected) < 1e-13);
}
} // namespace

int main() {
  check_boundary(-1e-9, 0.2);
  check_boundary(0.0, 0.2);
  check_boundary(1e-9, 0.3);
  check_update(1.0, 0.3);
  check_update(-1.0, 0.2);
  // The same update through the filter step, which also skips NaN (eclipse).
  const Sensor sensor = pair_sensor(Eigen::Vector3d(0.6, 0.0, 0.8));
  const State state{Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d::Zero(),
                    Matrix6::Identity() * 1e-3};
  Eigen::VectorXd readings(1);
  readings << 0.19;
  const State stepped =
      AttitudeMEKF::step(state, Eigen::Matrix3d::Zero(), 0, readings, {sensor});
  CHECK(stepped.quaternion[2] > 1e-6);
  CHECK(is_scalar_sun(8) && is_scalar_sun(3) && !is_scalar_sun(4));
  readings[0] = std::nan("");
  const State skipped =
      AttitudeMEKF::step(state, Eigen::Matrix3d::Zero(), 0, readings, {sensor});
  CHECK((skipped.quaternion - state.quaternion).norm() == 0);
  return 0;
}
