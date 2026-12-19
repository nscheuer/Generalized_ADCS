#include "attitude_ekf.hpp"
#include "../../../../helpers/math/rotations/attitude_math.hpp"
#include "../../../../helpers/math/time/time_grid.hpp"
#include "direction_correction.hpp"
#include "innovation.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace omni::hardware::estimator {
namespace {
using Q = Eigen::Quaterniond;
using omni::math::expmap;
using omni::math::logmap;
using omni::math::quat;
using omni::math::skew;
using omni::math::vec;
using Matrix3x7 = Eigen::Matrix<double, 3, 7>;
using Matrix7x3 = Eigen::Matrix<double, 7, 3>;
using Matrix6x7 = Eigen::Matrix<double, 6, 7>;
using Matrix7x6 = Eigen::Matrix<double, 7, 6>;
using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Vector7d = Eigen::Matrix<double, 7, 1>;

Eigen::Matrix<double, 3, 4> attitude_jacobian(const Eigen::Vector4d &q) {
  Eigen::Matrix<double, 3, 4> result;
  result.col(0) = -2.0 * q.tail<3>();
  result.rightCols<3>() =
      2.0 * (q[0] * Eigen::Matrix3d::Identity() + skew(q.tail<3>()));
  return result;
}
Matrix6x7 state_error_jacobian(const Eigen::Vector4d &q) {
  Matrix6x7 result = Matrix6x7::Zero();
  result.topLeftCorner<3, 4>() = attitude_jacobian(q);
  result.bottomRightCorner<3, 3>().setIdentity();
  return result;
}
Eigen::MatrixXd tangent_covariance(const Eigen::Vector4d &q,
                                   const Eigen::MatrixXd &p) {
  Eigen::Matrix<double, 7, 7> projection =
      Eigen::Matrix<double, 7, 7>::Identity();
  projection.topLeftCorner<4, 4>() -= q * q.transpose();
  const Eigen::Matrix<double, 7, 7> result =
      projection * p * projection.transpose();
  return 0.5 * (result + result.transpose()).eval();
}
void require_seven_state(const State &state) {
  require_nonzero_quaternion(state.quaternion);
  if (state.covariance.rows() != 7 || state.covariance.cols() != 7) {
    throw std::invalid_argument("EKF covariance must be 7x7");
  }
}
} // namespace

Eigen::Vector3d AttitudeEKF::tracker_residual(const Eigen::Vector4d &q,
                                              const Eigen::Vector4d &measured,
                                              const Eigen::Vector4d &mounting_quaternion) {
  const Q predicted = quat(mounting_quaternion).normalized() * quat(q);
  Q observation = quat(measured);
  if (observation.coeffs().dot(predicted.coeffs()) < 0.0) {
    observation.coeffs() *= -1.0;
  }
  return logmap(observation * predicted.conjugate());
}

// With P = M q and residual = Log(z P*), a left change Exp(e) q turns P into
// Exp(R(M) e) P, so the residual becomes Log(Exp(residual) Exp(-R(M) e)):
// -J_r(residual)^-1 R(M) e to first order, with J_r(v)^-1 = J_l(-v)^-1. The
// raw components enter through quaternion_error_jacobian, which includes the
// normalisation.
Eigen::Matrix<double, 3, 4>
AttitudeEKF::tracker_jacobian(const Eigen::Vector4d &q, const Eigen::Vector3d &residual,
                              const Eigen::Vector4d &mounting_quaternion) {
  return omni::math::so3_left_jacobian_inverse(-residual) *
         quat(mounting_quaternion).normalized().toRotationMatrix() *
         omni::math::quaternion_error_jacobian(q);
}

AttitudeEKF::AttitudeEKF(Eigen::Vector4d q, Eigen::Vector3d w,
                         Eigen::MatrixXd p, Eigen::Matrix3d a,
                         std::set<std::string> record,
                         PropagationOptions options)
    : AttitudeEstimator(std::move(q), std::move(w), std::move(p), std::move(a),
                        std::move(record), std::move(options)) {
  if (covariance.rows() != 7) {
    throw std::invalid_argument("EKF covariance must be 7x7");
  }
}

namespace {
Matrix7x6 lift(const Eigen::Vector4d &q) {
  Matrix7x6 result = Matrix7x6::Zero();
  result.topLeftCorner<4, 3>() = quaternion_error_basis(q);
  result.bottomRightCorner<3, 3>().setIdentity();
  return result;
}
/// Seven-state prediction shared by the constant-rate and dynamics models:
/// the transition F, the lifted error noise q6 and the raw-state noise `held`.
State predict_general(const State &state, const EKFTransition &transition, const Matrix6d &q6,
                      const Eigen::MatrixXd &held) {
  const Matrix7x6 g = lift(transition.quaternion);
  Eigen::Matrix<double, 7, 7> p =
      transition.f * state.covariance * transition.f.transpose() + g * q6 * g.transpose() + held;
  p = tangent_covariance(transition.quaternion, p);
  return {transition.quaternion, transition.rate, p};
}
} // namespace

EKFTransition AttitudeEKF::constant_rate_transition(const Eigen::Vector4d &q,
                                                    const Eigen::Vector3d &w, double dt) {
  // q maps inertial to body, so a body rate w turns it by -w * dt.
  const Eigen::Vector3d rotation = -w * dt;
  const Q increment = expmap(rotation);
  Eigen::Matrix4d left;
  left(0, 0) = increment.w();
  left.block<1, 3>(0, 1) = -increment.vec().transpose();
  left.block<3, 1>(1, 0) = increment.vec();
  left.block<3, 3>(1, 1) = increment.w() * Eigen::Matrix3d::Identity() + skew(increment.vec());
  // Exp(-w dt) q of the raw q: the normalisation is part of the step.
  const Eigen::Vector4d product = left * q;
  const double norm = product.norm();
  Eigen::Vector4d q_next = product / norm;
  const Eigen::Matrix4d normalization =
      Eigen::Matrix4d::Identity() / norm - product * product.transpose() / (norm * norm * norm);
  EKFTransition result{q_next, w, Eigen::Matrix<double, 7, 7>::Identity(),
                       Eigen::MatrixXd::Zero(7, 0)};
  result.f.topLeftCorner<4, 4>() = normalization * left;
  result.f.topRightCorner<4, 3>() =
      -dt * (quaternion_error_basis(q_next) * omni::math::so3_left_jacobian(rotation));
  if (q_next.dot(q) < 0.0) {
    result.quaternion *= -1.0;
    result.f.topRows<4>() *= -1.0;
  }
  return result;
}

EKFTransition AttitudeEKF::dynamics_transition(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                               const ProcessModel &model,
                                               const ProcessInputs &inputs, double dt) {
  const double norm = q.norm();
  Eigen::MatrixXd seed = Eigen::MatrixXd::Zero(7, 7);
  seed.topLeftCorner<4, 4>() =
      Eigen::Matrix4d::Identity() / norm - q * q.transpose() / (norm * norm * norm);
  seed.bottomRightCorner<3, 3>().setIdentity();
  const Sensitivity s = propagate_sensitivity(Eigen::Vector4d(q.normalized()), w, seed, model,
                                              inputs, dt, substeps(w, dt));
  EKFTransition result{s.quaternion, s.rate, s.jacobian.leftCols<7>(),
                       s.jacobian.rightCols(s.jacobian.cols() - 7)};
  if (result.quaternion.dot(q) < 0.0) {
    result.quaternion *= -1.0;
    result.f.topRows<4>() *= -1.0;
    result.gamma.topRows(4) *= -1.0;
  }
  return result;
}

State AttitudeEKF::predict(const State &state,
                           const Eigen::Matrix3d &acceleration_psd, double dt) {
  require_seven_state(state);
  if (!std::isfinite(dt) || dt < 0.0) {
    throw std::invalid_argument("dt must be finite and nonnegative");
  }
  Matrix6d q6 = Matrix6d::Zero();
  q6.topLeftCorner<3, 3>() = acceleration_psd * (dt * dt * dt / 3.0);
  q6.topRightCorner<3, 3>() = -acceleration_psd * (dt * dt / 2.0);
  q6.bottomLeftCorner<3, 3>() = q6.topRightCorner<3, 3>();
  q6.bottomRightCorner<3, 3>() = acceleration_psd * dt;
  return predict_general(state, constant_rate_transition(state.quaternion, state.rate, dt), q6,
                         Eigen::MatrixXd::Zero(7, 7));
}

State AttitudeEKF::predict_dynamics(const State &state,
                                    const Eigen::Matrix3d &acceleration_psd,
                                    double dt, const ProcessModel &model,
                                    const ProcessInputs &inputs) {
  require_seven_state(state);
  if (!std::isfinite(dt) || dt < 0.0) {
    throw std::invalid_argument("dt must be finite and nonnegative");
  }
  const Matrix6d q6 = acceleration_noise(state.quaternion.normalized(), state.rate,
                                         acceleration_psd, model, inputs, dt);
  const EKFTransition transition =
      dynamics_transition(state.quaternion, state.rate, model, inputs, dt);
  return predict_general(state, transition, q6, held_command_noise(transition.gamma, model));
}

EKFCorrection AttitudeEKF::correct(const State &state,
                                   const Eigen::Vector3d &residual,
                                   const Matrix3x7 &h,
                                   const Eigen::Matrix3d &r) {
  require_seven_state(state);
  const auto hp = (h * state.covariance).eval();
  const Eigen::Matrix3d s = hp * h.transpose() + r;
  const auto solved = innovation_solve(s, hp);
  if (!solved) {
    throw std::invalid_argument("innovation covariance is singular");
  }
  const Matrix7x3 gain = solved->transpose();
  const Vector7d delta = gain * residual;
  Eigen::Vector4d q = state.quaternion + delta.head<4>();
  if (!q.allFinite() || q.norm() == 0.0) {
    throw EstimatorFailure("EKF quaternion correction is invalid");
  }
  q.normalize();
  const Eigen::Matrix<double, 7, 7> remainder =
      Eigen::Matrix<double, 7, 7>::Identity() - gain * h;
  Eigen::Matrix<double, 7, 7> p =
      remainder * state.covariance * remainder.transpose() +
      gain * r * gain.transpose();
  p = tangent_covariance(q, p);
  State result{q, state.rate + delta.tail<3>(),
               0.5 * (p + p.transpose()).eval()};
  return {result, residual, s, gain, residual - h * delta};
}

EKFCorrection AttitudeEKF::correct_gyro(const State &state,
                                        const Eigen::Vector3d &measured_rate,
                                        const Eigen::Matrix3d &mounting,
                                        const Eigen::Matrix3d &covariance) {
  Matrix3x7 h = Matrix3x7::Zero();
  h.rightCols<3>() = mounting;
  return correct(state, measured_rate - mounting * state.rate, h, covariance);
}

EKFCorrection
AttitudeEKF::correct_star_tracker(const State &state,
                                  const Eigen::Vector4d &measured_quaternion,
                                  const Eigen::Vector4d &mounting_quaternion,
                                  const Eigen::Matrix3d &covariance) {
  require_seven_state(state);
  const Eigen::Vector3d residual =
      tracker_residual(state.quaternion, measured_quaternion, mounting_quaternion);
  Matrix3x7 h = Matrix3x7::Zero();
  h.leftCols<4>() = tracker_jacobian(state.quaternion, residual, mounting_quaternion);
  return correct(state, residual, h, covariance);
}

State AttitudeEKF::step(const State &state,
                        const Eigen::Matrix3d &acceleration_psd, double dt,
                        const Eigen::VectorXd &readings,
                        const std::vector<Sensor> &sensors) {
  State current = predict(state, acceleration_psd, dt);
  for (const Sensor &sensor : sensors) {
    if (!sensor.enabled || sensor.code < SENSOR_GYROSCOPE ||
        sensor.code > SENSOR_FINE_EARTH_SENSOR) {
      continue;
    }
    const Eigen::Index width = sensor_width(sensor.code);
    if (sensor.offset < 0 || sensor.offset + width > readings.size()) {
      throw std::invalid_argument("sensor reading offset is out of range");
    }
    const Eigen::VectorXd value = readings.segment(sensor.offset, width);
    if (sensor.code == SENSOR_AUTONOMOUS_STAR_TRACKER && (value.array() == 0.0).all()) {
      continue;
    }
    if (!value.allFinite()) {
      continue;
    }
    try {
      if (sensor.code == SENSOR_MAGNETOMETER || sensor.code == SENSOR_COARSE_SUN_SENSOR ||
          sensor.code == SENSOR_FINE_SUN_SENSOR || sensor.code == SENSOR_FINE_EARTH_SENSOR) {
        if (!direction_prediction(sensor, current.quaternion, !latent_field(sensor)).allFinite()) {
          report_skipped(sensor, "EKF measurement", "non-finite direction prediction");
          continue;
        }
        current = correct_direction(current, sensor, value).state;
        continue;
      }
      const Q mount = (quat(sensor.misalignment) * quat(sensor.orientation)).normalized();
      Eigen::Matrix3d noise = sensor.noise_cholesky * sensor.noise_cholesky.transpose();
      if (sensor.code == SENSOR_GYROSCOPE) {
        Eigen::Matrix3d gyro_mount = mount.toRotationMatrix();
        Eigen::Vector3d reading = value.head<3>() - sensor.bias;
        if (!condition_gyro(current, sensor, value, gyro_mount, reading, noise).any())
          continue;
        current = correct_gyro(current, reading, gyro_mount, noise).state;
      } else {
        current =
            correct_star_tracker(current, value.head<4>(), vec(mount), noise)
                .state;
      }
    } catch (const EstimatorFailure &) {
      throw;
    } catch (const std::invalid_argument &e) {
      report_skipped(sensor, "EKF measurement", e.what());
    }
  }
  return current;
}

std::map<std::string, Eigen::MatrixXd>
AttitudeEKF::sample(const AttitudeEKF &estimator, const Eigen::VectorXd &times,
                    const Eigen::MatrixXd &truth,
                    const Eigen::MatrixXd &readings,
                    const std::vector<Sensor> &sensors, double interval,
                    const std::set<std::string> &fields) {
  if (!std::isfinite(interval) || interval <= 0.0 ||
      truth.rows() != times.size() || truth.cols() < 7 ||
      readings.rows() != times.size()) {
    throw std::invalid_argument(
        "invalid estimator sample trajectory or interval");
  }
  auto output = allocate_samples(times.size(), fields);
  State current = estimator.prepare();
  double previous = 0.0;
  for (Eigen::Index row = 0; row < times.size(); ++row) {
    const double time = times[row];
    if (!std::isfinite(time) || time < 0.0 || (row && time < times[row - 1])) {
      throw std::invalid_argument(
          "estimator times must be finite, nonnegative and ordered");
    }
    if (!omni::propagation::on_grid(time, interval)) {
      continue;
    }
    update_sample(current, estimator.acceleration_psd, time - previous,
                  truth.row(row).transpose(), readings.row(row).transpose(),
                  sensors, output, row);
    previous = time;
  }
  return output;
}
std::map<std::string, Eigen::MatrixXd>
AttitudeEKF::allocate_samples(Eigen::Index rows,
                              const std::set<std::string> &fields) {
  const std::map<std::string, int> widths{
      {"estimated_attitude", 4},
      {"estimated_rate", 3},
      {"estimated_covariance", 49},
      {"estimated_attitude_covariance", 9},
      {"estimated_rate_covariance", 9},
      {"measurement_innovation", 3},
      {"measurement_innovation_covariance", 9},
      {"normalized_innovation_squared", 1},
      {"normalized_estimation_error_squared", 1},
      {"measurement_residual", 3},
      {"kalman_gain", 18}};
  std::map<std::string, Eigen::MatrixXd> output;
  for (const auto &name : fields) {
    if (!widths.count(name)) {
      throw std::invalid_argument("unknown estimator diagnostic field: " +
                                  name);
    }
    output[name] = Eigen::MatrixXd::Constant(
        rows, widths.at(name), std::numeric_limits<double>::quiet_NaN());
  }
  return output;
}
void AttitudeEKF::update_sample(State &current,
                                const Eigen::Matrix3d &acceleration_psd,
                                double dt, const Eigen::VectorXd &truth,
                                const Eigen::VectorXd &readings,
                                const std::vector<Sensor> &sensors,
                                std::map<std::string, Eigen::MatrixXd> &output,
                                Eigen::Index row, const ProcessModel *model,
                                const ProcessInputs *inputs) {
  current = model != nullptr ? predict_dynamics(current, acceleration_psd, dt,
                                                *model, *inputs)
                             : predict(current, acceleration_psd, dt);
  auto store = [&](const std::string &name, const auto &value) {
    const auto found = output.find(name);
    if (found == output.end()) {
      return;
    }
    Eigen::Index index = 0;
    for (Eigen::Index i = 0; i < value.rows(); ++i) {
      for (Eigen::Index j = 0; j < value.cols(); ++j) {
        found->second(row, index++) = value(i, j);
      }
    }
  };
  auto scalar = [&](const std::string &name, double value) {
    const auto found = output.find(name);
    if (found != output.end()) {
      found->second(row, 0) = value;
    }
  };
  for (const Sensor &sensor : sensors) {
    if (!sensor.enabled || sensor.code > SENSOR_FINE_EARTH_SENSOR ||
        sensor.code < SENSOR_GYROSCOPE) {
      continue;
    }
    const int width = sensor_width(sensor.code);
    if (sensor.offset < 0 || sensor.offset + width > readings.size()) {
      throw std::invalid_argument("sensor reading offset is out of range");
    }
    const Eigen::VectorXd value = readings.segment(sensor.offset, width);
    if (sensor.code == SENSOR_AUTONOMOUS_STAR_TRACKER && (value.array() == 0.0).all()) {
      continue;
    }
    if (!value.allFinite()) {
      continue;
    }
    try {
      if (sensor.code == SENSOR_MAGNETOMETER || sensor.code == SENSOR_COARSE_SUN_SENSOR ||
          sensor.code == SENSOR_FINE_SUN_SENSOR || sensor.code == SENSOR_FINE_EARTH_SENSOR) {
        if (!direction_prediction(sensor, current.quaternion, !latent_field(sensor)).allFinite()) {
          report_skipped(sensor, "EKF measurement", "non-finite direction prediction");
          continue;
        }
        SaturationAdjustment adjustment;
        const DirectionCorrection correction =
            correct_direction(current, sensor, value,
                              output.count("normalized_innovation_squared") != 0, &adjustment);
        if (!adjustment.any())
          continue;
        const auto nan = std::numeric_limits<double>::quiet_NaN();
        Eigen::Vector3d innovation = Eigen::Vector3d::Constant(nan);
        Eigen::Vector3d residual = Eigen::Vector3d::Constant(nan);
        Eigen::Matrix3d covariance = Eigen::Matrix3d::Constant(nan);
        Eigen::Matrix<double, 6, 3> gain =
            Eigen::Matrix<double, 6, 3>::Constant(nan);
        const int m = width;
        for (int i = 0; i < m && i < 3; ++i) {
          innovation[i] = correction.innovation[i];
          residual[i] = correction.residual[i];
        }
        covariance.topLeftCorner(m, m) = correction.innovation_covariance;
        gain.leftCols(m) =
            state_error_jacobian(current.quaternion) * correction.gain;
        store("measurement_innovation", innovation);
        store("measurement_innovation_covariance", covariance);
        store("measurement_residual", residual);
        store("kalman_gain", gain);
        if (output.count("normalized_innovation_squared"))
          scalar("normalized_innovation_squared", correction.nis);
        adjustment.mask(row, output);
        current = correction.state;
        continue;
      }
      const Q mount = (quat(sensor.misalignment) * quat(sensor.orientation)).normalized();
      Eigen::Matrix3d noise = sensor.noise_cholesky * sensor.noise_cholesky.transpose();
      SaturationAdjustment adjustment;
      Eigen::Matrix3d gyro_mount = mount.toRotationMatrix();
      Eigen::Vector3d reading = value.head<3>() - sensor.bias;
      if (sensor.code == SENSOR_GYROSCOPE) {
        adjustment = condition_gyro(current, sensor, value, gyro_mount, reading, noise);
        if (!adjustment.any())
          continue;
      }
      const EKFCorrection correction =
          sensor.code == SENSOR_GYROSCOPE
              ? correct_gyro(current, reading, gyro_mount, noise)
              : correct_star_tracker(current, value.head<4>(), vec(mount), noise);
      store("measurement_innovation", correction.innovation);
      store("measurement_innovation_covariance",
            correction.innovation_covariance);
      store("measurement_residual", correction.residual);
      const Matrix6x7 tangent = state_error_jacobian(current.quaternion);
      store("kalman_gain", tangent * correction.gain);
      if (output.count("normalized_innovation_squared")) {
        scalar("normalized_innovation_squared",
               innovation_nis(correction.innovation_covariance,
                              correction.innovation));
      }
      adjustment.mask(row, output);
      current = correction.state;
    } catch (const EstimatorFailure &) {
      throw;
    } catch (const std::invalid_argument &e) {
      report_skipped(sensor, "EKF measurement", e.what());
    }
  }
  store("estimated_attitude", current.quaternion);
  store("estimated_rate", current.rate);
  store("estimated_covariance", current.covariance);
  const Matrix6x7 error_jacobian = state_error_jacobian(current.quaternion);
  const Matrix6d error_covariance =
      error_jacobian * current.covariance * error_jacobian.transpose();
  store("estimated_attitude_covariance",
        error_covariance.topLeftCorner<3, 3>());
  store("estimated_rate_covariance",
        error_covariance.bottomRightCorner<3, 3>());
  if (output.count("normalized_estimation_error_squared")) {
    Vector6 error;
    error.head<3>() =
        logmap(quat(truth.head<4>()) * quat(current.quaternion).conjugate());
    error.tail<3>() = truth.segment<3>(4) - current.rate;
    const double score = attitude_nees(error_covariance, error);
    scalar("normalized_estimation_error_squared", score);
  }
}
} // namespace omni::hardware::estimator
