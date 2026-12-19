#include "augmented_attitude_mekf.hpp"
#include "../../../../helpers/math/rotations/attitude_math.hpp"
#include "../../../../helpers/math/time/time_grid.hpp"
#include "augmented_diagnostics.hpp"
#include "direction_correction.hpp"
#include "filter_limits.hpp"
#include "innovation.hpp"
#include <Eigen/Geometry>
#include <algorithm>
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
using omni::math::so3_left_jacobian;
using omni::math::vec;

Eigen::Vector4d quaternion_derivative(const Eigen::Vector4d &q, const Eigen::Vector3d &w) {
  return 0.5 * Eigen::Vector4d(q[1] * w[0] + q[2] * w[1] + q[3] * w[2],
                               -(q[0] * w[0] + w[1] * q[3] - w[2] * q[2]),
                               -(q[0] * w[1] + w[2] * q[1] - w[0] * q[3]),
                               -(q[0] * w[2] + w[0] * q[2] - w[1] * q[1]));
}

Eigen::Vector4d normalize_q(const Eigen::Vector4d &q) {
  const double n = q.norm();
  if (n == 0.0 || !std::isfinite(n)) {
    throw EstimatorFailure("quaternion must have nonzero finite norm");
  }
  return q / n;
}

Eigen::Matrix3d build_inertia(const Eigen::Matrix<double, 6, 1> &j6) {
  Eigen::Matrix3d j;
  j << j6[0], j6[3], j6[4], j6[3], j6[1], j6[5], j6[4], j6[5], j6[2];
  return j;
}

// The augmented parameters are constant over one RK4 step. Rebuild for
// each new state so a changed inertia never reuses a previous factor.
struct InertiaSolve {
  Eigen::Matrix3d matrix;
  Eigen::LDLT<Eigen::Matrix3d> factor;

  InertiaSolve(const Eigen::VectorXd &state, const AugmentedLayout &meta,
               const Eigen::Matrix3d &nominal)
      : matrix(meta.estimate_inertia == 1 ? build_inertia(state.segment<6>(meta.idx_inertia))
                                          : nominal),
        factor(matrix) {}
};

Eigen::Vector3d stage_acceleration(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                   const Eigen::VectorXd &aug_state,
                                   const AugmentedLayout &aug_meta, const InertiaSolve &inertia,
                                   const Eigen::Vector3d &applied_torque,
                                   const Eigen::Vector3d &wheel_momentum,
                                   const Eigen::Vector3d &mag_field_i) {
  const auto &j = inertia.matrix;
  Eigen::Vector3d torque = applied_torque;
  if (aug_meta.estimate_residual_dipole == 1) {
    const Eigen::Index idx_d = aug_meta.idx_dipole;
    const Eigen::Vector3d dipole_b = aug_state.segment<3>(idx_d);
    if (mag_field_i.allFinite()) {
      const Eigen::Matrix3d r_bi = quat(q).normalized().toRotationMatrix();
      const Eigen::Vector3d b_body = r_bi * mag_field_i;
      torque += dipole_b.cross(b_body);
    }
  }
  if (aug_meta.estimate_external_torque == 1) {
    const Eigen::Index idx_t = aug_meta.idx_torque;
    torque += aug_state.segment<3>(idx_t);
  }

  const Eigen::Vector3d h_total = j * w + wheel_momentum;
  const Eigen::Vector3d rhs = torque - w.cross(h_total);
  return inertia.factor.solve(rhs);
}

Eigen::MatrixXd stage_jacobian(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                               const Eigen::VectorXd &aug_state, const AugmentedLayout &aug_meta,
                               const InertiaSolve &inertia, const Eigen::Vector3d &wdot,
                               const Eigen::Vector3d &wheel_momentum,
                               const Eigen::Vector3d &mag_field_i) {
  const auto &j = inertia.matrix;
  Eigen::MatrixXd jacobian = Eigen::MatrixXd::Zero(3, 6 + aug_state.size());
  if (aug_meta.estimate_residual_dipole == 1 && mag_field_i.allFinite()) {
    const Eigen::Index idx_d = aug_meta.idx_dipole;
    const Eigen::Matrix3d r_bi = quat(q).normalized().toRotationMatrix();
    const Eigen::Matrix3d field_cross = skew(Eigen::Vector3d(r_bi * mag_field_i));
    jacobian.leftCols<3>() = -(skew(Eigen::Vector3d(aug_state.segment<3>(idx_d))) * field_cross);
    jacobian.middleCols(6 + idx_d, 3) = -field_cross;
  }
  jacobian.middleCols<3>(3) = skew(Eigen::Vector3d(j * w + wheel_momentum)) - skew(w) * j;
  if (aug_meta.estimate_inertia == 1) {
    for (int k = 0; k < 6; ++k) {
      Eigen::Matrix<double, 6, 1> unit = Eigen::Matrix<double, 6, 1>::Zero();
      unit[k] = 1.0;
      const Eigen::Matrix3d e = build_inertia(unit);
      // Fixed-size temporary, as in AugmentedProcess (GCC 15 -Wstringop-overread).
      const Eigen::Vector3d column = -(e * wdot) - w.cross(e * w);
      jacobian.block<3, 1>(0, 6 + aug_meta.idx_inertia + k) = column;
    }
  }
  if (aug_meta.estimate_external_torque == 1) {
    jacobian.middleCols(6 + aug_meta.idx_torque, 3) = Eigen::Matrix3d::Identity();
  }
  return inertia.factor.solve(jacobian);
}

} // namespace

Eigen::Vector3d omega_dot(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                          const Eigen::VectorXd &aug_state, const AugmentedLayout &aug_meta,
                          const Eigen::Matrix3d &nominal_inertia,
                          const Eigen::Vector3d &applied_torque,
                          const Eigen::Vector3d &wheel_momentum,
                          const Eigen::Vector3d &mag_field_i) {
  const InertiaSolve inertia(aug_state, aug_meta, nominal_inertia);
  return stage_acceleration(q, w, aug_state, aug_meta, inertia, applied_torque, wheel_momentum,
                            mag_field_i);
}

Eigen::MatrixXd
omega_dot_jacobian(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                   const Eigen::VectorXd &aug_state, const AugmentedLayout &aug_meta,
                   const Eigen::Matrix3d &nominal_inertia, const Eigen::Vector3d &applied_torque,
                   const Eigen::Vector3d &wheel_momentum, const Eigen::Vector3d &mag_field_i) {
  const InertiaSolve inertia(aug_state, aug_meta, nominal_inertia);
  Eigen::Vector3d wdot = Eigen::Vector3d::Zero();
  if (aug_meta.estimate_inertia == 1)
    wdot = stage_acceleration(q, w, aug_state, aug_meta, inertia, applied_torque, wheel_momentum,
                              mag_field_i);
  return stage_jacobian(q, w, aug_state, aug_meta, inertia, wdot, wheel_momentum, mag_field_i);
}

namespace {
struct StageDerivative {
  Eigen::Vector4d k_q;
  Eigen::Vector3d k_w;
  Eigen::MatrixXd d_q, d_w;
};

// Rates of one standalone stage and their derivative along [tq; tw].
StageDerivative standalone_stage(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                 const Eigen::MatrixXd &tq, const Eigen::MatrixXd &tw,
                                 const Eigen::VectorXd &aug_state, const AugmentedLayout &aug_meta,
                                 const InertiaSolve &inertia, const Eigen::Vector3d &applied_torque,
                                 const Eigen::Vector3d &wheel_momentum,
                                 const Eigen::Vector3d &mag_field_i) {
  StageDerivative r;
  r.k_q = quaternion_derivative(q, w);
  r.k_w = stage_acceleration(q, w, aug_state, aug_meta, inertia, applied_torque, wheel_momentum,
                             mag_field_i);
  const Eigen::MatrixXd jacobian =
      stage_jacobian(q, w, aug_state, aug_meta, inertia, r.k_w, wheel_momentum, mag_field_i);
  Eigen::Matrix4d omega = Eigen::Matrix4d::Zero();
  omega.block<1, 3>(0, 1) = 0.5 * w.transpose();
  omega.block<3, 1>(1, 0) = -0.5 * w;
  omega.block<3, 3>(1, 1) = -0.5 * skew(w);
  Eigen::Matrix<double, 4, 3> rate;
  rate << q[1], q[2], q[3], -q[0], -q[3], q[2], q[3], -q[0], -q[1], -q[2], q[1], -q[0];
  rate *= 0.5;
  r.d_q = omega * tq + rate * tw;
  // The attitude columns are in the left error: dtheta = 4 G(q)^T dq.
  const Eigen::Matrix<double, 3, 4> error = 4.0 * quaternion_error_basis(q).transpose();
  r.d_w = jacobian.leftCols<3>() * (error * tq) + jacobian.middleCols<3>(3) * tw;
  r.d_w.rightCols(aug_state.size()) += jacobian.rightCols(aug_state.size());
  return r;
}

Eigen::Matrix4d normalization_jacobian(const Eigen::Vector4d &v) {
  const double m = v.norm();
  return Eigen::Matrix4d::Identity() / m - v * v.transpose() / (m * m * m);
}

Eigen::VectorXd direction_prediction_aug(const Sensor &sensor, const Eigen::Vector4d &q,
                                         const Eigen::VectorXd &bias_override, bool use_override,
                                         bool clipped) {
  Sensor s = sensor;
  if (use_override) {
    if (sensor.code == SENSOR_MAGNETOMETER) {
      s.bias = bias_override.head<3>();
    } else if (sensor.code == SENSOR_COARSE_SUN_SENSOR) {
      s.bias[0] = bias_override[0];
    } else if (sensor.code == SENSOR_FINE_SUN_SENSOR || sensor.code == SENSOR_FINE_EARTH_SENSOR) {
      s.bias[0] = bias_override[0];
      s.bias[1] = bias_override[1];
    }
  }
  return direction_prediction(s, q, clipped);
}

struct AugCorrection {
  AugmentedState state;
  Eigen::VectorXd innovation;
  Eigen::MatrixXd innovation_covariance;
  Eigen::MatrixXd gain;
  Eigen::VectorXd delta;
};

AugCorrection correct_augmented_detail(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                       const Eigen::VectorXd &aug_state, const Eigen::MatrixXd &p,
                                       const Eigen::VectorXd &residual, const Eigen::MatrixXd &h,
                                       const Eigen::MatrixXd &r_cov) {
  detail::validate_augmented_correct_inputs(q, w, aug_state, p, residual, h, r_cov);
  const Eigen::Index n_total = p.rows();
  const auto hp = (h * p).eval();
  const Eigen::MatrixXd innovation = hp * h.transpose() + r_cov;
  const auto solved = innovation_solve(innovation, hp);
  if (!solved) {
    throw std::invalid_argument("innovation covariance is singular");
  }
  const Eigen::MatrixXd gain = solved->transpose();
  Eigen::VectorXd delta = gain * residual;
  const Eigen::Vector4d q_next = vec(expmap(delta.head<3>()) * quat(q));
  const Eigen::Vector3d w_next = w + delta.segment<3>(3);
  const Eigen::VectorXd aug_next = aug_state + delta.tail(n_total - 6);
  const Eigen::MatrixXd identity = Eigen::MatrixXd::Identity(n_total, n_total);
  const Eigen::MatrixXd remainder = identity - gain * h;
  Eigen::MatrixXd updated = remainder * p * remainder.transpose() + gain * r_cov * gain.transpose();
  Eigen::MatrixXd reset = Eigen::MatrixXd::Identity(n_total, n_total);
  reset.topLeftCorner<3, 3>() += 0.5 * skew(delta.head<3>());
  updated = reset * updated * reset.transpose();
  AugmentedState next{q_next, w_next, aug_next, 0.5 * (updated + updated.transpose())};
  return {std::move(next), residual, innovation, gain, std::move(delta)};
}

int sensor_bias_width(int code) {
  switch (code) {
  case SENSOR_GYROSCOPE:
    return 3;
  case SENSOR_MAGNETOMETER:
    return 3;
  case SENSOR_COARSE_SUN_SENSOR:
    return 1;
  case SENSOR_FINE_SUN_SENSOR:
  case SENSOR_FINE_EARTH_SENSOR:
    return 2;
  default:
    return 0;
  }
}
} // namespace

AugmentedAttitudeMEKF::AugmentedAttitudeMEKF(
    Eigen::Vector4d quaternion_in, Eigen::Vector3d rate_in, Eigen::MatrixXd covariance_in,
    Eigen::Matrix3d acceleration_psd_in, bool sensor_bias_psd_is_scalar_in,
    double sensor_bias_psd_scalar_in, Eigen::VectorXd sensor_bias_psd_vec_in,
    std::optional<Eigen::VectorXd> initial_sensor_bias_in, bool estimate_inertia_in,
    std::optional<Eigen::Matrix<double, 6, 1>> initial_inertia_in,
    Eigen::Matrix<double, 6, 1> inertia_psd_in, bool estimate_residual_dipole_in,
    std::optional<Eigen::Vector3d> initial_residual_dipole_in,
    Eigen::Vector3d residual_dipole_psd_in, bool estimate_external_torque_in,
    std::optional<Eigen::Vector3d> initial_external_torque_in,
    Eigen::Vector3d external_torque_psd_in, std::optional<Eigen::Matrix3d> inertia_in,
    std::set<std::string> record_in, const std::string &propagation,
    std::vector<std::string> disturbance_torques, std::optional<Eigen::VectorXd> control_noise)
    : AttitudeEstimator(std::move(quaternion_in), std::move(rate_in), std::move(covariance_in),
                        std::move(acceleration_psd_in), std::move(record_in), true,
                        PropagationOptions::make(propagation, inertia_in,
                                                 std::move(disturbance_torques),
                                                 std::move(control_noise))),
      sensor_bias_psd_is_scalar(sensor_bias_psd_is_scalar_in),
      sensor_bias_psd_scalar(sensor_bias_psd_scalar_in),
      sensor_bias_psd_vec(std::move(sensor_bias_psd_vec_in)),
      initial_sensor_bias(std::move(initial_sensor_bias_in)), estimate_inertia(estimate_inertia_in),
      estimate_residual_dipole(estimate_residual_dipole_in),
      estimate_external_torque(estimate_external_torque_in), inertia(std::move(inertia_in)) {
  if (options.propagation == Propagation::constant_rate &&
      (estimate_inertia || estimate_residual_dipole || estimate_external_torque))
    throw std::invalid_argument("physical parameter estimation requires dynamics");
  if (sensor_bias_psd_is_scalar) {
    if (!std::isfinite(sensor_bias_psd_scalar) || sensor_bias_psd_scalar < 0.0) {
      throw std::invalid_argument("sensor_bias_psd must be finite and nonnegative");
    }
  } else {
    if (!sensor_bias_psd_vec.allFinite() || (sensor_bias_psd_vec.array() < 0.0).any()) {
      throw std::invalid_argument("sensor_bias_psd must be finite and nonnegative");
    }
  }
  if (initial_sensor_bias.has_value() && !initial_sensor_bias->allFinite()) {
    throw std::invalid_argument("initial_sensor_bias must be finite");
  }

  if (estimate_inertia) {
    if (!initial_inertia_in.has_value() || !initial_inertia_in->allFinite()) {
      throw std::invalid_argument("initial_inertia is required and must be finite when "
                                  "estimate_inertia=True");
    }
    initial_inertia = *initial_inertia_in;
    if (!inertia_psd_in.allFinite() || (inertia_psd_in.array() < 0.0).any()) {
      throw std::invalid_argument("inertia_psd must be finite and nonnegative");
    }
    inertia_psd = inertia_psd_in;
  } else {
    initial_inertia.setZero();
    inertia_psd.setZero();
  }

  if (estimate_residual_dipole) {
    initial_residual_dipole = initial_residual_dipole_in.has_value() ? *initial_residual_dipole_in
                                                                     : Eigen::Vector3d::Zero();
    if (!initial_residual_dipole.allFinite()) {
      throw std::invalid_argument("initial_residual_dipole must be a finite 3-vector");
    }
    if (!residual_dipole_psd_in.allFinite() || (residual_dipole_psd_in.array() < 0.0).any()) {
      throw std::invalid_argument("residual_dipole_psd must be finite and nonnegative");
    }
    residual_dipole_psd = residual_dipole_psd_in;
  } else {
    initial_residual_dipole.setZero();
    residual_dipole_psd.setZero();
  }

  if (estimate_external_torque) {
    initial_external_torque = initial_external_torque_in.has_value() ? *initial_external_torque_in
                                                                     : Eigen::Vector3d::Zero();
    if (!initial_external_torque.allFinite()) {
      throw std::invalid_argument("initial_external_torque must be a finite 3-vector");
    }
    if (!external_torque_psd_in.allFinite() || (external_torque_psd_in.array() < 0.0).any()) {
      throw std::invalid_argument("external_torque_psd must be finite and nonnegative");
    }
    external_torque_psd = external_torque_psd_in;
  } else {
    initial_external_torque.setZero();
    external_torque_psd.setZero();
  }

  if (inertia.has_value()) {
    if (!inertia->allFinite() || !inertia->isApprox(inertia->transpose(), 1e-8)) {
      throw std::invalid_argument("inertia must be a finite symmetric 3x3 matrix");
    }
  }

  const Eigen::Index min_aug = (estimate_inertia ? 6 : 0) + (estimate_residual_dipole ? 3 : 0) +
                               (estimate_external_torque ? 3 : 0);
  if (covariance.rows() < 6 + min_aug) {
    throw std::invalid_argument(
        "covariance is smaller than required for configured augmented blocks");
  }
}

AugmentedConfig AugmentedAttitudeMEKF::build_augmented_config(
    const std::vector<Sensor> &sensors, std::optional<Eigen::Matrix3d> satellite_inertia) const {
  AugmentedConfig cfg;
  const Eigen::Index n_sensors = static_cast<Eigen::Index>(sensors.size());
  cfg.sensor_bias_map = Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 2>::Constant(n_sensors, 2, -1);
  Eigen::Index n_bias = 0;
  for (Eigen::Index i = 0; i < n_sensors; ++i) {
    if (sensors[static_cast<std::size_t>(i)].estimate_bias) {
      if (sensors[static_cast<std::size_t>(i)].code == SENSOR_AUTONOMOUS_STAR_TRACKER) {
        throw std::invalid_argument(
            "AutonomousStarTracker has no bias states; set estimate_bias=False");
      }
      const int w = sensor_bias_width(sensors[static_cast<std::size_t>(i)].code);
      if (w > 0) {
        cfg.sensor_bias_map(i, 0) = n_bias;
        cfg.sensor_bias_map(i, 1) = w;
        n_bias += w;
      }
    }
  }

  Eigen::VectorXd bias0 = Eigen::VectorXd::Zero(n_bias);
  if (initial_sensor_bias.has_value()) {
    if (initial_sensor_bias->size() != n_bias || !initial_sensor_bias->allFinite()) {
      throw std::invalid_argument(
          "initial_sensor_bias size does not match number of estimated bias "
          "components");
    }
    bias0 = *initial_sensor_bias;
  }

  Eigen::VectorXd bias_psd = Eigen::VectorXd::Zero(n_bias);
  if (n_bias > 0) {
    if (sensor_bias_psd_is_scalar) {
      bias_psd.setConstant(sensor_bias_psd_scalar);
    } else {
      if (sensor_bias_psd_vec.size() != n_bias) {
        throw std::invalid_argument("sensor_bias_psd size does not match number of estimated bias "
                                    "components");
      }
      bias_psd = sensor_bias_psd_vec;
    }
  }

  const Eigen::Index idx_inertia = n_bias;
  const Eigen::Index n_inertia = estimate_inertia ? 6 : 0;
  const Eigen::Index idx_dipole = idx_inertia + n_inertia;
  const Eigen::Index n_dipole = estimate_residual_dipole ? 3 : 0;
  const Eigen::Index idx_torque = idx_dipole + n_dipole;
  const Eigen::Index n_torque = estimate_external_torque ? 3 : 0;
  const Eigen::Index n_aug = n_bias + n_inertia + n_dipole + n_torque;

  const Eigen::Index expected_dim = 6 + n_aug;
  if (covariance.rows() != expected_dim || covariance.cols() != expected_dim) {
    throw std::invalid_argument(
        "covariance dimension does not match 6 physical + augmented states");
  }

  cfg.aug_state = Eigen::VectorXd::Zero(n_aug);
  cfg.aug_psd = Eigen::VectorXd::Zero(n_aug);
  if (n_bias > 0) {
    cfg.aug_state.head(n_bias) = bias0;
    cfg.aug_psd.head(n_bias) = bias_psd;
  }
  if (n_inertia > 0) {
    cfg.aug_state.segment<6>(idx_inertia) = initial_inertia;
    cfg.aug_psd.segment<6>(idx_inertia) = inertia_psd;
  }
  if (n_dipole > 0) {
    cfg.aug_state.segment<3>(idx_dipole) = initial_residual_dipole;
    cfg.aug_psd.segment<3>(idx_dipole) = residual_dipole_psd;
  }
  if (n_torque > 0) {
    cfg.aug_state.segment<3>(idx_torque) = initial_external_torque;
    cfg.aug_psd.segment<3>(idx_torque) = external_torque_psd;
  }

  cfg.aug_meta.n_bias = n_bias;
  cfg.aug_meta.estimate_inertia = estimate_inertia;
  cfg.aug_meta.idx_inertia = idx_inertia;
  cfg.aug_meta.estimate_residual_dipole = estimate_residual_dipole;
  cfg.aug_meta.idx_dipole = idx_dipole;
  cfg.aug_meta.estimate_external_torque = estimate_external_torque;
  cfg.aug_meta.idx_torque = idx_torque;
  cfg.aug_meta.n_aug = n_aug;

  if (inertia.has_value()) {
    cfg.nominal_inertia = *inertia;
  } else if (satellite_inertia.has_value()) {
    cfg.nominal_inertia = *satellite_inertia;
  } else {
    cfg.nominal_inertia = Eigen::Matrix3d::Identity();
  }

  return cfg;
}

StandaloneTransition rk4_transition_state(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                          const Eigen::VectorXd &aug_state,
                                          const AugmentedLayout &aug_meta,
                                          const Eigen::Matrix3d &nominal_inertia,
                                          const Eigen::Vector3d &applied_torque,
                                          const Eigen::Vector3d &wheel_momentum,
                                          const Eigen::Vector3d &mag_field_i, double dt) {
  const Eigen::Index n = 6 + aug_state.size();
  Eigen::MatrixXd tq = Eigen::MatrixXd::Zero(4, n), tw = Eigen::MatrixXd::Zero(3, n);
  tq.leftCols<3>() = quaternion_error_basis(q);
  tw.middleCols<3>(3).setIdentity();
  const InertiaSolve inertia(aug_state, aug_meta, nominal_inertia);
  auto stage = [&](const Eigen::Vector4d &qs, const Eigen::Vector3d &ws, const Eigen::MatrixXd &a,
                   const Eigen::MatrixXd &b) {
    return standalone_stage(qs, ws, a, b, aug_state, aug_meta, inertia, applied_torque,
                            wheel_momentum, mag_field_i);
  };
  const StageDerivative s1 = stage(q, w, tq, tw);
  const Eigen::Vector4d v2 = q + 0.5 * dt * s1.k_q;
  const Eigen::Vector4d q2 = normalize_q(v2);
  const Eigen::Vector3d w2 = w + 0.5 * dt * s1.k_w;
  const StageDerivative s2 =
      stage(q2, w2, normalization_jacobian(v2) * (tq + 0.5 * dt * s1.d_q), tw + 0.5 * dt * s1.d_w);
  const Eigen::Vector4d v3 = q + 0.5 * dt * s2.k_q;
  const Eigen::Vector4d q3 = normalize_q(v3);
  const Eigen::Vector3d w3 = w + 0.5 * dt * s2.k_w;
  const StageDerivative s3 =
      stage(q3, w3, normalization_jacobian(v3) * (tq + 0.5 * dt * s2.d_q), tw + 0.5 * dt * s2.d_w);
  const Eigen::Vector4d v4 = q + dt * s3.k_q;
  const Eigen::Vector4d q4 = normalize_q(v4);
  const Eigen::Vector3d w4 = w + dt * s3.k_w;
  const StageDerivative s4 =
      stage(q4, w4, normalization_jacobian(v4) * (tq + dt * s3.d_q), tw + dt * s3.d_w);
  const Eigen::Vector4d v_next = q + (dt / 6.0) * (s1.k_q + 2.0 * s2.k_q + 2.0 * s3.k_q + s4.k_q);
  const Eigen::Vector4d q_next = normalize_q(v_next);
  const Eigen::MatrixXd sq = normalization_jacobian(v_next) *
                             (tq + (dt / 6.0) * (s1.d_q + 2.0 * s2.d_q + 2.0 * s3.d_q + s4.d_q));
  StandaloneTransition result{q_next,
                              w + (dt / 6.0) * (s1.k_w + 2.0 * s2.k_w + 2.0 * s3.k_w + s4.k_w),
                              Eigen::MatrixXd(6, n)};
  result.phi.topRows<3>() = (4.0 * quaternion_error_basis(q_next).transpose()) * sq;
  result.phi.bottomRows<3>() = tw + (dt / 6.0) * (s1.d_w + 2.0 * s2.d_w + 2.0 * s3.d_w + s4.d_w);
  return result;
}

AugmentedState AugmentedAttitudeMEKF::predict_augmented(
    const Eigen::Vector4d &q, const Eigen::Vector3d &w, const Eigen::VectorXd &aug_state,
    const Eigen::MatrixXd &p, const Eigen::Matrix3d &acceleration_psd,
    const Eigen::VectorXd &aug_psd, const AugmentedLayout &aug_meta,
    const Eigen::Matrix3d &nominal_inertia, const Eigen::Vector3d &applied_torque,
    const Eigen::Vector3d &wheel_momentum, const Eigen::Vector3d &mag_field_i, double dt,
    AugmentedProcess *process) {
  require_nonzero_quaternion(q);
  detail::validate_augmented_predict_inputs(q, w, aug_state, p, acceleration_psd, aug_psd, aug_meta,
                                            nominal_inertia, applied_torque, wheel_momentum, dt);
  const Eigen::Index n_total = p.rows();
  const Eigen::Index n_aug = aug_state.size();
  if (dt == 0.0) {
    return {vec(quat(q)), w, aug_state, 0.5 * (p + p.transpose())};
  }

  const bool dynamic_mode = (aug_meta.estimate_inertia == 1) ||
                            (aug_meta.estimate_residual_dipole == 1) ||
                            (aug_meta.estimate_external_torque == 1);

  // The simulation passes its process model: the mean and transition of
  // AugmentedProcess, as Python augmented_process.predict_mekf and Rust
  // AugmentedProcess::predict_mekf. Without one this is the standalone
  // prediction, as Python and Rust predict_augmented.
  if (process) {
    const auto linear = process->linearise(q, w, aug_state, acceleration_psd, aug_psd, dt);
    const Eigen::MatrixXd next =
        linear.transition * p * linear.transition.transpose() + linear.noise;
    return {linear.quaternion, linear.rate, aug_state, 0.5 * (next + next.transpose())};
  }

  Eigen::Vector4d q_next;
  Eigen::Vector3d w_next;
  Eigen::MatrixXd phi = Eigen::MatrixXd::Identity(n_total, n_total);

  if (!dynamic_mode) {
    // q maps inertial to body, so a body rate w turns it by -w * dt.
    const Eigen::Vector3d rotation = -w * dt;
    const Q increment = expmap(rotation);
    q_next = vec(increment * quat(q));
    w_next = w;
    phi.topLeftCorner<3, 3>() = increment.toRotationMatrix();
    phi.block<3, 3>(0, 3) = -so3_left_jacobian(rotation) * dt;
  } else {
    const StandaloneTransition transition =
        rk4_transition_state(q, w, aug_state, aug_meta, nominal_inertia, applied_torque,
                             wheel_momentum, mag_field_i, dt);
    q_next = transition.quaternion;
    w_next = transition.rate;
    phi.topRows(6) = transition.phi;
  }

  Eigen::MatrixXd noise = Eigen::MatrixXd::Zero(n_total, n_total);
  noise.topLeftCorner<3, 3>() = acceleration_psd * (dt * dt * dt / 3.0);
  noise.block<3, 3>(0, 3) = -acceleration_psd * (dt * dt / 2.0);
  noise.block<3, 3>(3, 0) = noise.block<3, 3>(0, 3);
  noise.block<3, 3>(3, 3) = acceleration_psd * dt;
  for (Eigen::Index j = 0; j < n_aug; ++j) {
    noise(6 + j, 6 + j) = aug_psd[j] * dt;
  }

  const Eigen::MatrixXd p_next = phi * p * phi.transpose() + noise;
  return {q_next, w_next, aug_state, 0.5 * (p_next + p_next.transpose())};
}

AugmentedState
AugmentedAttitudeMEKF::correct_augmented(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                         const Eigen::VectorXd &aug_state, const Eigen::MatrixXd &p,
                                         const Eigen::VectorXd &residual, const Eigen::MatrixXd &h,
                                         const Eigen::MatrixXd &r_cov) {
  require_nonzero_quaternion(q);
  return correct_augmented_detail(q, w, aug_state, p, residual, h, r_cov).state;
}

namespace {
// Use the full augmented Jacobian for the post-fit residual. The projected
// solve still reports a fixed-bias magnetometer in sensor coordinates.
AugmentedState correct_sensor(const AugmentedState &prior, const Eigen::VectorXd &r,
                              const Eigen::MatrixXd &h, const Eigen::MatrixXd &noise,
                              const detail::AugmentedDiagnostics *log,
                              const MagneticProjection *projection = nullptr) {
  auto correction = projection
                        ? correct_augmented_detail(prior.quaternion, prior.rate, prior.aug_state,
                                                   prior.covariance, projection->project(r),
                                                   projection->basis * h, projection->noise)
                        : correct_augmented_detail(prior.quaternion, prior.rate, prior.aug_state,
                                                   prior.covariance, r, h, noise);
  if (log) {
    Eigen::VectorXd post;
    if (log->residual)
      post = r - h * correction.delta;
    double nis = std::numeric_limits<double>::quiet_NaN();
    if (log->nis && (!projection || projection->variance > 0.0)) {
      nis = innovation_nis(correction.innovation_covariance, correction.innovation);
      if (projection) {
        double radial = 0.0;
        for (int j = 0; j < 3; ++j)
          radial += projection->u[j] * r[j];
        nis += radial * radial / projection->variance;
      }
    }
    if (projection) {
      if (log->gain)
        correction.gain = (correction.gain * projection->transform).eval();
      if (log->covariance)
        correction.innovation_covariance = h * prior.covariance * h.transpose() + noise;
    }
    log->store(r, correction.innovation_covariance, correction.gain, post, nis);
  }
  return std::move(correction.state);
}

AugmentedState
step_impl(const Eigen::Vector4d &q_in, const Eigen::Vector3d &w_in, const Eigen::VectorXd &aug_in,
          const Eigen::MatrixXd &p_in, const Eigen::Matrix3d &acceleration_psd,
          const Eigen::VectorXd &aug_psd, const AugmentedLayout &aug_meta,
          const Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 2> &sensor_bias_map,
          const Eigen::Matrix3d &nominal_inertia, const Eigen::Vector3d &applied_torque,
          const Eigen::Vector3d &wheel_momentum, double dt, const Eigen::VectorXd &readings,
          const std::vector<Sensor> &sensors, const Eigen::Vector3d *mag_field_i_override,
          const detail::AugmentedDiagnostics *log) {
  detail::validate_sensor_bias_map(sensor_bias_map, sensors, aug_in.size());
  Eigen::Vector3d mag_field_i = Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
  if (mag_field_i_override != nullptr) {
    mag_field_i = *mag_field_i_override;
  } else {
    for (const auto &s : sensors) {
      if (s.code == SENSOR_MAGNETOMETER) {
        mag_field_i = s.reference;
        break;
      }
    }
  }

  AugmentedState st = AugmentedAttitudeMEKF::predict_augmented(
      q_in, w_in, aug_in, p_in, acceleration_psd, aug_psd, aug_meta, nominal_inertia,
      applied_torque, wheel_momentum, mag_field_i, dt);

  const Eigen::Index n_total = st.covariance.rows();
  const Eigen::Index n_sensors = static_cast<Eigen::Index>(sensors.size());

  // 1. Direction sensors (magnetometer, sun sensors, earth sensor)
  for (Eigen::Index i = 0; i < n_sensors; ++i) {
    const Sensor &sensor = sensors[static_cast<std::size_t>(i)];
    const int kind = sensor.code;
    if (!sensor.enabled || (kind != SENSOR_MAGNETOMETER && kind != SENSOR_COARSE_SUN_SENSOR &&
                            kind != SENSOR_FINE_SUN_SENSOR && kind != SENSOR_FINE_EARTH_SENSOR)) {
      continue;
    }
    const int width = sensor_width(kind);
    if (sensor.offset < 0 || sensor.offset + width > readings.size()) {
      throw std::invalid_argument("sensor reading offset is out of range");
    }
    const Eigen::VectorXd observed = readings.segment(sensor.offset, width);
    if (!observed.allFinite()) {
      continue;
    }

    const Eigen::Index b_off = i < sensor_bias_map.rows() ? sensor_bias_map(i, 0) : -1;
    const bool use_override = b_off >= 0;
    const Eigen::VectorXd b_est = use_override ? Eigen::VectorXd(st.aug_state.segment(b_off, width))
                                               : Eigen::VectorXd::Zero(width);

    const bool saturated = saturated_vector(sensor, observed);
    const bool latent = latent_field(sensor);
    const Eigen::VectorXd expected =
        direction_prediction_aug(sensor, st.quaternion, b_est, use_override, !latent);
    if (!expected.allFinite()) {
      report_skipped(sensor, "augmented MEKF measurement", "non-finite direction prediction");
      continue;
    }

    Eigen::MatrixXd h = Eigen::MatrixXd::Zero(width, n_total);
    h.leftCols(3) = direction_attitude_jacobian(sensor, st.quaternion, expected, !latent, false);
    if (use_override) {
      const Eigen::VectorXd columns =
          latent ? Eigen::VectorXd::Ones(3) : direction_bias_jacobian(sensor, expected);
      for (int j = 0; j < width; ++j) {
        h(j, 6 + b_off + j) = columns[j];
      }
    }
    if (!h.allFinite()) {
      continue;
    }

    Eigen::MatrixXd r_cov = sensor.noise_cholesky.topLeftCorner(width, width) *
                            sensor.noise_cholesky.topLeftCorner(width, width).transpose();
    if (kind == SENSOR_COARSE_SUN_SENSOR) {
      r_cov(0, 0) = sensor.noise_std * sensor.noise_std;
    }
    Eigen::VectorXd residual = observed - expected;
    if (kind == SENSOR_FINE_SUN_SENSOR || kind == SENSOR_FINE_EARTH_SENSOR) {
      for (int k = 0; k < width; ++k) {
        residual[k] = std::remainder(residual[k], 2.0 * 3.14159265358979323846);
      }
    }
    // A fitted bias makes the radial observation informative about the state.
    const auto projection =
        use_override ? std::nullopt : magnetic_projection(sensor, expected, observed);
    try {
      SaturationAdjustment adjustment;
      if (saturated) {
        adjustment = condition_linear(sensor, observed, st.covariance, h, residual, r_cov);
        if (!adjustment.any())
          continue;
      }
      st = correct_sensor(st, residual, h, r_cov, log,
                          projection ? &*projection : nullptr);
      if (log && saturated)
        adjustment.mask(log->row, log->innovation, log->covariance, log->residual);
    } catch (const EstimatorFailure &) {
      throw;
    } catch (const std::invalid_argument &e) {
      report_skipped(sensor, "augmented MEKF measurement", e.what());
    }
  }

  // 2. Gyroscope and AutonomousStarTracker
  for (Eigen::Index i = 0; i < n_sensors; ++i) {
    const Sensor &sensor = sensors[static_cast<std::size_t>(i)];
    if (!sensor.enabled) {
      continue;
    }
    const int kind = sensor.code;
    if (kind != SENSOR_GYROSCOPE && kind != SENSOR_AUTONOMOUS_STAR_TRACKER) {
      continue;
    }
    const int width = sensor_width(kind);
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

    const Q mounting_q = (quat(sensor.misalignment) * quat(sensor.orientation)).normalized();
    const Eigen::Matrix3d mount = mounting_q.toRotationMatrix();
    Eigen::Matrix3d noise = sensor.noise_cholesky * sensor.noise_cholesky.transpose();
    Eigen::MatrixXd h = Eigen::MatrixXd::Zero(3, n_total);
    Eigen::Vector3d residual;
    if (kind == SENSOR_GYROSCOPE) {
      h.block<3, 3>(0, 3) = mount;
      const Eigen::Index b_off = i < sensor_bias_map.rows() ? sensor_bias_map(i, 0) : -1;
      Eigen::Vector3d b_est;
      if (b_off >= 0) {
        b_est = st.aug_state.segment<3>(b_off);
        h.block<3, 3>(0, 6 + b_off) = Eigen::Matrix3d::Identity();
      } else {
        b_est = sensor.bias;
      }
      residual = value.head<3>() - (mount * st.rate + b_est);
    } else {
      residual = AttitudeMEKF::tracker_residual(st.quaternion, value.head<4>(), vec(mounting_q));
      h.block<3, 3>(0, 0) = AttitudeMEKF::tracker_jacobian(residual, vec(mounting_q));
    }

    try {
      SaturationAdjustment adjustment;
      if (saturated_vector(sensor, value)) {
        adjustment = condition_linear(sensor, value, st.covariance, h, residual, noise);
        if (!adjustment.any())
          continue;
      }
      st = correct_sensor(st, residual, h, noise, log);
      if (log)
        adjustment.mask(log->row, log->innovation, log->covariance, log->residual);
      detail::clamp_inertia_augmented(st.aug_state, aug_meta);
    } catch (const EstimatorFailure &) {
      throw;
    } catch (const std::invalid_argument &e) {
      report_skipped(sensor, "augmented MEKF measurement", e.what());
    }
  }

  return st;
}

} // namespace

AugmentedState AugmentedAttitudeMEKF::step_augmented(
    const Eigen::Vector4d &q_in, const Eigen::Vector3d &w_in, const Eigen::VectorXd &aug_in,
    const Eigen::MatrixXd &p_in, const Eigen::Matrix3d &acceleration_psd,
    const Eigen::VectorXd &aug_psd, const AugmentedLayout &aug_meta,
    const Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 2> &sensor_bias_map,
    const Eigen::Matrix3d &nominal_inertia, const Eigen::Vector3d &applied_torque,
    const Eigen::Vector3d &wheel_momentum, double dt, const Eigen::VectorXd &readings,
    const std::vector<Sensor> &sensors, const Eigen::Vector3d *mag_field_i_override) {
  require_nonzero_quaternion(q_in);
  return step_impl(q_in, w_in, aug_in, p_in, acceleration_psd, aug_psd, aug_meta, sensor_bias_map,
                   nominal_inertia, applied_torque, wheel_momentum, dt, readings, sensors,
                   mag_field_i_override, nullptr);
}

std::map<std::string, Eigen::MatrixXd>
AugmentedAttitudeMEKF::allocate_samples(Eigen::Index rows, const std::set<std::string> &fields,
                                        Eigen::Index n_bias, Eigen::Index cov_size) {
  const std::map<std::string, Eigen::Index> widths{{"estimated_attitude", 4},
                                                   {"estimated_rate", 3},
                                                   {"estimated_covariance", cov_size},
                                                   {"estimated_attitude_covariance", 9},
                                                   {"estimated_rate_covariance", 9},
                                                   {"estimated_sensor_biases", n_bias},
                                                   {"estimated_inertia", 6},
                                                   {"estimated_residual_dipole", 3},
                                                   {"estimated_external_torque", 3},
                                                   {"measurement_innovation", 3},
                                                   {"measurement_innovation_covariance", 9},
                                                   {"normalized_innovation_squared", 1},
                                                   {"normalized_estimation_error_squared", 1},
                                                   {"measurement_residual", 3},
                                                   {"kalman_gain", 18}};
  std::map<std::string, Eigen::MatrixXd> output;
  for (const auto &name : fields) {
    auto it = widths.find(name);
    if (it == widths.end()) {
      throw std::invalid_argument("unknown estimator diagnostic field: " + name);
    }
    output[name] =
        Eigen::MatrixXd::Constant(rows, it->second, std::numeric_limits<double>::quiet_NaN());
  }
  return output;
}

void AugmentedAttitudeMEKF::update_sample(
    AugmentedState &current, const Eigen::Matrix3d &acceleration_psd, const AugmentedConfig &config,
    const Eigen::Vector3d &applied_torque, const Eigen::Vector3d &wheel_momentum,
    const Eigen::Vector3d &mag_field_i, double dt, const Eigen::VectorXd &truth,
    const Eigen::VectorXd &readings, const std::vector<Sensor> &sensors,
    std::map<std::string, Eigen::MatrixXd> &output, Eigen::Index row) {
  const detail::AugmentedDiagnostics log(output, row);
  current = step_impl(current.quaternion, current.rate, current.aug_state, current.covariance,
                      acceleration_psd, config.aug_psd, config.aug_meta, config.sensor_bias_map,
                      config.nominal_inertia, applied_torque, wheel_momentum, dt, readings, sensors,
                      &mag_field_i, log.requested() ? &log : nullptr);

  auto store = [&](const std::string &name, const auto &value) {
    auto found = output.find(name);
    if (found == output.end()) {
      return;
    }
    Eigen::Index index = 0;
    for (Eigen::Index i = 0; i < value.rows(); ++i) {
      for (Eigen::Index j = 0; j < value.cols(); ++j) {
        if (index < found->second.cols()) {
          found->second(row, index++) = value(i, j);
        }
      }
    }
  };
  auto scalar = [&](const std::string &name, double value) {
    auto found = output.find(name);
    if (found != output.end()) {
      found->second(row, 0) = value;
    }
  };

  store("estimated_attitude", current.quaternion);
  store("estimated_rate", current.rate);
  store("estimated_covariance", current.covariance);
  store("estimated_attitude_covariance", current.covariance.topLeftCorner<3, 3>());
  store("estimated_rate_covariance", current.covariance.block<3, 3>(3, 3));

  const Eigen::Index n_bias = config.aug_meta.n_bias;
  if (n_bias > 0) {
    store("estimated_sensor_biases", current.aug_state.head(n_bias));
  }
  if (config.aug_meta.estimate_inertia == 1) {
    store("estimated_inertia", current.aug_state.segment<6>(config.aug_meta.idx_inertia));
  }
  if (config.aug_meta.estimate_residual_dipole == 1) {
    store("estimated_residual_dipole", current.aug_state.segment<3>(config.aug_meta.idx_dipole));
  }
  if (config.aug_meta.estimate_external_torque == 1) {
    store("estimated_external_torque", current.aug_state.segment<3>(config.aug_meta.idx_torque));
  }

  if (output.count("normalized_estimation_error_squared")) {
    Vector6 error;
    error.head<3>() = logmap(quat(truth.head<4>()) * quat(current.quaternion).conjugate());
    error.tail<3>() = truth.segment<3>(4) - current.rate;
    const Matrix6 p6 = current.covariance.topLeftCorner<6, 6>();
    const double score = attitude_nees(p6, error);
    scalar("normalized_estimation_error_squared", score);
  }
}

std::map<std::string, Eigen::MatrixXd> AugmentedAttitudeMEKF::sample_augmented_mekf(
    const AugmentedAttitudeMEKF &estimator, const Eigen::VectorXd &times,
    const Eigen::MatrixXd &truth, const Eigen::MatrixXd &readings,
    const std::vector<Sensor> &sensors, double interval, const std::set<std::string> &fields,
    std::optional<Eigen::Matrix3d> satellite_inertia, const Eigen::MatrixXd &applied_torques,
    const Eigen::MatrixXd &wheel_momenta, const Eigen::MatrixXd &mag_fields_i) {
  if (!std::isfinite(interval) || interval <= 0.0 || truth.rows() != times.size() ||
      truth.cols() < 7 || readings.rows() != times.size()) {
    throw std::invalid_argument("invalid estimator sample trajectory or interval");
  }
  const AugmentedConfig config = estimator.build_augmented_config(sensors, satellite_inertia);
  const State base_state = estimator.prepare();
  auto output =
      allocate_samples(times.size(), fields, config.aug_meta.n_bias, base_state.covariance.size());
  AugmentedState current{base_state.quaternion, base_state.rate, config.aug_state,
                         base_state.covariance};
  double previous = 0.0;
  std::vector<Sensor> local_sensors = sensors;
  for (Eigen::Index row = 0; row < times.size(); ++row) {
    const double time = times[row];
    if (!std::isfinite(time) || time < 0.0 || (row && time < times[row - 1])) {
      throw std::invalid_argument("estimator times must be finite, nonnegative and ordered");
    }
    if (!omni::propagation::on_grid(time, interval)) {
      continue;
    }
    const Eigen::Vector3d torque =
        (applied_torques.rows() == times.size() && applied_torques.cols() == 3)
            ? Eigen::Vector3d(applied_torques.row(row).transpose())
            : Eigen::Vector3d::Zero();
    const Eigen::Vector3d momentum =
        (wheel_momenta.rows() == times.size() && wheel_momenta.cols() == 3)
            ? Eigen::Vector3d(wheel_momenta.row(row).transpose())
            : Eigen::Vector3d::Zero();
    Eigen::Vector3d mag = Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
    if (mag_fields_i.rows() == times.size() && mag_fields_i.cols() == 3) {
      mag = mag_fields_i.row(row).transpose();
      for (auto &s : local_sensors) {
        if (s.code == SENSOR_MAGNETOMETER) {
          s.reference = mag;
        }
      }
    } else {
      for (const auto &s : local_sensors) {
        if (s.code == SENSOR_MAGNETOMETER) {
          mag = s.reference;
          break;
        }
      }
    }
    update_sample(current, estimator.acceleration_psd, config, torque, momentum, mag,
                  time - previous, truth.row(row).transpose(), readings.row(row).transpose(),
                  local_sensors, output, row);
    previous = time;
  }
  return output;
}

} // namespace omni::hardware::estimator
