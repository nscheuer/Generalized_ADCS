#pragma once

#include "augmented_attitude_mekf.hpp"
#include "../../../../helpers/math/rotations/attitude_math.hpp"
#include "direction_correction.hpp"
#include "filter_limits.hpp"
#include "innovation.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <Eigen/QR>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "correlation.hpp"

namespace omni::hardware::estimator::detail {

using Q = Eigen::Quaterniond;
using omni::math::expmap;
using omni::math::logmap;
using omni::math::quat;
using omni::math::so3_left_jacobian;
using omni::math::vec;

inline constexpr double kPi = 3.14159265358979323846;

inline double wrap_angle(double value) {
  constexpr double two_pi = 2.0 * kPi;
  return value - two_pi * std::floor((value + kPi) / two_pi);
}

inline Eigen::Vector4d normalize_q(const Eigen::Vector4d &q) {
  const double n = q.norm();
  if (n == 0.0 || !std::isfinite(n)) {
    throw EstimatorFailure("quaternion must have nonzero finite norm");
  }
  return q / n;
}

/// kappa of an augmented filter: the given value, or 3 - n (sigma points at
/// sqrt(3) standard deviations for every state dimension n) when none is given.
inline double resolve_kappa(const std::optional<double> &kappa,
                            Eigen::Index dim) {
  return kappa.has_value() ? *kappa : 3.0 - static_cast<double>(dim);
}

inline void validate_aug_ukf_params(double alpha, double beta, double kappa,
                                    Eigen::Index dim) {
  if (!std::isfinite(alpha) || alpha <= 0.0) {
    throw std::invalid_argument("alpha must be finite and positive");
  }
  if (!std::isfinite(beta)) {
    throw std::invalid_argument("beta must be finite");
  }
  if (!std::isfinite(kappa)) {
    throw std::invalid_argument("kappa must be finite");
  }
  if (alpha * alpha * (static_cast<double>(dim) + kappa) <= 0.0) {
    throw std::invalid_argument("alpha and kappa must give a positive UKF scale");
  }
}

inline void ukf_weights_dyn(double alpha, double beta, double kappa,
                            Eigen::Index dim, double &gamma,
                            Eigen::VectorXd &w_m, Eigen::VectorXd &w_c) {
  validate_aug_ukf_params(alpha, beta, kappa, dim);
  const double d = static_cast<double>(dim);
  const double scale = alpha * alpha * (d + kappa);
  const double lam = scale - d;
  gamma = std::sqrt(scale);
  const Eigen::Index count = 2 * dim + 1;
  w_m = Eigen::VectorXd::Constant(count, 0.5 / scale);
  w_c = Eigen::VectorXd::Constant(count, 0.5 / scale);
  w_m[0] = lam / scale;
  w_c[0] = lam / scale + (1.0 - alpha * alpha + beta);
}

inline Eigen::MatrixXd cholesky_psd_dyn(const Eigen::MatrixXd &p) {
  const Eigen::Index n = p.rows();
  if (n == 1) {
    Eigen::MatrixXd out(1, 1);
    out(0, 0) = p(0, 0) > 0.0 ? std::sqrt(p(0, 0)) : 0.0;
    return out;
  }
  const Eigen::MatrixXd p_sym = 0.5 * (p + p.transpose());
  if (!p_sym.allFinite()) {
    throw EstimatorFailure("UKF covariance must be finite");
  }
  Eigen::VectorXd d = Eigen::VectorXd::Zero(n);
  bool has_positive = false;
  for (Eigen::Index i = 0; i < n; ++i) {
    if (p_sym(i, i) > 0.0) {
      d[i] = std::sqrt(p_sym(i, i));
      has_positive = true;
    }
  }
  if (!has_positive) {
    return Eigen::MatrixXd::Zero(n, n);
  }
  Eigen::MatrixXd c_mat = Eigen::MatrixXd::Identity(n, n);
  for (Eigen::Index i = 0; i < n; ++i) {
    if (d[i] > 0.0) {
      for (Eigen::Index j = i + 1; j < n; ++j) {
        if (d[j] > 0.0) {
          const double val = p_sym(i, j) / (d[i] * d[j]);
          if (!std::isfinite(val))
            throw EstimatorFailure("UKF correlation must be finite");
          c_mat(i, j) = val;
          c_mat(j, i) = val;
        }
      }
    }
  }
  if (correlation_is_well_conditioned(c_mat)) {
    Eigen::LLT<Eigen::MatrixXd> direct(c_mat);
    if (direct.info() == Eigen::Success) {
      const Eigen::MatrixXd lower = direct.matrixL();
      return d.asDiagonal() * lower;
    }
  }
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(c_mat);
  if (es.info() == Eigen::Success && es.eigenvalues()[0] > 1.0e-12) {
    Eigen::LLT<Eigen::MatrixXd> llt(c_mat);
    if (llt.info() == Eigen::Success) {
      const Eigen::MatrixXd l_c = llt.matrixL();
      return d.asDiagonal() * l_c;
    }
  }
  if (es.info() != Eigen::Success) {
    throw EstimatorFailure("UKF covariance eigensolver failed before repair");
  }
  const Eigen::VectorXd vals = es.eigenvalues().cwiseMax(0.0);
  const Eigen::MatrixXd rec =
      es.eigenvectors() * vals.asDiagonal() * es.eigenvectors().transpose() +
      1.0e-12 * Eigen::MatrixXd::Identity(n, n);
  const Eigen::MatrixXd rec_sym = 0.5 * (rec + rec.transpose());
  Eigen::LLT<Eigen::MatrixXd> llt(rec_sym);
  if (llt.info() != Eigen::Success) {
    throw EstimatorFailure("UKF Cholesky failed after covariance repair");
  }
  const Eigen::MatrixXd l_c = llt.matrixL();
  return d.asDiagonal() * l_c;
}

inline Q quaternion_mean_dyn(const std::vector<Q> &quaternions,
                             const Eigen::VectorXd &weights) {
  const std::size_t count = quaternions.size();
  std::vector<Q> normalized(count);
  for (std::size_t i = 0; i < count; ++i) {
    normalized[i] = quaternions[i].normalized();
  }
  Q mean = normalized[0];
  constexpr double eps = std::numeric_limits<double>::epsilon();
  for (int iter = 0; iter < 32; ++iter) {
    const Q mean_conj = mean.conjugate();
    double scale = 0.0;
    Eigen::Vector3d residual = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < count; ++i) {
      const Eigen::Vector3d dev = logmap(normalized[i] * mean_conj);
      const double w_i = weights[static_cast<Eigen::Index>(i)];
      scale += std::abs(w_i) * dev.norm();
      residual += w_i * dev;
    }
    const double residual_norm = residual.norm();
    const double tolerance = 1.0e-12 + 64.0 * eps * scale;
    if (residual_norm <= tolerance) {
      return mean;
    }
    const Eigen::Vector3d step =
        residual * std::min(1.0, (0.5 * kPi) / std::max(residual_norm, 1.0e-15));
    bool improved = false;
    double step_alpha = 1.0;
    for (int ls = 0; ls < 16; ++ls) {
      const Q candidate = (expmap(step_alpha * step) * mean).normalized();
      const Q cand_conj = candidate.conjugate();
      Eigen::Vector3d cand_residual = Eigen::Vector3d::Zero();
      for (std::size_t i = 0; i < count; ++i) {
        const double w_i = weights[static_cast<Eigen::Index>(i)];
        cand_residual += w_i * logmap(normalized[i] * cand_conj);
      }
      if (cand_residual.norm() < residual_norm) {
        mean = candidate;
        improved = true;
        break;
      }
      step_alpha *= 0.5;
    }
    if (!improved) {
      break;
    }
  }
  return mean;
}

inline Eigen::Matrix3d build_inertia(const Eigen::Matrix<double, 6, 1> &j6) {
  Eigen::Matrix3d j;
  j << j6[0], j6[3], j6[4], j6[3], j6[1], j6[5], j6[4], j6[5], j6[2];
  return j;
}

inline Eigen::Vector4d quaternion_derivative(const Eigen::Vector4d &q,
                                             const Eigen::Vector3d &w) {
  return 0.5 * Eigen::Vector4d(
                   q[1] * w[0] + q[2] * w[1] + q[3] * w[2],
                   -(q[0] * w[0] + w[1] * q[3] - w[2] * q[2]),
                   -(q[0] * w[1] + w[2] * q[1] - w[0] * q[3]),
                   -(q[0] * w[2] + w[0] * q[2] - w[1] * q[1]));
}

inline Eigen::Vector3d
omega_dot_aug(const Eigen::Vector4d &q, const Eigen::Vector3d &w, const Eigen::VectorXd &aug_state,
              const AugmentedLayout &aug_meta, const Eigen::Matrix3d &j,
              const Eigen::LDLT<Eigen::Matrix3d> &factor, const Eigen::Vector3d &applied_torque,
              const Eigen::Vector3d &wheel_momentum, const Eigen::Vector3d &mag_field_i) {
  Eigen::Vector3d torque = applied_torque;
  if (aug_meta.estimate_residual_dipole == 1) {
    const Eigen::Vector3d dipole_b = aug_state.segment<3>(aug_meta.idx_dipole);
    if (mag_field_i.allFinite()) {
      const Eigen::Matrix3d r_bi = quat(q).normalized().toRotationMatrix();
      torque += dipole_b.cross(r_bi * mag_field_i);
    }
  }
  if (aug_meta.estimate_external_torque == 1) {
    torque += aug_state.segment<3>(aug_meta.idx_torque);
  }

  const Eigen::Vector3d h_total = j * w + wheel_momentum;
  return factor.solve(torque - w.cross(h_total));
}

inline std::pair<Eigen::Vector4d, Eigen::Vector3d> rk4_propagate_state_aug(
    const Eigen::Vector4d &q, const Eigen::Vector3d &w, const Eigen::VectorXd &aug_state,
    const AugmentedLayout &aug_meta, const Eigen::Matrix3d &j,
    const Eigen::LDLT<Eigen::Matrix3d> &factor, const Eigen::Vector3d &applied_torque,
    const Eigen::Vector3d &wheel_momentum, const Eigen::Vector3d &mag_field_i, double dt) {
  const Eigen::Vector4d k1_q = quaternion_derivative(q, w);
  const Eigen::Vector3d k1_w = omega_dot_aug(q, w, aug_state, aug_meta, j, factor, applied_torque,
                                             wheel_momentum, mag_field_i);

  const Eigen::Vector4d q2 = normalize_q(q + 0.5 * dt * k1_q);
  const Eigen::Vector3d w2 = w + 0.5 * dt * k1_w;
  const Eigen::Vector4d k2_q = quaternion_derivative(q2, w2);
  const Eigen::Vector3d k2_w = omega_dot_aug(q2, w2, aug_state, aug_meta, j, factor, applied_torque,
                                             wheel_momentum, mag_field_i);

  const Eigen::Vector4d q3 = normalize_q(q + 0.5 * dt * k2_q);
  const Eigen::Vector3d w3 = w + 0.5 * dt * k2_w;
  const Eigen::Vector4d k3_q = quaternion_derivative(q3, w3);
  const Eigen::Vector3d k3_w = omega_dot_aug(q3, w3, aug_state, aug_meta, j, factor, applied_torque,
                                             wheel_momentum, mag_field_i);

  const Eigen::Vector4d q4 = normalize_q(q + dt * k3_q);
  const Eigen::Vector3d w4 = w + dt * k3_w;
  const Eigen::Vector4d k4_q = quaternion_derivative(q4, w4);
  const Eigen::Vector3d k4_w = omega_dot_aug(q4, w4, aug_state, aug_meta, j, factor, applied_torque,
                                             wheel_momentum, mag_field_i);

  const Eigen::Vector4d q_next =
      normalize_q(q + (dt / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q));
  const Eigen::Vector3d w_next = w + (dt / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w);
  return {q_next, w_next};
}

inline void sigma_points_from_factor_augmented(const Q &q, const Eigen::Vector3d &w,
                                               const Eigen::VectorXd &aug_state,
                                               const Eigen::MatrixXd &s_mat, double alpha,
                                               double beta, double kappa, std::vector<Q> &q_pts,
                                               Eigen::MatrixXd &w_pts, Eigen::MatrixXd &aug_pts,
                                               Eigen::VectorXd &w_m, Eigen::VectorXd &w_c) {
  const Eigen::Index n_total = s_mat.rows();
  const Eigen::Index n_aug = aug_state.size();
  double gamma = 0.0;
  // Rescale the entire set and its weights to preserve cross-covariances.
  double widest = 0.0;
  for (Eigen::Index i = 0; i < n_total; ++i) {
    widest = std::max(widest, s_mat.col(i).head<3>().norm());
  }
  const double root = std::sqrt(static_cast<double>(n_total) + kappa);
  const double spread = alpha * root * widest;
  const double effective_alpha =
      std::isfinite(spread) && spread > kChartLimitRad ? kChartLimitRad / (root * widest) : alpha;
  ukf_weights_dyn(effective_alpha, beta, kappa, n_total, gamma, w_m, w_c);
  const Eigen::Index count = 2 * n_total + 1;
  q_pts.resize(static_cast<std::size_t>(count));
  w_pts.resize(count, 3);
  aug_pts.resize(count, n_aug);

  q_pts[0] = q.normalized();
  w_pts.row(0) = w.transpose();
  if (n_aug > 0) {
    aug_pts.row(0) = aug_state.transpose();
  }
  for (Eigen::Index i = 0; i < n_total; ++i) {
    const Eigen::VectorXd offset = gamma * s_mat.col(i);
    const Eigen::Vector3d d_theta = offset.head<3>();
    const std::size_t idx_p = static_cast<std::size_t>(1 + i);
    const std::size_t idx_m = static_cast<std::size_t>(1 + n_total + i);
    // Copy only the attitude. Rate and bias offsets still carry information.
    if (d_theta == Eigen::Vector3d::Zero()) {
      q_pts[idx_p] = q_pts[idx_m] = q_pts[0];
    } else {
      const Q dq = expmap(d_theta);
      q_pts[idx_p] = (dq * q_pts[0]).normalized();
      q_pts[idx_m] = (dq.conjugate() * q_pts[0]).normalized();
    }
    w_pts.row(1 + i) = (w + offset.segment<3>(3)).transpose();
    w_pts.row(1 + n_total + i) = (w - offset.segment<3>(3)).transpose();
    if (n_aug > 0) {
      aug_pts.row(1 + i) = (aug_state + offset.tail(n_aug)).transpose();
      aug_pts.row(1 + n_total + i) = (aug_state - offset.tail(n_aug)).transpose();
    }
  }
}

inline Eigen::MatrixXd state_deviations_augmented(
    const std::vector<Q> &q_pts, const Eigen::MatrixXd &w_pts,
    const Eigen::MatrixXd &aug_pts, const Q &q_ref,
    const Eigen::Vector3d &w_ref, const Eigen::VectorXd &aug_ref) {
  const Eigen::Index count = static_cast<Eigen::Index>(q_pts.size());
  const Eigen::Index n_aug = aug_ref.size();
  Eigen::MatrixXd deviations(count, 6 + n_aug);
  const bool fixed_attitude = identical_attitudes(q_pts);
  const Q q_ref_conj = q_ref.conjugate();
  for (Eigen::Index k = 0; k < count; ++k) {
    if (fixed_attitude) {
      deviations.row(k).head<3>().setZero();
    } else {
      deviations.row(k).head<3>() =
          logmap(q_pts[static_cast<std::size_t>(k)] * q_ref_conj).transpose();
    }
    deviations.row(k).segment<3>(3) = w_pts.row(k) - w_ref.transpose();
    if (n_aug > 0) {
      deviations.row(k).tail(n_aug) = aug_pts.row(k) - aug_ref.transpose();
    }
  }
  return deviations;
}

inline void propagate_sigma_points_augmented(
    const std::vector<Q> &q_pts, const Eigen::MatrixXd &w_pts, const Eigen::MatrixXd &aug_pts,
    const Eigen::VectorXd &w_m, const AugmentedLayout &aug_meta,
    const Eigen::Matrix3d &nominal_inertia, const Eigen::Vector3d &applied_torque,
    const Eigen::Vector3d &wheel_momentum, const Eigen::Vector3d &mag_field_i, double dt, Q &q_mean,
    Eigen::Vector3d &w_mean, Eigen::VectorXd &aug_mean, Eigen::MatrixXd &deviations,
    AugmentedProcess *process) {
  const Eigen::Index count = static_cast<Eigen::Index>(q_pts.size());
  const Eigen::Index n_aug = aug_pts.cols();
  std::vector<Q> q_prop(static_cast<std::size_t>(count));
  Eigen::MatrixXd w_prop(count, 3);
  Eigen::MatrixXd aug_prop = aug_pts;
  const bool dynamic_mode = (aug_meta.estimate_inertia == 1) ||
                            (aug_meta.estimate_residual_dipole == 1) ||
                            (aug_meta.estimate_external_torque == 1);

  // The standalone dynamics hold inertia fixed through all four RK4 stages.
  // Only an estimated inertia can differ between sigma points.
  Eigen::LDLT<Eigen::Matrix3d> factor;
  if (!process && dynamic_mode && aug_meta.estimate_inertia != 1) {
    factor.compute(nominal_inertia);
  }
  for (Eigen::Index k = 0; k < count; ++k) {
    auto augmented = aug_prop.row(k);
    clamp_inertia_augmented(augmented, aug_meta);
    const Eigen::Vector3d w_k = w_pts.row(k).transpose();
    if (process) {
      const auto [q_next, w_next] =
          process->predict(vec(q_pts[k]), w_k, aug_prop.row(k).transpose(), dt);
      q_prop[k] = quat(q_next);
      w_prop.row(k) = w_next.transpose();
    } else if (!dynamic_mode) {
      const Q increment = expmap(-w_k * dt);
      q_prop[static_cast<std::size_t>(k)] =
          (increment * q_pts[static_cast<std::size_t>(k)]).normalized();
      w_prop.row(k) = w_pts.row(k);
    } else {
      const Eigen::Vector4d q_k = vec(q_pts[static_cast<std::size_t>(k)]);
      const Eigen::VectorXd aug_k =
          n_aug > 0 ? Eigen::VectorXd(aug_prop.row(k).transpose()) : Eigen::VectorXd(0);
      Eigen::Matrix3d j = nominal_inertia;
      if (aug_meta.estimate_inertia == 1) {
        j = build_inertia(aug_k.segment<6>(aug_meta.idx_inertia));
        factor.compute(j);
      }
      auto [q_next, w_next] = rk4_propagate_state_aug(
          q_k, w_k, aug_k, aug_meta, j, factor, applied_torque, wheel_momentum, mag_field_i, dt);
      q_prop[static_cast<std::size_t>(k)] = quat(q_next);
      w_prop.row(k) = w_next.transpose();
    }
  }

  q_mean = quaternion_mean_dyn(q_prop, w_m);
  w_mean = (w_m.transpose() * w_prop).transpose();
  aug_mean =
      n_aug > 0 ? Eigen::VectorXd((w_m.transpose() * aug_prop).transpose()) : Eigen::VectorXd(0);
  clamp_inertia_augmented(aug_mean, aug_meta);
  deviations =
      state_deviations_augmented(q_prop, w_prop, aug_prop, q_mean, w_mean, aug_mean);
}

inline Eigen::MatrixXd build_process_noise_augmented(
    const Eigen::Matrix3d &acceleration_psd, const Eigen::VectorXd &aug_psd,
    double dt) {
  const Eigen::Index n_aug = aug_psd.size();
  const Eigen::Index n_total = 6 + n_aug;
  Eigen::MatrixXd noise = Eigen::MatrixXd::Zero(n_total, n_total);
  noise.topLeftCorner<3, 3>() = acceleration_psd * (dt * dt * dt / 3.0);
  noise.block<3, 3>(0, 3) = -acceleration_psd * (dt * dt / 2.0);
  noise.block<3, 3>(3, 0) = noise.block<3, 3>(0, 3);
  noise.block<3, 3>(3, 3) = acceleration_psd * dt;
  for (Eigen::Index j = 0; j < n_aug; ++j) {
    noise(6 + j, 6 + j) = aug_psd[j] * dt;
  }
  return noise;
}

// Sigma-point prediction for the augmented UKF and SRUKF: no field-of-view
// test on fine Sun/Earth angles (the finite reading is the gate, as in the
// sequential UKF).
inline Eigen::VectorXd direction_prediction_aug(const Sensor &sensor, const Eigen::Vector4d &q,
                                                const Eigen::VectorXd &bias_override,
                                                bool use_override, bool clipped = true) {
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
  return direction_prediction(s, q, clipped, false);
}

// Covariance of the fine-sensor angle curvature the sigma points miss: the
// second_order_noise term of the sequential UKF (see there), built from the
// attitude rows of the augmented sigma points. A fine-sensor bias adds to the
// angles, so the other rows add no curvature. 2 w_m[1] is 1 / gamma^2.
// Returns false if an angle is not finite.
inline bool second_order_noise_aug(const Sensor &sensor, const Q &q, const Eigen::MatrixXd &dx_pts,
                                   const Eigen::VectorXd &w_m, Eigen::Matrix2d &extra) {
  extra.setZero();
  const Eigen::VectorXd no_bias = Eigen::VectorXd::Zero(2);
  const Eigen::VectorXd centre = direction_prediction_aug(sensor, vec(q), no_bias, false);
  const Eigen::Index n = (dx_pts.rows() - 1) / 2;
  for (Eigen::Index a = 0; a < n; ++a) {
    const Eigen::Vector3d u = dx_pts.row(1 + a).head<3>().transpose();
    if (u.isZero(0.0)) {
      continue;
    }
    for (Eigen::Index b = a + 1; b < n; ++b) {
      const Eigen::Vector3d v = dx_pts.row(1 + b).head<3>().transpose();
      if (v.isZero(0.0)) {
        continue;
      }
      Eigen::Vector2d diff = Eigen::Vector2d::Zero();
      for (int corner = 0; corner < 4; ++corner) {
        const double su = corner < 2 ? 0.5 : -0.5;
        const double sv = corner % 2 == 0 ? 0.5 : -0.5;
        const Eigen::VectorXd z = direction_prediction_aug(
            sensor, vec((expmap(su * u + sv * v) * q).normalized()), no_bias, false);
        for (int j = 0; j < 2; ++j) {
          diff[j] += 4.0 * su * sv * wrap_angle(z[j] - centre[j]);
        }
      }
      diff *= 2.0 * w_m[1];
      extra += diff * diff.transpose();
    }
  }
  return extra.allFinite();
}

inline int sensor_bias_width(int code) {
  switch (code) {
  case SENSOR_GYROSCOPE:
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

/// A numerical failure can surface between two sensor updates. Preserve
/// the recovery policy for a nonfinite state, but reject a malformed layout.
inline void validate_augmented_state_and_cov(const Eigen::Vector4d &q,
                                             const Eigen::Vector3d &w,
                                             const Eigen::VectorXd &aug_state,
                                             const Eigen::MatrixXd &p) {
  if (!q.allFinite() || q.norm() == 0.0) {
    throw EstimatorFailure("quaternion must be finite and nonzero");
  }
  if (!w.allFinite()) {
    throw EstimatorFailure("rate must be finite");
  }
  if (!aug_state.allFinite()) {
    throw EstimatorFailure("aug_state must be finite");
  }
  if (p.rows() != p.cols() || p.rows() < 6) {
    throw std::invalid_argument(
        "covariance p must be a square matrix of size >= 6 (got " +
        std::to_string(p.rows()) + "x" + std::to_string(p.cols()) + ")");
  }
  const Eigen::Index expected_dim = 6 + aug_state.size();
  if (p.rows() != expected_dim) {
    throw std::invalid_argument(
        "covariance p dimension (" + std::to_string(p.rows()) + "x" +
        std::to_string(p.cols()) + ") must match 6 + aug_state.size() (" +
        std::to_string(expected_dim) + ")");
  }
  if (!p.allFinite()) {
    throw EstimatorFailure("covariance p must be finite");
  }
}

/// Validate aug_meta block flags and offsets against aug_state size.
inline void validate_aug_meta(const AugmentedLayout &aug_meta, Eigen::Index n_aug) {
  if (aug_meta.n_bias < 0 || aug_meta.n_bias > n_aug) {
    throw std::invalid_argument(
        "aug_meta[0] (n_bias) must be in [0, aug_state.size()]");
  }
  // Biases occupy the prefix. Other active blocks may occur in any order.
  struct Block {
    Eigen::Index enabled, start, width;
  };
  const std::array<Block, 3> blocks{{
      {aug_meta.estimate_inertia, aug_meta.idx_inertia, 6},
      {aug_meta.estimate_residual_dipole, aug_meta.idx_dipole, 3},
      {aug_meta.estimate_external_torque, aug_meta.idx_torque, 3},
  }};
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    const auto [enabled, start, width] = blocks[i];
    if (enabled == 0) {
      continue;
    }
    if (enabled != 1 || start < aug_meta.n_bias || start > n_aug - width) {
      throw std::invalid_argument("invalid aug_meta block layout");
    }
    for (std::size_t j = 0; j < i; ++j) {
      const auto &other = blocks[j];
      if (other.enabled && start < other.start + other.width && other.start < start + width) {
        throw std::invalid_argument("overlapping aug_meta blocks");
      }
    }
  }
  if (aug_meta.n_aug != n_aug) {
    throw std::invalid_argument("aug_meta[7] (" + std::to_string(aug_meta.n_aug) +
                                ") must match aug_state.size() (" + std::to_string(n_aug) + ")");
  }
}

/// Validate all inputs for augmented predict functions before Eigen math.
inline void validate_augmented_predict_inputs(
    const Eigen::Vector4d &q, const Eigen::Vector3d &w, const Eigen::VectorXd &aug_state,
    const Eigen::MatrixXd &p, const Eigen::Matrix3d &acceleration_psd,
    const Eigen::VectorXd &aug_psd, const AugmentedLayout &aug_meta,
    const Eigen::Matrix3d &nominal_inertia, const Eigen::Vector3d &applied_torque,
    const Eigen::Vector3d &wheel_momentum, double dt) {
  validate_augmented_state_and_cov(q, w, aug_state, p);
  if (!std::isfinite(dt) || dt < 0.0) {
    throw std::invalid_argument("dt must be finite and nonnegative");
  }
  const Eigen::Index n_aug = aug_state.size();
  if (aug_psd.size() != n_aug) {
    throw std::invalid_argument(
        "aug_psd size (" + std::to_string(aug_psd.size()) +
        ") must match aug_state.size() (" + std::to_string(n_aug) + ")");
  }
  if (!aug_psd.allFinite() || (aug_psd.array() < 0.0).any()) {
    throw std::invalid_argument("aug_psd must be finite and nonnegative");
  }
  if (!acceleration_psd.allFinite()) {
    throw std::invalid_argument("acceleration_psd must be finite");
  }
  if (!nominal_inertia.allFinite()) {
    throw std::invalid_argument("nominal_inertia must be finite");
  }
  if (!applied_torque.allFinite()) {
    throw std::invalid_argument("applied_torque must be finite");
  }
  if (!wheel_momentum.allFinite()) {
    throw std::invalid_argument("wheel_momentum must be finite");
  }
  validate_aug_meta(aug_meta, n_aug);
}

/// Validate all inputs for augmented MEKF measurement correction.
inline void validate_augmented_correct_inputs(
    const Eigen::Vector4d &q, const Eigen::Vector3d &w,
    const Eigen::VectorXd &aug_state, const Eigen::MatrixXd &p,
    const Eigen::VectorXd &residual, const Eigen::MatrixXd &h,
    const Eigen::MatrixXd &r_cov) {
  validate_augmented_state_and_cov(q, w, aug_state, p);
  const Eigen::Index n_total = p.rows();
  const Eigen::Index m = residual.size();
  if (m <= 0) {
    throw std::invalid_argument("residual must be non-empty");
  }
  if (!residual.allFinite()) {
    throw std::invalid_argument("residual must be finite");
  }
  if (h.rows() != m || h.cols() != n_total) {
    throw std::invalid_argument(
        "measurement Jacobian H shape (" + std::to_string(h.rows()) + "x" +
        std::to_string(h.cols()) + ") must match (residual.size() x p.rows()) = (" +
        std::to_string(m) + "x" + std::to_string(n_total) + ")");
  }
  if (!h.allFinite()) {
    throw std::invalid_argument("measurement Jacobian H must be finite");
  }
  if (r_cov.rows() != m || r_cov.cols() != m) {
    throw std::invalid_argument(
        "measurement noise covariance r_cov shape (" +
        std::to_string(r_cov.rows()) + "x" + std::to_string(r_cov.cols()) +
        ") must match residual.size() (" + std::to_string(m) + "x" +
        std::to_string(m) + ")");
  }
  if (!r_cov.allFinite()) {
    throw std::invalid_argument("measurement noise covariance r_cov must be finite");
  }
}

/// Validate sensor_bias_map entries against aug_state size and sensor widths.
inline void validate_sensor_bias_map(
    const Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 2> &sensor_bias_map,
    const std::vector<Sensor> &sensors, Eigen::Index n_aug) {
  if (sensor_bias_map.rows() > 0 && sensor_bias_map.cols() != 2) {
    throw std::invalid_argument("sensor_bias_map must have 2 columns");
  }
  for (Eigen::Index r = 0; r < sensor_bias_map.rows(); ++r) {
    const Eigen::Index b_off = sensor_bias_map(r, 0);
    const Eigen::Index b_len = sensor_bias_map(r, 1);
    if (b_off >= 0) {
      if (b_len <= 0 || b_off + b_len > n_aug) {
        throw std::invalid_argument(
            "sensor_bias_map row " + std::to_string(r) +
            " is out of bounds for aug_state of size " + std::to_string(n_aug));
      }
    }
  }
  const Eigen::Index n_sensors = static_cast<Eigen::Index>(sensors.size());
  const Eigen::Index check_rows = std::min(n_sensors, sensor_bias_map.rows());
  for (Eigen::Index i = 0; i < check_rows; ++i) {
    const Sensor &sensor = sensors[static_cast<std::size_t>(i)];
    const Eigen::Index b_off = sensor_bias_map(i, 0);
    if (!sensor.enabled || b_off < 0) {
      continue;
    }
    const int width = sensor_bias_width(sensor.code);
    if (width > 0 && b_off + width > n_aug) {
      throw std::invalid_argument(
          "sensor_bias_map offset for sensor " + std::to_string(i) +
          " is out of bounds for aug_state of size " + std::to_string(n_aug));
    }
  }
}

inline Eigen::MatrixXd sensor_noise_matrix_dyn(const Sensor &sensor,
                                               int meas_width) {
  if (sensor.code == SENSOR_COARSE_SUN_SENSOR) {
    Eigen::MatrixXd r(1, 1);
    r(0, 0) = sensor.noise_std * sensor.noise_std;
    return r;
  }
  return sensor.noise_covariance(meas_width);
}

inline AugmentedConfig build_augmented_config_impl(
    const Eigen::MatrixXd &covariance, bool sensor_bias_psd_is_scalar,
    double sensor_bias_psd_scalar, const Eigen::VectorXd &sensor_bias_psd_vec,
    const std::optional<Eigen::VectorXd> &initial_sensor_bias,
    bool estimate_inertia, const Eigen::Matrix<double, 6, 1> &initial_inertia,
    const Eigen::Matrix<double, 6, 1> &inertia_psd,
    bool estimate_residual_dipole,
    const Eigen::Vector3d &initial_residual_dipole,
    const Eigen::Vector3d &residual_dipole_psd, bool estimate_external_torque,
    const Eigen::Vector3d &initial_external_torque,
    const Eigen::Vector3d &external_torque_psd,
    const std::optional<Eigen::Matrix3d> &inertia,
    const std::vector<Sensor> &sensors,
    std::optional<Eigen::Matrix3d> satellite_inertia) {
  AugmentedConfig cfg;
  const Eigen::Index n_sensors = static_cast<Eigen::Index>(sensors.size());
  cfg.sensor_bias_map =
      Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 2>::Constant(n_sensors, 2,
                                                               -1);
  Eigen::Index n_bias = 0;
  for (Eigen::Index i = 0; i < n_sensors; ++i) {
    if (sensors[static_cast<std::size_t>(i)].estimate_bias) {
      if (sensors[static_cast<std::size_t>(i)].code == SENSOR_AUTONOMOUS_STAR_TRACKER) {
        throw std::invalid_argument(
            "AutonomousStarTracker has no bias states; set estimate_bias=False");
      }
      const int w =
          sensor_bias_width(sensors[static_cast<std::size_t>(i)].code);
      if (w > 0) {
        cfg.sensor_bias_map(i, 0) = n_bias;
        cfg.sensor_bias_map(i, 1) = w;
        n_bias += w;
      }
    }
  }

  Eigen::VectorXd bias0 = Eigen::VectorXd::Zero(n_bias);
  if (initial_sensor_bias.has_value()) {
    if (initial_sensor_bias->size() != n_bias ||
        !initial_sensor_bias->allFinite()) {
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
        throw std::invalid_argument(
            "sensor_bias_psd size does not match number of estimated bias "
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

inline void store_augmented_sample_diagnostics(const AugmentedState &current,
                                               const AugmentedConfig &config,
                                               const Eigen::VectorXd &truth,
                                               std::map<std::string, Eigen::MatrixXd> &output,
                                               Eigen::Index row) {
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
  store("estimated_attitude_covariance",
        current.covariance.topLeftCorner<3, 3>());
  store("estimated_rate_covariance",
        current.covariance.block<3, 3>(3, 3));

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
    error.head<3>() =
        logmap(quat(truth.head<4>()) * quat(current.quaternion).conjugate());
    error.tail<3>() = truth.segment<3>(4) - current.rate;
    const Matrix6 p6 = current.covariance.topLeftCorner<6, 6>();
    const double score = attitude_nees(p6, error);
    scalar("normalized_estimation_error_squared", score);
  }
}

} // namespace omni::hardware::estimator::detail
