#include "attitude_sequential_ukf.hpp"
#include "../../../../helpers/math/rotations/attitude_math.hpp"
#include "ukf_diagnostics.hpp"
#include "filter_limits.hpp"
#include "innovation.hpp"
#include "../../../../helpers/math/time/time_grid.hpp"
#include "direction_correction.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "correlation.hpp"

namespace omni::hardware::estimator {
namespace {

constexpr int kDim = AttitudeSequentialUKF::COVARIANCE_SIZE;
constexpr int kSigmaCount = 2 * kDim + 1;
constexpr double kPi = 3.14159265358979323846;

using Q = Eigen::Quaterniond;
using omni::math::expmap;
using omni::math::logmap;
using omni::math::quat;
using omni::math::so3_left_jacobian;
using omni::math::vec;
using SigmaWeights = Eigen::Matrix<double, kSigmaCount, 1>;
using SigmaRates = Eigen::Matrix<double, kSigmaCount, 3>;
using SigmaDeviations = Eigen::Matrix<double, kSigmaCount, kDim>;
using SigmaQuats = std::array<Q, kSigmaCount>;

void validate_ukf_params(double alpha, double beta, double kappa) {
  if (!std::isfinite(alpha) || alpha <= 0.0) {
    throw std::invalid_argument("alpha must be finite and positive");
  }
  if (!std::isfinite(beta)) {
    throw std::invalid_argument("beta must be finite");
  }
  if (!std::isfinite(kappa)) {
    throw std::invalid_argument("kappa must be finite");
  }
  if (alpha * alpha * (kDim + kappa) <= 0.0) {
    throw std::invalid_argument("alpha and kappa must give a positive UKF scale");
  }
}

inline double wrap_angle(double value) {
  constexpr double two_pi = 2.0 * kPi;
  return value - two_pi * std::floor((value + kPi) / two_pi);
}

inline void ukf_weights(double alpha, double beta, double kappa, double &gamma,
                        SigmaWeights &w_m, SigmaWeights &w_c) {
  validate_ukf_params(alpha, beta, kappa);
  const double scale = alpha * alpha * (kDim + kappa);
  const double lam = scale - static_cast<double>(kDim);
  gamma = std::sqrt(scale);
  w_m.setConstant(0.5 / scale);
  w_c.setConstant(0.5 / scale);
  w_m[0] = lam / scale;
  w_c[0] = lam / scale + (1.0 - alpha * alpha + beta);
}

// Shrinks the whole sigma set instead of clipping single points so the weights
// for the returned alpha reproduce factor * factor^T within the chart limit.
inline double chart_limited_alpha(double alpha, double kappa,
                                  const Matrix6 &factor) {
  const double largest = factor.topRows<3>().colwise().norm().maxCoeff();
  const double root = std::sqrt(kDim + kappa);
  const double spread = alpha * root * largest;
  if (std::isfinite(spread) && spread > detail::kChartLimitRad) {
    return detail::kChartLimitRad / (root * largest);
  }
  return alpha;
}

inline Matrix6 cholesky_psd(const Matrix6 &p) {
  const Matrix6 p_sym = 0.5 * (p + p.transpose());
  if (!p_sym.allFinite()) {
    throw EstimatorFailure("UKF covariance must be finite");
  }
  Vector6 d = Vector6::Zero();
  bool has_positive = false;
  for (int i = 0; i < 6; ++i) {
    if (p_sym(i, i) > 0.0) {
      d[i] = std::sqrt(p_sym(i, i));
      has_positive = true;
    }
  }
  if (!has_positive) {
    return Matrix6::Zero();
  }
  Matrix6 c_mat = Matrix6::Identity();
  for (int i = 0; i < 6; ++i) {
    if (d[i] > 0.0) {
      for (int j = i + 1; j < 6; ++j) {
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
    Eigen::LLT<Matrix6> direct(c_mat);
    if (direct.info() == Eigen::Success) {
      const Matrix6 lower = direct.matrixL();
      return d.asDiagonal() * lower;
    }
  }
  Eigen::SelfAdjointEigenSolver<Matrix6> es(c_mat);
  Matrix6 l_c;
  if (es.info() == Eigen::Success && es.eigenvalues()[0] > 1.0e-12) {
    Eigen::LLT<Matrix6> llt(c_mat);
    if (llt.info() == Eigen::Success) {
      l_c = llt.matrixL();
      return d.asDiagonal() * l_c;
    }
  }
  if (es.info() != Eigen::Success) {
    throw EstimatorFailure("UKF covariance eigensolver failed before repair");
  }
  const Vector6 vals = es.eigenvalues().cwiseMax(0.0);
  const Matrix6 rec =
      es.eigenvectors() * vals.asDiagonal() * es.eigenvectors().transpose() +
      1.0e-12 * Matrix6::Identity();
  const Matrix6 rec_sym = 0.5 * (rec + rec.transpose());
  Eigen::LLT<Matrix6> llt(rec_sym);
  if (llt.info() != Eigen::Success) {
    throw EstimatorFailure("UKF Cholesky failed after covariance repair");
  }
  l_c = llt.matrixL();
  return d.asDiagonal() * l_c;
}

Q quaternion_mean(const SigmaQuats &quaternions, const SigmaWeights &weights) {
  SigmaQuats normalized;
  for (int i = 0; i < kSigmaCount; ++i) {
    normalized[i] = quaternions[i].normalized();
  }
  Q mean = normalized[0];
  std::array<Eigen::Vector3d, kSigmaCount> deviations;
  constexpr double eps = std::numeric_limits<double>::epsilon();
  for (int iter = 0; iter < 32; ++iter) {
    const Q mean_conj = mean.conjugate();
    double scale = 0.0;
    Eigen::Vector3d residual = Eigen::Vector3d::Zero();
    for (int i = 0; i < kSigmaCount; ++i) {
      deviations[i] = logmap(normalized[i] * mean_conj);
      scale += std::abs(weights[i]) * deviations[i].norm();
      residual += weights[i] * deviations[i];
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
      for (int i = 0; i < kSigmaCount; ++i) {
        cand_residual += weights[i] * logmap(normalized[i] * cand_conj);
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

void sigma_points(const Q &q, const Eigen::Vector3d &w, const Matrix6 &p,
                  double alpha, double beta, double kappa, SigmaQuats &q_pts,
                  SigmaRates &w_pts, SigmaWeights &w_m, SigmaWeights &w_c) {
  double gamma = 0.0;
  const Matrix6 chol = cholesky_psd(p);
  ukf_weights(chart_limited_alpha(alpha, kappa, chol), beta, kappa, gamma, w_m,
              w_c);
  q_pts[0] = q.normalized();
  w_pts.row(0) = w.transpose();
  for (int i = 0; i < kDim; ++i) {
    const Vector6 offset = gamma * chol.col(i);
    // Re-normalizing a zero rotation can create spurious measurement spread.
    if (offset.head<3>() == Eigen::Vector3d::Zero()) {
      q_pts[1 + i] = q_pts[1 + kDim + i] = q_pts[0];
    } else {
      const Q dq = expmap(offset.head<3>());
      q_pts[1 + i] = (dq * q_pts[0]).normalized();
      q_pts[1 + kDim + i] = (dq.conjugate() * q_pts[0]).normalized();
    }
    w_pts.row(1 + i) = (w + offset.tail<3>()).transpose();
    w_pts.row(1 + kDim + i) = (w - offset.tail<3>()).transpose();
  }
}

void state_deviations(const SigmaQuats &q_pts, const SigmaRates &w_pts,
                      const Q &q_ref, const Eigen::Vector3d &w_ref,
                      SigmaDeviations &deviations) {
  const bool fixed_attitude = identical_attitudes(q_pts);
  const Q q_ref_conj = q_ref.conjugate();
  for (int k = 0; k < kSigmaCount; ++k) {
    if (fixed_attitude) {
      deviations.row(k).head<3>().setZero();
    } else {
      deviations.row(k).head<3>() = logmap(q_pts[k] * q_ref_conj).transpose();
    }
    deviations.row(k).tail<3>() = w_pts.row(k) - w_ref.transpose();
  }
}

void predict_fixed(Q &q, Eigen::Vector3d &w, Matrix6 &p,
                   const Eigen::Matrix3d &acceleration_psd, double dt,
                   double alpha, double beta, double kappa,
                   const ProcessModel *model = nullptr,
                   const ProcessInputs *inputs = nullptr) {
  if (!std::isfinite(dt) || dt < 0.0) {
    throw std::invalid_argument("dt must be finite and nonnegative");
  }
  // No propagation at the initial measurement. Recombining an identical
  // attitude cloud can manufacture spread in a known direction.
  if (dt == 0.0) {
    validate_ukf_params(alpha, beta, kappa);
    if (!p.allFinite()) {
      throw EstimatorFailure("UKF covariance must be finite");
    }
    q.normalize();
    return;
  }
  SigmaQuats q_pts;
  SigmaRates w_pts;
  SigmaWeights w_m, w_c;
  sigma_points(q, w, p, alpha, beta, kappa, q_pts, w_pts, w_m, w_c);

  SigmaQuats q_prop;
  SigmaRates w_prop = w_pts;
  Matrix6 noise = Matrix6::Zero();
  if (model != nullptr) {
    // Rigid-body process model; additive Van Loan noise at the prior mean
    // plus the held actuator-noise term through the exact command columns
    // of the prior mean's RK4 step.
    for (int k = 0; k < kSigmaCount; ++k) {
      const auto [q_k, w_k] =
          propagate(vec(q_pts[k]), w_pts.row(k).transpose(), *model, *inputs, dt);
      q_prop[k] = quat(q_k);
      w_prop.row(k) = w_k.transpose();
    }
    noise = discrete_noise(vec(q), w, acceleration_psd, *model, *inputs, dt);
  } else {
    for (int k = 0; k < kSigmaCount; ++k) {
      const Eigen::Vector3d w_k = w_pts.row(k).transpose();
      const Q increment = expmap(-w_k * dt);
      q_prop[k] = (increment * q_pts[k]).normalized();
    }
    noise.topLeftCorner<3, 3>() = acceleration_psd * (dt * dt * dt / 3.0);
    noise.topRightCorner<3, 3>() = -acceleration_psd * (dt * dt / 2.0);
    noise.bottomLeftCorner<3, 3>() = noise.topRightCorner<3, 3>();
    noise.bottomRightCorner<3, 3>() = acceleration_psd * dt;
  }

  const Q q_mean = quaternion_mean(q_prop, w_m);
  const Eigen::Vector3d w_mean = (w_m.transpose() * w_prop).transpose();

  SigmaDeviations deviations;
  state_deviations(q_prop, w_prop, q_mean, w_mean, deviations);

  const Matrix6 p_pred =
      deviations.transpose() * w_c.asDiagonal() * deviations + noise;
  q = q_mean;
  w = w_mean;
  p = 0.5 * (p_pred + p_pred.transpose());
}

template <int M>
inline Eigen::Matrix<double, M, M> sensor_noise_matrix(const Sensor &sensor) {
  if constexpr (M == 1) {
    Eigen::Matrix<double, 1, 1> r;
    r(0, 0) = sensor.noise_std * sensor.noise_std;
    return r;
  } else {
    return sensor.noise_cholesky.topLeftCorner<M, M>() *
           sensor.noise_cholesky.topLeftCorner<M, M>().transpose();
  }
}

// With clipped = false the coarse Sun sensor prediction is left before the
// cosine cut-off and the output clip.
template <int M>
inline bool direction_measurement_fixed(const Sensor &sensor,
                                        const Eigen::Matrix3d &mount_rot,
                                        const Q &attitude,
                                        Eigen::Matrix<double, M, 1> &out,
                                        bool clipped = true) {
  const Eigen::Vector3d direction =
      mount_rot * (attitude.normalized().toRotationMatrix() * sensor.reference);
  if constexpr (M == 3) {
    out = direction + sensor.bias;
    if (clipped)
      out = out.cwiseMax(-sensor.saturation).cwiseMin(sensor.saturation);
    return out.allFinite();
  } else if constexpr (M == 1) {
    // The cosine law needs the Sun direction, not the vector in metres.
    if (!clipped) {
      out[0] = sensor.sensitivity * coarse_projection(sensor, direction) + sensor.bias[0];
      return std::isfinite(out[0]);
    }
    out[0] = std::clamp(sensor.sensitivity * std::max(0.0, coarse_projection(sensor, direction)) +
                            sensor.bias[0],
                        0.0, sensor.saturation);
    return std::isfinite(out[0]);
  } else {
    // No field-of-view test here: a sigma point is a hypothesis about the
    // attitude, not a statement that the sensor saw the target. The finite
    // reading checked in step_impl() is the availability gate.
    out[0] = std::atan2(direction[0], direction[2]) + sensor.bias[0];
    out[1] = std::atan2(direction[1], direction[2]) + sensor.bias[1];
    return out.allFinite();
  }
}

template <int M>
void correct_unscented(Q &q, Eigen::Vector3d &w, Matrix6 &p,
                       const SigmaDeviations &dx_pts,
                       const Eigen::Matrix<double, kSigmaCount, M> &dz_pts,
                       const SigmaWeights &w_c,
                       const Eigen::Matrix<double, M, M> &r,
                       const Eigen::Matrix<double, M, 1> &residual,
                       Eigen::Matrix<double, M, M> &p_zz_out,
                       Eigen::Matrix<double, kDim, M> &gain_out,
                       const Eigen::Matrix<double, M, 3> *gyro_mount = nullptr) {
  Eigen::Matrix<double, M, M> p_zz = dz_pts.transpose() * w_c.asDiagonal() * dz_pts + r;
  p_zz = 0.5 * (p_zz + p_zz.transpose());
  const Eigen::Matrix<double, kDim, M> p_xz =
      dx_pts.transpose() * w_c.asDiagonal() * dz_pts;

  const auto solved = innovation_solve(p_zz, p_xz.transpose());
  if (!solved) {
    throw std::invalid_argument("innovation covariance is singular");
  }
  const Eigen::Matrix<double, kDim, M> gain = solved->transpose();
  const Vector6 delta = gain * residual;
  const Q q_next = (expmap(delta.head<3>()) * q).normalized();
  const Eigen::Vector3d w_next = w + delta.tail<3>();

  Matrix6 p_raw;
  if (gyro_mount) {
    // Joseph form for H = [0, mount]. Preserve small gyro variances when
    // the prior and the covariance removed by the update nearly coincide.
    Matrix6 a = Matrix6::Identity();
    a.rightCols<3>() -= gain * (*gyro_mount);
    p_raw = a * p * a.transpose() + gain * r * gain.transpose();
  } else {
    p_raw = p - gain * p_zz * gain.transpose();
  }
  Matrix6 reset = Matrix6::Identity();
  reset.topLeftCorner<3, 3>() = so3_left_jacobian(delta.head<3>());
  Matrix6 p_next = reset * p_raw * reset.transpose();

  q = q_next;
  w = w_next;
  p = 0.5 * (p_next + p_next.transpose());
  p_zz_out = p_zz;
  gain_out = gain;
}

template <int M>
void record_measurement_diagnostics(
    const detail::UKFDiagnostics &output, Eigen::Index row,
    const Eigen::Matrix<double, M, 1> &residual,
    const Eigen::Matrix<double, M, M> &innovation,
    const Eigen::Matrix<double, M, 1> &post_residual,
    const Eigen::Matrix<double, kDim, M> &gain) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  if (auto *it = output.innovation) {
    it->second.row(row).setConstant(nan);
    it->second.row(row).head<M>() = residual.transpose();
  }
  if (auto *it = output.innovation_covariance) {
    Eigen::Matrix3d block = Eigen::Matrix3d::Constant(nan);
    block.topLeftCorner<M, M>() = innovation;
    Eigen::Index idx = 0;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        it->second(row, idx++) = block(i, j);
      }
    }
  }
  if (auto *it = output.nis) {
    it->second(row, 0) = innovation_nis(innovation, residual);
  }
  if (auto *it = output.residual) {
    it->second.row(row).setConstant(nan);
    it->second.row(row).head<M>() = post_residual.transpose();
  }
  if (auto *it = output.gain) {
    Eigen::Matrix<double, kDim, 3> block =
        Eigen::Matrix<double, kDim, 3>::Constant(nan);
    block.leftCols<M>() = gain;
    Eigen::Index idx = 0;
    for (int i = 0; i < kDim; ++i) {
      for (int j = 0; j < 3; ++j) {
        it->second(row, idx++) = block(i, j);
      }
    }
  }
}

// Covariance of the fine-sensor angle curvature the sigma points miss
// (measurement underweighting by the second-order term; Zanetti, DeMars and
// Bishop, "Underweighting Nonlinear Measurements", JGCD 33(5), 2010).
//
// To second order in the attitude error e the angles are
// h + H e + (1/2) e^T H_a e, and for a Gaussian prior P = C C^T the last term
// has covariance B_ab = (1/2) tr(H_a P H_b P) = (1/2) sum_ij M_a,ij M_b,ij
// with M_a = C^T H_a C. The sigma points +-gamma c_i move along one column of
// C at a time, so the second-order part of their spread P_zz is
// (gamma^2 / 4) sum_i M_a,ii M_b,ii + ((beta - alpha^2) / 4) t_a t_b with
// t_a = tr(M_a): the i = j terms and a trace term, and none of the i != j
// terms. Only those are added: sum_{i<j} M_a,ij M_b,ij.
//
// With the defaults (gamma^2 = 6, beta - alpha^2 = 1) the sigma points hold
// 1.5 sum_i M_ii^2 + 0.25 t^2 where a Gaussian prior gives 0.5 sum_i M_ii^2,
// so the total is conservative (above the Gaussian value). For a small alpha,
// which includes a wide prior whose spread the chart limit shrinks, the i = j
// weight goes to zero and only the trace term (beta / 4) t_a t_b is left:
// covering the i = j terms then relies on beta = 2.
//
// gamma^2 M_ij is the four-point second difference of the angles at
// (+-gamma c_i +- gamma c_j) / 2, half-way between sigma points. The sigma
// offsets gamma c_i are the attitude part of dx_pts and gamma^2 is
// 0.5 / w_m[1]. The term scales with the fourth power of the prior width and
// never reaches exactly zero: for a 1 mrad sensor it is about as large as R
// at a 0.05 rad prior and below 1% of R under about 0.01 rad (a few percent
// for a target near the edge of the field of view).
// Returns false if an angle is not finite.
inline bool second_order_noise(const Sensor &sensor,
                               const Eigen::Matrix3d &mount_rot, const Q &q,
                               const SigmaDeviations &dx_pts,
                               const SigmaWeights &w_m,
                               const Eigen::Vector2d &z_center,
                               Eigen::Matrix2d &extra) {
  extra.setZero();
  for (int a = 0; a < kDim; ++a) {
    const Eigen::Vector3d u = dx_pts.row(1 + a).head<3>().transpose();
    if (u.isZero(0.0)) {
      continue;
    }
    for (int b = a + 1; b < kDim; ++b) {
      const Eigen::Vector3d v = dx_pts.row(1 + b).head<3>().transpose();
      if (v.isZero(0.0)) {
        continue;
      }
      Eigen::Vector2d diff = Eigen::Vector2d::Zero();
      for (int corner = 0; corner < 4; ++corner) {
        const double su = corner < 2 ? 0.5 : -0.5;
        const double sv = corner % 2 == 0 ? 0.5 : -0.5;
        Eigen::Vector2d z;
        if (!direction_measurement_fixed<2>(
                sensor, mount_rot, (expmap(su * u + sv * v) * q).normalized(),
                z)) {
          return false;
        }
        for (int j = 0; j < 2; ++j) {
          diff[j] += 4.0 * su * sv * wrap_angle(z[j] - z_center[j]);
        }
      }
      diff *= 2.0 * w_m[1];
      extra += diff * diff.transpose();
    }
  }
  return extra.allFinite();
}

template <int M>
void process_direction_sensor(
    Q &q, Eigen::Vector3d &w, Matrix6 &p, const Sensor &sensor,
    const Eigen::Matrix<double, M, 1> &observed, const SigmaQuats &q_pts,
    const SigmaDeviations &dx_pts, const SigmaWeights &w_m,
    const SigmaWeights &w_c, bool fine_sensor_underweighting,
    const detail::UKFDiagnostics *output, Eigen::Index row) {
  const Q mount_q =
      (quat(sensor.misalignment) * quat(sensor.orientation)).normalized();
  const Eigen::Matrix3d mount_rot = mount_q.toRotationMatrix();

  const bool saturated = saturated_vector(sensor, observed);
  Eigen::Matrix<double, kSigmaCount, M> z_pts;
  for (int k = 0; k < kSigmaCount; ++k) {
    Eigen::Matrix<double, M, 1> z_k;
    if (!direction_measurement_fixed<M>(sensor, mount_rot, q_pts[k], z_k,
                                        sensor.code != SENSOR_COARSE_SUN_SENSOR &&
                                            !latent_field(sensor))) {
      return;
    }
    z_pts.row(k) = z_k.transpose();
  }

  Eigen::Matrix<double, M, 1> z_mean;
  Eigen::Matrix<double, kSigmaCount, M> dz_pts;
  Eigen::Matrix<double, M, 1> residual;
  if (sensor.code == SENSOR_FINE_SUN_SENSOR || sensor.code == SENSOR_FINE_EARTH_SENSOR) {
    for (int j = 0; j < M; ++j) {
      z_mean[j] = circular_mean(
          kSigmaCount, [&](int k) { return z_pts(k, j); },
          [&](int k) { return w_m[k]; }, z_pts(0, j));
      residual[j] = wrap_angle(observed[j] - z_mean[j]);
    }
    for (int k = 0; k < kSigmaCount; ++k) {
      for (int j = 0; j < M; ++j) {
        dz_pts(k, j) = wrap_angle(z_pts(k, j) - z_mean[j]);
      }
    }
  } else {
    z_mean = (w_m.transpose() * z_pts).transpose();
    dz_pts = z_pts.rowwise() - z_mean.transpose();
    residual = observed - z_mean;
  }

  Eigen::Matrix<double, M, M> r = sensor_noise_matrix<M>(sensor);
  if constexpr (M == 1) {
    // Coarse Sun sensor: moments of the clipped reading. Far from the limits
    // this changes nothing.
    const CensoredTerms terms = coarse_sun_censoring(
        sensor, z_mean[0], w_c.dot(dz_pts.col(0).cwiseAbs2()), observed[0]);
    dz_pts *= terms.slope;
    residual[0] = observed[0] - terms.expected;
    r(0, 0) = terms.noise;
  }
  if constexpr (M == 2) {
    r += smooth_fine_deviations(dz_pts, w_m);
    if (fine_sensor_underweighting) {
      Eigen::Matrix2d extra;
      if (!second_order_noise(sensor, mount_rot, q, dx_pts, w_m,
                              z_pts.row(0).transpose(), extra)) {
        return;
      }
      r += extra;
    }
  }
  SaturationAdjustment adjustment;
  if constexpr (M == 3) {
    if (saturated) {
      adjustment = condition_sigma(sensor, observed, w_c, dz_pts, residual, r, false);
      if (!adjustment.any())
        return;
    }
  }
  Eigen::Matrix<double, M, M> innovation;
  Eigen::Matrix<double, kDim, M> gain;
  correct_unscented<M>(q, w, p, dx_pts, dz_pts, w_c, r, residual, innovation,
                       gain);

  if (output != nullptr) {
    Eigen::Matrix<double, M, 1> post_pred;
    Eigen::Matrix<double, M, 1> post_res;
    if (direction_measurement_fixed<M>(sensor, mount_rot, q, post_pred, !latent_field(sensor))) {
      post_res = observed - post_pred;
      if constexpr (M == 3)
        post_res += adjustment.shift;
      if (sensor.code == SENSOR_FINE_SUN_SENSOR || sensor.code == SENSOR_FINE_EARTH_SENSOR) {
        for (int j = 0; j < M; ++j) {
          post_res[j] = wrap_angle(post_res[j]);
        }
      }
    } else {
      post_res.setConstant(std::numeric_limits<double>::quiet_NaN());
    }
    record_measurement_diagnostics<M>(*output, row, residual, innovation,
                                      post_res, gain);
    adjustment.mask(row, *output);
  }
}

// Non-detection update for a silent fine sensor; see direction_correction.hpp.
void correct_non_detection(Q &q, Eigen::Vector3d &w, Matrix6 &p,
                           const Sensor &sensor, const SigmaQuats &q_pts,
                           const SigmaDeviations &dx_pts,
                           const SigmaWeights &w_m, const SigmaWeights &w_c) {
  const Eigen::Matrix3d mount =
      (quat(sensor.misalignment) * quat(sensor.orientation))
          .normalized()
          .toRotationMatrix();
  SigmaWeights dz_pts;
  for (int k = 0; k < kSigmaCount; ++k) {
    dz_pts[k] = outside_fov_angle(
        sensor, mount * (q_pts[k].normalized().toRotationMatrix() *
                         sensor.reference));
  }
  const NonDetectionTerms terms = non_detection_sigma_terms(dz_pts, w_m, w_c);
  if (terms.shift == 0.0 && terms.spread == 0.0) {
    return;
  }
  const Vector6 p_xz = dx_pts.transpose() * w_c.asDiagonal() * dz_pts;
  const Vector6 delta = p_xz * terms.shift;
  Matrix6 reset = Matrix6::Identity();
  reset.topLeftCorner<3, 3>() = so3_left_jacobian(delta.head<3>());
  const Matrix6 p_next =
      reset * (p + terms.spread * (p_xz * p_xz.transpose())) *
      reset.transpose();
  p = 0.5 * (p_next + p_next.transpose());
  q = (expmap(delta.head<3>()) * q).normalized();
  w += delta.tail<3>();
}

void step_impl(Q &q, Eigen::Vector3d &w, Matrix6 &p,
               const Eigen::Matrix3d &acceleration_psd, double dt,
               const Eigen::VectorXd &readings,
               const std::vector<Sensor> &sensors, double alpha, double beta,
               double kappa, bool fine_sensor_underweighting,
               bool no_reading_update, bool sun_lit,
               const detail::UKFDiagnostics *output,
               Eigen::Index row, const ProcessModel *model = nullptr,
               const ProcessInputs *inputs = nullptr) {
  predict_fixed(q, w, p, acceleration_psd, dt, alpha, beta, kappa, model,
                inputs);

  SigmaQuats q_pts;
  SigmaRates w_pts;
  SigmaWeights w_m, w_c;
  SigmaDeviations dx_pts;

  for (const Sensor &sensor : sensors) {
    if (!sensor.enabled || sensor.code < SENSOR_GYROSCOPE ||
        sensor.code > SENSOR_FINE_EARTH_SENSOR) {
      continue;
    }
    const Eigen::Index obs_width = sensor_width(sensor.code);
    if (sensor.offset < 0 || sensor.offset + obs_width > readings.size()) {
      throw std::invalid_argument("sensor reading offset is out of range");
    }
    const auto observed_seg = readings.segment(sensor.offset, obs_width);
    if (sensor.code == SENSOR_AUTONOMOUS_STAR_TRACKER && (observed_seg.array() == 0.0).all()) {
      continue;
    }
    if (!observed_seg.allFinite()) {
      if (no_reading_update && observed_seg.array().isNaN().all() &&
          non_detection_valid(sensor, sun_lit)) {
        // No reading from a fine sensor: its target is outside the field of
        // view (non-detection update; see direction_correction.hpp).
        sigma_points(q, w, p, alpha, beta, kappa, q_pts, w_pts, w_m, w_c);
        state_deviations(q_pts, w_pts, q, w, dx_pts);
        correct_non_detection(q, w, p, sensor, q_pts, dx_pts, w_m, w_c);
      }
      continue;
    }

    sigma_points(q, w, p, alpha, beta, kappa, q_pts, w_pts, w_m, w_c);
    state_deviations(q_pts, w_pts, q, w, dx_pts);

    try {
      if (sensor.code == SENSOR_GYROSCOPE) {
        const Eigen::Vector3d observed = observed_seg;
        const Q mount_q =
            (quat(sensor.misalignment) * quat(sensor.orientation)).normalized();
        Eigen::Matrix3d mount = mount_q.toRotationMatrix();
        const Eigen::Matrix3d original_mount = mount;

        // A fixed bias shifts only the mean. Rotate deviations directly.
        const Eigen::Vector3d z_mean = mount * w + sensor.bias;
        Eigen::Matrix<double, kSigmaCount, 3> dz_pts = dx_pts.rightCols<3>() * mount.transpose();
        Eigen::Vector3d residual = observed - z_mean;
        Eigen::Matrix3d r = sensor_noise_matrix<3>(sensor);

        SaturationAdjustment adjustment;
        if (saturated_vector(sensor, observed)) {
          adjustment = condition_sigma(sensor, observed, w_c, dz_pts, residual, r, false);
          if (!adjustment.any())
            continue;
          // The Joseph update must use the retained rows of the gyro model.
          for (int j = 0; j < 3; ++j)
            if (!adjustment.keep[j])
              mount.row(j).setZero();
        }
        Eigen::Matrix3d innovation;
        Eigen::Matrix<double, kDim, 3> gain;
        correct_unscented<3>(q, w, p, dx_pts, dz_pts, w_c, r, residual, innovation, gain, &mount);
        if (output != nullptr) {
          const Eigen::Vector3d post_res =
              observed + adjustment.shift - (original_mount * w + sensor.bias);
          record_measurement_diagnostics<3>(*output, row, residual, innovation, post_res, gain);
          adjustment.mask(row, *output);
        }
      } else if (sensor.code == SENSOR_AUTONOMOUS_STAR_TRACKER) {
        const Eigen::Vector4d observed = observed_seg;
        const Q mount_q =
            (quat(sensor.misalignment) * quat(sensor.orientation)).normalized();

        SigmaQuats z_pts;
        for (int k = 0; k < kSigmaCount; ++k) {
          z_pts[k] = (mount_q * q_pts[k]).normalized();
        }
        const Q z_mean = quaternion_mean(z_pts, w_m);
        const Q z_mean_conj = z_mean.conjugate();
        Eigen::Matrix<double, kSigmaCount, 3> dz_pts;
        for (int k = 0; k < kSigmaCount; ++k) {
          dz_pts.row(k) = logmap(z_pts[k] * z_mean_conj).transpose();
        }
        const Q obs_q = quat(observed).normalized();
        const Eigen::Vector3d residual = logmap(obs_q * z_mean_conj);
        const Eigen::Matrix3d r = sensor_noise_matrix<3>(sensor);

        Eigen::Matrix3d innovation;
        Eigen::Matrix<double, kDim, 3> gain;
        correct_unscented<3>(q, w, p, dx_pts, dz_pts, w_c, r, residual,
                             innovation, gain);
        if (output != nullptr) {
          const Q post_pred = (mount_q * q).normalized();
          const Eigen::Vector3d post_res =
              logmap(obs_q * post_pred.conjugate());
          record_measurement_diagnostics<3>(*output, row, residual, innovation,
                                            post_res, gain);
        }
      } else if (sensor.code == SENSOR_MAGNETOMETER) {
        const Eigen::Vector3d observed = observed_seg;
        process_direction_sensor<3>(q, w, p, sensor, observed, q_pts, dx_pts, w_m,
                                    w_c, fine_sensor_underweighting, output, row);
      } else if (sensor.code == SENSOR_COARSE_SUN_SENSOR) {
        const Eigen::Matrix<double, 1, 1> observed = observed_seg;
        process_direction_sensor<1>(q, w, p, sensor, observed, q_pts, dx_pts, w_m,
                                    w_c, fine_sensor_underweighting, output, row);
      } else {
        const Eigen::Vector2d observed = observed_seg;
        process_direction_sensor<2>(q, w, p, sensor, observed, q_pts, dx_pts, w_m,
                                    w_c, fine_sensor_underweighting, output, row);
      }
    } catch (const EstimatorFailure &) {
      throw;
    } catch (const std::invalid_argument &e) {
      report_skipped(sensor, "sequential UKF measurement", e.what());
    }
  }
}

} // namespace

AttitudeSequentialUKF::AttitudeSequentialUKF(Eigen::Vector4d quaternion_in,
                                             Eigen::Vector3d rate_in,
                                             Eigen::MatrixXd covariance_in,
                                             Eigen::Matrix3d acceleration_psd_in,
                                             double alpha_in, double beta_in,
                                             double kappa_in,
                                             std::set<std::string> record_in,
                                             bool fine_sensor_underweighting_in,
                                             bool fine_sensor_no_reading_update_in,
    PropagationOptions options_in)
    : AttitudeEstimator(std::move(quaternion_in), std::move(rate_in),
                        std::move(covariance_in),
                        std::move(acceleration_psd_in), std::move(record_in),
                        std::move(options_in)),
      alpha(alpha_in), beta(beta_in), kappa(kappa_in),
      ukf_params(alpha_in, beta_in, kappa_in),
      fine_sensor_underweighting(fine_sensor_underweighting_in),
      fine_sensor_no_reading_update(fine_sensor_no_reading_update_in) {
  if (covariance.rows() != COVARIANCE_SIZE) {
    throw std::invalid_argument("UKF covariance must be 6x6");
  }
  validate_ukf_params(alpha, beta, kappa);
}

State AttitudeSequentialUKF::predict(const State &state,
                                     const Eigen::Matrix3d &acceleration_psd,
                                     double dt, double alpha, double beta,
                                     double kappa) {
  require_nonzero_quaternion(state.quaternion);
  if (state.covariance.rows() != COVARIANCE_SIZE ||
      state.covariance.cols() != COVARIANCE_SIZE) {
    throw std::invalid_argument("UKF covariance must be 6x6");
  }
  Q q = quat(state.quaternion);
  Eigen::Vector3d w = state.rate;
  Matrix6 p = state.covariance;
  predict_fixed(q, w, p, acceleration_psd, dt, alpha, beta, kappa);
  return {vec(q), w, p};
}

State AttitudeSequentialUKF::predict_dynamics(const State &state,
                                const Eigen::Matrix3d &acceleration_psd,
                                double dt, const ProcessModel &model,
                                const ProcessInputs &inputs, double alpha,
                                double beta, double kappa) {
  require_nonzero_quaternion(state.quaternion);
  if (state.covariance.rows() != COVARIANCE_SIZE ||
      state.covariance.cols() != COVARIANCE_SIZE) {
    throw std::invalid_argument("UKF covariance must be 6x6");
  }
  Q q = quat(state.quaternion);
  Eigen::Vector3d w = state.rate;
  Matrix6 p = state.covariance;
  predict_fixed(q, w, p, acceleration_psd, dt, alpha, beta, kappa, &model,
                &inputs);
  return {vec(q), w, p};
}

State AttitudeSequentialUKF::step(const State &state,
                                  const Eigen::Matrix3d &acceleration_psd,
                                  double dt, const Eigen::VectorXd &readings,
                                  const std::vector<Sensor> &sensors,
                                  double alpha, double beta, double kappa,
                                  bool fine_sensor_underweighting, bool no_reading_update,
                                  bool sun_lit) {
  require_nonzero_quaternion(state.quaternion);
  if (state.covariance.rows() != COVARIANCE_SIZE ||
      state.covariance.cols() != COVARIANCE_SIZE) {
    throw std::invalid_argument("UKF covariance must be 6x6");
  }
  Q q = quat(state.quaternion);
  Eigen::Vector3d w = state.rate;
  Matrix6 p = state.covariance;
  step_impl(q, w, p, acceleration_psd, dt, readings, sensors, alpha, beta,
            kappa, fine_sensor_underweighting, no_reading_update, sun_lit,
            nullptr, 0);
  return {vec(q), w, p};
}

std::map<std::string, Eigen::MatrixXd>
AttitudeSequentialUKF::allocate_samples(Eigen::Index rows,
                                        const std::set<std::string> &fields) {
  return AttitudeMEKF::allocate_samples(rows, fields);
}

void AttitudeSequentialUKF::update_sample(
    State &current, const Eigen::Matrix3d &acceleration_psd, double dt,
    const Eigen::VectorXd &truth, const Eigen::VectorXd &readings,
    const std::vector<Sensor> &sensors,
    std::map<std::string, Eigen::MatrixXd> &output, Eigen::Index row,
    double alpha, double beta, double kappa, bool fine_sensor_underweighting,
    bool no_reading_update, bool sun_lit, const ProcessModel *model,
    const ProcessInputs *inputs) {
  update_sample(current, acceleration_psd, dt, truth, readings, sensors,
                detail::UKFDiagnostics(output), row, alpha, beta, kappa,
                fine_sensor_underweighting, no_reading_update, sun_lit, model,
                inputs);
}

void AttitudeSequentialUKF::update_sample(
    State &current, const Eigen::Matrix3d &acceleration_psd, double dt,
    const Eigen::VectorXd &truth, const Eigen::VectorXd &readings,
    const std::vector<Sensor> &sensors,
    const detail::UKFDiagnostics &output, Eigen::Index row,
    double alpha, double beta, double kappa, bool fine_sensor_underweighting,
    bool no_reading_update, bool sun_lit, const ProcessModel *model,
    const ProcessInputs *inputs) {
  if (current.covariance.rows() != COVARIANCE_SIZE ||
      current.covariance.cols() != COVARIANCE_SIZE) {
    throw std::invalid_argument("UKF covariance must be 6x6");
  }
  Q q = quat(current.quaternion);
  Eigen::Vector3d w = current.rate;
  Matrix6 p = current.covariance;
  step_impl(q, w, p, acceleration_psd, dt, readings, sensors, alpha, beta,
            kappa, fine_sensor_underweighting, no_reading_update, sun_lit,
            &output, row, model, inputs);

  current.quaternion = vec(q);
  current.rate = w;
  current.covariance = p;

  if (auto *it = output.attitude) {
    it->second.row(row) = current.quaternion.transpose();
  }
  if (auto *it = output.rate) {
    it->second.row(row) = current.rate.transpose();
  }
  if (auto *it = output.covariance) {
    Eigen::Index idx = 0;
    for (int i = 0; i < kDim; ++i) {
      for (int j = 0; j < kDim; ++j) {
        it->second(row, idx++) = p(i, j);
      }
    }
  }
  if (auto *it = output.attitude_covariance) {
    Eigen::Index idx = 0;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        it->second(row, idx++) = p(i, j);
      }
    }
  }
  if (auto *it = output.rate_covariance) {
    Eigen::Index idx = 0;
    for (int i = 3; i < kDim; ++i) {
      for (int j = 3; j < kDim; ++j) {
        it->second(row, idx++) = p(i, j);
      }
    }
  }
  if (auto *it = output.nees) {
    Vector6 error;
    error.head<3>() = logmap(quat(truth.head<4>()) * q.conjugate());
    error.tail<3>() = truth.segment<3>(4) - w;
    const double score = attitude_nees(p, error);
    it->second(row, 0) = score;
  }
}

std::map<std::string, Eigen::MatrixXd> AttitudeSequentialUKF::sample(
    const AttitudeSequentialUKF &estimator, const Eigen::VectorXd &times,
    const Eigen::MatrixXd &truth, const Eigen::MatrixXd &readings,
    const std::vector<Sensor> &sensors, double interval,
    const std::set<std::string> &fields) {
  if (!std::isfinite(interval) || interval <= 0.0 ||
      truth.rows() != times.size() || truth.cols() < 7 ||
      readings.rows() != times.size()) {
    throw std::invalid_argument(
        "invalid estimator sample trajectory or interval");
  }
  auto output = allocate_samples(times.size(), fields);
  const detail::UKFDiagnostics diagnostics(output);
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
                  sensors, diagnostics, row, estimator.alpha, estimator.beta,
                  estimator.kappa, estimator.fine_sensor_underweighting, false,
                  false);
    previous = time;
  }
  return output;
}

} // namespace omni::hardware::estimator
