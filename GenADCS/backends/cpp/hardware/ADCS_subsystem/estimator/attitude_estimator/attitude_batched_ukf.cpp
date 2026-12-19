#include "attitude_batched_ukf.hpp"
#include "../../../../helpers/math/rotations/attitude_math.hpp"
#include "../../../../helpers/math/time/time_grid.hpp"
#include "batched_ukf_diagnostics.hpp"
#include "direction_correction.hpp"
#include "filter_limits.hpp"
#include "innovation.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "correlation.hpp"

namespace omni::hardware::estimator {
namespace {

constexpr int kDim = AttitudeBatchedUKF::COVARIANCE_SIZE;
constexpr int kSigmaCount = 2 * kDim + 1;
constexpr int kStackMaxMeas = 48;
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
  // A zero-time propagation is the identity. Reconstructing a perfectly
  // known attitude through the quaternion mean can turn roundoff into
  // apparent variance and make a singular noiseless update look usable.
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
// cosine cut-off and the output clip. The two angles of a fine Sun or Earth
// sensor carry no field-of-view test: a sigma point is a hypothesis about the
// attitude, not a statement that the sensor saw the target. The finite
// reading is the gate, as in the sequential UKF.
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
    const double angle_x = std::atan2(direction[0], direction[2]);
    const double angle_y = std::atan2(direction[1], direction[2]);
    out[0] = angle_x + sensor.bias[0];
    out[1] = angle_y + sensor.bias[1];
    return out.allFinite();
  }
}

template <int M, typename DzBuf, typename ResBuf, typename RBuf>
bool append_direction_sensor(const Sensor &sensor,
                             const Eigen::Matrix<double, M, 1> &observed,
                             const SigmaQuats &q_pts, const SigmaWeights &w_m,
                             const SigmaWeights &w_c, DzBuf &dz_buf,
                             ResBuf &res_buf, RBuf &r_buf,
                             Eigen::Index &m_total) {
  const Q mount_q =
      (quat(sensor.misalignment) * quat(sensor.orientation)).normalized();
  const Eigen::Matrix3d mount_rot = mount_q.toRotationMatrix();

  Eigen::Matrix<double, kSigmaCount, M> z_pts;
  for (int k = 0; k < kSigmaCount; ++k) {
    Eigen::Matrix<double, M, 1> z_k;
    if (!direction_measurement_fixed<M>(sensor, mount_rot, q_pts[k], z_k,
                                        sensor.code != SENSOR_COARSE_SUN_SENSOR &&
                                            !latent_field(sensor))) {
      return false;
    }
    z_pts.row(k) = z_k.transpose();
  }

  r_buf.template block<M, M>(m_total, m_total) = sensor_noise_matrix<M>(sensor);
  const Eigen::Matrix<double, M, 1> z_mean =
      (w_m.transpose() * z_pts).transpose();
  dz_buf.template middleRows<M>(m_total) =
      (z_pts.rowwise() - z_mean.transpose()).transpose();
  res_buf.template segment<M>(m_total) = observed - z_mean;
  if constexpr (M == 1) {
    // Coarse Sun sensor: moments of the clipped reading. Far from the
    // limits this changes nothing.
    const CensoredTerms terms = coarse_sun_censoring(
        sensor, z_mean[0],
        w_c.dot(dz_buf.row(m_total).transpose().cwiseAbs2()), observed[0]);
    dz_buf.row(m_total) *= terms.slope;
    res_buf(m_total) = observed[0] - terms.expected;
    r_buf(m_total, m_total) = terms.noise;
  }

  m_total += M;
  return true;
}

// Fine Sun and Earth sensors, one at a time in sensor order, after the stacked
// update of the other sensors: sigma points are drawn again from the current
// estimate and carry no field-of-view test (the finite reading is the gate).
// This is the update of the sequential UKF. Diagnostics are those of the
// last sensor applied.
void fine_sensor_updates(Q &q, Eigen::Vector3d &w, Matrix6 &p,
                         const Eigen::VectorXd &readings,
                         const std::vector<Sensor> &sensors, double alpha,
                         double beta, double kappa,
                         const detail::BatchedUKFDiagnostics *output,
                         Eigen::Index row) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (std::size_t sensor_index = 0; sensor_index < sensors.size();
       ++sensor_index) {
    const Sensor &sensor = sensors[sensor_index];
    if (!sensor.enabled ||
        (sensor.code != SENSOR_FINE_SUN_SENSOR && sensor.code != SENSOR_FINE_EARTH_SENSOR)) {
      continue;
    }
    if (sensor.offset < 0 || sensor.offset + 2 > readings.size()) {
      throw std::invalid_argument("sensor reading offset is out of range");
    }
    const Eigen::Vector2d observed = readings.segment<2>(sensor.offset);
    if (!observed.allFinite()) {
      continue;
    }

    SigmaQuats q_pts;
    SigmaRates w_pts;
    SigmaWeights w_m, w_c;
    sigma_points(q, w, p, alpha, beta, kappa, q_pts, w_pts, w_m, w_c);
    SigmaDeviations dx_pts;
    state_deviations(q_pts, w_pts, q, w, dx_pts);

    const Q mount_q =
        (quat(sensor.misalignment) * quat(sensor.orientation)).normalized();
    const Eigen::Matrix3d mount_rot = mount_q.toRotationMatrix();
    Eigen::Matrix<double, kSigmaCount, 2> z_pts;
    bool all_finite = true;
    for (int k = 0; k < kSigmaCount; ++k) {
      Eigen::Vector2d z_k;
      if (!direction_measurement_fixed<2>(sensor, mount_rot, q_pts[k], z_k)) {
        all_finite = false;
        break;
      }
      z_pts.row(k) = z_k.transpose();
    }
    if (!all_finite) {
      report_skipped(sensor, "batched UKF sensor " + std::to_string(sensor_index),
                     "predicted measurement is not finite");
      continue;
    }

    Eigen::Vector2d z_mean, residual;
    Eigen::Matrix<double, kSigmaCount, 2> dz_pts;
    for (int j = 0; j < 2; ++j) {
      z_mean[j] = circular_mean(
          kSigmaCount, [&](int k) { return z_pts(k, j); },
          [&](int k) { return w_m[k]; }, z_pts(0, j));
      residual[j] = wrap_angle(observed[j] - z_mean[j]);
      for (int k = 0; k < kSigmaCount; ++k) {
        dz_pts(k, j) = wrap_angle(z_pts(k, j) - z_mean[j]);
      }
    }

    const Eigen::Matrix2d extra = smooth_fine_deviations(dz_pts, w_m);
    // A known attitude gives a constant bearing even when the rate varies.
    if (p.topLeftCorner<3, 3>().isZero(0.0)) {
      dz_pts.setZero();
    }
    Eigen::Matrix2d p_zz = dz_pts.transpose() * w_c.asDiagonal() * dz_pts +
                           (sensor_noise_matrix<2>(sensor) + extra);
    p_zz = (0.5 * (p_zz + p_zz.transpose())).eval();
    const Eigen::Matrix<double, kDim, 2> p_xz =
        dx_pts.transpose() * w_c.asDiagonal() * dz_pts;
    const auto solved = innovation_solve(p_zz, p_xz.transpose());
    if (!solved) {
      report_skipped(sensor, "batched UKF sensor " + std::to_string(sensor_index),
                     "innovation covariance is singular");
      continue;
    }
    const Eigen::Matrix<double, kDim, 2> gain = solved->transpose();
    const Vector6 delta = gain * residual;
    q = (expmap(delta.head<3>()) * q).normalized();
    w = w + delta.tail<3>();
    const Matrix6 p_raw = p - gain * p_zz * gain.transpose();
    Matrix6 reset = Matrix6::Identity();
    reset.topLeftCorner<3, 3>() = so3_left_jacobian(delta.head<3>());
    const Matrix6 p_next = reset * p_raw * reset.transpose();
    p = 0.5 * (p_next + p_next.transpose());

    if (output == nullptr) {
      continue;
    }
    if (auto *it = output->innovation) {
      it->second.row(row).setConstant(nan);
      for (int j = 0; j < 2; ++j) {
        it->second(row, j) = residual[j];
      }
    }
    if (auto *it = output->innovation_covariance) {
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          it->second(row, 3 * i + j) = (i < 2 && j < 2) ? p_zz(i, j) : nan;
        }
      }
    }
    if (auto *it = output->nis) {
      it->second(row, 0) = innovation_nis(p_zz, residual);
    }
    if (auto *it = output->residual) {
      it->second.row(row).setConstant(nan);
      Eigen::Vector2d post_pred;
      if (direction_measurement_fixed<2>(sensor, mount_rot, q, post_pred)) {
        for (int j = 0; j < 2; ++j) {
          it->second(row, j) = wrap_angle(observed[j] - post_pred[j]);
        }
      }
    }
    if (auto *it = output->gain) {
      for (int i = 0; i < kDim; ++i) {
        for (int j = 0; j < 3; ++j) {
          it->second(row, 3 * i + j) = j < 2 ? gain(i, j) : nan;
        }
      }
    }
  }
}

template <int MaxMeas>
void step_impl_capacity(Q &q, Eigen::Vector3d &w, Matrix6 &p,
                        const Eigen::Matrix3d &acceleration_psd, double dt,
                        const Eigen::VectorXd &readings,
                        const std::vector<Sensor> &sensors, double alpha,
                        double beta, double kappa,
                        const detail::BatchedUKFDiagnostics *output,
                        Eigen::Index row, Eigen::Index max_meas,
                        const ProcessModel *model, const ProcessInputs *inputs) {
  predict_fixed(q, w, p, acceleration_psd, dt, alpha, beta, kappa, model,
                inputs);

  if (sensors.empty()) {
    return;
  }

  SigmaQuats q_pts;
  SigmaRates w_pts;
  SigmaWeights w_m, w_c;
  sigma_points(q, w, p, alpha, beta, kappa, q_pts, w_pts, w_m, w_c);
  SigmaDeviations dx_pts;
  state_deviations(q_pts, w_pts, q, w, dx_pts);
  // Multiplying q by its conjugate can leave a few ulps in the vector
  // part. For a deterministic attitude the cross-covariance is exactly zero.
  if (p.topLeftCorner<3, 3>().isZero(0.0)) {
    dx_pts.leftCols<3>().setZero();
  }

  using DzBuf = Eigen::Matrix<double, Eigen::Dynamic, kSigmaCount,
                              Eigen::ColMajor, MaxMeas, kSigmaCount>;
  using ResBuf =
      Eigen::Matrix<double, Eigen::Dynamic, 1, Eigen::ColMajor, MaxMeas, 1>;
  using MeasMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                Eigen::ColMajor, MaxMeas, MaxMeas>;

  DzBuf dz_buf(max_meas, kSigmaCount);
  ResBuf res_buf(max_meas);
  MeasMat r_buf = MeasMat::Zero(max_meas, max_meas);
  Eigen::Index m_total = 0;
  // (sensor index, first row, width) of each stacked measurement block.
  std::vector<std::array<Eigen::Index, 3>> blocks;
  std::vector<Eigen::Index> discarded;

  for (std::size_t sensor_index = 0; sensor_index < sensors.size();
       ++sensor_index) {
    const Sensor &sensor = sensors[sensor_index];
    if (!sensor.enabled || sensor.code < SENSOR_GYROSCOPE ||
        sensor.code > SENSOR_FINE_EARTH_SENSOR) {
      continue;
    }
    const Eigen::Index block_start = m_total;
    const Eigen::Index obs_width = sensor_width(sensor.code);
    if (sensor.offset < 0 || sensor.offset + obs_width > readings.size()) {
      throw std::invalid_argument("sensor reading offset is out of range");
    }
    const auto observed_seg = readings.segment(sensor.offset, obs_width);
    if (sensor.code == SENSOR_AUTONOMOUS_STAR_TRACKER && (observed_seg.array() == 0.0).all()) {
      continue;
    }
    if (!observed_seg.allFinite()) {
      continue;
    }
    if (sensor.code == SENSOR_FINE_SUN_SENSOR || sensor.code == SENSOR_FINE_EARTH_SENSOR) {
      // Applied one at a time after the stacked update (fine_sensor_updates).
      continue;
    }

    if (sensor.code == SENSOR_GYROSCOPE) {
      const Eigen::Vector3d observed = observed_seg;
      const Q mount_q =
          (quat(sensor.misalignment) * quat(sensor.orientation)).normalized();
      const Eigen::Matrix3d mount = mount_q.toRotationMatrix();

      // A fixed bias shifts only the mean. Rotate deviations directly.
      const Eigen::Vector3d z_mean = mount * w + sensor.bias;
      dz_buf.template middleRows<3>(m_total) = mount * dx_pts.rightCols<3>().transpose();
      res_buf.template segment<3>(m_total) = observed - z_mean;
      r_buf.template block<3, 3>(m_total, m_total) =
          sensor_noise_matrix<3>(sensor);
      m_total += 3;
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
      for (int k = 0; k < kSigmaCount; ++k) {
        dz_buf.template block<3, 1>(m_total, k) =
            logmap(z_pts[k] * z_mean_conj);
      }
      const Q obs_q = quat(observed).normalized();
      res_buf.template segment<3>(m_total) = logmap(obs_q * z_mean_conj);
      r_buf.template block<3, 3>(m_total, m_total) =
          sensor_noise_matrix<3>(sensor);
      m_total += 3;
    } else {
      bool appended = false;
      if (sensor.code == SENSOR_MAGNETOMETER) {
        const Eigen::Vector3d observed = observed_seg;
        appended = append_direction_sensor<3>(sensor, observed, q_pts, w_m,
                                              w_c, dz_buf, res_buf, r_buf,
                                              m_total);
      } else {
        const Eigen::Matrix<double, 1, 1> observed = observed_seg;
        appended = append_direction_sensor<1>(sensor, observed, q_pts, w_m,
                                              w_c, dz_buf, res_buf, r_buf,
                                              m_total);
      }
      if (!appended) {
        report_skipped(sensor, "batched UKF sensor " + std::to_string(sensor_index),
                       "predicted measurement is not finite");
      }
    }
    if (m_total > block_start && saturated_vector(sensor, observed_seg)) {
      Eigen::Matrix<double, kSigmaCount, 3> dz =
          dz_buf.template middleRows<3>(block_start).transpose();
      auto residual = res_buf.template segment<3>(block_start);
      auto noise = r_buf.template block<3, 3>(block_start, block_start);
      const auto adjustment =
          condition_sigma(sensor, observed_seg, w_c, dz, residual, noise, false);
      if (!adjustment.any()) {
        m_total = block_start;
        r_buf.template block<3, 3>(block_start, block_start).setZero();
        continue;
      }
      dz_buf.template middleRows<3>(block_start) = dz.transpose();
      for (int i = 0; i < 3; ++i)
        if (!adjustment.keep[i])
          discarded.push_back(block_start + i);
    }
    if (m_total > block_start) {
      blocks.push_back({static_cast<Eigen::Index>(sensor_index), block_start,
                        m_total - block_start});
    }
  }

  if (m_total > 0) {
    const auto dz_t = dz_buf.topRows(m_total);
    const auto r_all = r_buf.topLeftCorner(m_total, m_total);

    Eigen::MatrixXd p_zz = dz_t * w_c.asDiagonal() * dz_t.transpose() + r_all;
    p_zz = (0.5 * (p_zz + p_zz.transpose())).eval();
    Eigen::MatrixXd p_xz =
        dx_pts.transpose() * w_c.asDiagonal() * dz_t.transpose();
    Eigen::VectorXd res_all = res_buf.head(m_total);

    auto solved = innovation_solve(p_zz, p_xz.transpose());
    std::vector<Eigen::Index> rows;
    if (!solved) {
      // Drop only the offending sensors: keep each block, in sensor order,
      // while the kept rows still pass the shared singular test.
      for (const auto &block : blocks) {
        std::vector<Eigen::Index> trial = rows;
        for (Eigen::Index k = 0; k < block[2]; ++k)
          trial.push_back(block[1] + k);
        const Eigen::Index n = static_cast<Eigen::Index>(trial.size());
        Eigen::MatrixXd sub(n, n);
        for (Eigen::Index a = 0; a < n; ++a)
          for (Eigen::Index b = 0; b < n; ++b)
            sub(a, b) = p_zz(trial[a], trial[b]);
        if (innovation_solve(sub, Eigen::MatrixXd::Zero(n, 1))) {
          rows = std::move(trial);
        } else {
          report_skipped(sensors[static_cast<std::size_t>(block[0])],
                         "batched UKF sensor " + std::to_string(block[0]),
                         "innovation covariance is singular");
        }
      }
      if (rows.empty()) {
        return;
      }
      const Eigen::Index n = static_cast<Eigen::Index>(rows.size());
      Eigen::MatrixXd kept_zz(n, n);
      Eigen::MatrixXd kept_xz(kDim, n);
      Eigen::VectorXd kept_res(n);
      for (Eigen::Index a = 0; a < n; ++a) {
        kept_res[a] = res_all[rows[a]];
        kept_xz.col(a) = p_xz.col(rows[a]);
        for (Eigen::Index b = 0; b < n; ++b)
          kept_zz(a, b) = p_zz(rows[a], rows[b]);
      }
      p_zz = std::move(kept_zz);
      p_xz = std::move(kept_xz);
      res_all = std::move(kept_res);
      m_total = n;
      solved = innovation_solve(p_zz, p_xz.transpose());
      if (!solved) {
        return;
      }
    }
    const Eigen::MatrixXd gain = solved->transpose();
    const Vector6 delta = gain * res_all;
    const Matrix6 p_prior = p;

    q = (expmap(delta.head<3>()) * q).normalized();
    w = w + delta.tail<3>();

    Matrix6 p_raw;
    // A retained gyro can remove almost the entire rate prior. Form the
    // covariance of corrected sigma errors plus independent sensor noise.
    // For a linear measurement this is precisely the Joseph update.
    const auto kept = [&](const auto &block) {
      return rows.empty() || std::binary_search(rows.begin(), rows.end(), block[1]);
    };
    if (std::any_of(blocks.begin(), blocks.end(), [&](const auto &block) {
          return kept(block) && sensors[block[0]].code == SENSOR_GYROSCOPE;
        })) {
      auto errors = dx_pts.eval();
      Matrix6 noise = Matrix6::Zero();
      Eigen::Index col = 0;
      for (const auto &block : blocks) {
        if (!kept(block))
          continue;
        const auto start = block[1], width = block[2];
        const auto k = gain.middleCols(col, width);
        errors -= dz_t.middleRows(start, width).transpose() * k.transpose();
        noise += k * r_all.block(start, start, width, width) * k.transpose();
        col += width;
      }
      p_raw = errors.transpose() * w_c.asDiagonal() * errors + noise;
    } else {
      p_raw = p - gain * p_zz * gain.transpose();
    }
    Matrix6 reset = Matrix6::Identity();
    reset.topLeftCorner<3, 3>() = so3_left_jacobian(delta.head<3>());
    const Matrix6 p_next = reset * p_raw * reset.transpose();
    p = 0.5 * (p_next + p_next.transpose());

    if (output != nullptr) {
      const double nan = std::numeric_limits<double>::quiet_NaN();
      const Eigen::Index diag_w = std::min<Eigen::Index>(3, m_total);
      if (auto *it = output->innovation) {
        it->second.row(row).setConstant(nan);
        it->second.row(row).head(diag_w) = res_all.head(diag_w).transpose();
      }
      if (auto *it = output->innovation_covariance) {
        Eigen::Matrix3d block = Eigen::Matrix3d::Constant(nan);
        block.topLeftCorner(diag_w, diag_w) =
            p_zz.topLeftCorner(diag_w, diag_w);
        Eigen::Index idx = 0;
        for (int i = 0; i < 3; ++i) {
          for (int j = 0; j < 3; ++j) {
            it->second(row, idx++) = block(i, j);
          }
        }
      }
      if (auto *it = output->nis) {
        it->second(row, 0) = innovation_nis(p_zz, res_all);
      }
      if (auto *it = output->residual) {
        const auto p_inv_xz = innovation_solve(p_prior, p_xz);
        if (!p_inv_xz) {
          it->second.row(row).setConstant(nan);
        } else {
          const Eigen::VectorXd post_res =
              res_all - p_inv_xz->transpose() * delta;
          it->second.row(row).setConstant(nan);
          it->second.row(row).head(diag_w) = post_res.head(diag_w).transpose();
        }
      }
      if (!discarded.empty()) {
        SaturationAdjustment adjustment;
        for (Eigen::Index i = 0; i < diag_w; ++i) {
          const auto original = rows.empty() ? i : rows[i];
          adjustment.keep[i] = !std::binary_search(discarded.begin(), discarded.end(), original);
        }
        adjustment.mask(row, *output);
      }
      if (auto *it = output->gain) {
        Eigen::Matrix<double, kDim, 3> block =
            Eigen::Matrix<double, kDim, 3>::Constant(nan);
        block.leftCols(diag_w) = gain.leftCols(diag_w);
        Eigen::Index idx = 0;
        for (int i = 0; i < kDim; ++i) {
          for (int j = 0; j < 3; ++j) {
            it->second(row, idx++) = block(i, j);
          }
        }
      }
    }
  }
}

void step_impl(Q &q, Eigen::Vector3d &w, Matrix6 &p,
               const Eigen::Matrix3d &acceleration_psd, double dt,
               const Eigen::VectorXd &readings,
               const std::vector<Sensor> &sensors, double alpha, double beta,
               double kappa, const detail::BatchedUKFDiagnostics *output,
               Eigen::Index row, const ProcessModel *model = nullptr,
               const ProcessInputs *inputs = nullptr) {
  const Eigen::Index max_meas = 3 * static_cast<Eigen::Index>(sensors.size());
  if (max_meas <= kStackMaxMeas) {
    step_impl_capacity<kStackMaxMeas>(q, w, p, acceleration_psd, dt, readings,
                                      sensors, alpha, beta, kappa, output, row,
                                      max_meas, model, inputs);
  } else {
    step_impl_capacity<Eigen::Dynamic>(q, w, p, acceleration_psd, dt, readings,
                                       sensors, alpha, beta, kappa, output, row,
                                       max_meas, model, inputs);
  }
  fine_sensor_updates(q, w, p, readings, sensors, alpha, beta, kappa, output,
                      row);
}

} // namespace

AttitudeBatchedUKF::AttitudeBatchedUKF(Eigen::Vector4d quaternion_in,
                                       Eigen::Vector3d rate_in,
                                       Eigen::MatrixXd covariance_in,
                                       Eigen::Matrix3d acceleration_psd_in,
                                       double alpha_in, double beta_in,
                                       double kappa_in,
                                       std::set<std::string> record_in,
                         PropagationOptions options_in)
    : AttitudeEstimator(std::move(quaternion_in), std::move(rate_in),
                        std::move(covariance_in),
                        std::move(acceleration_psd_in), std::move(record_in),
                        std::move(options_in)),
      alpha(alpha_in), beta(beta_in), kappa(kappa_in),
      ukf_params(alpha_in, beta_in, kappa_in) {
  if (covariance.rows() != COVARIANCE_SIZE) {
    throw std::invalid_argument("UKF covariance must be 6x6");
  }
  validate_ukf_params(alpha, beta, kappa);
}

State AttitudeBatchedUKF::predict(const State &state,
                                  const Eigen::Matrix3d &acceleration_psd,
                                  double dt, double alpha, double beta,
                                  double kappa) {
  require_nonzero_quaternion(state.quaternion);
  if (state.covariance.rows() != COVARIANCE_SIZE ||
      state.covariance.cols() != COVARIANCE_SIZE) {
    throw std::invalid_argument("UKF covariance must be 6x6");
  }
  if (!state.covariance.allFinite()) {
    throw EstimatorFailure("UKF covariance must be finite");
  }
  Q q = quat(state.quaternion);
  Eigen::Vector3d w = state.rate;
  Matrix6 p = state.covariance;
  predict_fixed(q, w, p, acceleration_psd, dt, alpha, beta, kappa);
  return {vec(q), w, p};
}

State AttitudeBatchedUKF::predict_dynamics(const State &state,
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

State AttitudeBatchedUKF::step(const State &state,
                               const Eigen::Matrix3d &acceleration_psd,
                               double dt, const Eigen::VectorXd &readings,
                               const std::vector<Sensor> &sensors,
                               double alpha, double beta, double kappa) {
  require_nonzero_quaternion(state.quaternion);
  if (state.covariance.rows() != COVARIANCE_SIZE ||
      state.covariance.cols() != COVARIANCE_SIZE) {
    throw std::invalid_argument("UKF covariance must be 6x6");
  }
  Q q = quat(state.quaternion);
  Eigen::Vector3d w = state.rate;
  Matrix6 p = state.covariance;
  step_impl(q, w, p, acceleration_psd, dt, readings, sensors, alpha, beta,
            kappa, nullptr, 0);
  return {vec(q), w, p};
}

std::map<std::string, Eigen::MatrixXd>
AttitudeBatchedUKF::allocate_samples(Eigen::Index rows,
                                     const std::set<std::string> &fields) {
  return AttitudeMEKF::allocate_samples(rows, fields);
}

void AttitudeBatchedUKF::update_sample(
    State &current, const Eigen::Matrix3d &acceleration_psd, double dt,
    const Eigen::VectorXd &truth, const Eigen::VectorXd &readings,
    const std::vector<Sensor> &sensors,
    std::map<std::string, Eigen::MatrixXd> &output, Eigen::Index row,
    double alpha, double beta, double kappa, const ProcessModel *model,
    const ProcessInputs *inputs) {
  detail::BatchedUKFDiagnostics(output).update_sample(
      current, acceleration_psd, dt, truth, readings, sensors, row, alpha,
      beta, kappa, model, inputs);
}

detail::UKFDiagnostics::UKFDiagnostics(Rows &output) {
  auto find = [&](const char *name) -> Field * {
    const auto it = output.find(name);
    return it == output.end() ? nullptr : &*it;
  };
  innovation = find("measurement_innovation");
  innovation_covariance = find("measurement_innovation_covariance");
  nis = find("normalized_innovation_squared");
  residual = find("measurement_residual");
  gain = find("kalman_gain");
  attitude = find("estimated_attitude");
  rate = find("estimated_rate");
  covariance = find("estimated_covariance");
  attitude_covariance = find("estimated_attitude_covariance");
  rate_covariance = find("estimated_rate_covariance");
  nees = find("normalized_estimation_error_squared");
}

void detail::BatchedUKFDiagnostics::update_sample(
    State &current, const Eigen::Matrix3d &acceleration_psd, double dt,
    const Eigen::VectorXd &truth, const Eigen::VectorXd &readings,
    const std::vector<Sensor> &sensors, Eigen::Index row, double alpha,
    double beta, double kappa, const ProcessModel *model,
    const ProcessInputs *inputs) const {
  if (current.covariance.rows() != kDim || current.covariance.cols() != kDim) {
    throw std::invalid_argument("UKF covariance must be 6x6");
  }
  Q q = quat(current.quaternion);
  Eigen::Vector3d w = current.rate;
  Matrix6 p = current.covariance;
  step_impl(q, w, p, acceleration_psd, dt, readings, sensors, alpha, beta,
            kappa, this, row, model, inputs);

  current.quaternion = vec(q);
  current.rate = w;
  current.covariance = p;

  if (auto *it = attitude) {
    it->second.row(row) = current.quaternion.transpose();
  }
  if (auto *it = rate) {
    it->second.row(row) = current.rate.transpose();
  }
  if (auto *it = covariance) {
    Eigen::Index idx = 0;
    for (int i = 0; i < kDim; ++i) {
      for (int j = 0; j < kDim; ++j) {
        it->second(row, idx++) = p(i, j);
      }
    }
  }
  if (auto *it = attitude_covariance) {
    Eigen::Index idx = 0;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        it->second(row, idx++) = p(i, j);
      }
    }
  }
  if (auto *it = rate_covariance) {
    Eigen::Index idx = 0;
    for (int i = 3; i < kDim; ++i) {
      for (int j = 3; j < kDim; ++j) {
        it->second(row, idx++) = p(i, j);
      }
    }
  }
  if (auto *it = nees) {
    Vector6 error;
    error.head<3>() = logmap(quat(truth.head<4>()) * q.conjugate());
    error.tail<3>() = truth.segment<3>(4) - w;
    const double score = attitude_nees(p, error);
    it->second(row, 0) = score;
  }
}

std::map<std::string, Eigen::MatrixXd> AttitudeBatchedUKF::sample(
    const AttitudeBatchedUKF &estimator, const Eigen::VectorXd &times,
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
  const detail::BatchedUKFDiagnostics diagnostics(output);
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
    diagnostics.update_sample(
        current, estimator.acceleration_psd, time - previous,
        truth.row(row).transpose(), readings.row(row).transpose(), sensors,
        row, estimator.alpha, estimator.beta, estimator.kappa);
    previous = time;
  }
  return output;
}

} // namespace omni::hardware::estimator
