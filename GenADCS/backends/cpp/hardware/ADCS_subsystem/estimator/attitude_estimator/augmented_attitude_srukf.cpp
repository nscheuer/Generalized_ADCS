#include "augmented_attitude_srukf.hpp"
#include "innovation.hpp"
#include "../../../../helpers/math/time/time_grid.hpp"
#include "augmented_diagnostics.hpp"
#include <Eigen/QR>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace omni::hardware::estimator {
namespace {

using detail::Q;

// Bound the row sums of |L^-1 D| by forward substitution, D^2 = diag(P).
// Their squared sum bounds the inverse correlation spectral norm. If this
// cannot certify a minimum eigenvalue above 1e-8, recheck P as usual.
void retain_factor(Eigen::MatrixXd *live, Eigen::MatrixXd &lower, const Eigen::MatrixXd &p) {
  if (!live)
    return;
  live->resize(0, 0);
  Eigen::VectorXd bound(lower.rows());
  double total = 0.0;
  for (Eigen::Index i = 0; i < lower.rows(); ++i) {
    if (!(lower(i, i) > 0.0 && p(i, i) > 0.0))
      return;
    double row = std::sqrt(p(i, i));
    for (Eigen::Index j = 0; j < i; ++j)
      row += std::abs(lower(i, j)) * bound(j);
    bound(i) = row / lower(i, i);
    total += bound(i) * bound(i);
    if (!(total < 1e8))
      return;
  }
  live->swap(lower);
}

Eigen::MatrixXd take_factor(const Eigen::MatrixXd &p, Eigen::MatrixXd *live) {
  if (!live || live->rows() != p.rows() || live->cols() != p.cols())
    return detail::cholesky_psd_dyn(p);
  Eigen::MatrixXd factor;
  live->swap(factor);
  return factor;
}

Eigen::MatrixXd cholupdate_dyn(const Eigen::MatrixXd &s_mat,
                               const Eigen::VectorXd &vec, double sign,
                               bool innovation = false) {
  const Eigen::Index n = s_mat.rows();
  const auto fallback = [&]() -> Eigen::MatrixXd {
    const Eigen::MatrixXd raw = s_mat * s_mat.transpose() +
                               sign * (vec * vec.transpose());
    if (innovation && innovation_singular(raw)) {
      throw std::invalid_argument("innovation covariance is singular");
    }
    return detail::cholesky_psd_dyn(raw);
  };
  Eigen::MatrixXd out = s_mat;
  Eigen::VectorXd x = vec;
  for (Eigen::Index k = 0; k < n; ++k) {
    const double diag = out(k, k);
    if (std::abs(diag) < 1.0e-15) {
      return fallback();
    }
    const double r2 = diag * diag + sign * x[k] * x[k];
    if (r2 <= 1.0e-30) {
      return fallback();
    }
    const double r = std::sqrt(r2);
    const double c = r / diag;
    const double s = x[k] / diag;
    out(k, k) = r;
    for (Eigen::Index j = k + 1; j < n; ++j) {
      out(j, k) = (out(j, k) + sign * s * x[j]) / c;
      x[j] = c * x[j] - s * out(j, k);
    }
  }
  return out;
}

Eigen::MatrixXd qr_lower_triangular_dyn(const Eigen::MatrixXd &compound) {
  const Eigen::Index cols = compound.cols();
  Eigen::HouseholderQR<Eigen::MatrixXd> qr(compound);
  const Eigen::MatrixXd r =
      qr.matrixQR().topLeftCorner(cols, cols).triangularView<Eigen::Upper>();
  Eigen::MatrixXd s = r.transpose();
  for (Eigen::Index i = 0; i < cols; ++i) {
    if (s(i, i) < 0.0) {
      s.col(i) = -s.col(i);
    }
  }
  return s;
}

Eigen::MatrixXd sensor_noise_sqrt_dyn(const Sensor &sensor, int meas_width) {
  if (sensor.code == SENSOR_COARSE_SUN_SENSOR) {
    Eigen::MatrixXd s_r(1, 1);
    s_r(0, 0) = std::abs(sensor.noise_std);
    return s_r;
  }
  return sensor.noise_cholesky.topLeftCorner(meas_width, meas_width);
}

void predict_sqrt_augmented(Q &q, Eigen::Vector3d &w, Eigen::VectorXd &aug_state,
                            Eigen::MatrixXd &s_mat, const Eigen::Matrix3d &acceleration_psd,
                            const Eigen::VectorXd &aug_psd, const AugmentedLayout &aug_meta,
                            const Eigen::Matrix3d &nominal_inertia,
                            const Eigen::Vector3d &applied_torque,
                            const Eigen::Vector3d &wheel_momentum,
                            const Eigen::Vector3d &mag_field_i, double dt, double alpha,
                            double beta, double kappa, AugmentedProcess *process = nullptr) {
  if (!std::isfinite(dt) || dt < 0.0) {
    throw std::invalid_argument("dt must be nonnegative");
  }
  if (dt == 0.0) {
    return;
  }
  const Eigen::Index n_total = s_mat.rows();
  std::vector<Q> q_pts;
  Eigen::MatrixXd w_pts, aug_pts;
  Eigen::VectorXd w_m, w_c;
  detail::sigma_points_from_factor_augmented(q, w, aug_state, s_mat, alpha,
                                             beta, kappa, q_pts, w_pts, aug_pts,
                                             w_m, w_c);
  const Eigen::Index count = static_cast<Eigen::Index>(q_pts.size());

  Q q_mean;
  Eigen::Vector3d w_mean;
  Eigen::VectorXd aug_mean;
  Eigen::MatrixXd deviations;
  detail::propagate_sigma_points_augmented(
      q_pts, w_pts, aug_pts, w_m, aug_meta, nominal_inertia, applied_torque,
      wheel_momentum, mag_field_i, dt, q_mean, w_mean, aug_mean, deviations,
      process);

  const Eigen::MatrixXd noise =
      process ? process->noise(detail::vec(q), w, aug_state, acceleration_psd, aug_psd, dt)
              : detail::build_process_noise_augmented(acceleration_psd, aug_psd, dt);
  const bool has_noise = dt > 0.0 && noise.cwiseAbs().maxCoeff() > 0.0;
  const Eigen::Index rows = (count - 1) + (has_noise ? n_total : 0);
  Eigen::MatrixXd compound(rows, n_total);
  for (Eigen::Index k = 1; k < count; ++k) {
    compound.row(k - 1) = std::sqrt(w_c[k]) * deviations.row(k);
  }
  if (has_noise) {
    const Eigen::MatrixXd s_q = detail::cholesky_psd_dyn(noise);
    compound.bottomRows(n_total) = s_q.transpose();
  }
  Eigen::MatrixXd s_pred = qr_lower_triangular_dyn(compound);
  const double sign0 = (w_c[0] >= 0.0) ? 1.0 : -1.0;
  s_pred = cholupdate_dyn(
      s_pred, std::sqrt(std::abs(w_c[0])) * deviations.row(0).transpose(),
      sign0);

  q = q_mean;
  w = w_mean;
  aug_state = std::move(aug_mean);
  s_mat = std::move(s_pred);
}

void correct_srukf_augmented(Q &q, Eigen::Vector3d &w, Eigen::VectorXd &aug_state,
                             Eigen::MatrixXd &s_mat, const Eigen::MatrixXd &dx_pts,
                             const Eigen::MatrixXd &dz_pts, const Eigen::VectorXd &w_c,
                             const Eigen::MatrixXd &s_r, const Eigen::VectorXd &residual,
                             const AugmentedLayout &aug_meta,
                             detail::UnscentedMeasurement *measurement) {
  const Eigen::Index count = dz_pts.rows();
  const Eigen::Index m = dz_pts.cols();
  const Eigen::Index n_total = s_mat.rows();
  const Eigen::Index n_aug = aug_state.size();

  Eigen::MatrixXd compound(count - 1 + m, m);
  for (Eigen::Index k = 1; k < count; ++k) {
    compound.row(k - 1) = std::sqrt(w_c[k]) * dz_pts.row(k);
  }
  compound.bottomRows(m) = s_r.transpose();
  Eigen::MatrixXd s_z = qr_lower_triangular_dyn(compound);

  const double sign0 = (w_c[0] >= 0.0) ? 1.0 : -1.0;
  s_z = cholupdate_dyn(
      s_z, std::sqrt(std::abs(w_c[0])) * dz_pts.row(0).transpose(), sign0,
      /*innovation=*/true);

  if (sqrt_factor_singular(s_z)) {
    throw std::invalid_argument("innovation covariance is singular");
  }

  const Eigen::MatrixXd p_xz = dx_pts.transpose() * w_c.asDiagonal() * dz_pts;
  const Eigen::MatrixXd y_solve =
      s_z.triangularView<Eigen::Lower>().solve(p_xz.transpose());
  Eigen::MatrixXd gain =
      s_z.transpose().triangularView<Eigen::Upper>().solve(y_solve).transpose();
  if (!gain.allFinite()) {
    throw std::invalid_argument("non-finite Kalman gain");
  }

  const Eigen::VectorXd delta = gain * residual;
  const Q q_next = (detail::expmap(delta.head<3>()) * q).normalized();
  const Eigen::Vector3d w_next = w + delta.segment<3>(3);
  Eigen::VectorXd aug_next =
      n_aug > 0 ? Eigen::VectorXd(aug_state + delta.tail(n_aug))
                : Eigen::VectorXd(0);
  detail::clamp_inertia_augmented(aug_next, aug_meta);

  const Eigen::MatrixXd u_mat = gain * s_z;
  Eigen::MatrixXd s_raw = s_mat;
  for (Eigen::Index j = 0; j < m; ++j) {
    s_raw = cholupdate_dyn(s_raw, u_mat.col(j), -1.0);
  }

  Eigen::MatrixXd reset = Eigen::MatrixXd::Identity(n_total, n_total);
  reset.topLeftCorner<3, 3>() = detail::so3_left_jacobian(delta.head<3>());
  const Eigen::MatrixXd s_next =
      qr_lower_triangular_dyn((reset * s_raw).transpose());

  q = q_next;
  w = w_next;
  aug_state = std::move(aug_next);
  s_mat = s_next;
  if (measurement) {
    measurement->gain = std::move(gain);
    measurement->innovation = std::move(s_z);
  }
}

} // namespace

AugmentedAttitudeSRUKF::AugmentedAttitudeSRUKF(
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
    double alpha_in, double beta_in, std::optional<double> kappa_in,
    std::set<std::string> record_in, const std::string &propagation,
    std::vector<std::string> disturbance_torques, std::optional<Eigen::VectorXd> control_noise,
    bool fine_sensor_underweighting_in)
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
      estimate_external_torque(estimate_external_torque_in), inertia(std::move(inertia_in)),
      alpha(alpha_in), beta(beta_in), kappa(detail::resolve_kappa(kappa_in, covariance.rows())),
      ukf_params(alpha_in, beta_in, kappa),
      fine_sensor_underweighting(fine_sensor_underweighting_in) {
  if (options.propagation == Propagation::constant_rate &&
      (estimate_inertia || estimate_residual_dipole || estimate_external_torque))
    throw std::invalid_argument("physical parameter estimation requires dynamics");
  if (sensor_bias_psd_is_scalar) {
    if (!std::isfinite(sensor_bias_psd_scalar) ||
        sensor_bias_psd_scalar < 0.0) {
      throw std::invalid_argument(
          "sensor_bias_psd must be finite and nonnegative");
    }
  } else {
    if (!sensor_bias_psd_vec.allFinite() ||
        (sensor_bias_psd_vec.array() < 0.0).any()) {
      throw std::invalid_argument(
          "sensor_bias_psd must be finite and nonnegative");
    }
  }
  if (initial_sensor_bias.has_value() && !initial_sensor_bias->allFinite()) {
    throw std::invalid_argument("initial_sensor_bias must be finite");
  }

  if (estimate_inertia) {
    if (!initial_inertia_in.has_value() || !initial_inertia_in->allFinite()) {
      throw std::invalid_argument(
          "initial_inertia is required and must be finite when "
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
    initial_residual_dipole = initial_residual_dipole_in.has_value()
                                  ? *initial_residual_dipole_in
                                  : Eigen::Vector3d::Zero();
    if (!initial_residual_dipole.allFinite()) {
      throw std::invalid_argument(
          "initial_residual_dipole must be a finite 3-vector");
    }
    if (!residual_dipole_psd_in.allFinite() ||
        (residual_dipole_psd_in.array() < 0.0).any()) {
      throw std::invalid_argument(
          "residual_dipole_psd must be finite and nonnegative");
    }
    residual_dipole_psd = residual_dipole_psd_in;
  } else {
    initial_residual_dipole.setZero();
    residual_dipole_psd.setZero();
  }

  if (estimate_external_torque) {
    initial_external_torque = initial_external_torque_in.has_value()
                                  ? *initial_external_torque_in
                                  : Eigen::Vector3d::Zero();
    if (!initial_external_torque.allFinite()) {
      throw std::invalid_argument(
          "initial_external_torque must be a finite 3-vector");
    }
    if (!external_torque_psd_in.allFinite() ||
        (external_torque_psd_in.array() < 0.0).any()) {
      throw std::invalid_argument(
          "external_torque_psd must be finite and nonnegative");
    }
    external_torque_psd = external_torque_psd_in;
  } else {
    initial_external_torque.setZero();
    external_torque_psd.setZero();
  }

  if (inertia.has_value()) {
    if (!inertia->allFinite() ||
        !inertia->isApprox(inertia->transpose(), 1e-8)) {
      throw std::invalid_argument(
          "inertia must be a finite symmetric 3x3 matrix");
    }
  }

  const Eigen::Index min_aug = (estimate_inertia ? 6 : 0) +
                               (estimate_residual_dipole ? 3 : 0) +
                               (estimate_external_torque ? 3 : 0);
  if (covariance.rows() < 6 + min_aug) {
    throw std::invalid_argument(
        "covariance is smaller than required for configured augmented blocks");
  }

  detail::validate_aug_ukf_params(alpha, beta, kappa, covariance.rows());
}

AugmentedConfig AugmentedAttitudeSRUKF::build_augmented_config(
    const std::vector<Sensor> &sensors,
    std::optional<Eigen::Matrix3d> satellite_inertia) const {
  return detail::build_augmented_config_impl(
      covariance, sensor_bias_psd_is_scalar, sensor_bias_psd_scalar,
      sensor_bias_psd_vec, initial_sensor_bias, estimate_inertia,
      initial_inertia, inertia_psd, estimate_residual_dipole,
      initial_residual_dipole, residual_dipole_psd, estimate_external_torque,
      initial_external_torque, external_torque_psd, inertia, sensors,
      satellite_inertia);
}

AugmentedState AugmentedAttitudeSRUKF::predict_augmented_srukf(
    const Eigen::Vector4d &q_in, const Eigen::Vector3d &w_in, const Eigen::VectorXd &aug_in,
    const Eigen::MatrixXd &p_in, const Eigen::Matrix3d &acceleration_psd,
    const Eigen::VectorXd &aug_psd, const AugmentedLayout &aug_meta,
    const Eigen::Matrix3d &nominal_inertia, const Eigen::Vector3d &applied_torque,
    const Eigen::Vector3d &wheel_momentum, const Eigen::Vector3d &mag_field_i, double dt,
    double alpha, double beta, std::optional<double> kappa_in, AugmentedProcess *process) {
  return predict_with_factor(q_in, w_in, aug_in, p_in, acceleration_psd, aug_psd, aug_meta,
                             nominal_inertia, applied_torque, wheel_momentum, mag_field_i, dt,
                             alpha, beta, kappa_in, process, nullptr);
}

AugmentedState AugmentedAttitudeSRUKF::predict_with_factor(
    const Eigen::Vector4d &q_in, const Eigen::Vector3d &w_in, const Eigen::VectorXd &aug_in,
    const Eigen::MatrixXd &p_in, const Eigen::Matrix3d &acceleration_psd,
    const Eigen::VectorXd &aug_psd, const AugmentedLayout &aug_meta,
    const Eigen::Matrix3d &nominal_inertia, const Eigen::Vector3d &applied_torque,
    const Eigen::Vector3d &wheel_momentum, const Eigen::Vector3d &mag_field_i, double dt,
    double alpha, double beta, std::optional<double> kappa_in, AugmentedProcess *process,
    Eigen::MatrixXd *live_factor) {
  require_nonzero_quaternion(q_in);
  const double kappa = detail::resolve_kappa(kappa_in, p_in.rows());
  detail::validate_augmented_predict_inputs(q_in, w_in, aug_in, p_in, acceleration_psd, aug_psd,
                                            aug_meta, nominal_inertia, applied_torque,
                                            wheel_momentum, dt);
  detail::validate_aug_ukf_params(alpha, beta, kappa, p_in.rows());
  if (dt == 0.0) {
    return {detail::vec(detail::quat(q_in)), w_in, aug_in, 0.5 * (p_in + p_in.transpose())};
  }
  Q q = detail::quat(q_in);
  Eigen::Vector3d w = w_in;
  Eigen::VectorXd aug_state = aug_in;
  Eigen::MatrixXd s_mat = take_factor(p_in, live_factor);
  predict_sqrt_augmented(q, w, aug_state, s_mat, acceleration_psd, aug_psd, aug_meta,
                         nominal_inertia, applied_torque, wheel_momentum, mag_field_i, dt, alpha,
                         beta, kappa, process);
  const Eigen::MatrixXd p_pred = s_mat * s_mat.transpose();
  retain_factor(live_factor, s_mat, p_pred);
  return {detail::vec(q), w, std::move(aug_state), 0.5 * (p_pred + p_pred.transpose())};
}

namespace {
AugmentedState
step_impl(const Eigen::Vector4d &q_in, const Eigen::Vector3d &w_in, const Eigen::VectorXd &aug_in,
          const Eigen::MatrixXd &p_in, const Eigen::Matrix3d &acceleration_psd,
          const Eigen::VectorXd &aug_psd, const AugmentedLayout &aug_meta,
          const Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 2> &sensor_bias_map,
          const Eigen::Matrix3d &nominal_inertia, const Eigen::Vector3d &applied_torque,
          const Eigen::Vector3d &wheel_momentum, double dt, const Eigen::VectorXd &readings,
          const std::vector<Sensor> &sensors, const Eigen::Vector3d *mag_field_i_override,
          double alpha, double beta, std::optional<double> kappa_in, bool underweighting,
          const detail::AugmentedDiagnostics *log, Eigen::MatrixXd *live_factor) {
  const double kappa = detail::resolve_kappa(kappa_in, p_in.rows());
  detail::validate_augmented_predict_inputs(
      q_in, w_in, aug_in, p_in, acceleration_psd, aug_psd, aug_meta,
      nominal_inertia, applied_torque, wheel_momentum, dt);
  detail::validate_aug_ukf_params(alpha, beta, kappa, p_in.rows());
  detail::validate_sensor_bias_map(sensor_bias_map, sensors, aug_in.size());
  Eigen::Vector3d mag_field_i =
      Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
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

  Q q = detail::quat(q_in);
  Eigen::Vector3d w = w_in;
  Eigen::VectorXd aug_state = aug_in;
  Eigen::MatrixXd s_mat = take_factor(p_in, live_factor);

  predict_sqrt_augmented(q, w, aug_state, s_mat, acceleration_psd, aug_psd,
                         aug_meta, nominal_inertia, applied_torque,
                         wheel_momentum, mag_field_i, dt, alpha, beta, kappa);

  const Eigen::Index n_sensors = static_cast<Eigen::Index>(sensors.size());
  for (Eigen::Index i = 0; i < n_sensors; ++i) {
    const Sensor &sensor = sensors[static_cast<std::size_t>(i)];
    const int kind = sensor.code;
    if (!sensor.enabled || kind < SENSOR_GYROSCOPE || kind > SENSOR_FINE_EARTH_SENSOR) {
      continue;
    }
    const int obs_width = sensor_width(kind);
    if (sensor.offset < 0 || sensor.offset + obs_width > readings.size()) {
      throw std::invalid_argument("sensor reading offset is out of range");
    }
    const Eigen::VectorXd observed = readings.segment(sensor.offset, obs_width);
    if (sensor.code == SENSOR_AUTONOMOUS_STAR_TRACKER && (observed.array() == 0.0).all()) {
      continue;
    }
    if (!observed.allFinite()) {
      continue;
    }

    Sensor local_sensor = sensor;
    if (kind == SENSOR_MAGNETOMETER && mag_field_i_override != nullptr) {
      local_sensor.reference = *mag_field_i_override;
    }
    if ((kind == SENSOR_MAGNETOMETER || kind == SENSOR_COARSE_SUN_SENSOR ||
         kind == SENSOR_FINE_SUN_SENSOR || kind == SENSOR_FINE_EARTH_SENSOR) &&
        !local_sensor.reference.allFinite()) {
      report_skipped(sensor, "augmented SRUKF sensor " + std::to_string(i),
                     "predicted measurement is not finite");
      continue;
    }

    std::vector<Q> q_pts;
    Eigen::MatrixXd w_pts, aug_pts;
    Eigen::VectorXd w_m, w_c;
    detail::sigma_points_from_factor_augmented(q, w, aug_state, s_mat, alpha,
                                               beta, kappa, q_pts, w_pts,
                                               aug_pts, w_m, w_c);
    const Eigen::Index count = static_cast<Eigen::Index>(q_pts.size());
    const Eigen::MatrixXd dx_pts = detail::state_deviations_augmented(
        q_pts, w_pts, aug_pts, q, w, aug_state);

    const int meas_width = sensor_residual_width(kind);
    Eigen::MatrixXd s_r = sensor_noise_sqrt_dyn(sensor, meas_width);

    const bool saturated = saturated_vector(sensor, observed);
    Eigen::MatrixXd dz_pts(count, meas_width);
    Eigen::VectorXd residual(meas_width);

    if (kind == SENSOR_GYROSCOPE) {
      const Eigen::Matrix3d mount = sensor.rotation();
      const Eigen::Index b_off =
          i < sensor_bias_map.rows() ? sensor_bias_map(i, 0) : -1;
      Eigen::MatrixXd z_pts(count, 3);
      for (Eigen::Index k = 0; k < count; ++k) {
        const Eigen::Vector3d b_k =
            b_off >= 0 ? Eigen::Vector3d(aug_pts.row(k).segment<3>(b_off).transpose())
                       : sensor.bias;
        z_pts.row(k) = (mount * w_pts.row(k).transpose() + b_k).transpose();
      }
      const Eigen::Vector3d z_mean = (w_m.transpose() * z_pts).transpose();
      dz_pts = z_pts.rowwise() - z_mean.transpose();
      for (int j = 0; j < 3; ++j) {
        residual[j] = observed[j] - z_mean[j];
      }
    } else if (kind == SENSOR_AUTONOMOUS_STAR_TRACKER) {
      const Q mount_q = sensor.mounting();
      std::vector<Q> z_pts(static_cast<std::size_t>(count));
      for (Eigen::Index k = 0; k < count; ++k) {
        z_pts[static_cast<std::size_t>(k)] =
            (mount_q * q_pts[static_cast<std::size_t>(k)]).normalized();
      }
      const Q z_mean = detail::quaternion_mean_dyn(z_pts, w_m);
      const Q z_mean_conj = z_mean.conjugate();
      for (Eigen::Index k = 0; k < count; ++k) {
        dz_pts.row(k) =
            detail::logmap(z_pts[static_cast<std::size_t>(k)] * z_mean_conj)
                .transpose();
      }
      const Eigen::Vector3d err =
          detail::logmap(detail::quat(observed).normalized() * z_mean_conj);
      for (int j = 0; j < 3; ++j) {
        residual[j] = err[j];
      }
    } else {
      const Eigen::Index b_off =
          i < sensor_bias_map.rows() ? sensor_bias_map(i, 0) : -1;
      const bool use_override = b_off >= 0;
      Eigen::MatrixXd z_pts(count, meas_width);
      bool all_finite = true;
      for (Eigen::Index k = 0; k < count; ++k) {
        const Eigen::VectorXd b_k =
            use_override
                ? Eigen::VectorXd(
                      aug_pts.row(k).segment(b_off, meas_width).transpose())
                : Eigen::VectorXd::Zero(meas_width);
        const Eigen::VectorXd z_k = detail::direction_prediction_aug(
            local_sensor, detail::vec(q_pts[static_cast<std::size_t>(k)]), b_k, use_override,
            !latent_field(sensor));
        if (!z_k.allFinite()) {
          all_finite = false;
          break;
        }
        z_pts.row(k) = z_k.transpose();
      }
      if (!all_finite) {
        report_skipped(sensor, "augmented SRUKF sensor " + std::to_string(i),
                       "predicted measurement is not finite");
        continue;
      }
      if (kind == SENSOR_FINE_SUN_SENSOR || kind == SENSOR_FINE_EARTH_SENSOR) {
        Eigen::VectorXd z_mean(meas_width);
        Eigen::MatrixX2d poles(count, 2);
        for (Eigen::Index k = 0; k < count; ++k) {
          poles.row(k) =
              fine_pole_weights(local_sensor, q_pts[static_cast<std::size_t>(k)]).transpose();
        }
        for (int c = 0; c < meas_width; ++c) {
          z_mean[c] = circular_mean(
              static_cast<int>(count), [&](int k) { return z_pts(k, c); },
              [&](int k) { return w_m[k]; }, [&](int k) { return poles(k, c); }, z_pts(0, c));
        }
        for (Eigen::Index k = 0; k < count; ++k) {
          for (int c = 0; c < meas_width; ++c) {
            dz_pts(k, c) = detail::wrap_angle(z_pts(k, c) - z_mean[c]);
          }
        }
        for (int c = 0; c < meas_width; ++c) {
          residual[c] = detail::wrap_angle(observed[c] - z_mean[c]);
        }
        Eigen::Matrix2d extra = smooth_fine_deviations(dz_pts, w_m, poles);
        if (underweighting) {
          Eigen::Matrix2d second;
          if (!detail::second_order_noise_aug(local_sensor, q_pts[0], dx_pts, w_m, second)) {
            report_skipped(sensor, "augmented SRUKF sensor " + std::to_string(i),
                           "predicted measurement is not finite");
            continue;
          }
          extra += second;
        }
        if (extra(0, 0) > 0.0 || extra(1, 1) > 0.0) {
          add_fine_noise(s_r, extra);
        }
      } else {
        const Eigen::VectorXd z_mean = (w_m.transpose() * z_pts).transpose();
        dz_pts = z_pts.rowwise() - z_mean.transpose();
        residual = observed - z_mean;
      }
    }

    detail::UnscentedMeasurement measurement;
    SaturationAdjustment adjustment;
    if (saturated) {
      adjustment = condition_sigma(sensor, observed, w_c, dz_pts, residual, s_r, true);
      if (!adjustment.any())
        continue;
    }
    try {
      correct_srukf_augmented(q, w, aug_state, s_mat, dx_pts, dz_pts, w_c, s_r,
                              residual, aug_meta, log ? &measurement : nullptr);
    } catch (const EstimatorFailure &) {
      throw;
    } catch (const std::invalid_argument &e) {
      report_skipped(sensor, "augmented SRUKF measurement", e.what());
      continue;
    }
    if (log) {
      const Eigen::Index b_off = i < sensor_bias_map.rows() ? sensor_bias_map(i, 0) : -1;
      measurement.record(*log, local_sensor, observed, residual, detail::vec(q), w, aug_state,
                         b_off, true, adjustment);
    }
  }

  const Eigen::MatrixXd p_out = s_mat * s_mat.transpose();
  retain_factor(live_factor, s_mat, p_out);
  return {detail::vec(q), w, std::move(aug_state),
          0.5 * (p_out + p_out.transpose())};
}

} // namespace

AugmentedState AugmentedAttitudeSRUKF::step_augmented_srukf(
    const Eigen::Vector4d &q_in, const Eigen::Vector3d &w_in, const Eigen::VectorXd &aug_in,
    const Eigen::MatrixXd &p_in, const Eigen::Matrix3d &acceleration_psd,
    const Eigen::VectorXd &aug_psd, const AugmentedLayout &aug_meta,
    const Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 2> &sensor_bias_map,
    const Eigen::Matrix3d &nominal_inertia, const Eigen::Vector3d &applied_torque,
    const Eigen::Vector3d &wheel_momentum, double dt, const Eigen::VectorXd &readings,
    const std::vector<Sensor> &sensors, const Eigen::Vector3d *mag_field_i_override, double alpha,
    double beta, std::optional<double> kappa, bool fine_sensor_underweighting) {
  require_nonzero_quaternion(q_in);
  return step_impl(q_in, w_in, aug_in, p_in, acceleration_psd, aug_psd, aug_meta, sensor_bias_map,
                   nominal_inertia, applied_torque, wheel_momentum, dt, readings, sensors,
                   mag_field_i_override, alpha, beta, kappa, fine_sensor_underweighting, nullptr,
                   nullptr);
}

std::map<std::string, Eigen::MatrixXd> AugmentedAttitudeSRUKF::allocate_samples(
    Eigen::Index rows, const std::set<std::string> &fields,
    Eigen::Index n_bias, Eigen::Index cov_size) {
  return AugmentedAttitudeMEKF::allocate_samples(rows, fields, n_bias, cov_size);
}

void AugmentedAttitudeSRUKF::update_sample(
    AugmentedState &current, const Eigen::Matrix3d &acceleration_psd, const AugmentedConfig &config,
    const Eigen::Vector3d &applied_torque, const Eigen::Vector3d &wheel_momentum,
    const Eigen::Vector3d &mag_field_i, double dt, const Eigen::VectorXd &truth,
    const Eigen::VectorXd &readings, const std::vector<Sensor> &sensors,
    std::map<std::string, Eigen::MatrixXd> &output, Eigen::Index row, double alpha, double beta,
    std::optional<double> kappa, bool fine_sensor_underweighting) {
  update_with_factor(current, acceleration_psd, config, applied_torque, wheel_momentum, mag_field_i,
                     dt, truth, readings, sensors, output, row, alpha, beta, kappa,
                     fine_sensor_underweighting, nullptr);
}

void AugmentedAttitudeSRUKF::update_with_factor(
    AugmentedState &current, const Eigen::Matrix3d &acceleration_psd, const AugmentedConfig &config,
    const Eigen::Vector3d &applied_torque, const Eigen::Vector3d &wheel_momentum,
    const Eigen::Vector3d &mag_field_i, double dt, const Eigen::VectorXd &truth,
    const Eigen::VectorXd &readings, const std::vector<Sensor> &sensors,
    std::map<std::string, Eigen::MatrixXd> &output, Eigen::Index row, double alpha, double beta,
    std::optional<double> kappa, bool fine_sensor_underweighting, Eigen::MatrixXd *live_factor) {
  const detail::AugmentedDiagnostics log(output, row);
  current = step_impl(current.quaternion, current.rate, current.aug_state, current.covariance,
                      acceleration_psd, config.aug_psd, config.aug_meta, config.sensor_bias_map,
                      config.nominal_inertia, applied_torque, wheel_momentum, dt, readings, sensors,
                      &mag_field_i, alpha, beta, kappa, fine_sensor_underweighting,
                      log.requested() ? &log : nullptr, live_factor);
  detail::store_augmented_sample_diagnostics(current, config, truth, output, row);
}

std::map<std::string, Eigen::MatrixXd>
AugmentedAttitudeSRUKF::sample_augmented_srukf(
    const AugmentedAttitudeSRUKF &estimator, const Eigen::VectorXd &times,
    const Eigen::MatrixXd &truth, const Eigen::MatrixXd &readings,
    const std::vector<Sensor> &sensors, double interval,
    const std::set<std::string> &fields,
    std::optional<Eigen::Matrix3d> satellite_inertia,
    const Eigen::MatrixXd &applied_torques,
    const Eigen::MatrixXd &wheel_momenta,
    const Eigen::MatrixXd &mag_fields_i) {
  if (!std::isfinite(interval) || interval <= 0.0 ||
      truth.rows() != times.size() || truth.cols() < 7 ||
      readings.rows() != times.size()) {
    throw std::invalid_argument(
        "invalid estimator sample trajectory or interval");
  }
  const AugmentedConfig config =
      estimator.build_augmented_config(sensors, satellite_inertia);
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
      throw std::invalid_argument(
          "estimator times must be finite, nonnegative and ordered");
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
    Eigen::Vector3d mag =
        Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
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
                  local_sensors, output, row, estimator.alpha, estimator.beta, estimator.kappa,
                  estimator.fine_sensor_underweighting);
    previous = time;
  }
  return output;
}

} // namespace omni::hardware::estimator
