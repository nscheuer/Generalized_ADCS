#pragma once
#include "../../../../helpers/math/rotations/attitude_math.hpp"
#include "../../sensors/kernels.hpp"
#include "attitude_mekf.hpp"
#include "censored_measurement.hpp"
#include "innovation.hpp"
#include "saturation.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>

namespace omni::hardware::estimator {
inline double coarse_projection(const Sensor &sensor, const Eigen::Vector3d &direction) {
  const double cosine = sensor.normal.dot(direction.normalized());
  return sensors::kernels::outside_coarse_cone(cosine, sensor.fov[0]) ? 0.0 : cosine;
}

// All attitude sigma points can coincide even while rates or biases vary.
// In this case the attitude error is exactly zero. Multiplying the common
// quaternion by its conjugate can otherwise create a false cross-covariance.
template <typename Quaternions>
inline bool identical_attitudes(const Quaternions &points) {
  return std::all_of(points.begin(), points.end(), [&](const auto &q) {
    return q.coeffs() == points.front().coeffs();
  });
}

struct DirectionCorrection {
  State state;
  Eigen::VectorXd innovation;
  Eigen::MatrixXd innovation_covariance;
  Eigen::MatrixXd gain;
  Eigen::VectorXd residual;
  double nis;
};

struct MagneticProjection {
  Eigen::Matrix<double, 2, 3> basis;
  Eigen::Matrix<double, 2, 3> transform;
  Eigen::Matrix2d noise;
  Eigen::Vector3d u;
  double variance;

  Eigen::VectorXd project(const Eigen::VectorXd &residual) const {
    // Avoid a packet copy from a two-double temporary into VectorXd. GCC
    // can diagnose a four-double load past the end under AVX and -Werror.
    Eigen::VectorXd result(2);
    for (Eigen::Index i = 0; i < 2; ++i) {
      result[i] = transform(i, 0) * residual[0] +
                  transform(i, 1) * residual[1] +
                  transform(i, 2) * residual[2];
    }
    return result;
  }
};

// For a fixed-bias magnetometer u^T H = 0. Condition transverse noise on
// the measured radial noise before discarding that row (see innovation.py).
inline std::optional<MagneticProjection>
magnetic_projection(const Sensor &sensor, const Eigen::VectorXd &expected,
                    const Eigen::VectorXd &observed) {
  if (sensor.code != SENSOR_MAGNETOMETER || expected.cwiseAbs().maxCoeff() >= sensor.saturation ||
      observed.cwiseAbs().maxCoeff() >= sensor.saturation)
    return std::nullopt;
  const Eigen::Vector3d field = expected - sensor.bias;
  if (!(field.norm() > 0.0))
    return std::nullopt;
  const Eigen::Vector3d u = field.normalized();
  Eigen::Index axis;
  u.cwiseAbs().minCoeff(&axis);
  const Eigen::Vector3d tangent = u.cross(Eigen::Vector3d::Unit(axis)).normalized();
  Eigen::Matrix<double, 2, 3> basis;
  basis.row(0) = tangent.transpose();
  basis.row(1) = u.cross(tangent).transpose();
  const auto &factor = sensor.noise_cholesky;
  const Eigen::Vector3d radial = factor.transpose() * u;
  const double variance = radial.squaredNorm();
  auto transform = basis;
  if (variance > 0.0)
    transform -= ((basis * factor * radial) / variance) * u.transpose();
  const Eigen::Matrix<double, 2, 3> noise = transform * factor;
  return MagneticProjection{basis, transform, noise * noise.transpose(), u, variance};
}

// Clipped-reading terms for a coarse Sun sensor whose unclipped prediction
// sensitivity * cos(incidence) + bias has this mean and variance under the
// state uncertainty. The sensor holds the bias below the cosine cut-off, adds
// its noise, and clips the result to [0, saturation]. The unclipped value lies
// within bias +/- sensitivity; the update uses that range to stay stable when
// the prior is wide (about 1 rad).
inline CensoredTerms coarse_sun_censoring(const Sensor &sensor, double mean,
                                          double variance, double reading) {
  const double reach = std::abs(sensor.sensitivity);
  return censored_measurement_update(
      reading, mean, variance, sensor.noise_std * sensor.noise_std,
      sensor.bias[0], 0.0, sensor.saturation, sensor.bias[0] - reach,
      sensor.bias[0] + reach);
}
// Radius, on the unit sphere, of the disc around each projection pole of a
// fine Sun or Earth angle inside which a sigma point's angle is treated as
// undefined. See fine_pole_weights and the estimator guide.
constexpr double kFinePoleRadius = 0.1;

// Weight of each fine-sensor angle of a sigma point near a projection pole.
// atan2(x, z) is undefined where x and z both vanish, and atan2(y, z) where y
// and z do. With r = hypot(x, z) or hypot(y, z) of the unit target direction
// in sensor axes the weight is the smoothstep t^2 (3 - 2 t) of
// t = min(1, r / kFinePoleRadius): zero at the pole and one outside the disc.
inline Eigen::Vector2d fine_pole_weights(const Eigen::Vector3d &direction) {
  const double norm = std::sqrt(direction.dot(direction));
  Eigen::Vector2d result = Eigen::Vector2d::Ones();
  if (!(norm > 0.0)) {
    return result;
  }
  const Eigen::Vector3d s = direction / norm;
  for (int a = 0; a < 2; ++a) {
    const double t = std::min(1.0, std::hypot(s[a], s[2]) / kFinePoleRadius);
    result[a] = t * t * (3.0 - 2.0 * t);
  }
  return result;
}

inline Eigen::Vector2d fine_pole_weights(const Sensor &sensor, const Eigen::Quaterniond &q) {
  return fine_pole_weights(sensor.rotation() *
                           (q.normalized().toRotationMatrix() * sensor.reference));
}

// Local circular prediction for a fine Sun or Earth sensor. Limit the
// angular shift by forward support and the paired projections at a pole.
// See the estimator guide. Relative angles keep equal predictions exact.
// pole(k) is the weight from fine_pole_weights: a point at a projection pole
// takes the centre's angle.
template <typename Angle, typename Weight, typename Pole>
inline double circular_mean(int count, Angle angle, Weight weight, Pole pole,
                            double fallback) {
  const double pi = 3.14159265358979323846;
  double sine = 0.0;
  double cosine = 0.0;
  const int n = count / 2;
  double bound = 1.0;
  const auto projection = [&](int k) {
    return pole(k) * std::cos(angle(k) - fallback) + (1.0 - pole(k));
  };
  for (int k = 0; k < count; ++k) {
    const double relative = angle(k) - fallback;
    sine += weight(k) * (pole(k) * std::sin(relative));
    cosine += weight(k) * projection(k);
    if (k > 0 && k <= n) {
      const double pair = std::abs(projection(k)) + std::abs(projection(k + n));
      bound = std::min(bound, pair);
    }
  }
  if (!(cosine > 1e-12)) {
    return fallback;
  }
  bound = std::min(bound, cosine);
  double value = fallback + std::clamp(std::atan2(sine, cosine), -bound, bound);
  if (value > pi) {
    value -= 2.0 * pi;
  } else if (value < -pi) {
    value += 2.0 * pi;
  }
  return value;
}

// An off-centre sigma point near the opposite bearing can represent either
// side of the angle cut. Smooth its signed deviation there, retaining the
// variance of the two possible branches as independent measurement noise.
// Only the centre can have a negative weight, so leave it untouched.
// Near a projection pole (weight poles(k, j) < 1) the point's angle is its
// own with probability poles(k, j) and the centre's otherwise. Use the mean
// and variance of that mixture. See the estimator guide.
template <typename Deviations, typename Weights, typename Poles>
inline Eigen::Matrix2d smooth_fine_deviations(Deviations &dz, const Weights &w_m,
                                              const Poles &poles) {
  constexpr double pi = 3.14159265358979323846;
  Eigen::Matrix2d extra = Eigen::Matrix2d::Zero();
  for (int j = 0; j < 2; ++j) {
    const double centre = dz(0, j);
    double spread = 0.0;
    for (Eigen::Index k = 1; k < dz.rows(); ++k) {
      const double angle = dz(k, j);
      const double rho = poles(k, j);
      spread += w_m[k] * (rho * (angle * angle) + (1.0 - rho) * (centre * centre));
    }
    const double width = std::min(0.5 * pi, spread / (4.0 * pi));
    for (Eigen::Index k = 1; k < dz.rows(); ++k) {
      double angle = dz(k, j);
      const double gap = pi - std::abs(angle);
      double variance = 0.0;
      if (gap < width) {
        const double x = gap / width;
        const double sign_mean = 0.5 * x * (3.0 - x * x);
        angle = std::copysign(pi * sign_mean - gap, angle);
        variance = (pi * pi) * (1.0 - sign_mean * sign_mean);
      }
      const double rho = poles(k, j);
      if (rho < 1.0) {
        const double offset = angle - centre;
        variance = rho * variance + rho * (1.0 - rho) * (offset * offset);
        angle = rho * angle + (1.0 - rho) * centre;
      }
      dz(k, j) = angle;
      extra(j, j) += w_m[k] * variance;
    }
  }
  return extra;
}

// Lower Cholesky factor of s_r s_r^T + extra for a two-angle measurement.
template <typename Factor>
inline void add_fine_noise(Factor &s_r, const Eigen::Matrix2d &extra) {
  const Eigen::Matrix2d factor = s_r;
  const Eigen::Matrix2d r = factor * factor.transpose() + extra;
  s_r.setZero();
  s_r(0, 0) = std::sqrt(std::max(r(0, 0), 0.0));
  if (s_r(0, 0) > 0.0) {
    s_r(1, 0) = 0.5 * (r(1, 0) + r(0, 1)) / s_r(0, 0);
  }
  s_r(1, 1) = std::sqrt(std::max(r(1, 1) - s_r(1, 0) * s_r(1, 0), 0.0));
}

// With clipped = false the coarse Sun sensor prediction is left before the
// cosine cut-off and the output clip (negative with the Sun behind the sensor).
// With fov_gate = false the two angles of a fine Sun or Earth sensor are
// returned for any attitude: the augmented UKF and SRUKF use this for sigma
// points, which are hypotheses about the attitude, and gate on the reading.
inline Eigen::VectorXd direction_prediction(const Sensor &sensor,
                                            const Eigen::Vector4d &q,
                                            bool clipped = true,
                                            bool fov_gate = true) {
  const Eigen::Quaterniond attitude(q[0], q[1], q[2], q[3]);
  const Eigen::Vector3d direction =
      sensor.rotation() * attitude.normalized().toRotationMatrix() * sensor.reference;
  if (sensor.code == SENSOR_MAGNETOMETER) {
    if (!clipped)
      return direction + sensor.bias;
    return (direction + sensor.bias)
        .cwiseMax(-sensor.saturation)
        .cwiseMin(sensor.saturation);
  }
  if (sensor.code == SENSOR_COARSE_SUN_SENSOR) {
    // The cosine law needs the Sun direction, not the vector in metres.
    Eigen::VectorXd result(1);
    if (!clipped) {
      result[0] = sensor.sensitivity * coarse_projection(sensor, direction) + sensor.bias[0];
      return result;
    }
    result[0] = std::clamp(
        sensor.sensitivity * std::max(0.0, coarse_projection(sensor, direction)) + sensor.bias[0],
        0.0, sensor.saturation);
    return result;
  }
  const double angle_x = std::atan2(direction[0], direction[2]);
  const double angle_y = std::atan2(direction[1], direction[2]);
  // Match fine_direction_available(): unavailable directions produce no
  // predicted measurement, so the caller skips this correction.
  if (fov_gate && (std::abs(angle_x) > sensor.fov[0] ||
                   std::abs(angle_y) > sensor.fov[1])) {
    return Eigen::Vector2d::Constant(
        std::numeric_limits<double>::quiet_NaN());
  }
  Eigen::Vector2d result;
  result << angle_x + sensor.bias[0], angle_y + sensor.bias[1];
  return result;
}
// Jacobian of direction_prediction(sensor, q, clipped) in the left attitude
// error: the derivative at Exp(e) q with respect to e at zero, one row per
// reading. expected is that prediction at q: a row that a saturation or clip
// holds constant is zero. With full, the columns are instead the four raw
// quaternion components, through the normalisation.
//
// The reference turns into the sensor frame as M R(q) v, which moves by
// -M [R(q) v x] e. The magnetometer reads it directly; the coarse Sun sensor
// reads sensitivity * normal . M R(q) v / |v| (the cosine law, held at zero
// behind the sensor when clipped); the fine sensors read the two atan2
// angles, whose gradients are (z, 0, -x) / (x^2 + z^2) and
// (0, z, -y) / (y^2 + z^2).
inline Eigen::MatrixXd direction_attitude_jacobian(const Sensor &sensor, const Eigen::Vector4d &q,
                                                   const Eigen::VectorXd &expected, bool clipped,
                                                   bool full) {
  const Eigen::Matrix3d mount = sensor.rotation();
  const Eigen::Vector3d body =
      omni::math::quat(q).normalized().toRotationMatrix() * sensor.reference;
  const Eigen::Matrix3d rotated = -mount * omni::math::skew(body);
  Eigen::MatrixXd h;
  if (sensor.code == SENSOR_MAGNETOMETER) {
    h = rotated;
    for (Eigen::Index row = 0; row < 3; ++row)
      if (clipped && !(std::abs(expected[row]) < sensor.saturation))
        h.row(row).setZero();
  } else if (sensor.code == SENSOR_COARSE_SUN_SENSOR) {
    h = Eigen::MatrixXd::Zero(1, 3);
    const double norm = sensor.reference.norm();
    const double cosine = norm > 0.0 ? sensor.normal.dot(mount * body) / norm : 0.0;
    const bool accepted = !sensors::kernels::outside_coarse_cone(cosine, sensor.fov[0]);
    const bool lit = cosine > 0.0;
    // A blocked signal still needs the four-column lift for the additive EKF.
    if (norm > 0.0 && accepted &&
        (!clipped || (lit && expected[0] > 0.0 && expected[0] < sensor.saturation)))
      h.row(0) = sensor.sensitivity * (sensor.normal.transpose() * rotated) / norm;
  } else {
    const Eigen::Vector3d s = mount * body;
    const double xden = s[0] * s[0] + s[2] * s[2];
    const double yden = s[1] * s[1] + s[2] * s[2];
    Eigen::Matrix<double, 2, 3> angles = Eigen::Matrix<double, 2, 3>::Zero();
    angles(0, 0) = s[2] / xden;
    angles(0, 2) = -s[0] / xden;
    angles(1, 1) = s[2] / yden;
    angles(1, 2) = -s[1] / yden;
    h = angles * rotated;
  }
  if (full)
    return h * omni::math::quaternion_error_jacobian(q);
  return h;
}

// Derivative of the clipped prediction of a direction sensor in its bias: the
// diagonal, as reading k depends only on bias k. expected is the clipped
// prediction with the bias estimate. The bias adds before the clamp, so the
// derivative is one inside the limits and zero where the clamp holds the
// reading: a magnetometer axis with |expected| >= saturation, a coarse Sun
// reading at zero or at saturation (behind the sensor the reading is the bias,
// clamped). The fine sensors add their bias without a clamp.
inline Eigen::VectorXd direction_bias_jacobian(const Sensor &sensor,
                                               const Eigen::VectorXd &expected) {
  if (sensor.code == SENSOR_MAGNETOMETER) {
    Eigen::VectorXd h = Eigen::VectorXd::Ones(3);
    for (Eigen::Index row = 0; row < 3; ++row)
      if (!(std::abs(expected[row]) < sensor.saturation))
        h[row] = 0.0;
    return h;
  }
  if (sensor.code == SENSOR_COARSE_SUN_SENSOR) {
    const bool inside = expected[0] > 0.0 && expected[0] < sensor.saturation;
    return Eigen::VectorXd::Constant(1, inside ? 1.0 : 0.0);
  }
  return Eigen::VectorXd::Ones(2);
}

// Angle by which the target of a fine Sun or fine Earth sensor is outside its
// field of view; direction is the target in the sensor frame.
//
// The sensor reads while |atan2(x, z)| and |atan2(y, z)| are within its two
// half-angles: a rectangular pyramid bounded by four planes through the
// sensor. This is the largest of the angles from those planes to the target,
// positive outside: the sensor reads exactly while it is not positive. It
// changes one for one with a rotation towards the nearest side and, unlike the
// two atan2 angles, has no jump behind the sensor.
inline double outside_fov_angle(const Sensor &sensor,
                                const Eigen::Vector3d &direction) {
  const Eigen::Vector3d s = direction.normalized();
  const double side_x = std::abs(s[0]) * std::cos(sensor.fov[0]) -
                        s[2] * std::sin(sensor.fov[0]);
  const double side_y = std::abs(s[1]) * std::cos(sensor.fov[1]) -
                        s[2] * std::sin(sensor.fov[1]);
  return std::asin(std::clamp(std::max(side_x, side_y), -1.0, 1.0));
}
// Whether a missing reading from this sensor can only mean "target out of
// view": an enabled fine Sun or fine Earth sensor with a finite, non-zero
// target reference and both half-angles in (0, 90) degrees. The Sun sensor
// also needs sun_lit: the caller states that the Sun is not eclipsed, the
// condition under which the Sun sensors are sampled. The Earth sensor has no
// such condition: it is silent only when the Earth is out of view.
inline bool non_detection_valid(const Sensor &sensor, bool sun_lit) {
  if ((sensor.code != SENSOR_FINE_SUN_SENSOR && sensor.code != SENSOR_FINE_EARTH_SENSOR) ||
      !sensor.enabled)
    return false;
  if (sensor.code == SENSOR_FINE_SUN_SENSOR && !sun_lit)
    return false;
  if (!sensor.reference.allFinite() || !(sensor.reference.squaredNorm() > 0.0))
    return false;
  for (int axis = 0; axis < 2; ++axis)
    if (!(sensor.fov[axis] > 0.0 && sensor.fov[axis] < 0.5 * 3.14159265358979323846))
      return false;
  return true;
}
struct NonDetectionTerms {
  double shift;  // change of the mean of the angle, over its variance
  double spread; // change of its variance, over its variance squared
};
// Unscented terms for a silent fine sensor: a negative-information
// (non-detection) update. outside_fov_angle is treated as a scalar
// measurement known only to be positive. On entry dz_pts holds that angle at
// each sigma point; on return its deviations, with variance
// v = sum(w_c * dz_pts^2). non_detection_moments gives the mean and variance
// after the silence (the moments of the truncated normal distribution: the
// fully censored case of the Tobit Kalman filter, Allik et al., IEEE Trans.
// Control Systems Technology 24(1), 2016). With p_xz the cross-covariance
// with the state, the state moves by p_xz * shift and its covariance changes
// by p_xz * p_xz^T * spread. Both are zero when the filter already has the
// target out of view.
template <typename Angles, typename Weights>
inline NonDetectionTerms non_detection_sigma_terms(Angles &dz_pts,
                                                   const Weights &w_m,
                                                   const Weights &w_c) {
  const double mean = w_m.dot(dz_pts);
  dz_pts.array() -= mean;
  const double variance = (w_c.array() * dz_pts.array().square()).sum();
  if (!(variance > 0.0))
    return {0.0, 0.0};
  const TruncatedMoments after = non_detection_moments(mean, variance, 0.0);
  return {(after.expected - mean) / variance,
          (after.variance - variance) / (variance * variance)};
}
// With nearly noiseless Sun readings the gain can amplify roundoff in
// (I-KH) P (I-KH)^T enough to make a variance negative. Apply I-KH to
// the columns of a diagonally pivoted square root instead. Zero pivots
// are legitimate unobservable directions. No noise is added to P or R.
inline Eigen::MatrixXd direction_factor(Eigen::MatrixXd p) {
  const Eigen::Index n = p.rows();
  Eigen::MatrixXd l = Eigen::MatrixXd::Zero(n, n);
  const double tol =
      64 * std::numeric_limits<double>::epsilon() * p.diagonal().cwiseAbs().maxCoeff();
  for (Eigen::Index k = 0; k < n; ++k) {
    Eigen::Index pivot;
    const double d = p.diagonal().maxCoeff(&pivot);
    if (d <= 0.0) {
      if (p.cwiseAbs().maxCoeff() > tol)
        throw EstimatorFailure("direction covariance is indefinite");
      break;
    }
    l.col(k) = p.col(pivot) / std::sqrt(d);
    p.noalias() -= l.col(k) * l.col(k).transpose();
    p.row(pivot).setZero();
    p.col(pivot).setZero();
  }
  return l;
}

inline DirectionCorrection correct_direction(const State &prior, const Sensor &sensor,
                                             const Eigen::VectorXd &observed,
                                             bool compute_nis = false,
                                             SaturationAdjustment *adjustment = nullptr) {
  const bool full = prior.covariance.rows() == 7;
  const int n = full ? 7 : 6;
  const Eigen::Index width = observed.size();
  // The coarse Sun sensor is linearised before its clip; see below.
  const bool saturated = saturated_vector(sensor, observed);
  const bool clipped = sensor.code != SENSOR_COARSE_SUN_SENSOR && !latent_field(sensor);
  Eigen::VectorXd expected =
      direction_prediction(sensor, prior.quaternion, clipped);
  if (!expected.allFinite() || !observed.allFinite())
    throw std::invalid_argument("direction prediction or observation is non-finite");
  Eigen::MatrixXd h = Eigen::MatrixXd::Zero(width, n);
  h.leftCols(full ? 4 : 3) =
      direction_attitude_jacobian(sensor, prior.quaternion, expected, clipped, full);
  if (!h.allFinite())
    throw std::invalid_argument("direction Jacobian is non-finite");
  double coarse_sun_noise = sensor.noise_std * sensor.noise_std;
  if (sensor.code == SENSOR_COARSE_SUN_SENSOR) {
    // A clipped reading is not a point on the cosine law: use the moments of
    // the clipped reading. Far from the limits this changes nothing.
    const CensoredTerms terms = coarse_sun_censoring(
        sensor, expected[0], (h * prior.covariance * h.transpose())(0, 0),
        observed[0]);
    expected[0] = terms.expected;
    h *= terms.slope;
    coarse_sun_noise = terms.noise;
  }
  Eigen::VectorXd residual = observed - expected;
  if (sensor.code == SENSOR_FINE_SUN_SENSOR || sensor.code == SENSOR_FINE_EARTH_SENSOR)
    for (Eigen::Index i = 0; i < width; ++i)
      residual[i] = std::remainder(residual[i], 2 * 3.14159265358979323846);
  Eigen::MatrixXd r = sensor.noise_covariance(width);
  if (sensor.code == SENSOR_COARSE_SUN_SENSOR)
    r(0, 0) = coarse_sun_noise;
  if (saturated) {
    const auto result = condition_linear(sensor, observed, prior.covariance, h, residual, r);
    if (adjustment)
      *adjustment = result;
    if (!result.any())
      return {prior, {}, {}, {}, {}, std::numeric_limits<double>::quiet_NaN()};
  }
  const Eigen::MatrixXd s = h * prior.covariance * h.transpose() + r;
  Eigen::MatrixXd gain;
  double nis = std::numeric_limits<double>::quiet_NaN();
  if (const auto projection = magnetic_projection(sensor, expected, observed)) {
    const Eigen::MatrixXd h2 = projection->basis * h;
    const Eigen::MatrixXd hp = h2 * prior.covariance;
    const Eigen::MatrixXd s2 = hp * h2.transpose() + projection->noise;
    const auto solved = innovation_solve(s2, hp);
    if (!solved)
      throw std::invalid_argument("innovation covariance is singular");
    gain = solved->transpose() * projection->transform;
    if (compute_nis && projection->variance > 0.0) {
      const double radial = projection->u.dot(residual);
      nis = innovation_nis(s2, projection->project(residual)) +
            radial * radial / projection->variance;
    }
  } else {
    const auto solved = innovation_solve(s, (h * prior.covariance).eval());
    if (!solved)
      throw std::invalid_argument("innovation covariance is singular");
    gain = solved->transpose();
    if (compute_nis)
      nis = innovation_nis(s, residual);
  }
  const Eigen::VectorXd delta = gain * residual;
  State next = prior;
  Eigen::MatrixXd a = Eigen::MatrixXd::Identity(n, n) - gain * h;
  Eigen::MatrixXd p;
  const Eigen::Index cols = full ? 4 : 3;
  // Below sqrt(eps) the direct product can lose half its significant digits.
  if (sensor.code == SENSOR_COARSE_SUN_SENSOR &&
      coarse_sun_noise < std::sqrt(std::numeric_limits<double>::epsilon()) * h.squaredNorm() *
                             prior.covariance.diagonal().head(cols).maxCoeff()) {
    const Eigen::MatrixXd al = a * direction_factor(prior.covariance);
    p = al * al.transpose() + gain * r * gain.transpose();
  } else {
    p = a * prior.covariance * a.transpose() + gain * r * gain.transpose();
  }
  if (full) {
    next.quaternion = (prior.quaternion + delta.head(4)).normalized();
    next.rate += delta.tail(3);
    Eigen::MatrixXd reset = Eigen::MatrixXd::Identity(7, 7);
    reset.topLeftCorner(4, 4) -= next.quaternion * next.quaternion.transpose();
    p = reset * p * reset.transpose();
  } else {
    const Eigen::Vector3d d = delta.head(3);
    const Eigen::Quaterniond dq =
        d.norm() < 1e-12
            ? Eigen::Quaterniond(1., d[0] / 2, d[1] / 2, d[2] / 2).normalized()
            : Eigen::Quaterniond(Eigen::AngleAxisd(d.norm(), d.normalized()));
    const auto q =
        dq * Eigen::Quaterniond(prior.quaternion[0], prior.quaternion[1],
                                prior.quaternion[2], prior.quaternion[3]);
    next.quaternion = {q.w(), q.x(), q.y(), q.z()};
    next.rate += delta.tail(3);
    Eigen::MatrixXd reset = Eigen::MatrixXd::Identity(6, 6);
    Eigen::Matrix3d skew;
    skew << 0, -d[2], d[1], d[2], 0, -d[0], -d[1], d[0], 0;
    reset.topLeftCorner(3, 3) += 0.5 * skew;
    p = reset * p * reset.transpose();
  }
  next.covariance = 0.5 * (p + p.transpose()).eval();
  return {next, residual, s, gain, residual - h * delta, nis};
}
} // namespace omni::hardware::estimator
