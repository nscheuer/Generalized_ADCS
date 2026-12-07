// Clipped coarse Sun sensor readings in the five attitude filters.
//
// Reference, independent of the filters: the mean, variance and covariance
// with the unclipped cosine of the 3.0 sensor reading
//   y = clip(k * max(0, cos) + noise, 0, saturation),
// by Simpson quadrature over the cosine and the noise, and from them the best
// linear update. Prior: 0.005 rad per axis, so the cosine is linear in the
// attitude error to a few 1e-3 of its spread.
#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_batched_ukf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_ekf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_mekf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_srukf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_ukf.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>
using namespace omni::hardware::estimator;

namespace {
const double kPi = 3.14159265358979323846;
const double kSigma = 0.005;   // prior attitude standard deviation, rad
const double kNoise = 0.00025; // sensor noise standard deviation
const double kRateVariance = 1e-8;
// Largest covariance entry allowed in the wide-prior acquisition (the prior
// itself is 2.25 rad^2).
const double kWidePriorLimit = 1e3;

double simpson_weight(int i, int n) {
  return (i == 0 || i == n) ? 1.0 : (i % 2 == 1 ? 4.0 : 2.0);
}

struct Moments {
  double mean, variance, covariance;
};

// Moments of the reading for an unclipped cosine u ~ N(mu, s^2).
Moments reading_moments(double mu, double s, double saturation) {
  const int nu = 2000, nv = 800;
  const double du = 16.0 * s / nu, dv = 16.0 * kNoise / nv;
  double e1 = 0.0, e2 = 0.0, cross = 0.0;
  for (int i = 0; i <= nu; ++i) {
    const double z = -8.0 + 16.0 * i / nu;
    const double u = mu + s * z;
    double m1 = 0.0, m2 = 0.0;
    for (int j = 0; j <= nv; ++j) {
      const double t = -8.0 + 16.0 * j / nv;
      const double y =
          std::clamp(std::max(u, 0.0) + kNoise * t, 0.0, saturation);
      const double weight = simpson_weight(j, nv) * dv / 3.0 *
                            std::exp(-0.5 * t * t) /
                            (kNoise * std::sqrt(2.0 * kPi));
      m1 += weight * y;
      m2 += weight * y * y;
    }
    const double weight = simpson_weight(i, nu) * du / 3.0 *
                          std::exp(-0.5 * z * z) / (s * std::sqrt(2.0 * kPi));
    e1 += weight * m1;
    e2 += weight * m2;
    cross += weight * (u - mu) * m1;
  }
  return {e1, e2 - e1 * e1, cross};
}

Eigen::Vector4d qmul(const Eigen::Vector4d &a, const Eigen::Vector4d &b) {
  return {a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
          a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
          a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
          a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
}

// d q / d e for q(e) = Exp(e) * q: 4x3, columns orthogonal with norm 1/2.
Eigen::Matrix<double, 4, 3> error_to_quaternion(const Eigen::Vector4d &q) {
  Eigen::Matrix<double, 4, 3> g;
  for (int i = 0; i < 3; ++i) {
    Eigen::Vector4d axis = Eigen::Vector4d::Zero();
    axis[1 + i] = 1.0;
    g.col(i) = 0.5 * qmul(axis, q);
  }
  return g;
}

struct Update {
  double shift_x;    // attitude correction about x, rad
  double variance_x; // posterior attitude variance about x, rad^2
  double off_axis;   // largest correction about y or z, rad
};

using Filter = std::function<State(const State &, const Eigen::VectorXd &,
                                   const std::vector<Sensor> &)>;

Update run(const Filter &filter, bool full, double incidence, double reading,
           double saturation) {
  Sensor css;
  css.code = 3;
  css.reference = Eigen::Vector3d(0.0, 0.0, 1.0);
  css.normal = Eigen::Vector3d(0.0, 0.0, 1.0);
  css.sensitivity = 1.0;
  css.saturation = saturation;
  css.noise_std = kNoise;
  const Eigen::Vector4d q0(std::cos(0.5 * incidence), std::sin(0.5 * incidence),
                           0.0, 0.0);
  Matrix6 p6 = Matrix6::Zero();
  p6.diagonal() << kSigma * kSigma, kSigma * kSigma, kSigma * kSigma,
      kRateVariance, kRateVariance, kRateVariance;
  Eigen::MatrixXd prior = p6;
  if (full) {
    Eigen::Matrix<double, 7, 6> lift = Eigen::Matrix<double, 7, 6>::Zero();
    lift.topLeftCorner<4, 3>() = error_to_quaternion(q0);
    lift.bottomRightCorner<3, 3>().setIdentity();
    prior = lift * p6 * lift.transpose();
  }
  Eigen::VectorXd readings(1);
  readings << reading;
  const State next =
      filter({q0, Eigen::Vector3d::Zero(), prior}, readings, {css});
  const Eigen::Vector4d q0_inv(q0[0], -q0[1], -q0[2], -q0[3]);
  const Eigen::Vector4d dq = qmul(next.quaternion, q0_inv);
  const Eigen::Vector3d shift = 2.0 * dq.tail<3>() / dq[0];
  double variance_x = next.covariance(0, 0);
  if (full) {
    const Eigen::Vector4d g = error_to_quaternion(next.quaternion).col(0);
    variance_x =
        16.0 * g.dot(next.covariance.topLeftCorner(4, 4) * g);
  }
  return {shift[0], variance_x,
          std::max(std::abs(shift[1]), std::abs(shift[2]))};
}
using Stepper = std::function<State(const State &, const Eigen::Matrix3d &,
                                    double, const Eigen::VectorXd &,
                                    const std::vector<Sensor> &)>;

Eigen::Vector4d qexp(const Eigen::Vector3d &v) {
  const double angle = v.norm();
  if (angle < 1e-300)
    return {1.0, 0.0, 0.0, 0.0};
  const Eigen::Vector3d xyz = std::sin(0.5 * angle) / angle * v;
  return {std::cos(0.5 * angle), xyz[0], xyz[1], xyz[2]};
}

// Acquisition from a 1.5 rad prior with the given initial attitude error:
// gyro and six coarse Sun sensors (saturation equal to the sensitivity) on a
// body spinning at 0.05 rad/s about an axis 20 deg from the Sun line, 60
// noise-free ticks. Returns the largest covariance entry seen, or infinity if
// the covariance stops being finite (and, for the 6-state filters, positive
// definite).
double wide_prior_loop(const Stepper &filter, bool full,
                       const Eigen::Vector3d &error) {
  const double inf = std::numeric_limits<double>::infinity();
  const double prior = 1.5, tilt = 20.0 * kPi / 180.0;
  const Eigen::Vector3d sun(0.0, 0.0, 1.0);
  const Eigen::Vector3d rate =
      0.05 * Eigen::Vector3d(std::sin(tilt), 0.0, std::cos(tilt));
  std::vector<Sensor> sensors(7);
  sensors[0].code = 0;
  sensors[0].noise_cholesky = 1e-3 * Eigen::Matrix3d::Identity();
  for (int i = 0; i < 6; ++i) {
    Sensor &css = sensors[1 + i];
    css.code = 3;
    css.offset = 3 + i;
    css.reference = sun;
    css.normal = Eigen::Vector3d::Zero();
    css.normal[i / 2] = i % 2 == 0 ? 1.0 : -1.0;
    css.sensitivity = 1.0;
    css.saturation = 1.0;
    css.noise_std = 5e-3;
  }
  Eigen::Vector4d q_true(1.0, 0.0, 0.0, 0.0);
  const Eigen::Vector4d q0 = qmul(qexp(error), q_true);
  Matrix6 p6 = Matrix6::Zero();
  p6.diagonal() << prior * prior, prior * prior, prior * prior, 0.01, 0.01,
      0.01;
  Eigen::MatrixXd covariance = p6;
  if (full) {
    Eigen::Matrix<double, 7, 6> lift = Eigen::Matrix<double, 7, 6>::Zero();
    lift.topLeftCorner<4, 3>() = error_to_quaternion(q0);
    lift.bottomRightCorner<3, 3>().setIdentity();
    covariance = lift * p6 * lift.transpose();
  }
  State state{q0, Eigen::Vector3d::Zero(), covariance};
  const Eigen::Matrix3d psd = 1e-10 * Eigen::Matrix3d::Identity();
  double largest = 0.0;
  for (int tick = 0; tick < 60; ++tick) {
    q_true = qmul(qexp(-rate), q_true);
    const Eigen::Vector3d sun_body =
        Eigen::Quaterniond(q_true[0], q_true[1], q_true[2], q_true[3])
            .toRotationMatrix() *
        sun;
    Eigen::VectorXd readings(9);
    readings.head<3>() = rate;
    for (int i = 0; i < 6; ++i)
      readings[3 + i] =
          std::clamp(std::max(sensors[1 + i].normal.dot(sun_body), 0.0), 0.0, 1.0);
    try {
      state = filter(state, psd, 1.0, readings, sensors);
    } catch (const std::exception &) {
      return inf;
    }
    if (!state.covariance.allFinite() || !state.quaternion.allFinite())
      return inf;
    if (!full && Eigen::LLT<Eigen::MatrixXd>(state.covariance).info() !=
                     Eigen::Success)
      return inf;
    largest = std::max(largest, state.covariance.cwiseAbs().maxCoeff());
  }
  return largest;
}
} // namespace

int main() {
  const Eigen::Matrix3d no_psd = Eigen::Matrix3d::Zero();
  const std::vector<std::pair<Filter, bool>> filters = {
      {[&](const State &s, const Eigen::VectorXd &z,
           const std::vector<Sensor> &sensors) {
         return AttitudeMEKF::step(s, no_psd, 0.0, z, sensors);
       },
       false},
      {[&](const State &s, const Eigen::VectorXd &z,
           const std::vector<Sensor> &sensors) {
         return AttitudeEKF::step(s, no_psd, 0.0, z, sensors);
       },
       true},
      {[&](const State &s, const Eigen::VectorXd &z,
           const std::vector<Sensor> &sensors) {
         return AttitudeSequentialUKF::step(s, no_psd, 0.0, z, sensors);
       },
       false},
      {[&](const State &s, const Eigen::VectorXd &z,
           const std::vector<Sensor> &sensors) {
         return AttitudeSequentialSRUKF::step(s, no_psd, 0.0, z, sensors);
       },
       false},
      {[&](const State &s, const Eigen::VectorXd &z,
           const std::vector<Sensor> &sensors) {
         return AttitudeBatchedUKF::step(s, no_psd, 0.0, z, sensors);
       },
       false},
  };

  // {Sun incidence angle (rad), reading, saturation}. The cosine has standard
  // deviation sin(incidence) * 0.005 under the prior.
  const double edge = 0.5 * kPi, knee = std::acos(0.9);
  const double cases[][3] = {
      {edge + 0.0025, 0.005, 2.5}, // estimate in the dark, valid reading
      {edge - 0.0025, 0.0, 2.5},   // estimate lit, reading clipped at zero
      {knee + 0.0025, 0.9, 0.9},   // estimate unsaturated, saturated reading
      {knee - 0.0025, 0.898, 0.9}, // estimate saturated, valid reading
  };
  // The two valid readings are within 1 sigma of the limit. Further out the
  // best linear update would pass the reading and the step is bounded
  // instead: see below.
  for (const auto &c : cases) {
    const double incidence = c[0], reading = c[1], saturation = c[2];
    const double mu = std::cos(incidence);
    const double slope = -std::sin(incidence); // d cos / d (rotation about x)
    const double s = std::abs(slope) * kSigma;
    const Moments m = reading_moments(mu, s, saturation);
    // Best linear update of the x attitude error e, with Cov(e, u) = slope * sigma^2.
    const double gain = slope * kSigma * kSigma * m.covariance / (s * s * m.variance);
    const double shift = gain * (reading - m.mean);
    const double reduction = gain * gain * m.variance;
    for (const auto &[filter, full] : filters) {
      const Update u = run(filter, full, incidence, reading, saturation);
      CHECK(std::abs(u.shift_x - shift) < 0.03 * std::abs(shift));
      CHECK(std::abs((kSigma * kSigma - u.variance_x) - reduction) <
            0.03 * reduction);
      CHECK(u.off_axis < 1e-3 * std::abs(shift));
    }
  }

  // Far from both limits (cosine 0.5, 115 standard deviations inside): the
  // textbook Kalman update with H = slope and R = noise^2.
  {
    const double incidence = kPi / 3.0, reading = 0.5025;
    const double slope = -std::sin(incidence);
    const double variance = slope * slope * kSigma * kSigma + kNoise * kNoise;
    const double gain = slope * kSigma * kSigma / variance;
    for (const auto &[filter, full] : filters) {
      const Update u = run(filter, full, incidence, reading, 2.5);
      // The unscented filters also see the cosine's curvature over the
      // sigma spread.
      const double tol = 1e-2;
      CHECK(std::abs(u.shift_x - gain * (reading - 0.5)) <
            tol * std::abs(gain * 0.0025));
      CHECK(std::abs((kSigma * kSigma - u.variance_x) - gain * gain * variance) <
            tol * gain * gain * variance);
    }
  }

  // Estimate 1 sigma in the dark, reading 0.03 (6 sigma of the cosine above
  // the dark level): the reading is the cosine plus noise, so the estimate
  // moves by the Kalman step on the unclipped cosine, 0.0349 rad (0.0350 rad
  // explains the reading exactly). The best linear update over all readings
  // would move it 0.068 rad.
  {
    const double incidence = edge + kSigma, reading = 0.03;
    const double slope = -std::sin(incidence);
    const double variance = slope * slope * kSigma * kSigma + kNoise * kNoise;
    const double shift =
        slope * kSigma * kSigma / variance * (reading - std::cos(incidence));
    for (const auto &[filter, full] : filters) {
      const Update u = run(filter, full, incidence, reading, 2.5);
      CHECK(std::abs(u.shift_x - shift) < 0.03 * std::abs(shift));
      CHECK(u.variance_x > kSigma * kSigma * kNoise * kNoise / variance);
    }
  }

  // Acquisition from a 1.5 rad prior. The cosine's spread exceeds its range,
  // so the linearised update is crude, but the covariance must stay finite
  // and positive definite. The clipped-reading step without its bounds made
  // the MEKF covariance exceed 1e11 rad^2 within three ticks in both cases.
  const std::vector<std::pair<Stepper, bool>> steppers = {
      {[](const State &s, const Eigen::Matrix3d &psd, double dt,
          const Eigen::VectorXd &z, const std::vector<Sensor> &sensors) {
         return AttitudeMEKF::step(s, psd, dt, z, sensors);
       },
       false},
      {[](const State &s, const Eigen::Matrix3d &psd, double dt,
          const Eigen::VectorXd &z, const std::vector<Sensor> &sensors) {
         return AttitudeEKF::step(s, psd, dt, z, sensors);
       },
       true},
      {[](const State &s, const Eigen::Matrix3d &psd, double dt,
          const Eigen::VectorXd &z, const std::vector<Sensor> &sensors) {
         return AttitudeBatchedUKF::step(s, psd, dt, z, sensors);
       },
       false},
  };
  for (const auto &[stepper, full] : steppers) {
    CHECK(wide_prior_loop(stepper, full, {-0.7, 1.1, 0.4}) < kWidePriorLimit);
    CHECK(wide_prior_loop(stepper, full, {0.3, 0.2, -1.4}) < kWidePriorLimit);
  }
  return 0;
}
