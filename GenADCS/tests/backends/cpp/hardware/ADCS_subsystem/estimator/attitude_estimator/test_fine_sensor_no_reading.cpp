// No-reading (non-detection) update of the fine Sun and fine Earth sensors in
// the sequential UKF and SRUKF.
//
// References, independent of the filters:
// * truncated normal moments by Simpson quadrature of the density, and from
//   scipy.stats.truncnorm;
// * the sensor rule |atan2(x, z)| <= f0 and |atan2(y, z)| <= f1, and the angle
//   to the nearest of the four planes that bound that field of view;
// * one-update results from a separate numpy sigma-point implementation with
//   scipy.stats.truncnorm moments (reference_update in GenADCS/tests/
//   conformance/hardware/ADCS_subsystem/estimators/
//   fine_sensor_no_reading_reference.py).
#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_srukf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_ukf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/direction_correction.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>
using namespace omni::hardware::estimator;

namespace {
const double kPi = 3.14159265358979323846;
const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kHalf = kPi / 3.0;
const double kRateVariance = 1e-8;

// Mean and variance of u >= lower for u ~ N(mean, s^2), by Simpson quadrature.
// The density is taken relative to its value at the limit so that a limit far
// above the mean does not underflow.
std::array<double, 2> quadrature_moments(double mean, double s, double lower) {
  const double a = (lower - mean) / s;
  const double start = std::max(a, -10.0);
  const double stop = a > 1.0 ? a + 40.0 / a : a + 12.0 + std::max(-a, 0.0);
  const int n = 200000;
  const double h = (stop - start) / n;
  double m0 = 0.0, m1 = 0.0, m2 = 0.0;
  for (int i = 0; i <= n; ++i) {
    // Moments of the distance from the start of the range, which does not
    // cancel when the limit is far above the mean.
    const double t = i * h, z = start + t;
    const double weight = ((i == 0 || i == n) ? 1.0 : (i % 2 == 1 ? 4.0 : 2.0)) *
                          std::exp(-0.5 * (z * z - start * start));
    m0 += weight;
    m1 += weight * t;
    m2 += weight * t * t;
  }
  const double e = m1 / m0;
  return {mean + s * (start + e), s * s * (m2 / m0 - e * e)};
}

bool in_view(const Eigen::Vector3d &d, double f0, double f1) {
  return std::abs(std::atan2(d[0], d[2])) <= f0 &&
         std::abs(std::atan2(d[1], d[2])) <= f1;
}

// Largest angle from the four bounding planes of the field of view.
double plane_angle(const Eigen::Vector3d &direction, double f0, double f1) {
  const Eigen::Vector3d d = direction.normalized();
  const std::array<Eigen::Vector3d, 4> outward = {
      Eigen::Vector3d(std::cos(f0), 0.0, -std::sin(f0)),
      Eigen::Vector3d(-std::cos(f0), 0.0, -std::sin(f0)),
      Eigen::Vector3d(0.0, std::cos(f1), -std::sin(f1)),
      Eigen::Vector3d(0.0, -std::cos(f1), -std::sin(f1))};
  double largest = -1.0;
  for (const auto &normal : outward)
    largest = std::max(largest, normal.dot(d));
  return std::asin(largest);
}

Sensor fine_sensor(int code, double f0 = kHalf, double f1 = kHalf) {
  Sensor sensor;
  sensor.code = code;
  sensor.offset = 0;
  sensor.reference = Eigen::Vector3d(0.0, 0.0, 1.0);
  sensor.fov = Eigen::Vector2d(f0, f1);
  sensor.noise_cholesky = 1e-3 * Eigen::Matrix3d::Identity();
  return sensor;
}

State prior(const Eigen::Vector4d &q, double sigma) {
  Matrix6 p = Matrix6::Zero();
  p.diagonal() << sigma * sigma, sigma * sigma, sigma * sigma, kRateVariance,
      kRateVariance, kRateVariance;
  return {q, Eigen::Vector3d::Zero(), p};
}

using Stepper = std::function<State(const State &, const std::vector<Sensor> &,
                                    const Eigen::VectorXd &, bool, bool)>;

bool same(const State &a, const State &b) {
  return a.quaternion == b.quaternion && a.rate == b.rate &&
         a.covariance == b.covariance;
}

struct Case {
  Eigen::Vector4d q0;
  double sigma, f1;
  Eigen::Vector4d q1;
  Eigen::Vector3d variance;   // P00, P11, P22
  Eigen::Vector3d covariance; // P01, P02, P12
};
} // namespace

int main() {
  // Truncated normal moments: quadrature, and scipy.stats.truncnorm values
  // {mean, sigma, lower, expected, variance}.
  const double table[7][5] = {
      {0.0, 1.0, 0.0, 0.7978845608028654, 0.3633802276324186},
      {0.3, 0.5, 0.1, 0.5809413518984814, 0.11488368641375732},
      {-1.0, 0.5, 0.0, 0.18660776641142007, 0.028569775103520823},
      {-2.0, 0.4, 0.0, 0.07460158685034068, 0.005231429538729896},
      {1.0, 0.25, 0.0, 1.0000334586161173, 0.06246654026440386},
      {-3.0, 0.1, 0.0, 0.003325966743466413, 1.1037714822382807e-05},
      {-0.7, 0.02, 0.0, 0.0005704994119211104, 3.2494207626396766e-07}};
  for (const auto &row : table) {
    const TruncatedMoments m =
        truncated_gaussian_moments(row[0], row[1] * row[1], row[2]);
    CHECK(std::abs(m.expected - row[3]) < 1e-12 * std::max(1.0, std::abs(row[3])));
    // scipy's variance loses digits far in the tail (2.7e-8 at 30 sigma); the
    // quadrature below is the sharper reference there.
    const double tail = (row[2] - row[0]) / row[1] > 3.0 ? 1e-7 : 1e-11;
    CHECK(std::abs(m.variance - row[4]) < tail * row[4]);
    const auto q = quadrature_moments(row[0], row[1], row[2]);
    CHECK(std::abs(m.expected - q[0]) < 1e-9 * row[1]);
    CHECK(std::abs(m.variance - q[1]) < 1e-8 * row[4]);
  }
  // Across the switch to the continued fraction at 3 sigma.
  for (double a = 2.9; a < 3.11; a += 0.02) {
    const TruncatedMoments m = truncated_gaussian_moments(-a, 1.0, 0.0);
    const auto q = quadrature_moments(-a, 1.0, 0.0);
    CHECK(std::abs(m.expected - q[0]) < 1e-10);
    CHECK(std::abs(m.variance - q[1]) < 1e-10);
  }
  // Limits: silence was certain; no spread.
  CHECK(truncated_gaussian_moments(1.0, 0.01, 0.0).expected == 1.0);
  CHECK(truncated_gaussian_moments(1.0, 0.01, 0.0).variance == 0.01);
  CHECK(truncated_gaussian_moments(-0.2, 0.0, 0.0).expected == 0.0);
  CHECK(truncated_gaussian_moments(0.2, 0.0, 0.0).expected == 0.2);

  // non_detection_moments: the truncated moments up to 3 sigma, then with the
  // standard deviation widened to a third of the distance (scipy values).
  {
    const TruncatedMoments near = non_detection_moments(-0.1, 0.0025, 0.0);
    CHECK(std::abs(near.expected - 0.018660776641142005) < 1e-14);
    CHECK(std::abs(near.variance - 0.00028569775103520827) < 1e-15);
    const TruncatedMoments edge = non_detection_moments(-0.14, 0.0025, 0.0);
    CHECK(std::abs(edge.expected - 0.014893304046339623) < 1e-13);
    CHECK(std::abs(edge.variance - 0.00019312692809573737) < 1e-14);
    const TruncatedMoments far = non_detection_moments(-0.6, 0.0025, 0.0);
    CHECK(std::abs(far.expected - 0.05661973098608797) < 1e-13);
    CHECK(std::abs(far.variance - 0.002822367471410234) < 1e-14);
    CHECK(far.variance > 0.0025); // wider than the prediction that failed
    const TruncatedMoments out = non_detection_moments(0.5, 0.0025, 0.0);
    CHECK(out.expected == 0.5 && out.variance == 0.0025);
    const TruncatedMoments flat = non_detection_moments(-0.5, 0.0, 0.0);
    CHECK(flat.expected == -0.5 && flat.variance == 0.0);
  }

  // outside_fov_angle: positive exactly when the sensor rule gives no reading,
  // and equal to the angle from the nearest bounding plane.
  {
    const double f1 = kPi / 6.0;
    const Sensor square = fine_sensor(5), wide = fine_sensor(5, kHalf, f1);
    int inside = 0, outside = 0;
    for (int i = 0; i < 4000; ++i) {
      // A fixed lattice of directions over the whole sphere.
      const double z = -1.0 + 2.0 * (i + 0.5) / 4000.0;
      const double phi = 2.399963229728653 * i;
      const double r = std::sqrt(1.0 - z * z);
      const Eigen::Vector3d d(r * std::cos(phi), r * std::sin(phi), z);
      for (const Sensor *sensor : {&square, &wide}) {
        const double angle = outside_fov_angle(*sensor, 3.0 * d);
        const bool seen = in_view(d, sensor->fov[0], sensor->fov[1]);
        CHECK((angle <= 0.0) == seen);
        CHECK(std::abs(angle - plane_angle(d, sensor->fov[0], sensor->fov[1])) <
              1e-12);
        (seen ? inside : outside) += 1;
      }
    }
    CHECK(inside > 500 && outside > 5000);
    // One for one with a rotation towards a side.
    for (double theta : {0.2, 0.9, 1.0, 1.2, 1.5}) {
      const Eigen::Vector3d d(std::sin(theta), 0.0, std::cos(theta));
      CHECK(std::abs(outside_fov_angle(square, d) - (theta - kHalf)) < 1e-12);
    }
  }

  // non_detection_valid.
  {
    Sensor earth = fine_sensor(5), sun = fine_sensor(4);
    CHECK(non_detection_valid(earth, false) && non_detection_valid(earth, true));
    CHECK(non_detection_valid(sun, true) && !non_detection_valid(sun, false));
    Sensor other = earth;
    other.enabled = false;
    CHECK(!non_detection_valid(other, true));
    other = earth;
    other.reference.setZero();
    CHECK(!non_detection_valid(other, true));
    other.reference = Eigen::Vector3d(kNaN, 0.0, 1.0);
    CHECK(!non_detection_valid(other, true));
    other = earth;
    other.fov[1] = 0.5 * kPi;
    CHECK(!non_detection_valid(other, true));
    other.fov[1] = 0.0;
    CHECK(!non_detection_valid(other, true));
    for (int code : {0, 1, 2, 3}) {
      other = earth;
      other.code = code;
      CHECK(!non_detection_valid(other, true));
    }
  }

  const std::vector<std::pair<const char *, Stepper>> filters = {
      {"ukf",
       [](const State &s, const std::vector<Sensor> &sensors,
          const Eigen::VectorXd &z, bool on, bool lit) {
         // Underweighting off, then the no-reading switch and sun_lit.
         return AttitudeSequentialUKF::step(s, Eigen::Matrix3d::Zero(), 0.0, z,
                                            sensors, 1.0, 2.0, 0.0, false, on,
                                            lit);
       }},
      {"srukf",
       [](const State &s, const std::vector<Sensor> &sensors,
          const Eigen::VectorXd &z, bool on, bool lit) {
         return AttitudeSequentialSRUKF::step(s, Eigen::Matrix3d::Zero(), 0.0,
                                              z, sensors, 1.0, 2.0, 0.0, false,
                                              on, lit);
       }},
  };
  const Eigen::VectorXd silent = Eigen::Vector2d(kNaN, kNaN);

  // One update against the separate numpy implementation. Target +z inertial,
  // identity mount; q0 puts it (1 sigma inside, azimuth 0.4), (12 sigma
  // inside, azimuth 0.4: the bound on a surprising silence), (1 sigma outside)
  // of a 60 deg square field of view, and 1 sigma inside the narrow side of a
  // 60 x 30 deg one.
  const std::vector<Case> cases = {
      {{0.8782534828982841, -0.1862180514967034, 0.44044711041600043, 0.0},
       0.05, kHalf,
       {0.8527396659373209, -0.19514873216173184, 0.48448819201384186,
        -0.004819364266543246},
       {0.0023327818402727883, 0.0005769189770463825, 0.0024487045982430995},
       {0.0005793948875584792, -0.00010047220743183998,
        0.00033464726749265637}},
      {{0.9751057720756807, -0.08634971600729065, 0.2042362842644539, 0.0},
       0.05, kHalf,
       {0.8485109327021187, -0.13204587951599894, 0.5121396047721063,
        -0.017495942721024865},
       {0.002792652625160051, 0.0029935045769229163, 0.002788096018516969},
       {-3.7800041914606155e-05, 3.996226404642637e-06,
        -2.1961281042505893e-05}},
      {{0.8532560869835718, 0.0, 0.5214921380284495, 0.0},
       0.05, kHalf,
       {0.8494777199677123, 0.0, 0.5276244907872049, 0.0},
       {0.002500129705079941, 0.0015740336899614437, 0.002500129705079941},
       {0.0, 0.0, 0.0}},
      {{0.9720937923301699, -0.2345925380593945, 0.0, 0.0},
       0.05, kPi / 6.0,
       {0.9624620572999629, -0.271416263805106, 0.0, 0.0},
       {0.0005009599741647628, 0.0025036223300984404, 0.0025036223300984404},
       {0.0, 0.0, 0.0}},
  };
  for (const auto &[name, filter] : filters) {
    (void)name;
    for (const Case &c : cases) {
      const std::vector<Sensor> sensors = {fine_sensor(5, kHalf, c.f1)};
      const State next = filter(prior(c.q0, c.sigma), sensors, silent, true, false);
      CHECK((next.quaternion - c.q1).norm() < 1e-9);
      const double scale = c.sigma * c.sigma;
      for (int i = 0; i < 3; ++i)
        CHECK(std::abs(next.covariance(i, i) - c.variance[i]) < 2e-9 * scale);
      CHECK(std::abs(next.covariance(0, 1) - c.covariance[0]) < 2e-9 * scale);
      CHECK(std::abs(next.covariance(0, 2) - c.covariance[1]) < 2e-9 * scale);
      CHECK(std::abs(next.covariance(1, 2) - c.covariance[2]) < 2e-9 * scale);
      CHECK((next.covariance - next.covariance.transpose()).norm() < 1e-15);
      CHECK(next.rate.norm() < 1e-12);
      // Switched off (the default), the silent sensor is skipped as before.
      const State off = filter(prior(c.q0, c.sigma), sensors, silent, false, true);
      CHECK(!same(next, off));
      CHECK((off.quaternion - c.q0).norm() < 1e-12);
      CHECK(std::abs(off.covariance(0, 0) - scale) < 1e-12 * scale);
    }

    // When the silence must not be used, the result is bit-identical to the
    // update switched off.
    const Case &c = cases[0];
    const State start = prior(c.q0, c.sigma);
    const std::vector<Sensor> earth = {fine_sensor(5)}, sun = {fine_sensor(4)};
    const State off = filter(start, earth, silent, false, true);
    CHECK(!same(filter(start, sun, silent, true, true), off));
    // Eclipse: the Sun sensor is silent whatever the attitude.
    CHECK(same(filter(start, sun, silent, true, false), off));
    // The Earth sensor does not depend on the Sun.
    CHECK(same(filter(start, earth, silent, true, false),
               filter(start, earth, silent, true, true)));
    std::vector<Sensor> changed = earth;
    changed[0].enabled = false;
    CHECK(same(filter(start, changed, silent, true, true), off));
    changed = earth;
    changed[0].fov[1] = 0.5 * kPi;
    CHECK(same(filter(start, changed, silent, true, true), off));
    changed = earth;
    changed[0].reference.setZero();
    CHECK(same(filter(start, changed, silent, true, true), off));
    // A reading that is only partly NaN is not "no reading".
    const Eigen::VectorXd partly = Eigen::Vector2d(0.1, kNaN);
    CHECK(same(filter(start, earth, partly, true, true),
               filter(start, earth, partly, false, true)));
    // The filter already has the target 10 sigma out of view.
    const double far = 0.5 * (kHalf + 10.0 * c.sigma);
    const State out = prior({std::cos(far), 0.0, std::sin(far), 0.0}, c.sigma);
    CHECK(same(filter(out, earth, silent, true, true),
               filter(out, earth, silent, false, true)));
  }

  // The estimator carries the switch, off by default.
  {
    const Matrix6 p = Matrix6::Identity() * 1e-4;
    const Eigen::Vector4d q(1.0, 0.0, 0.0, 0.0);
    const Eigen::Matrix3d psd = Eigen::Matrix3d::Identity() * 1e-10;
    CHECK(!AttitudeSequentialUKF(q, Eigen::Vector3d::Zero(), p, psd)
               .fine_sensor_no_reading_update);
    CHECK(!AttitudeSequentialSRUKF(q, Eigen::Vector3d::Zero(), p, psd)
               .fine_sensor_no_reading_update);
    // After record: fine_sensor_underweighting, then this switch.
    const AttitudeSequentialUKF ukf_on(q, Eigen::Vector3d::Zero(), p, psd, 1.0,
                                       2.0, 0.0, {}, false, true);
    const AttitudeSequentialSRUKF srukf_on(q, Eigen::Vector3d::Zero(), p, psd,
                                           1.0, 2.0, 0.0, {}, false, true);
    CHECK(ukf_on.fine_sensor_no_reading_update);
    CHECK(!ukf_on.fine_sensor_underweighting);
    CHECK(srukf_on.fine_sensor_no_reading_update);
    CHECK(!srukf_on.fine_sensor_underweighting);
  }
  return 0;
}
