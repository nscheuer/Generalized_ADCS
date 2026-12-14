// GNSS pass-through against closed forms: the reading and covariance pass
// through, ECEF-axis noise rotates by the Earth rotation angle at J2000, and
// a Monte Carlo NEES of the pass-through error is chi-square(6) consistent.
#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/orbit_estimator/orbit_gnss.hpp"
#include "orbit_test_support.hpp"
#include <Eigen/Eigenvalues>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace omni::hardware::estimator::orbit;
using orbit_test::era;
using orbit_test::rz;

int main() {
  Matrix6 noise;
  noise << 100, 20, 0, 1, 0, 0, 20, 64, 5, 0, 0.5, 0, 0, 5, 36, 0, 0, 0.2, 1, 0,
      0, 0.04, 0.001, 0, 0, 0.5, 0, 0.001, 0.0225, 0, 0, 0, 0.2, 0, 0, 0.01;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double j2000 = 2451545.0;

  OrbitGNSS gnss;
  OrbitEstimate estimate = gnss.prepare();
  CHECK(!estimate.valid);
  CHECK(std::isnan(estimate.position[0]));
  Vector6 reading;
  reading << 6.9e6, 1.0e3, -2.0e3, 1.0, 7.6e3, 0.5;
  std::vector<OrbitMeasurement> measurements = {
      {Vector6::Constant(nan), noise}, {reading, 4 * noise},
      {reading.array() + 100.0, noise}};
  estimate = gnss.update(estimate, measurements, 10.0, j2000);
  CHECK(estimate.valid);
  CHECK(estimate.state() == reading);
  CHECK(estimate.covariance == 4 * noise);
  const OrbitEstimate held =
      gnss.update(estimate, {{Vector6::Constant(nan), noise}}, 10.0, j2000 + 1e-3);
  CHECK(held.state() == reading);
  CHECK(held.covariance == 4 * noise);
  CHECK(held.julian_date == j2000 + 1e-3);

  // ECEF-axis noise at J2000: z-rotation by the Earth rotation angle, within
  // the nutation size (below 1e-4 rad).
  const Vector6 std_ecef = (Vector6() << 3, 7, 11, 0.05, 0.2, 0.4).finished();
  const Matrix6 diag = std_ecef.array().square().matrix().asDiagonal();
  const Matrix6 rotated = measurement_covariance(diag, true, j2000);
  const Eigen::Matrix3d c = rz(era(j2000));
  for (int start : {0, 3}) {
    const Eigen::Matrix3d d =
        std_ecef.segment<3>(start).array().square().matrix().asDiagonal();
    const Eigen::Matrix3d expected = c * d * c.transpose();
    const double tol = 2e-4 * std_ecef[start + 2] * std_ecef[start + 2];
    CHECK((rotated.block<3, 3>(start, start) - expected).cwiseAbs().maxCoeff() < tol);
  }
  CHECK((rotated.block<3, 3>(0, 3).isZero(0.0)));
  // Eigenvalues and trace are preserved at any epoch.
  for (double jd : {2451545.0, 2460000.25, 2461000.5}) {
    const Matrix6 r = measurement_covariance(diag, true, jd);
    for (int start : {0, 3}) {
      const Eigen::Matrix3d block = r.block<3, 3>(start, start);
      CHECK(block == block.transpose());
      Eigen::Vector3d eig =
          Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(block).eigenvalues();
      Eigen::Vector3d want = std_ecef.segment<3>(start).array().square();
      std::sort(want.data(), want.data() + 3);
      CHECK(((eig - want).array().abs() <= 1e-12 * want.array()).all());
      CHECK(std::abs(block.trace() - want.sum()) <= 1e-13 * want.sum());
    }
  }
  OrbitGNSS ecef("ecef");
  const OrbitEstimate e2 = ecef.update(ecef.prepare(), {{reading, diag}}, 0.0, j2000);
  CHECK(e2.covariance == rotated);
  CHECK(measurement_covariance(noise, false, j2000) == noise);

  // Monte Carlo NEES of the pass-through error: chi-square(6 * 400) bounds.
  std::mt19937_64 rng(20261207);
  const Matrix6 chol = noise.llt().matrixL();
  Vector6 truth;
  truth << 6.9e6, -1.0e5, 2.0e5, 10.0, 7.5e3, -200.0;
  OrbitEstimate current = gnss.prepare();
  double total = 0.0;
  for (int k = 0; k < 400; ++k) {
    const Vector6 z = truth + chol * orbit_test::normals(rng);
    current = gnss.update(current, {{z, noise}}, 1.0, j2000);
    const Vector6 err = current.state() - truth;
    total += err.dot(current.covariance.ldlt().solve(err));
  }
  CHECK(total > 2266.11383082 && total < 2537.67455387);

  bool threw = false;
  try {
    OrbitGNSS bad("itrs");
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
  threw = false;
  try {
    OrbitGNSS bad("sensor", {"estimated_attitude"});
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
  return 0;
}
