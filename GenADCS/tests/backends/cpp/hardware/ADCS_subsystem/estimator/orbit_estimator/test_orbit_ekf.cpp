// Orbit EKF against independent references: the J-gravity kernel (central
// differences for the gradient), an in-test RK4 (state and finite-difference
// STM), closed-form Kalman algebra, and NEES consistency (Bar-Shalom, Li &
// Kirubarajan 2001, sec. 5.4) on a Keplerian truth and on a J2 truth
// integrated here with RK4 at a 0.1 s substep.
#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/orbit_estimator/orbit_ekf.hpp"
#include "orbit_test_support.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace omni::hardware::estimator::orbit;
namespace ot = orbit_test;

namespace {
const double kJd = 2461000.5;
Matrix6 noise_matrix() {
  return (Vector6() << 100, 100, 100, 0.01, 0.01, 0.01).finished().asDiagonal();
}
Matrix6 prior() {
  return (Vector6() << 1e6, 1e6, 1e6, 1, 1, 1).finished().asDiagonal();
}

// Per-time-step NEES averaged over runs; true when at least 90 % of the
// steps lie in the chi-square(6 M)/M 95 % band. Errors are strongly
// correlated in time, so the time mean is held to the same band.
bool nees_consistent(const std::vector<std::vector<double>> &nees) {
  const std::size_t steps = nees.front().size();
  const double runs = static_cast<double>(nees.size());
  int inside = 0;
  double mean = 0.0;
  for (std::size_t k = 0; k < steps; ++k) {
    double avg = 0.0;
    for (const auto &run : nees)
      avg += run[k] / runs;
    if (avg > 4.5786321 && avg < 7.61057014)
      ++inside;
    mean += avg / static_cast<double>(steps);
  }
  const bool ok =
      inside >= 0.9 * static_cast<double>(steps) && mean > 4.5786321 &&
      mean < 7.61057014;
  if (!ok)
    std::cerr << "NEES: " << inside << "/" << steps << " steps in band, mean "
              << mean << "\n";
  return ok;
}

std::vector<double> run_filter(const std::vector<Vector6> &truths, double dt,
                               int degree, std::uint64_t seed,
                               double *final_position_error = nullptr) {
  std::mt19937_64 rng(seed);
  const Matrix6 p0 = prior();
  const Matrix6 r = noise_matrix();
  const Matrix6 lp = p0.llt().matrixL();
  const Matrix6 lr = r.llt().matrixL();
  const Vector6 x0 = truths[0] + lp * ot::normals(rng);
  OrbitEKF ekf(x0.head<3>(), x0.tail<3>(), p0, Matrix6::Zero(), degree);
  OrbitEstimate estimate = ekf.prepare();
  std::vector<double> nees;
  for (std::size_t k = 0; k < truths.size(); ++k) {
    const Vector6 z = truths[k] + lr * ot::normals(rng);
    estimate = ekf.update(estimate, {{z, r}}, k == 0 ? 0.0 : dt,
                          kJd + k * dt / 86400.0);
    const Vector6 err = estimate.state() - truths[k];
    nees.push_back(err.dot(estimate.covariance.ldlt().solve(err)));
    if (final_position_error)
      *final_position_error = err.head<3>().norm();
  }
  return nees;
}
} // namespace

int main() {
  const std::vector<Eigen::Vector3d> positions = {
      {6.878e6, 0.0, 0.0}, {3.1e6, -4.2e6, 4.5e6}, {-1.0e6, 2.0e6, -6.6e6}};
  for (int degree : {0, 2}) {
    for (const auto &r : positions) {
      Vector6 x;
      x << r, 1.0, 7.5e3, -3.0;
      const Vector6 d = two_body_derivative(x, degree);
      const Eigen::Vector3d a = ot::accel(r, degree == 2);
      CHECK((d.head<3>() - x.tail<3>()).isZero(0.0));
      CHECK(((d.tail<3>() - a).array().abs() <= 1e-13 * a.norm()).all());
      Eigen::Matrix3d numeric;
      for (int j = 0; j < 3; ++j) {
        Eigen::Vector3d delta = Eigen::Vector3d::Zero();
        delta[j] = 1.0;
        numeric.col(j) = (ot::accel(r + delta, degree == 2) -
                          ot::accel(r - delta, degree == 2)) / 2.0;
      }
      const Eigen::Matrix3d g = two_body_gradient(r, degree);
      CHECK((g - numeric).cwiseAbs().maxCoeff() <=
            1e-9 * numeric.cwiseAbs().maxCoeff());
    }
  }
  // RK4 state and STM against an in-test RK4 and its central differences.
  Vector6 x;
  x << positions[1], -5.0e3, -4.0e3, 2.0e3;
  for (double dt : {1.0, 10.0, 60.0}) {
    const auto [x_next, phi] = rk4_state_and_stm(x, dt, 2);
    CHECK((x_next - ot::rk4_reference(x, dt, true)).cwiseAbs().maxCoeff() < 1e-6);
    const Vector6 scale = (Vector6() << 100, 100, 100, 1, 1, 1).finished();
    Matrix6 numeric;
    for (int j = 0; j < 6; ++j) {
      Vector6 delta = Vector6::Zero();
      delta[j] = scale[j];
      numeric.col(j) = (ot::rk4_reference(x + delta, dt, true) -
                        ot::rk4_reference(x - delta, dt, true)) / (2 * scale[j]);
    }
    CHECK((phi - numeric).cwiseAbs().maxCoeff() < 1e-9 * std::max(1.0, dt));
  }
  // First tick updates only; later ticks predict and add Q once.
  const Vector6 x0 = ot::kepler_state(0.0);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const Matrix6 q = (Vector6() << 4, 4, 4, 1e-4, 1e-4, 1e-4).finished().asDiagonal();
  OrbitEKF ekf(x0.head<3>(), x0.tail<3>(), prior(), q);
  OrbitEstimate e = ekf.update(ekf.prepare(), {{Vector6::Constant(nan), noise_matrix()}}, 10.0, kJd);
  CHECK(e.state() == x0);
  CHECK(e.covariance == prior());
  e = ekf.update(e, {{Vector6::Constant(nan), noise_matrix()}}, 10.0, kJd);
  const auto [xp, phi] = rk4_state_and_stm(x0, 10.0, 2);
  CHECK((e.state() - xp).cwiseAbs().maxCoeff() < 1e-8);
  const Matrix6 expected_p = phi * prior() * phi.transpose() + q;
  CHECK(((e.covariance - expected_p).array().abs() <=
         1e-12 * expected_p.cwiseAbs().maxCoeff()).all());
  // One update equals the closed-form Kalman update; two receivers equal the
  // stacked update.
  {
    Matrix6 p = prior();
    p(0, 3) = p(3, 0) = 20.0;
    OrbitEKF f(x0.head<3>(), x0.tail<3>(), p, Matrix6::Zero());
    Vector6 z = x0;
    z += (Vector6() << 30, -20, 10, 0.3, -0.1, 0.2).finished();
    const OrbitEstimate u = f.update(f.prepare(), {{z, noise_matrix()}}, 0.0, kJd);
    const Matrix6 gain = p * (p + noise_matrix()).inverse();
    CHECK((u.state() - (x0 + gain * (z - x0))).cwiseAbs().maxCoeff() < 1e-6);
    const Matrix6 pk = (Matrix6::Identity() - gain) * p;
    CHECK((u.covariance - pk).cwiseAbs().maxCoeff() < 1e-9 * 1e6);
  }
  {
    OrbitEKF f(x0.head<3>(), x0.tail<3>(), prior(), Matrix6::Zero());
    const Vector6 z1 = x0.array() + 5.0, z2 = x0.array() - 3.0;
    const Matrix6 r2 = 2.5 * noise_matrix();
    const OrbitEstimate u = f.update(f.prepare(), {{z1, noise_matrix()}, {z2, r2}}, 0.0, kJd);
    Eigen::Matrix<double, 12, 6> h;
    h << Matrix6::Identity(), Matrix6::Identity();
    Eigen::Matrix<double, 12, 12> r = Eigen::Matrix<double, 12, 12>::Zero();
    r.topLeftCorner<6, 6>() = noise_matrix();
    r.bottomRightCorner<6, 6>() = r2;
    const Eigen::Matrix<double, 6, 12> gain =
        prior() * h.transpose() * (h * prior() * h.transpose() + r).inverse();
    Eigen::Matrix<double, 12, 1> z;
    z << z1, z2;
    CHECK((u.state() - (x0 + gain * (z - h * x0))).cwiseAbs().maxCoeff() < 1e-6);
    CHECK((u.covariance - (Matrix6::Identity() - gain * h) * prior())
              .cwiseAbs().maxCoeff() < 1e-9 * 1e6);
  }
  // NEES consistency on a Keplerian truth (point-mass filter).
  {
    std::vector<Vector6> truths;
    for (int k = 0; k <= 120; ++k)
      truths.push_back(ot::kepler_state(10.0 * k));
    std::vector<std::vector<double>> nees;
    double final_error = 0.0, sum_sq = 0.0;
    for (std::uint64_t seed = 0; seed < 20; ++seed) {
      nees.push_back(run_filter(truths, 10.0, 0, seed, &final_error));
      sum_sq += final_error * final_error;
    }
    CHECK(nees_consistent(nees));
    CHECK(std::sqrt(sum_sq / 20.0) < 100.0);
  }
  // NEES consistency on a J2 truth integrated here with RK4 at 0.1 s.
  {
    std::vector<Vector6> truths = {ot::kepler_state(0.0)};
    Vector6 s = truths[0];
    for (int k = 1; k <= 120; ++k) {
      for (int sub = 0; sub < 100; ++sub)
        s = ot::rk4_reference(s, 0.1, true);
      truths.push_back(s);
    }
    std::vector<std::vector<double>> nees;
    for (std::uint64_t seed = 0; seed < 20; ++seed)
      nees.push_back(run_filter(truths, 10.0, 2, seed));
    CHECK(nees_consistent(nees));
  }
  // Validation.
  auto throws = [](auto make) {
    try {
      make();
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  CHECK(throws([&] { OrbitEKF(x0.head<3>(), x0.tail<3>(), -prior(), Matrix6::Zero()); }));
  CHECK(throws([&] { OrbitEKF(x0.head<3>(), x0.tail<3>(), prior(), Matrix6::Zero(), 3); }));
  CHECK(throws([&] {
    OrbitEKF(Eigen::Vector3d(nan, 0, 0), x0.tail<3>(), prior(), Matrix6::Zero());
  }));
  CHECK(throws([&] { ekf.update(ekf.prepare(), {}, -1.0, kJd); }));
  return 0;
}
