// Matrix exponential and Van Loan discretization against closed forms and a
// fine-step reference written here (RK4 of dPhi/ds = F Phi, trapezoid sums).
#include "matrix_exponential.hpp"
#include <Eigen/Dense>
#include <cmath>
#include <stdexcept>
#include <string>
#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition))                                                          \
      throw std::runtime_error(std::string(__FILE__) + ":" +                   \
                               std::to_string(__LINE__) +                      \
                               " failed: " #condition);                        \
  } while (false)
namespace math = omni::math;
using Eigen::MatrixXd;

namespace {
struct Reference {
  MatrixXd phi, q, gamma;
};
Reference reference_integrals(const MatrixXd &f, const MatrixXd &qc,
                              const MatrixXd &b, double dt, int steps) {
  const double h = dt / steps;
  MatrixXd phi = MatrixXd::Identity(f.rows(), f.cols());
  MatrixXd q = MatrixXd::Zero(f.rows(), f.cols());
  MatrixXd gamma = MatrixXd::Zero(b.rows(), b.cols());
  MatrixXd prev_q = phi * qc * phi.transpose(), prev_g = phi * b;
  for (int i = 0; i < steps; ++i) {
    const MatrixXd k1 = f * phi;
    const MatrixXd k2 = f * (phi + 0.5 * h * k1);
    const MatrixXd k3 = f * (phi + 0.5 * h * k2);
    const MatrixXd k4 = f * (phi + h * k3);
    phi += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    const MatrixXd next_q = phi * qc * phi.transpose(), next_g = phi * b;
    q += 0.5 * h * (prev_q + next_q);
    gamma += 0.5 * h * (prev_g + next_g);
    prev_q = next_q;
    prev_g = next_g;
  }
  return {phi, q, gamma};
}

void test_skew_matches_rodrigues() {
  const Eigen::Vector3d v(0.3, -1.1, 0.7);
  const double theta = v.norm();
  Eigen::Matrix3d k;
  k << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  const Eigen::Matrix3d expected = Eigen::Matrix3d::Identity() +
                                   std::sin(theta) / theta * k +
                                   (1 - std::cos(theta)) / (theta * theta) * k * k;
  CHECK((math::matrix_exponential(k) - expected).cwiseAbs().maxCoeff() < 1e-14);
}

void test_nilpotent_series() {
  MatrixXd n(4, 4);
  n << 0, 2, -1, 3, 0, 0, 4, 0.5, 0, 0, 0, -2, 0, 0, 0, 0;
  // N^2 has (0,2) = 8, (0,3) = 3, (1,3) = -8; N^3 has (0,3) = -16.
  MatrixXd expected(4, 4);
  expected << 1, 2, -1 + 8.0 / 2, 3 + 3.0 / 2 - 16.0 / 6, 0, 1, 4,
      0.5 - 8.0 / 2, 0, 0, 1, -2, 0, 0, 0, 1;
  CHECK((math::matrix_exponential(n) - expected).cwiseAbs().maxCoeff() < 1e-13);
}

void test_scaling_and_squaring() {
  MatrixXd d = MatrixXd::Zero(3, 3);
  d.diagonal() << 12.0, -30.0, 0.5;
  const MatrixXd e = math::matrix_exponential(d);
  CHECK(std::abs(e(0, 0) / std::exp(12.0) - 1) < 1e-13);
  CHECK(std::abs(e(1, 1) / std::exp(-30.0) - 1) < 1e-12);
  CHECK(std::abs(e(2, 2) - std::exp(0.5)) < 1e-14);
  bool threw = false;
  try {
    math::matrix_exponential(MatrixXd::Constant(1, 1, std::nan("")));
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
}

void test_double_integrator() {
  const double dt = 3.0, q = 2e-4;
  MatrixXd f(2, 2), qc(2, 2);
  f << 0, 1, 0, 0;
  qc << 0, 0, 0, q;
  const auto [phi, qd] = math::van_loan_discretize(f, qc, dt);
  MatrixXd phi_expected(2, 2), q_expected(2, 2);
  phi_expected << 1, dt, 0, 1;
  q_expected << q * dt * dt * dt / 3, q * dt * dt / 2, q * dt * dt / 2, q * dt;
  CHECK((phi - phi_expected).cwiseAbs().maxCoeff() < 1e-15);
  CHECK((qd - q_expected).cwiseAbs().maxCoeff() < 1e-17);
}

void test_fine_step_reference() {
  MatrixXd f(4, 4), qc(4, 4), b(4, 2), qu(2, 2);
  f << -0.05, 0.4, -1.0, 0.0, -0.4, -0.05, 0.0, -1.0, 0.0, 0.0, -0.02, 0.15,
      0.0, 0.0, -0.15, -0.02;
  qc << 1e-6, 0, 0, 0, 0, 2e-6, 0, 0, 0, 0, 3e-5, 1e-5, 0, 0, 1e-5, 4e-5;
  b << 0, 0, 0, 0, 0.7, -0.2, 0.1, 0.9;
  qu << 4e-4, 0, 0, 9e-4;
  const double dt = 5.0;
  const Reference ref = reference_integrals(f, qc, b, dt, 200000);
  const auto [phi, qd] = math::van_loan_discretize(f, qc, dt);
  CHECK((phi - ref.phi).cwiseAbs().maxCoeff() < 1e-12);
  CHECK((qd - ref.q).cwiseAbs().maxCoeff() <
        1e-9 * ref.q.cwiseAbs().maxCoeff());
  const MatrixXd held = math::zero_order_hold_noise(f, b, qu, dt);
  const MatrixXd expected = ref.gamma * qu * ref.gamma.transpose();
  CHECK((held - expected).cwiseAbs().maxCoeff() <
        1e-9 * expected.cwiseAbs().maxCoeff());
  CHECK(math::zero_order_hold_noise(f, b, MatrixXd::Zero(2, 2), dt).isZero(0));
}
} // namespace

int main() {
  test_skew_matches_rodrigues();
  test_nilpotent_series();
  test_scaling_and_squaring();
  test_double_integrator();
  test_fine_step_reference();
  return 0;
}
