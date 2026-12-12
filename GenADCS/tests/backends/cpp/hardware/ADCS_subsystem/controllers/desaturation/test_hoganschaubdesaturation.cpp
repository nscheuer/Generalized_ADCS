#include "check.hpp"
#include "hardware/ADCS_subsystem/controllers/desaturation/hoganschaubdesaturation.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace omni::hardware::controllers;

namespace {

template <typename F> bool throws_invalid_argument(F &&f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}

void test_validation_and_scalar_u0() {
  CHECK(throws_invalid_argument([] { HoganSchaubManagement bad(0.0); }));
  CHECK(throws_invalid_argument([] {
    HoganSchaubManagement bad(0.5, std::numeric_limits<double>::quiet_NaN());
  }));

  HoganSchaubManagement hs(0.5, 0.1, 0.2);
  CHECK(!hs.per_wheel());
  CHECK(hs.to_params().isApprox(Eigen::Vector3d(0.5, 0.1, 0.2), 1e-12));
  CHECK(NoDesaturation().to_params().isApprox(Eigen::Vector3d::Zero(), 1e-12));

  const Eigen::VectorXd u0 = hogan_schaub_u0(
      Eigen::Vector3d(0.3, -0.1, 0.1), 0.5, Eigen::Vector3d::Constant(0.1));
  CHECK(u0.isApprox(Eigen::Vector3d(0.1, -0.1, 0.0), 1e-12));
}

void test_per_wheel_validation() {
  Eigen::VectorXd bad_nan(3);
  bad_nan << 0.1, std::numeric_limits<double>::quiet_NaN(), 0.0;
  CHECK(throws_invalid_argument(
      [&] { HoganSchaubManagement bad(0.5, bad_nan); }));
  Eigen::VectorXd bad_inf(2);
  bad_inf << 0.1, std::numeric_limits<double>::infinity();
  CHECK(throws_invalid_argument(
      [&] { HoganSchaubManagement bad(0.5, bad_inf); }));
  CHECK(throws_invalid_argument(
      [] { HoganSchaubManagement bad(0.5, Eigen::VectorXd(0)); }));

  Eigen::VectorXd t(4);
  t << 0.1, -0.2, 0.0, 0.05;
  HoganSchaubManagement hs(0.5, t, 0.2);
  CHECK(hs.per_wheel());
  CHECK(hs.target_momenta() == t);
  CHECK(std::isnan(hs.target_momentum()));
  CHECK(std::isnan(hs.to_params()[1]));
  CHECK(hs.target_vector(4) == t);
  CHECK(throws_invalid_argument([&] { (void)hs.target_vector(3); }));

  // A scalar target broadcasts to any wheel count; NoDesaturation gives zeros.
  HoganSchaubManagement scalar(0.5, 0.02);
  CHECK(scalar.target_vector(4) == Eigen::VectorXd::Constant(4, 0.02));
  CHECK(NoDesaturation().target_vector(3) == Eigen::VectorXd::Zero(3));
}

void test_per_wheel_u0() {
  // u_0 = k (h - h*): 0.5 * ([0.3, -0.1, 0.1, 0.05] - [0.1, -0.2, 0, 0.05]).
  Eigen::VectorXd h(4), t(4), expected(4);
  h << 0.3, -0.1, 0.1, 0.05;
  t << 0.1, -0.2, 0.0, 0.05;
  expected << 0.1, 0.05, 0.05, 0.0;
  CHECK((hogan_schaub_u0(h, 0.5, t) - expected).cwiseAbs().maxCoeff() < 1e-15);
  CHECK(throws_invalid_argument(
      [&] { (void)hogan_schaub_u0(h, 0.5, Eigen::Vector3d::Zero()); }));
}

void test_per_wheel_mtq_dump() {
  // Three orthogonal wheels: H_err = h - t = [0.2, 0.1, 0.1].
  // B = [0, 0, 2e-5]: H_err x B = [2e-6, -4e-6, 0], |B|^2 = 4e-10,
  // m = k_m (H_err x B) / |B|^2 = 2e-6 / 4e-10 * [2e-6, -4e-6, 0]
  //   = [0.01, -0.02, 0].
  const Eigen::Vector3d h(0.3, -0.1, 0.1);
  const Eigen::Vector3d t(0.1, -0.2, 0.0);
  const Eigen::MatrixXd axes = Eigen::Matrix3d::Identity();
  const Eigen::MatrixXd mtq_pinv = Eigen::Matrix3d::Identity();
  const Eigen::VectorXd mtq_max = Eigen::VectorXd::Constant(3, 1.0);
  const Eigen::Vector3d readings(0.0, 0.0, 2e-5);
  SensorConfig sc;
  sc.push_back(SensorEntry{1, Eigen::Vector4d(1.0, 0.0, 0.0, 0.0), true, 0});

  Eigen::VectorXd dipole = Eigen::VectorXd::Zero(3);
  hogan_schaub_mtq_dump(h, axes, 2e-6, t, readings, sc, mtq_pinv, mtq_max,
                        dipole);
  CHECK((dipole - Eigen::Vector3d(0.01, -0.02, 0.0)).cwiseAbs().maxCoeff() <
        1e-15);
}

void test_scalar_and_broadcast_vector_are_bitwise_equal() {
  Eigen::VectorXd h(4);
  h << 0.31, -0.17, 0.05, 0.123;
  const double s3 = 1.0 / std::sqrt(3.0);
  Eigen::MatrixXd axes(4, 3);
  axes << 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, s3, s3, s3;
  const Eigen::VectorXd t = HoganSchaubManagement(0.37, 0.021).target_vector(4);
  const Eigen::VectorXd targets = Eigen::VectorXd::Constant(4, 0.021);
  const Eigen::VectorXd per_wheel =
      HoganSchaubManagement(0.37, targets).target_vector(4);
  CHECK(t == targets);
  CHECK(t == per_wheel);
  const Eigen::VectorXd u0 = hogan_schaub_u0(h, 0.37, t);
  CHECK(u0 == hogan_schaub_u0(h, 0.37, per_wheel));

  // Reference: the scalar formula gain * (h_i - t) written out per wheel.
  for (Eigen::Index i = 0; i < 4; ++i) {
    CHECK(u0[i] == 0.37 * (h[i] - 0.021));
  }

  SensorConfig sc;
  sc.push_back(SensorEntry{1, Eigen::Vector4d(1.0, 0.0, 0.0, 0.0), true, 0});
  const Eigen::Vector3d readings(1.3e-5, -2.1e-5, 0.7e-5);
  const auto dump = [&](const Eigen::VectorXd &target) {
    Eigen::VectorXd dipole = Eigen::VectorXd::Zero(3);
    hogan_schaub_mtq_dump(h, axes, 1e-5, target, readings, sc,
                          Eigen::Matrix3d::Identity(),
                          Eigen::VectorXd::Constant(3, 10.0), dipole);
    return dipole;
  };
  const Eigen::VectorXd dip_scalar = dump(t);
  CHECK(dip_scalar == dump(per_wheel));

  // The independent reference can round differently under fused arithmetic.
  Eigen::Vector3d h_err = Eigen::Vector3d::Zero();
  for (Eigen::Index w = 0; w < 4; ++w) {
    h_err += axes.row(w).transpose() * (h[w] - 0.021);
  }
  const Eigen::Vector3d expected =
      (1e-5 / readings.squaredNorm()) * h_err.cross(readings);
  CHECK(dip_scalar.isApprox(expected, 8.0 * std::numeric_limits<double>::epsilon()));
}

} // namespace

int main() {
  test_validation_and_scalar_u0();
  test_per_wheel_validation();
  test_per_wheel_u0();
  test_per_wheel_mtq_dump();
  test_scalar_and_broadcast_vector_are_bitwise_equal();
  return 0;
}
