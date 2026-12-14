#include "derivatives.hpp"
#include "dynamics.hpp"
#include "rotation_types.hpp"
#include "vector.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>
#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition))                                                          \
      throw std::runtime_error(std::string(__FILE__) + ":" +                   \
                               std::to_string(__LINE__) +                      \
                               " failed: " #condition);                        \
  } while (false)
#define CHECK_NEAR(actual, expected, tolerance)                                \
  CHECK(std::abs((actual) - (expected)) <= (tolerance))
namespace math = omni::math;
namespace rotations = omni::rotations;
constexpr double pi = 3.14159265358979323846;
template <typename Function, typename Input, typename Output>
Eigen::MatrixXd finite_difference_jacobian(Function function,
                                           const Input &input,
                                           double step = 1e-6) {
  Eigen::MatrixXd jacobian(Output::RowsAtCompileTime, Input::RowsAtCompileTime);
  for (Eigen::Index column = 0; column < input.size(); ++column) {
    Input plus = input, minus = input;
    plus[column] += step;
    minus[column] -= step;
    const Output plus_value = function(plus);
    const Output minus_value = function(minus);
    for (Eigen::Index row = 0; row < plus_value.size(); ++row) {
      jacobian(row, column) =
          (plus_value[row] - minus_value[row]) / (2.0 * step);
    }
  }
  return jacobian;
}
void test_derivatives() {
  Eigen::Vector4d q(0.72, -0.2, 0.31, 0.57);
  q.normalize();
  const Eigen::Vector3d omega(0.4, -0.7, 0.2);
  const Eigen::Vector4d qdot = math::quaternion_derivative(q, omega);
  CHECK(qdot.isApprox(math::quaternion_rate_matrix(q) * omega, 1e-14));
  CHECK(math::angular_velocity_from_quaternion_derivative(q, qdot).isApprox(
      omega, 1e-14));
  CHECK(std::abs(q.dot(qdot)) < 1e-14);

  Eigen::Vector4d raw(0.4, -1.2, 0.7, 2.0);
  const auto normalize = [](const Eigen::Vector4d &value) {
    return value.normalized();
  };
  const Eigen::Matrix4d normalization_jacobian =
      math::quaternion_normalization_jacobian(raw);
  const Eigen::MatrixXd normalization_fd =
      finite_difference_jacobian<decltype(normalize), Eigen::Vector4d,
                                 Eigen::Vector4d>(normalize, raw);
  CHECK(normalization_jacobian.isApprox(normalization_fd, 2e-9));
  CHECK((normalization_jacobian * raw).norm() < 1e-13);
  CHECK(normalization_jacobian.isApprox(normalization_jacobian.transpose(),
                                        1e-14));
  bool zero_quaternion_rejected = false;
  try {
    (void)math::quaternion_normalization_jacobian(Eigen::Vector4d::Zero());
  } catch (const std::invalid_argument &) {
    zero_quaternion_rejected = true;
  }
  CHECK(zero_quaternion_rejected);

  const Eigen::Vector3d vector(1.3, -0.7, 2.1);
  const auto rotate = [&vector](const Eigen::Vector4d &value) {
    return rotations::rotate_vector(value, vector);
  };
  const Eigen::Matrix<double, 3, 4> rotation_jacobian =
      math::rotated_vector_quaternion_jacobian(q, vector);
  const Eigen::MatrixXd rotation_fd =
      finite_difference_jacobian<decltype(rotate), Eigen::Vector4d,
                                 Eigen::Vector3d>(rotate, q);
  CHECK(rotation_jacobian.isApprox(rotation_fd, 2e-8));

  // quaternion_to_euler321: angles of the body relative to the inertial frame.
  // [BN] = R1(roll) R2(pitch) R3(yaw) is built from elementary rotations and
  // converted to the body-from-inertial quaternion with the trace formula.
  const auto body_from_inertial = [](double roll, double pitch, double yaw) {
    Eigen::Matrix3d r1, r2, r3;
    r1 << 1, 0, 0, 0, std::cos(roll), std::sin(roll), 0, -std::sin(roll),
        std::cos(roll);
    r2 << std::cos(pitch), 0, -std::sin(pitch), 0, 1, 0, std::sin(pitch), 0,
        std::cos(pitch);
    r3 << std::cos(yaw), std::sin(yaw), 0, -std::sin(yaw), std::cos(yaw), 0, 0,
        0, 1;
    const Eigen::Matrix3d bn = r1 * r2 * r3;
    const double w = 0.5 * std::sqrt(1.0 + bn.trace());
    CHECK(w > 0.3);
    return Eigen::Vector4d(w, (bn(2, 1) - bn(1, 2)) / (4.0 * w),
                           (bn(0, 2) - bn(2, 0)) / (4.0 * w),
                           (bn(1, 0) - bn(0, 1)) / (4.0 * w));
  };
  const auto check_euler = [&](double roll, double pitch, double yaw,
                               double tolerance) {
    const Eigen::Vector3d angles =
        math::quaternion_to_euler321(body_from_inertial(roll, pitch, yaw));
    CHECK((angles - Eigen::Vector3d(roll, pitch, yaw)).cwiseAbs().maxCoeff() <=
          tolerance);
  };
  check_euler(0.0, 0.0, 0.0, 1e-14);
  check_euler(0.0, 0.0, pi / 2, 1e-14); // body yawed +90 deg about +z
  check_euler(pi / 2, 0.0, 0.0, 1e-14);
  check_euler(0.0, 0.7, 0.0, 1e-14);
  check_euler(0.4, -0.3, 1.1, 1e-14); // general case
  check_euler(-2.5, 1.2, -2.9, 1e-13);
  check_euler(0.4, pi / 2 - 1e-3, 1.1, 1e-9); // near gimbal lock
  check_euler(0.4, -pi / 2 + 1e-3, 1.1, 1e-9);

  // A body yawed +90 deg about +z has q_body_from_inertial = [c, 0, 0, -s].
  const double half = std::sqrt(0.5);
  CHECK((body_from_inertial(0.0, 0.0, pi / 2) -
         Eigen::Vector4d(half, 0, 0, -half))
            .cwiseAbs()
            .maxCoeff() <= 1e-15);
  CHECK((math::quaternion_to_euler321(Eigen::Vector4d(half, 0, 0, -half)) -
         Eigen::Vector3d(0, 0, pi / 2))
            .cwiseAbs()
            .maxCoeff() <= 1e-14);

  // At the pitch singularity the sine is clamped and the output stays finite.
  for (const double sign : {1.0, -1.0}) {
    const Eigen::Vector3d singular = math::quaternion_to_euler321(
        Eigen::Vector4d(half, 0, -sign * (half + 1e-15), 0));
    CHECK(singular.allFinite());
    CHECK_NEAR(singular[1], sign * pi / 2, 1e-12);
  }
}
int main() { test_derivatives(); }
