#include "attitude_math.hpp"

#include <stdexcept>

// The left Jacobian is the mean of Exp(s v) for s from 0 to 1, which does not
// use the closed form. The angles include both sides of the 1e-5 rad series
// limit, where 1 - cos t has lost most of its digits.
int main() {
  namespace math = omni::math;
  const Eigen::Vector3d axis = Eigen::Vector3d(1.0, -2.0, 0.5).normalized();
  for (const double angle : {0.0, 1e-13, 1e-9, 9.9e-6, 1.01e-5, 1e-3, 0.4, 2.5}) {
    const Eigen::Vector3d v = angle * axis;
    const auto rotation = [&](double s) {
      return math::expmap(s * v).toRotationMatrix();
    };
    constexpr int n = 200; // Simpson's rule
    Eigen::Matrix3d mean = rotation(0.0) + rotation(1.0);
    for (int i = 1; i < n; ++i) {
      mean += (i % 2 ? 4.0 : 2.0) * rotation(static_cast<double>(i) / n);
    }
    mean /= 3.0 * n;
    if ((math::so3_left_jacobian(v) - mean).norm() > 2e-10) {
      throw std::runtime_error("left Jacobian differs from its integral");
    }
    const Eigen::Quaterniond q = math::expmap(v);
    const Eigen::Quaterniond minus_q(-q.w(), -q.x(), -q.y(), -q.z());
    if ((math::logmap(q) - v).norm() > 1e-15 + 1e-14 * angle ||
        (math::logmap(minus_q) - v).norm() > 1e-15 + 1e-14 * angle) {
      throw std::runtime_error("logmap does not invert expmap");
    }
  }
}
