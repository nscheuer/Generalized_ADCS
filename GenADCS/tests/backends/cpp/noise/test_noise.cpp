#include "../hardware/ADCS_subsystem/check.hpp"
#include "noise/noise.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>
namespace {
template <typename F> bool rejects(F &&make) {
  try {
    make();
  } catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}
} // namespace
int main() {
  omni::noise::Noise noise(Eigen::MatrixXd::Identity(3, 3));
  CHECK(noise.cholesky_factor->isIdentity());
  CHECK(noise.sample(12, 3).isApprox(noise.sample(12, 3)));
  CHECK(!noise.sample(12, 3).isApprox(noise.sample(12, 4)));
  CHECK(noise.apply(Eigen::Vector3d::Ones(), 1)
            .isApprox(Eigen::Vector3d::Ones() + noise.sample(0, 0)));
  // Independent Philox4x32-10 and Box-Muller result at seed 0, tick 0,
  // stream 0x40000000. Default standalone noise must not reuse sensor 0.
  const Eigen::Vector3d first_draw(1.0947258535005027, -1.7402604666720687, -0.4209246590623039);
  CHECK((noise.sample(0, 0) - first_draw).norm() < 1e-14);
  noise.set_seed(0);
  CHECK((noise.apply(Eigen::Vector3d::Zero(), 1) - first_draw).norm() < 1e-14);
  bool rejected = false;
  try {
    omni::noise::Noise bad(-Eigen::MatrixXd::Identity(3, 3));
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);

  // One high-variance axis must not hide a one-sided correlation.
  Eigen::Matrix3d unequal = Eigen::Vector3d(1e-14, 1e-14, 1.0).asDiagonal();
  unequal(0, 1) = 0.7e-14;
  CHECK(rejects([&] { omni::noise::Noise n(unequal); }));
  CHECK(rejects([&] { omni::noise::Noise n(unequal.transpose()); }));

  // Mean offset: a negligible covariance leaves value + mean.
  {
    const Eigen::Vector3d mean(1.0, -2.0, 3.0);
    omni::noise::Noise offset(1e-24 * Eigen::MatrixXd::Identity(3, 3), mean);
    CHECK((offset.apply(Eigen::Vector3d::Zero(), 1) - mean).cwiseAbs().maxCoeff() <
          1e-11);
    // A size-1 mean broadcasts to every axis.
    omni::noise::Noise scalar(1e-24 * Eigen::MatrixXd::Identity(3, 3),
                              Eigen::VectorXd::Constant(1, 0.5));
    CHECK(scalar.mean->isApprox(Eigen::Vector3d::Constant(0.5)));
  }
  // Known draw: L = [[2, 0], [1, sqrt 2]], z = (0.5, -0.25), mean (0.3, -0.2):
  // mean + L z = (1.3, 0.5 - 0.25 sqrt 2 - 0.2 = -0.0536), clipped to
  // [-inf, 1.2] x [0, inf] gives (1.2, 0.0).
  {
    Eigen::MatrixXd covariance(2, 2);
    covariance << 4.0, 2.0, 2.0, 3.0;
    const double inf = std::numeric_limits<double>::infinity();
    omni::noise::Noise noise_shaped(
        covariance, Eigen::Vector2d(0.3, -0.2),
        omni::noise::Noise::Bounds(Eigen::Vector2d(-inf, 0.0),
                                   Eigen::Vector2d(1.2, inf)));
    const Eigen::VectorXd draw =
        *noise_shaped.cholesky_factor * Eigen::Vector2d(0.5, -0.25);
    const Eigen::VectorXd shaped = noise_shaped.shape(draw);
    CHECK(std::abs(shaped[0] - 1.2) < 1e-15);
    CHECK(shaped[1] == 0.0);
  }
  // Bounds (-0.1, 0.1) on a unit-variance sample: every sample stays inside,
  // and the clipped fraction matches 2 Phi(-0.1) = erfc(0.1 / sqrt 2).
  {
    omni::noise::Noise bounded(
        Eigen::MatrixXd::Identity(1, 1), std::nullopt,
        omni::noise::Noise::Bounds(Eigen::VectorXd::Constant(1, -0.1),
                                   Eigen::VectorXd::Constant(1, 0.1)));
    constexpr int draws = 20000;
    int clipped = 0;
    bool inside = true;
    for (int i = 0; i < draws; ++i) {
      const double n = bounded.apply(Eigen::VectorXd::Zero(1), 1)[0];
      inside = inside && n >= -0.1 && n <= 0.1;
      clipped += (std::abs(n) == 0.1) ? 1 : 0;
    }
    CHECK(inside);
    const double expected = std::erfc(0.1 / std::sqrt(2.0));
    const double sigma = std::sqrt(expected * (1.0 - expected) / draws);
    CHECK(std::abs(static_cast<double>(clipped) / draws - expected) <
          5.0 * sigma);
  }
  // Invalid mean and bounds.
  const Eigen::MatrixXd eye2 = Eigen::MatrixXd::Identity(2, 2);
  CHECK(rejects([&] {
    omni::noise::Noise n(eye2, std::nullopt,
                         omni::noise::Noise::Bounds(
                             Eigen::VectorXd::Constant(1, 1.0),
                             Eigen::VectorXd::Constant(1, -1.0)));
  }));
  CHECK(rejects([&] {
    omni::noise::Noise n(eye2, Eigen::Vector3d::Zero());
  }));
  CHECK(rejects([&] {
    omni::noise::Noise n(eye2, Eigen::VectorXd::Constant(1, std::nan("")));
  }));
  CHECK(rejects([&] {
    omni::noise::Noise n(std::nullopt, Eigen::VectorXd::Constant(1, 1.0));
  }));
}
