// Native SMAD atmosphere checks against the published table (GenADCS 0.2.2,
// from Wertz and Larson, Space Mission Analysis and Design, 3rd ed.) and
// values computed by hand: ln(rho) is linear between nodes, so an interval
// midpoint has the geometric mean of its node densities, and each 50 km above
// 1000 km multiplies the density by 2.86/3.78.
#include "check.hpp"
#include "environment/atmosphere/SMAD/smad.hpp"
#include <Eigen/Core>
#include <cmath>
#include <stdexcept>
#include <string>

using namespace omni::environment;

namespace {
bool close(double actual, double expected, double rtol) {
  return std::abs(actual - expected) <= rtol * std::abs(expected);
}
template <typename F> bool throws_invalid(F f, const char *needle) {
  try {
    f();
  } catch (const std::invalid_argument &error) {
    return std::string(error.what()).find(needle) != std::string::npos;
  }
  return false;
}
Eigen::VectorXd vec(std::initializer_list<double> values) {
  Eigen::VectorXd result(static_cast<Eigen::Index>(values.size()));
  Eigen::Index i = 0;
  for (double v : values) {
    result[i++] = v;
  }
  return result;
}
} // namespace

int main() {
  const double nodes[25][2] = {
      {0.0, 1.2},        {100.0, 5.69e-7},  {150.0, 2.02e-9},
      {175.0, 7.66e-10}, {200.0, 2.90e-10}, {225.0, 1.46e-10},
      {250.0, 7.30e-11}, {275.0, 4.10e-11}, {300.0, 2.30e-11},
      {325.0, 1.38e-11}, {350.0, 8.33e-12}, {375.0, 5.24e-12},
      {400.0, 3.29e-12}, {450.0, 1.39e-12}, {500.0, 6.15e-13},
      {550.0, 2.84e-13}, {600.0, 1.37e-13}, {650.0, 6.87e-14},
      {700.0, 3.63e-14}, {750.0, 2.02e-14}, {800.0, 1.21e-14},
      {850.0, 7.69e-15}, {900.0, 5.24e-15}, {950.0, 3.78e-15},
      {1000.0, 2.86e-15}};
  const SMADAtmosphere model;
  for (const auto &node : nodes) {
    CHECK(close(model.interpolate(node[0]), node[1], 1e-13));
  }
  CHECK(model.altitude_range().size() == 25);
  CHECK(close(model.interpolate(125.0), std::sqrt(5.69e-7 * 2.02e-9), 1e-12));
  CHECK(close(model.interpolate(425.0), std::sqrt(3.29e-12 * 1.39e-12), 1e-12));
  CHECK(close(model.interpolate(410.0),
              3.29e-12 * std::pow(1.39e-12 / 3.29e-12, 0.2), 1e-12));
  CHECK(close(model.interpolate(-10.0), 1.2, 1e-15));
  CHECK(close(model.interpolate(1100.0),
              2.86e-15 * std::pow(2.86 / 3.78, 2.0), 1e-12));

  double previous = model.interpolate(0.0);
  for (int i = 1; i <= 4000; ++i) {
    const double current = model.interpolate(0.5 * i);
    CHECK(current < previous);
    previous = current;
  }
  const Eigen::VectorXd many = model.interpolate(vec({50.0, 400.0, 1200.0}));
  CHECK(many.size() == 3 && many[1] == model.interpolate(400.0));

  // Spherical altitude |r| - 6378.1363 km; the epoch is unused.
  const double r = (6378.1363 + 400.0) * 1000.0;
  CHECK(close(model.density(Eigen::Vector3d(0.0, 0.0, r), 2451545.0),
              3.29e-12, 1e-9));
  CHECK(model.density(Eigen::Vector3d(r, 0.0, 0.0), 2451545.0) ==
        model.density(Eigen::Vector3d(r, 0.0, 0.0), 2460000.5));
  const AtmosphericModel &base = model;
  CHECK(base.density(Eigen::Vector3d(r, 0.0, 0.0), 0.0) ==
        model.density(Eigen::Vector3d(r, 0.0, 0.0), 0.0));

  const SMADAtmosphere custom(vec({0.0, 500.0, 1000.0}),
                              vec({1e-9, 1e-12, 1e-13}));
  CHECK(close(custom.interpolate(250.0), std::sqrt(1e-9 * 1e-12), 1e-12));
  CHECK(close(custom.interpolate(1500.0), 1e-14, 1e-12));

  CHECK(throws_invalid(
      [] {
        SMADAtmosphere(vec({0.0, 500.0, 1000.0}), vec({1e-9, 1e-12, 1e-12}));
      },
      "decrease"));
  CHECK(throws_invalid(
      [] {
        SMADAtmosphere(vec({0.0, 500.0, 1000.0}), vec({1e-9, 1e-12, 1e-11}));
      },
      "decrease"));
  CHECK(throws_invalid(
      [] {
        SMADAtmosphere(vec({0.0, 600.0, 500.0}), vec({1e-9, 1e-12, 1e-13}));
      },
      "strictly ordered"));
  CHECK(throws_invalid(
      [] {
        SMADAtmosphere(vec({-1.0, 500.0, 1000.0}), vec({1e-9, 1e-12, 1e-13}));
      },
      "strictly ordered"));
  CHECK(throws_invalid(
      [] {
        SMADAtmosphere(vec({0.0, 500.0, 1000.0}), vec({1e-9, 0.0, 1e-13}));
      },
      "strictly ordered"));
  CHECK(throws_invalid(
      [] { SMADAtmosphere(vec({0.0, 500.0}), vec({1e-9, 1e-12, 1e-13})); },
      "strictly ordered"));
  CHECK(throws_invalid([] { SMADAtmosphere(vec({0.0}), vec({1e-9})); },
                       "strictly ordered"));
  return 0;
}
