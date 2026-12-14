// The simulation sampler runs the orbit estimator on the GNSS readings,
// records it, and hands its estimate to the goal when selected.
#include "propagation/attitude_propagators/simulation_sampling.hpp"
#include "hardware/ADCS_subsystem/estimator/orbit_estimator/orbit_ekf.hpp"
#include "hardware/ADCS_subsystem/estimator/orbit_estimator/orbit_gnss.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omni::propagation;
namespace orbit = omni::hardware::estimator::orbit;
using omni::hardware::sensors::GNSS;

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition))                                                          \
      throw std::runtime_error(std::string(__FILE__) + ":" +                   \
                               std::to_string(__LINE__) +                      \
                               " failed: " #condition);                        \
  } while (false)

namespace {
const std::set<std::string> kFields = {
    "gnss_reading", "estimated_position", "estimated_velocity",
    "estimated_orbit_covariance"};

std::vector<omni::hardware::Sensor> gnss(double sigma) {
  GNSS::M6 covariance{};
  for (int i = 0; i < 6; ++i)
    covariance[i][i] = sigma * sigma;
  return {GNSS(covariance, {{0, 0, 0, 0, 0, 0}})};
}

Vector state() {
  Vector y = Vector::Zero(13);
  y[0] = 1.0;
  y[7] = 7.0e6;
  y[11] = 7.5e3;
  return y;
}
} // namespace

int main() {
  const Vector y = state();
  {
    Runtime runtime;
    orbit::OrbitGNSS estimator;
    SimulationSampler sampler(runtime, gnss(1.0e3), nullptr, 2461000.5, 3,
                              kFields, {}, &estimator, true);
    sampler.allocate(2);
    sampler.sample(y, 0.0, 0);
    sampler.record(0);
    const Eigen::RowVectorXd reading = sampler.output.at("gnss_reading").row(0);
    CHECK(std::abs(reading[0] - y[7]) > 1.0);
    CHECK((sampler.output.at("estimated_position").row(0) == reading.head(3)));
    CHECK((sampler.output.at("estimated_velocity").row(0) == reading.tail(3)));
    CHECK(std::abs(sampler.output.at("estimated_orbit_covariance")(0, 0) - 1.0e6) < 1e-6);
    const Vector goal = sampler.goal_state(y);
    CHECK((goal.segment<6>(7).transpose() == reading));
    CHECK((goal.head<7>() == y.head<7>()));
    // Rows that are not sampled stay NaN.
    CHECK(std::isnan(sampler.output.at("estimated_position")(1, 0)));
  }
  {
    Runtime runtime;
    orbit::OrbitGNSS estimator;
    SimulationSampler sampler(runtime, gnss(1.0e3), nullptr, 2461000.5, 3,
                              kFields, {}, &estimator, false);
    sampler.allocate(1);
    sampler.sample(y, 0.0, 0);
    sampler.record(0);
    CHECK(std::isfinite(sampler.output.at("estimated_position")(0, 0)));
    CHECK((sampler.goal_state(y) == y));
  }
  {
    Runtime runtime;
    const orbit::Matrix6 p = orbit::Matrix6::Identity() * 1.0e6;
    orbit::OrbitEKF estimator(Eigen::Vector3d(7.0e6, 0, 0),
                              Eigen::Vector3d(0, 7.5e3, 0), p,
                              orbit::Matrix6::Zero(), 0);
    SimulationSampler sampler(runtime, gnss(10.0), nullptr, 2461000.5, 3,
                              kFields, {}, &estimator, true);
    sampler.allocate(2);
    sampler.sample(y, 0.0, 0);
    CHECK(sampler.orbit_estimate().predicted);
    const double first_sigma = std::sqrt(sampler.orbit_estimate().covariance(0, 0));
    sampler.sample(y, 10.0, 1);
    CHECK(std::sqrt(sampler.orbit_estimate().covariance(0, 0)) < first_sigma);
    CHECK(std::abs(sampler.orbit_estimate().julian_date -
                   (2461000.5 + 10.0 / 86400.0)) < 1e-12);
  }
  {
    Runtime runtime;
    orbit::OrbitGNSS estimator;
    bool threw = false;
    try {
      SimulationSampler sampler(runtime, {}, nullptr, 2461000.5, 0, kFields,
                                {}, &estimator, true);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    CHECK(threw);
  }
  return 0;
}
