#pragma once
#include "attitude_mekf.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <functional>
#include <utility>
#include <vector>

namespace omni::hardware::estimator {
/// The sensors of a direct filter call, each with its own skip counter. A
/// simulation counts skipped readings in its result; a direct call has no
/// result for them, so the binding raises a Python warning for each one,
/// with the same text as the Python and Rust backends.
class CountedSensors {
public:
  explicit CountedSensors(std::vector<Sensor> sensors, const SaturationSettings *settings = nullptr)
      : sensors_(std::move(sensors)), counts_(sensors_.size(), 0.0) {
    for (std::size_t i = 0; i < sensors_.size(); ++i) {
      sensors_[i].skipped = &counts_[i];
      // Low-level step calls have only Sensor records. A full sample
      // call takes its policy from the owning estimator, as simulate does.
      if (settings) {
        sensors_[i].saturation_policy = settings->code;
        sensors_[i].saturation_inflation = settings->inflation.value_or(1.0);
      }
    }
  }
  CountedSensors(const CountedSensors &other) = delete;
  CountedSensors &operator=(const CountedSensors &other) = delete;

  const std::vector<Sensor> &sensors() const { return sensors_; }

  /// Warn once for each skipped reading. Needs the GIL.
  void warn() const {
    pybind11::module_::import("GenADCS.backends.shared.skipped_updates")
        .attr("warn_skipped_updates")(counts_);
  }

private:
  std::vector<Sensor> sensors_;
  std::vector<double> counts_;
};

template <class Result, class Estimator, class... Rest>
using SampleFunction = Result(const Estimator &estimator, const Eigen::VectorXd &times,
                              const Eigen::MatrixXd &truth, const Eigen::MatrixXd &readings,
                              const std::vector<Sensor> &sensors, Rest... rest);

/// Bind a sample function without the GIL, then warn about skipped readings.
template <class Result, class Estimator, class... Rest>
std::function<SampleFunction<Result, Estimator, Rest...>>
counted_sample(SampleFunction<Result, Estimator, Rest...> *sample) {
  return [sample](const Estimator &estimator, const Eigen::VectorXd &times,
                  const Eigen::MatrixXd &truth, const Eigen::MatrixXd &readings,
                  const std::vector<Sensor> &sensors, Rest... rest) {
    const CountedSensors counted(sensors, &estimator.saturation);
    Result result;
    {
      pybind11::gil_scoped_release release;
      result =
          sample(estimator, times, truth, readings, counted.sensors(), std::forward<Rest>(rest)...);
    }
    counted.warn();
    return result;
  };
}
} // namespace omni::hardware::estimator
