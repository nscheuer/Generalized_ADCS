#include "integrate.hpp"
#include "../../helpers/math/time/time_grid.hpp"
#include "runtime_python_py.hpp"
#include "sensor_sampling.hpp"
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using namespace omni::propagation;
namespace {
py::tuple output(const Trajectory &result) {
  py::array_t<double> times(result.times.size());
  py::array_t<double> states(
      {static_cast<py::ssize_t>(result.states.size()),
       static_cast<py::ssize_t>(result.states.front().size())});
  auto t = times.mutable_unchecked<1>();
  auto s = states.mutable_unchecked<2>();
  for (std::size_t i = 0; i < result.times.size(); ++i) {
    t(i) = result.times[i];
    for (Eigen::Index j = 0; j < result.states[i].size(); ++j) {
      s(i, j) = result.states[i][j];
    }
  }
  return py::make_tuple(times, states);
}
struct ProgressBar {
  py::object bar = py::none();
  std::size_t pending = 0;
  std::size_t remaining;
  std::size_t chunk_steps;
  ProgressBar(bool enabled, std::size_t total, py::handle chunk)
      : remaining(total) {
    if (!py::isinstance<py::int_>(chunk) || py::isinstance<py::bool_>(chunk) ||
        py::cast<py::ssize_t>(chunk) < 1) {
      throw py::value_error("progress_chunk_steps must be a positive integer");
    }
    chunk_steps = py::cast<std::size_t>(chunk);
    if (enabled) {
      bar = py::module_::import("tqdm").attr("tqdm")(
          py::arg("total") = total, py::arg("desc") = "Running C++ (native)",
          py::arg("unit") = "step");
    }
  }
  Progress callback() {
    return [this](std::size_t n) {
      // Adaptive steps may cross several dt intervals. Report the actual
      // count and flush the last partial chunk without changing step sizes.
      pending += n;
      remaining -= n;
      if (pending >= chunk_steps || remaining == 0) {
        if (PyErr_CheckSignals() != 0) {
          throw py::error_already_set();
        }
        if (!bar.is_none()) {
          bar.attr("update")(pending);
        }
        pending = 0;
      }
    };
  }
  ~ProgressBar() {
    if (!bar.is_none()) {
      try {
        bar.attr("close")();
      } catch (py::error_already_set &e) {
        e.discard_as_unraisable("progress close");
      }
    }
  }
};
} // namespace
void bind_integrate(py::module_ &m) {
  const auto check_interrupted = omni::propagation::python_signal_check();
  m.def("set_interrupted", &omni::propagation::set_interrupted,
        py::arg("value"),
        "Set the stop flag checked by the native integration loops.");
  m.def("sample_sensors",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> times,
           const Eigen::MatrixXd &states, double jd, double interval,
           py::object runtime, py::object adcs, std::uint64_t seed) {
          constexpr const char *cache_name = "_genadcs_sensor_runtime";
          Runtime *r;
          if (py::hasattr(runtime, cache_name)) {
            r = runtime.attr(cache_name).cast<py::capsule>().get_pointer<Runtime>();
          } else {
            auto *created = new Runtime(runtime_from_python(runtime));
            py::capsule capsule(created, [](void *pointer) {
              delete static_cast<Runtime *>(pointer);
            });
            runtime.attr(cache_name) = capsule;
            r = created;
          }
          auto input = times.unchecked<1>();
          Eigen::VectorXd native_times(input.shape(0));
          for (py::ssize_t i = 0; i < input.shape(0); ++i) {
            native_times[i] = input(i);
          }
          std::vector<omni::hardware::Sensor> sensors;
          for (py::handle item : adcs.attr("sensors")) {
            namespace hw = omni::hardware;
            namespace sen = omni::hardware::sensors;
            if (py::isinstance<sen::Gyroscope>(item)) {
              sensors.emplace_back(item.cast<sen::Gyroscope>());
            } else if (py::isinstance<sen::Magnetometer>(item)) {
              sensors.emplace_back(item.cast<sen::Magnetometer>());
            } else if (py::isinstance<sen::Accelerometer>(item)) {
              sensors.emplace_back(item.cast<sen::Accelerometer>());
            } else if (py::isinstance<sen::CoarseSunSensor>(item)) {
              sensors.emplace_back(item.cast<sen::CoarseSunSensor>());
            } else if (py::isinstance<sen::FineEarthSensor>(item)) {
              sensors.emplace_back(item.cast<sen::FineEarthSensor>());
            } else if (py::isinstance<sen::FineSunSensor>(item)) {
              sensors.emplace_back(item.cast<sen::FineSunSensor>());
            } else if (py::isinstance<sen::GNSS>(item)) {
              sensors.emplace_back(item.cast<sen::GNSS>());
            } else if (py::isinstance<sen::AutonomousStarTracker>(item)) {
              sensors.emplace_back(item.cast<sen::AutonomousStarTracker>());
            } else {
              throw py::type_error("unsupported C++ sensor");
            }
          }
          return sample_sensors(native_times, states, jd, interval, *r,
                                std::move(sensors), seed);
        },
        py::arg("times"), py::arg("states"), py::arg("jd"), py::arg("interval"),
        py::arg("runtime"), py::arg("adcs"), py::arg("seed"),
        "Sample states at elapsed times (s) from UTC Julian date jd with interval in seconds.");
  m.def(
      "integrate_rk4",
      [check_interrupted](Vector y, double jd, double dt, double tf, py::object runtime, bool progress,
         std::size_t every, py::handle chunk_steps) {
        auto r = runtime_from_python(runtime);
        ProgressBar bar(progress, dt > 0 ? step_count(tf, dt) : 0, chunk_steps);
        return output(integrate_rk4(y, jd, dt, tf, r, bar.callback(), every,
                                    {}, check_interrupted));
      },
      py::arg("y"), py::arg("jd"), py::arg("dt"), py::arg("tf"),
      py::arg("runtime"), py::arg("progress") = false,
      py::arg("record_every") = 1, py::arg("progress_chunk_steps") = 500,
      "Integrate by fixed RK4 steps of dt seconds from UTC Julian date jd to elapsed time tf (s).");
  m.def(
      "integrate_dop853",
      [check_interrupted](Vector y, double jd, double dt, double tf, py::object runtime, double rtol,
         Vector atol, double max_step, double min_step, bool progress,
         std::size_t every, py::handle chunk_steps) {
        auto r = runtime_from_python(runtime);
        ProgressBar bar(progress, dt > 0 ? step_count(tf, dt) : 0, chunk_steps);
        return output(integrate_dop853(y, jd, dt, tf, r, rtol, atol, max_step,
                                       min_step, bar.callback(), every, {},
                                       check_interrupted));
      },
      py::arg("y"), py::arg("jd"), py::arg("dt"), py::arg("tf"),
      py::arg("runtime"), py::arg("rtol"), py::arg("atol"), py::arg("max_step"),
      py::arg("min_step"), py::arg("progress") = false,
      py::arg("record_every") = 0, py::arg("progress_chunk_steps") = 500,
      "Integrate with adaptive steps from UTC Julian date jd. All durations are in seconds.");
}
