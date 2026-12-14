#include "coupled_solver.hpp"
#include "solver.hpp"
#include <limits>
#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;

namespace {
using PythonSolver =
    omni::solver::BasicSolver<py::object, py::object, py::object, py::object>;

std::optional<py::object> optional_object(const py::object &value) {
  if (value.is_none()) {
    return std::nullopt;
  }
  return value;
}

constexpr const char *kDynamicsNotUsed =
    "Solver.dynamics is not used by simulate(): pass the DynamicsConfig with "
    "the force and torque models as the dynamics argument of simulate()";

// Solver.dynamics is kept for compatibility. It must hold no model; None
// becomes an empty DynamicsConfig.
py::object checked_dynamics(const py::object &value) {
  if (value.is_none()) {
    return py::module_::import("GenADCS.backends.cpp.config")
        .attr("DynamicsConfig")();
  }
  if (!py::hasattr(value, "forces") || !py::hasattr(value, "torques")) {
    throw py::type_error("dynamics must be a DynamicsConfig or None");
  }
  if (py::len(value.attr("forces")) != 0 || py::len(value.attr("torques")) != 0) {
    throw py::value_error(kDynamicsNotUsed);
  }
  return value;
}

py::object object_or_none(const std::optional<py::object> &value) {
  return value.has_value() ? *value : py::none();
}

std::optional<double> optional_time(const py::object &value) {
  if (value.is_none()) {
    return std::nullopt;
  }
  return py::module_::import("builtins").attr("float")(value).cast<double>();
}
} // namespace

void bind_solver(py::module_ &m) {
  py::class_<PythonSolver>(m, "Solver")
      .def(py::init([](py::object dynamics, py::object orbital,
                       py::object attitude, py::object coupled, py::object tf,
                       bool progress, long long progress_chunk_steps,
                       bool ignore_thruster_force) {
             if (progress_chunk_steps < 1 ||
                 progress_chunk_steps > std::numeric_limits<int>::max()) {
               throw py::value_error(
                   "progress_chunk_steps must be a positive integer");
             }
             dynamics = checked_dynamics(dynamics);
             return PythonSolver(std::move(dynamics), optional_object(orbital),
                                 optional_object(attitude), optional_object(coupled),
                                 optional_time(tf), progress,
                                 static_cast<int>(progress_chunk_steps),
                                 ignore_thruster_force);
           }),
           py::arg("dynamics") = py::none(), py::arg("orbital") = py::none(),
           py::arg("attitude") = py::none(), py::arg("coupled") = py::none(),
           py::arg("tf") = py::none(), py::arg("progress") = true,
           py::arg("progress_chunk_steps") = 500,
           py::arg("ignore_thruster_force") = false)
      .def_property(
          "dynamics",
          [](const PythonSolver &self) { return self.dynamics; },
          [](PythonSolver &self, const py::object &value) {
            self.dynamics = checked_dynamics(value);
          })
      .def_readwrite("progress", &PythonSolver::progress)
      .def_readwrite("progress_chunk_steps", &PythonSolver::progress_chunk_steps)
      .def_readwrite("ignore_thruster_force", &PythonSolver::ignore_thruster_force)
      .def_property(
          "tf", [](const PythonSolver &self) -> py::object {
            if (self.tf.has_value()) {
              return py::float_(*self.tf);
            }
            return py::none();
          },
          [](PythonSolver &self, py::object value) {
            self.tf = optional_time(value);
          })
      .def_property(
          "orbital",
          [](const PythonSolver &self) { return object_or_none(self.orbital); },
          [](PythonSolver &self, py::object value) {
            self.orbital = optional_object(value);
          })
      .def_property(
          "attitude",
          [](const PythonSolver &self) {
            return object_or_none(self.attitude);
          },
          [](PythonSolver &self, py::object value) {
            self.attitude = optional_object(value);
          })
      .def_property(
          "coupled",
          [](const PythonSolver &self) { return object_or_none(self.coupled); },
          [](PythonSolver &self, py::object value) {
            self.coupled = optional_object(value);
          });
}
