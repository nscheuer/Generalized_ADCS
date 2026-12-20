#include "dynamics_config.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstddef>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace {
using PythonDynamicsConfig = omni::config::BasicDynamicsConfig<py::object>;

py::tuple as_tuple(const std::vector<py::object> &models) {
  py::tuple out(models.size());
  for (std::size_t i = 0; i < models.size(); ++i) {
    out[i] = models[i];
  }
  return out;
}
} // namespace

void bind_dynamics_config(py::module_ &m) {
  py::class_<PythonDynamicsConfig>(m, "DynamicsConfig",
                                   "Force and torque model instances configured for a simulation.")
      .def(py::init<>(), "Create a configuration without force or torque models.")
      .def(py::init<std::vector<py::object>, std::vector<py::object>>(),
           py::arg("forces") = std::vector<py::object>{},
           py::arg("torques") = std::vector<py::object>{},
           "Create the configuration from a list of force models and a list of torque models, "
           "both empty by default.")
      // Read-only tuples: an in-place append on a copied list would be lost.
      .def_property(
          "forces", [](const PythonDynamicsConfig &self) { return as_tuple(self.forces); },
          [](PythonDynamicsConfig &self, std::vector<py::object> forces) {
            self.forces = std::move(forces);
          },
          "Force models as a read-only tuple; assign a new sequence to change them.")
      .def_property(
          "torques", [](const PythonDynamicsConfig &self) { return as_tuple(self.torques); },
          [](PythonDynamicsConfig &self, std::vector<py::object> torques) {
            self.torques = std::move(torques);
          },
          "Torque models as a read-only tuple; assign a new sequence to change them.");
}
