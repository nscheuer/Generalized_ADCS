#include "orbit_gnss.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace omni::hardware::estimator::orbit;

void bind_orbit_gnss(py::module_ &m) {
  py::class_<OrbitGNSS, OrbitEstimator>(m, "OrbitGNSS")
      .def(py::init<std::string, std::set<std::string>>(), py::kw_only(),
           py::arg("measurement_noise_frame") = "sensor",
           py::arg("record") = std::set<std::string>{});
}
