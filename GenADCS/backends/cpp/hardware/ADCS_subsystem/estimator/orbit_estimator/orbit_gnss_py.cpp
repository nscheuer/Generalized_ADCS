#include "orbit_gnss.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace omni::hardware::estimator::orbit;

void bind_orbit_gnss(py::module_ &m) {
  py::class_<OrbitGNSS, OrbitEstimator>(m, "OrbitGNSS",
                                        "Orbit estimator that takes the newest finite GNSS "
                                        "reading as the estimate, with no dynamics.")
      .def(py::init<std::string, std::set<std::string>>(), py::kw_only(),
           py::arg("measurement_noise_frame") = "sensor",
           py::arg("record") = std::set<std::string>{},
           "Create the pass-through. measurement_noise_frame is sensor (the 6 x 6 inertial "
           "covariance of the GNSS sensor) or ecef (per-axis variances in ECEF axes, rotated into "
           "GCRF). record names the diagnostic fields to record.");
}
