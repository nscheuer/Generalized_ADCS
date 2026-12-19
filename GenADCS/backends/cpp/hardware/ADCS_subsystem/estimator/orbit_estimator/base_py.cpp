#include "base.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cmath>
#include <limits>

namespace py = pybind11;
using namespace omni::hardware::estimator::orbit;

std::vector<OrbitMeasurement>
orbit_measurements_from_python(const std::vector<Vector6> &values,
                               const std::vector<Matrix6> &noises) {
  if (values.size() != noises.size()) {
    throw py::value_error(
        "measurements and measurement_noises must have the same length");
  }
  std::vector<OrbitMeasurement> result;
  result.reserve(values.size());
  for (std::size_t i = 0; i < values.size(); ++i)
    result.push_back({values[i], noises[i]});
  return result;
}

void bind_orbit_estimator_base(py::module_ &m) {
  py::class_<OrbitEstimate>(m, "OrbitEstimate",
                            "Run-time orbit estimate: GCRF position (m), GCRF velocity (m/s) and "
                            "their 6 x 6 covariance.")
      .def(py::init([](Eigen::Vector3d position, Eigen::Vector3d velocity,
                       Matrix6 covariance, double julian_date, bool valid,
                       bool predicted) {
             OrbitEstimate estimate;
             estimate.position = position;
             estimate.velocity = velocity;
             estimate.covariance = covariance;
             estimate.julian_date = julian_date;
             estimate.valid = valid;
             estimate.predicted = predicted;
             return estimate;
           }),
           py::arg("position"), py::arg("velocity"), py::arg("covariance"),
           py::arg("julian_date") = std::numeric_limits<double>::quiet_NaN(),
           py::arg("valid") = true, py::arg("predicted") = false,
           "Create an estimate from GCRF position (m), GCRF velocity (m/s) and the 6 x 6 "
           "covariance of position and velocity. julian_date is the epoch of the estimate. valid "
           "is false before the first estimate exists, and predicted records whether the estimate "
           "has been used once, after which an update first predicts over dt.")
      .def_readwrite("position", &OrbitEstimate::position)
      .def_readwrite("velocity", &OrbitEstimate::velocity)
      .def_readwrite("covariance", &OrbitEstimate::covariance)
      .def_readwrite("julian_date", &OrbitEstimate::julian_date)
      .def_readwrite("valid", &OrbitEstimate::valid)
      .def_readwrite("predicted", &OrbitEstimate::predicted)
      .def(
          "to_dict",
          [](const OrbitEstimate &self) {
            py::dict out;
            out["position"] = self.position;
            out["velocity"] = self.velocity;
            out["covariance"] = self.covariance;
            out["julian_date"] = self.julian_date;
            return out;
          },
          "Return the orbit block of an estimate hand-off: position, velocity, covariance and "
          "julian_date.");
  py::class_<OrbitEstimator>(m, "OrbitEstimator",
                             "Validated configuration shared by the GNSS pass-through and the "
                             "orbit EKF.")
      .def_readonly("position", &OrbitEstimator::position)
      .def_readonly("velocity", &OrbitEstimator::velocity)
      .def_readonly("covariance", &OrbitEstimator::covariance)
      .def_readonly("process_noise", &OrbitEstimator::process_noise)
      .def_readonly("gravity_degree", &OrbitEstimator::gravity_degree)
      .def_readonly("measurement_noise_frame",
                    &OrbitEstimator::measurement_noise_frame)
      .def_readonly("record", &OrbitEstimator::record)
      .def("prepare", &OrbitEstimator::prepare,
           "Return an independent run-time OrbitEstimate for one simulation run.")
      .def(
          "update",
          [](const OrbitEstimator &self, const OrbitEstimate &estimate,
             const std::vector<Vector6> &measurements,
             const std::vector<Matrix6> &noises, double dt,
             double julian_date) {
            return self.update(
                estimate, orbit_measurements_from_python(measurements, noises),
                dt, julian_date);
          },
          py::arg("estimate"), py::arg("measurements"), py::arg("measurement_noises"),
          py::arg("dt"), py::arg("julian_date"),
          "Advance estimate over dt seconds, consume the GNSS readings and return the new "
          "OrbitEstimate. measurements are GCRF 6-vectors of position (m) and velocity (m/s); a "
          "reading with a non-finite entry is skipped. measurement_noises are the matching 6 x 6 "
          "covariances in the frame selected by measurement_noise_frame, and julian_date is the "
          "epoch of the readings.");
  m.def("two_body_derivative", &two_body_derivative, py::arg("x"), py::arg("gravity_degree"),
        "Return the time derivative of x, the GCRF position (m) and velocity (m/s), as velocity "
        "(m/s) and acceleration (m/s^2) for point-mass Earth gravity, plus J2 when gravity_degree "
        "is 2 or more.");
  m.def("two_body_gradient", &two_body_gradient, py::arg("position"), py::arg("gravity_degree"),
        "Return the 3 x 3 gravity gradient, the derivative of the acceleration of "
        "two_body_derivative with respect to the GCRF position (m), in 1/s^2.");
  m.def("rk4_state_and_stm", &rk4_state_and_stm, py::arg("x"), py::arg("dt"),
        py::arg("gravity_degree"),
        "Return the state after one RK4 step of two_body_derivative over dt seconds and the exact "
        "6 x 6 Jacobian of that step with respect to x, the GCRF position (m) and velocity (m/s).");
  m.def("measurement_covariance", &measurement_covariance, py::arg("noise"), py::arg("ecef_axes"),
        py::arg("julian_date"),
        "Return the 6 x 6 GCRF measurement covariance of one GNSS reading. With ecef_axes the "
        "diagonals of the position and velocity blocks of noise are per-axis ECEF variances and "
        "each block is rotated into GCRF at julian_date; otherwise noise is returned unchanged.");
}
