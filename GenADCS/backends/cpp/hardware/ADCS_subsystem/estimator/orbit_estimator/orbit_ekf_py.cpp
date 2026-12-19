#include "orbit_ekf.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace omni::hardware::estimator::orbit;

void bind_orbit_ekf(py::module_ &m) {
  py::class_<OrbitEKF, OrbitEstimator>(m, "OrbitEKF",
                                       "Extended Kalman filter on GCRF position (m) and velocity "
                                       "(m/s) with GNSS readings.")
      .def(py::init([](Eigen::Vector3d position, Eigen::Vector3d velocity,
                       Eigen::MatrixXd covariance, Eigen::MatrixXd process_noise,
                       int gravity_degree, std::string frame,
                       std::set<std::string> record) {
             if (covariance.rows() != 6 || covariance.cols() != 6)
               throw py::value_error("covariance must be 6x6");
             if (process_noise.rows() != 6 || process_noise.cols() != 6)
               throw py::value_error("process_noise must be 6x6");
             return OrbitEKF(position, velocity, covariance, process_noise,
                             gravity_degree, std::move(frame),
                             std::move(record));
           }),
           py::arg("position"), py::arg("velocity"), py::arg("covariance"),
           py::arg("process_noise"), py::kw_only(),
           py::arg("gravity_degree") = 2,
           py::arg("measurement_noise_frame") = "sensor",
           py::arg("record") = std::set<std::string>{},
           "Create the filter from the initial GCRF position (m), GCRF velocity (m/s) and their 6 "
           "x 6 covariance. process_noise is the discrete 6 x 6 process noise added once per "
           "prediction. gravity_degree is 0 for point-mass gravity or 2 to add J2. "
           "measurement_noise_frame is sensor (the 6 x 6 inertial covariance of the GNSS sensor) "
           "or ecef (per-axis variances in ECEF axes, rotated into GCRF). record names the "
           "diagnostic fields to record.");
}
