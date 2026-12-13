#include "orbit_ekf.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace omni::hardware::estimator::orbit;

void bind_orbit_ekf(py::module_ &m) {
  py::class_<OrbitEKF, OrbitEstimator>(m, "OrbitEKF")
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
           py::arg("record") = std::set<std::string>{});
}
