#include "derivatives.hpp"
#include "dynamics.hpp"
#include "rotations/_parameter_base.hpp"
#include "rotations/dcm/dcm.hpp"
#include "rotations/dcm/kernels.hpp"
#include "rotations/mrp/kernels.hpp"
#include "rotations/mrp/modified_rodrigues_parameters.hpp"
#include "rotations/quaternion/algebra.hpp"
#include "rotations/quaternion/conversions.hpp"
#include "rotations/quaternion/interpolation.hpp"
#include "rotations/quaternion/quaternion.hpp"
#include "rotations/rodrigues/kernels.hpp"
#include "rotations/rodrigues/rodrigues_parameters.hpp"
#include "vector.hpp"

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string>

namespace py = pybind11;
namespace math = omni::math;
namespace rotations = omni::rotations;

void bind_dynamics(py::module_ &module) {
  module.def("rigid_body_angular_acceleration", &math::rigid_body_angular_acceleration,
             py::arg("angular_velocity_b"), py::arg("torque_b"), py::arg("inertia_b"));
  module.def("wheel_coupled_angular_acceleration", &math::wheel_coupled_angular_acceleration,
             py::arg("angular_velocity_b"), py::arg("wheel_momentum"), py::arg("wheel_axes_b"),
             py::arg("torque_b"), py::arg("bus_inertia_b"));
  module.def(
      "relative_wheel_momentum_derivative",
      [](const py::array_t<double> &torque, const py::array_t<double> &alpha,
         const py::array_t<double> &axes, const py::array_t<double> &inertias) {
        // Check ranks before Eigen can treat a column matrix as a vector.
        if (torque.ndim() != 1 || alpha.ndim() != 1 || alpha.size() != 3 ||
            axes.ndim() != 2 || axes.shape(1) != 3 || inertias.ndim() != 1) {
          throw py::value_error("expected one torque, axis and inertia per wheel");
        }
        return math::relative_wheel_momentum_derivative(
            torque.cast<Eigen::VectorXd>(), alpha.cast<Eigen::Vector3d>(),
            axes.cast<Eigen::Matrix<double, Eigen::Dynamic, 3>>(),
            inertias.cast<Eigen::VectorXd>());
      },
      py::arg("motor_torque"), py::arg("angular_acceleration_b"),
      py::arg("wheel_axes_b"), py::arg("wheel_inertias"));
  module.def(
      "wheel_momentum_derivative",
      [](const Eigen::VectorXd &torque, const Eigen::Vector3d &alpha,
         const Eigen::Matrix<double, Eigen::Dynamic, 3> &axes) {
        if (PyErr_WarnEx(PyExc_DeprecationWarning,
                         "wheel_momentum_derivative assumes unit rotor inertia. "
                         "Use relative_wheel_momentum_derivative with wheel_inertias.",
                         1) < 0)
          throw py::error_already_set();
        return math::wheel_momentum_derivative(torque, alpha, axes);
      },
      py::arg("wheel_torque"), py::arg("angular_acceleration_b"), py::arg("wheel_axes_b"));
}
