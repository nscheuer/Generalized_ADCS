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
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string>

namespace py = pybind11;
namespace math = omni::math;
namespace rotations = omni::rotations;

void bind_derivatives(py::module_ &module) {
  module.def("quaternion_derivative", &math::quaternion_derivative, py::arg("q_b_from_i"),
             py::arg("angular_velocity_b"),
             "Return the time derivative (1/s) of the attitude quaternion, scalar-first from "
             "inertial to body axes, for the body angular velocity relative to the inertial frame "
             "in body axes (rad/s).");
  module.def("quaternion_rate_matrix", &math::quaternion_rate_matrix, py::arg("q_b_from_i"),
             "Return the 4 x 3 matrix G with dq/dt = G w for the attitude quaternion q, "
             "scalar-first from inertial to body axes, and the body angular velocity w in body "
             "axes (rad/s).");
  module.def("angular_velocity_from_quaternion_derivative",
             &math::angular_velocity_from_quaternion_derivative, py::arg("q_b_from_i"),
             py::arg("qdot_b_from_i"),
             "Return the body angular velocity relative to the inertial frame in body axes "
             "(rad/s) from the attitude quaternion, scalar-first from inertial to body axes, and "
             "its time derivative (1/s).");
  module.def("quaternion_normalization_jacobian", &math::quaternion_normalization_jacobian,
             py::arg("quaternion"),
             "Return the 4 x 4 Jacobian of q / norm(q) with respect to q. Raises ValueError for a "
             "zero quaternion.");
  module.def("rotated_vector_quaternion_jacobian", &math::rotated_vector_quaternion_jacobian,
             py::arg("q_b_from_i"), py::arg("vector_i"),
             "Return the 3 x 4 Jacobian of the rotated vector R(q) v with respect to the four "
             "components of the scalar-first quaternion q, for a 3-vector v in inertial "
             "coordinates. Exact only for a unit q and a perturbation tangent to the unit "
             "sphere (dq . q = 0); project a general perturbation with (I - q q^T) first.");
  module.def("quaternion_to_euler321", &math::quaternion_to_euler321, py::arg("q_b_from_i"),
             "Return the 3-2-1 Euler angles (roll, pitch, yaw) in rad of the body relative to the "
             "inertial frame from the scalar-first quaternion from inertial to body axes. Pitch "
             "lies between -pi/2 and pi/2.");
}
