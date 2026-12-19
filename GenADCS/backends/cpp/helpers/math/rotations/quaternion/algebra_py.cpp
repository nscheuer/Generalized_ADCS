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

void bind_rotations_quaternion_algebra(py::module_ &module) {
  module.def("_normalize_quaternion", &rotations::normalize_quaternion, py::arg("q"),
             "Return the quaternion divided by its norm. Raises ValueError for a zero quaternion.");
  module.def("_quaternion_norm", &rotations::quaternion_norm, py::arg("q"),
             "Return the Euclidean norm of a quaternion.");
  module.def("_jpl_to_hamilton", &rotations::jpl_to_hamilton, py::arg("q_jpl"),
             "Convert a JPL quaternion (x, y, z, w) to the scalar-first Hamilton quaternion (w, "
             "-x, -y, -z).");
  module.def("_hamilton_to_jpl", &rotations::hamilton_to_jpl, py::arg("q_hamilton"),
             "Convert a scalar-first Hamilton quaternion (w, x, y, z) to the JPL quaternion (-x, "
             "-y, -z, w).");
  module.def("_conjugate", &rotations::conjugate, py::arg("q"),
             "Return the quaternion conjugate (w, -x, -y, -z).");
  module.def("_inverse", &rotations::inverse, py::arg("q"),
             "Return the quaternion inverse, the conjugate divided by the squared norm.");
  module.def("_multiply", &rotations::multiply, py::arg("p"), py::arg("q"),
             "Return the Hamilton product of two scalar-first quaternions. As rotations, the "
             "right factor is applied first.");
  module.def("_relative_quaternion", &rotations::relative_quaternion, py::arg("reference"),
             py::arg("target"),
             "Return target times the inverse of reference, normalized and with a non-negative "
             "scalar part.");
  module.def("_rotate_vector",
             py::overload_cast<const rotations::QuaternionVector &, const rotations::Vector3 &>(
                 &rotations::rotate_vector),
             py::arg("q"), py::arg("vector"),
             "Rotate a 3-vector by a scalar-first Hamilton quaternion. An attitude quaternion "
             "maps GCRF coordinates into body axes.");
}
