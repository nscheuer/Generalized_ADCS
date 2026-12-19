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

namespace {
py::object numpy_array(py::object value, py::object dtype) {
  py::object numpy = py::module_::import("numpy");
  if (dtype.is_none()) {
    return numpy.attr("asarray")(value).attr("copy")();
  }
  return numpy.attr("asarray")(value, py::arg("dtype") = dtype).attr("copy")();
}
} // namespace
void bind_rotations_dcm_dcm(py::module_ &module) {
  py::class_<rotations::DCM>(module, "DCM",
                             "Rotation stored as a 3 x 3 direction cosine matrix R. As an "
                             "attitude it maps GCRF to body axes, v_body = R v_gcrf.")
      .def(py::init<const rotations::Matrix3 &>(),
           py::arg("matrix") = rotations::Matrix3::Identity(),
           "Create a DCM from a 3 x 3 matrix (identity by default). Raises ValueError unless the "
           "matrix is a proper rotation (orthonormal with determinant +1).")
      .def_static("identity", &rotations::DCM::identity, "Return the identity rotation.")
      .def_static("from_axis_angle", &rotations::DCM::from_axis_angle, py::arg("axis"),
                  py::arg("angle"),
                  "Create the rotation by angle (rad) about axis, a nonzero 3-vector of any "
                  "length.")
      .def_static("from_rotation_vector", &rotations::DCM::from_rotation_vector,
                  py::arg("rotation_vector"),
                  "Create the rotation from a rotation vector, the rotation axis scaled by the "
                  "angle in rad.")
      .def_static("from_quaternion", &rotations::DCM::from_quaternion, py::arg("quaternion"),
                  "Create the rotation from a Quaternion object.")
      .def_static("from_dcm", &rotations::DCM::from_dcm, py::arg("matrix"),
                  "Create the rotation from a 3 x 3 direction cosine matrix. Raises ValueError "
                  "unless the matrix is a proper rotation (orthonormal with determinant +1).")
      .def_property_readonly("components", &rotations::DCM::components)
      .def_property_readonly("hamilton_components",
                             &rotations::DCM::hamilton_components)
      .def_property_readonly("norm", &rotations::DCM::norm)
      .def_property_readonly("orthogonality_error", &rotations::DCM::orthogonality_error)
      .def("as_matrix", &rotations::DCM::as_matrix, "Return the 3 x 3 matrix as an array.")
      .def("to_dcm", &rotations::DCM::to_dcm, "Return the 3 x 3 matrix as an array.")
      .def("to_quaternion", &rotations::DCM::to_quaternion,
           "Return the rotation as a Quaternion object.")
      .def("normalized", &rotations::DCM::normalized,
           "Return a copy with re-orthonormalized columns (Gram-Schmidt, keeping the direction of "
           "the first column).")
      .def("inverse", &rotations::DCM::inverse, "Return the inverse rotation.")
      .def("conjugate", &rotations::DCM::conjugate, "Return the inverse rotation.")
      .def("multiply", &rotations::DCM::multiply, py::arg("other"),
           "Return the product self times other, which applies other first and then self.")
      .def("rotate", &rotations::DCM::rotate, py::arg("vector_i"),
           "Rotate a 3-vector by this rotation and return R v. For an attitude this maps GCRF "
           "coordinates into body axes.")
      .def("inertial_to_body", &rotations::DCM::inertial_to_body, py::arg("vector_i"),
           "Map a 3-vector from inertial (GCRF) coordinates into body axes, v_body = R "
           "v_inertial. Same as rotate.")
      .def("body_to_inertial", &rotations::DCM::body_to_inertial, py::arg("vector_b"),
           "Map a 3-vector from body axes into inertial (GCRF) coordinates with the inverse "
           "rotation.")
      .def("relative_to", &rotations::DCM::relative_to, py::arg("reference"),
           "Return this rotation times the inverse of reference, the rotation from reference to "
           "this one.")
      .def("__mul__", &rotations::DCM::multiply)
      .def(
          "__array__",
          [](const rotations::DCM &self, py::object dtype) {
            return numpy_array(py::cast(self.as_matrix()), dtype);
          },
          py::arg("dtype") = py::none());
}
