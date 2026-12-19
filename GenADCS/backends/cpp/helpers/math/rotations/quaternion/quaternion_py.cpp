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
void bind_rotations_quaternion_quaternion(py::module_ &module) {
  py::class_<rotations::Quaternion>(module, "Quaternion",
                                    "Rotation stored as a unit scalar-first Hamilton quaternion "
                                    "(w, x, y, z). As an attitude it maps GCRF to body axes, "
                                    "v_body = R(q) v_gcrf.")
      .def(py::init<const rotations::QuaternionVector &, const std::string &>(),
           py::arg("values") = rotations::QuaternionVector(1.0, 0.0, 0.0, 0.0),
           py::arg("convention") = "Hamilton",
           "Create a quaternion from four finite values (identity by default) and normalize it. "
           "convention is Hamilton (scalar-first, the default) or JPL (scalar-last x, y, z, w, "
           "stored as the Hamilton quaternion w, -x, -y, -z).")
      .def_static("identity", &rotations::Quaternion::identity, "Return the identity rotation.")
      .def_static("from_axis_angle", &rotations::Quaternion::from_axis_angle, py::arg("axis"),
                  py::arg("angle"),
                  "Create the rotation by angle (rad) about axis, a nonzero 3-vector of any "
                  "length.")
      .def_static("from_rotation_vector", &rotations::Quaternion::from_rotation_vector,
                  py::arg("rotation_vector"),
                  "Create the rotation from a rotation vector, the rotation axis scaled by the "
                  "angle in rad.")
      .def_static("from_dcm", &rotations::Quaternion::from_dcm, py::arg("matrix"),
                  "Create the rotation from a 3 x 3 direction cosine matrix. Raises ValueError "
                  "unless the matrix is a proper rotation (orthonormal with determinant +1).")
      .def_property_readonly("components", &rotations::Quaternion::components)
      .def_property_readonly("hamilton_components",
                             &rotations::Quaternion::hamilton_components)
      .def_property_readonly("convention", &rotations::Quaternion::convention)
      .def_property_readonly("norm", &rotations::Quaternion::norm)
      .def("as_convention", &rotations::Quaternion::as_convention,
           py::arg("convention") = "Hamilton",
           "Return the four components in the named convention. Hamilton gives (w, x, y, z) and "
           "JPL gives (-x, -y, -z, w) of the stored Hamilton quaternion.")
      .def("to_convention", &rotations::Quaternion::to_convention,
           py::arg("convention") = "Hamilton",
           "Return a Quaternion for the same rotation whose components property uses the named "
           "convention (Hamilton or JPL).")
      .def("normalized", &rotations::Quaternion::normalized, "Return a copy with unit norm.")
      .def("conjugate", &rotations::Quaternion::conjugate,
           "Return the conjugate (w, -x, -y, -z), which is the inverse rotation.")
      .def("inverse", &rotations::Quaternion::inverse, "Return the inverse rotation.")
      .def("multiply", &rotations::Quaternion::multiply, py::arg("other"),
           "Return the product self times other, which applies other first and then self.")
      .def("rotate", &rotations::Quaternion::rotate, py::arg("vector_i"),
           "Rotate a 3-vector by this rotation and return R v. For an attitude this maps GCRF "
           "coordinates into body axes.")
      .def("inertial_to_body", &rotations::Quaternion::inertial_to_body, py::arg("vector_i"),
           "Map a 3-vector from inertial (GCRF) coordinates into body axes, v_body = R "
           "v_inertial. Same as rotate.")
      .def("body_to_inertial", &rotations::Quaternion::body_to_inertial, py::arg("vector_b"),
           "Map a 3-vector from body axes into inertial (GCRF) coordinates with the inverse "
           "rotation.")
      .def("to_dcm", &rotations::Quaternion::to_dcm,
           "Return the 3 x 3 direction cosine matrix R as an array. For an attitude, v_body = R "
           "v_gcrf.")
      .def("relative_to", &rotations::Quaternion::relative_to, py::arg("reference"),
           "Return this rotation times the inverse of reference, the rotation from reference to "
           "this one.")
      .def("__mul__", &rotations::Quaternion::multiply)
      .def(
          "__array__",
          [](const rotations::Quaternion &self, py::object dtype) {
            return numpy_array(py::cast(self.hamilton_components()), dtype);
          },
          py::arg("dtype") = py::none())
      .def("__repr__", [](const rotations::Quaternion &self) {
        return "Quaternion(" +
               py::str(py::cast(self.hamilton_components()))
                   .cast<std::string>() +
               ", convention='Hamilton', frame='q_B<-I')";
      });
}
