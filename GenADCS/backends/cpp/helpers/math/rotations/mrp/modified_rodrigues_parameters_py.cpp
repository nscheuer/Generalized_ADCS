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
rotations::ModifiedRodriguesParameters
mrp_from_quaternion_product(const rotations::ModifiedRodriguesParameters &self,
                            const rotations::RotationParameter &other) {
  return rotations::ModifiedRodriguesParameters::from_quaternion(
      self.to_quaternion().multiply(other.to_quaternion()));
}
rotations::ModifiedRodriguesParameters
mrp_relative_to(const rotations::ModifiedRodriguesParameters &self,
                const rotations::RotationParameter &other) {
  return rotations::ModifiedRodriguesParameters::from_quaternion(
      self.to_quaternion().relative_to(other.to_quaternion()));
}
} // namespace
void bind_rotations_mrp_modified_rodrigues_parameters(py::module_ &module) {
  py::class_<rotations::ModifiedRodriguesParameters, rotations::RotationParameter>(
      module, "Modified_Rodriguez_Parameters",
      "Rotation stored as modified Rodrigues parameters, v / (1 + w) for the unit scalar-first "
      "Hamilton quaternion (w, v) with w >= 0. As an attitude it maps GCRF to body axes.")
      .def(py::init<const rotations::Vector3 &>(), py::arg("values") = rotations::Vector3::Zero(),
           "Create the parameters from a finite 3-vector (zero by default). A vector with norm "
           "above 1 is replaced by its shadow set.")
      .def_static("identity", &rotations::ModifiedRodriguesParameters::identity,
                  "Return the identity rotation.")
      .def_static("from_quaternion", &rotations::ModifiedRodriguesParameters::from_quaternion,
                  py::arg("quaternion"), "Create the rotation from a Quaternion object.")
      .def_static("from_quaternion_array",
                  &rotations::ModifiedRodriguesParameters::from_quaternion_array,
                  py::arg("quaternion"),
                  "Create the rotation from the four components (w, x, y, z) of a scalar-first "
                  "Hamilton quaternion.")
      .def_static("from_axis_angle", &rotations::ModifiedRodriguesParameters::from_axis_angle,
                  py::arg("axis"), py::arg("angle"),
                  "Create the rotation by angle (rad) about axis, a nonzero 3-vector of any "
                  "length.")
      .def_static("from_rotation_vector",
                  &rotations::ModifiedRodriguesParameters::from_rotation_vector,
                  py::arg("rotation_vector"),
                  "Create the rotation from a rotation vector, the rotation axis scaled by the "
                  "angle in rad.")
      .def_static("from_dcm", &rotations::ModifiedRodriguesParameters::from_dcm, py::arg("matrix"),
                  "Create the rotation from a 3 x 3 direction cosine matrix. Raises ValueError "
                  "unless the matrix is a proper rotation (orthonormal with determinant +1).")
      .def("switch_shadow_set", &rotations::ModifiedRodriguesParameters::switch_shadow_set,
           "Return the shadow set -p / (p . p), which describes the same rotation. Raises "
           "ValueError for the identity.")
      .def("normalized", &rotations::ModifiedRodriguesParameters::normalized,
           "Return a copy in the primary set (norm at most 1).")
      .def(
          "conjugate",
          [](const rotations::ModifiedRodriguesParameters &self) {
            return rotations::ModifiedRodriguesParameters::from_quaternion(
                self.to_quaternion().conjugate());
          },
          "Return the inverse rotation.")
      .def(
          "inverse",
          [](const rotations::ModifiedRodriguesParameters &self) {
            return rotations::ModifiedRodriguesParameters::from_quaternion(
                self.to_quaternion().inverse());
          },
          "Return the inverse rotation.")
      .def("multiply", &mrp_from_quaternion_product, py::arg("other"),
           "Return the product self times other, which applies other first and then self.")
      .def("relative_to", &mrp_relative_to, py::arg("reference"),
           "Return this rotation times the inverse of reference, the rotation from reference to "
           "this one.")
      .def("__mul__", &mrp_from_quaternion_product)
      .def(
          "__array__",
          [](const rotations::ModifiedRodriguesParameters &self,
             py::object dtype) {
            return numpy_array(py::cast(self.components()), dtype);
          },
          py::arg("dtype") = py::none());

  module.attr("Modified_Rodrigues_Parameters") =
      module.attr("Modified_Rodriguez_Parameters");
  module.attr("ModifiedRodriguesParameters") =
      module.attr("Modified_Rodriguez_Parameters");
}
