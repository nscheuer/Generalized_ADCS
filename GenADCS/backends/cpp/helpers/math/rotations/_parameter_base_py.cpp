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

void bind_rotations__parameter_base(py::module_ &module) {
  py::class_<rotations::RotationParameter>(module, "_RotationParameter",
                                           "Base class of the three-component rotation parameters "
                                           "(Rodrigues and modified Rodrigues parameters).")
      .def_property_readonly("components",
                             &rotations::RotationParameter::components)
      .def_property_readonly("hamilton_components",
                             &rotations::RotationParameter::hamilton_components)
      .def_property_readonly("norm", &rotations::RotationParameter::norm)
      .def("as_vector", &rotations::RotationParameter::as_vector,
           "Return the three parameters as an array.")
      .def("to_quaternion", &rotations::RotationParameter::to_quaternion,
           "Return the rotation as a Quaternion object.")
      .def(
          "to_dcm",
          [](const rotations::RotationParameter &self) { return self.to_quaternion().to_dcm(); },
          "Return the 3 x 3 direction cosine matrix R as an array. For an attitude, v_body = R "
          "v_gcrf.")
      .def("rotate", &rotations::RotationParameter::rotate, py::arg("vector_i"),
           "Rotate a 3-vector by this rotation and return R v. For an attitude this maps GCRF "
           "coordinates into body axes.")
      .def("inertial_to_body", &rotations::RotationParameter::inertial_to_body, py::arg("vector_i"),
           "Map a 3-vector from inertial (GCRF) coordinates into body axes, v_body = R "
           "v_inertial. Same as rotate.")
      .def("body_to_inertial", &rotations::RotationParameter::body_to_inertial, py::arg("vector_b"),
           "Map a 3-vector from body axes into inertial (GCRF) coordinates with the inverse "
           "rotation.");
}
