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

void bind_rotations_rodrigues_kernels(py::module_ &module) {
  module.def("rodrigues_to_quaternion", &rotations::rodrigues_to_quaternion_parameters,
             py::arg("parameters"),
             "Return the unit scalar-first Hamilton quaternion of Rodrigues parameters.");
  module.def("quaternion_to_rodrigues", &rotations::quaternion_to_rodrigues_parameters,
             py::arg("quaternion"),
             "Return the Rodrigues parameters v / w of a scalar-first Hamilton quaternion (w, v). "
             "Raises ValueError at a half turn, where they are singular.");
}
