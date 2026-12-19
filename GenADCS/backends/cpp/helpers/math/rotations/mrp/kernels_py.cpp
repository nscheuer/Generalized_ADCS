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

void bind_rotations_mrp_kernels(py::module_ &module) {
  module.def("mrp_to_quaternion", &rotations::mrp_to_quaternion_parameters, py::arg("parameters"),
             "Return the unit scalar-first Hamilton quaternion of modified Rodrigues parameters.");
  module.def("quaternion_to_mrp", &rotations::quaternion_to_mrp_parameters, py::arg("quaternion"),
             "Return the modified Rodrigues parameters v / (1 + w) of a scalar-first Hamilton "
             "quaternion (w, v), after normalizing it and making w non-negative.");
  module.def("mrp_shadow_set", &rotations::mrp_shadow_set, py::arg("parameters"),
             "Return the shadow set -p / (p . p) of modified Rodrigues parameters p. Raises "
             "ValueError for the identity.");
}
