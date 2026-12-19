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

void bind_vector(py::module_ &module) {
  module.def("cross", &math::cross, py::arg("a"), py::arg("b"),
             "Return the cross product a x b of two 3-vectors.");
  module.def("norm", &math::norm, py::arg("vector"), "Return the Euclidean norm of a vector.");
  module.def("normalize", &math::normalize, py::arg("vector"),
             "Return the vector divided by its norm, or a zero vector when the norm is zero.");
  module.def("unit", &math::unit, py::arg("vector"),
             "Return the vector divided by its norm. Raises ValueError for a zero vector.");
  module.def("skew", &math::skew, py::arg("vector"),
             "Return the 3 x 3 skew-symmetric matrix S of a 3-vector a, for which S b is the "
             "cross product a x b.");
}
