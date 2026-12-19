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

void bind_rotations_dcm_kernels(py::module_ &module) {
  module.def("axis_angle_to_dcm", &rotations::axis_angle_to_dcm, py::arg("axis"), py::arg("angle"),
             "Return the 3 x 3 direction cosine matrix for a rotation by angle (rad) about a "
             "nonzero axis.");
  module.def("rotate_vector",
             py::overload_cast<const rotations::Matrix3 &, const rotations::Vector3 &>(
                 &rotations::rotate_vector),
             py::arg("dcm_b_from_i"), py::arg("vector_i"),
             "Return the product of a 3 x 3 direction cosine matrix and a 3-vector. A "
             "GCRF-to-body matrix maps GCRF coordinates into body axes.");
  module.def("inverse_dcm", &rotations::inverse_dcm, py::arg("dcm_b_from_i"),
             "Return the transpose of a direction cosine matrix, which is the inverse rotation.");
  module.def("compose_dcm", &rotations::compose_dcm, py::arg("left"), py::arg("right"),
             "Return the matrix product of the left and the right direction cosine matrix, which "
             "applies the right one first.");
  module.def("relative_dcm", &rotations::relative_dcm, py::arg("target"), py::arg("reference"),
             "Return the target matrix times the transpose of the reference matrix, the rotation "
             "from reference to target.");
  module.def("dcm_orthogonality_error", &rotations::dcm_orthogonality_error, py::arg("matrix"),
             "Return the Frobenius norm of transpose(M) M - I for a 3 x 3 matrix M.");
  module.def("normalize_dcm", &rotations::normalize_dcm, py::arg("matrix"),
             "Return a 3 x 3 matrix with orthonormal columns built from the input by "
             "Gram-Schmidt. The first column keeps its direction and the third is the cross "
             "product of the first two.");
}
