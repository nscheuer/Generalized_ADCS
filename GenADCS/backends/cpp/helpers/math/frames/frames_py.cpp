#include "bindings_common_py.hpp"

using namespace frame_bindings;

void bind_conversions(py::module_ &module);

PYBIND11_MODULE(_frames, module) {
  module.doc() = "MISRA-oriented C++ reference-frame transforms";
  module.def(
      "inertial_to_body_matrix",
      [](py::object quaternion) {
        return matrix_to_array(omni_frames::inertial_to_body_matrix(
            to_fixed_vector<4>(quaternion, "q_b_from_i")));
      },
      py::arg("q_b_from_i"),
      "Return the 3 x 3 matrix that maps GCRF coordinates into body axes for the "
      "scalar-first attitude quaternion from GCRF to body axes.");
  module.def(
      "body_to_inertial_matrix",
      [](py::object quaternion) {
        return matrix_to_array(omni_frames::body_to_inertial_matrix(
            to_fixed_vector<4>(quaternion, "q_b_from_i")));
      },
      py::arg("q_b_from_i"),
      "Return the 3 x 3 matrix that maps body coordinates into GCRF for the scalar-first "
      "attitude quaternion from GCRF to body axes. It is the transpose of "
      "inertial_to_body_matrix.");
  module.def(
      "inertial_to_body",
      [](py::object vector, py::object quaternion) {
        return vector_to_array(omni_frames::inertial_to_body(
            to_fixed_vector<3>(vector, "vector_i"),
            to_fixed_vector<4>(quaternion, "q_b_from_i")));
      },
      py::arg("vector_i"), py::arg("q_b_from_i"),
      "Map a 3-vector from GCRF coordinates into body axes with the scalar-first attitude "
      "quaternion from GCRF to body axes.");
  module.def(
      "body_to_inertial",
      [](py::object vector, py::object quaternion) {
        return vector_to_array(omni_frames::body_to_inertial(
            to_fixed_vector<3>(vector, "vector_b"),
            to_fixed_vector<4>(quaternion, "q_b_from_i")));
      },
      py::arg("vector_b"), py::arg("q_b_from_i"),
      "Map a 3-vector from body axes into GCRF coordinates with the scalar-first attitude "
      "quaternion from GCRF to body axes.");
  module.def(
      "transform_vector",
      [](py::object vector, py::object matrix) {
        return vector_to_array(omni_frames::transform_vector(
            to_fixed_vector<3>(vector, "vector"),
            to_matrix(matrix, "source_to_target_dcm")));
      },
      py::arg("vector"), py::arg("source_to_target_dcm"),
      "Return the product of a 3 x 3 source-to-target rotation matrix and a 3-vector given "
      "in the source frame.");
  module.def(
      "transform_covariance",
      [](py::object covariance, py::object matrix) {
        return matrix_to_array(omni_frames::transform_covariance(
            to_matrix(covariance, "covariance_source"),
            to_matrix(matrix, "source_to_target_dcm")));
      },
      py::arg("covariance_source"), py::arg("source_to_target_dcm"),
      "Return R C transpose(R) for a 3 x 3 covariance C given in the source frame and a 3 "
      "x 3 source-to-target rotation matrix R.");

  bind_conversions(module);
}
