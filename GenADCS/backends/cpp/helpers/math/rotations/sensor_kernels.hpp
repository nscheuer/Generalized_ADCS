// The body-to-sensor rotation applies orientation first, then misalignment.
// See docs/source/CONVENTIONS.md.

#ifndef GENADCS_MATH_ROTATIONS_SENSOR_KERNELS_HPP
#define GENADCS_MATH_ROTATIONS_SENSOR_KERNELS_HPP
#include <array>
namespace omni::hardware::sensors::kernels {
using V = std::array<double, 3>;
/// Scalar-first quaternion [w, x, y, z] as a plain array.
using QuatArray = std::array<double, 4>;
using M = std::array<std::array<double, 3>, 3>;
QuatArray normalize(QuatArray q);
QuatArray multiply(const QuatArray &a, const QuatArray &b);
M identity();
M quaternion_matrix(const QuatArray &q);
V multiply(const M &a, const V &v);
M multiply(const M &a, const M &b);
M transpose(const M &a);
M add(const M &a, const M &b);
M scale(double s, const M &a);
M skew(const V &v);
M outer(const V &a, const V &b);
M cholesky(const M &a);
M inverse_from_cholesky(const M &l);
QuatArray rotation_vector_quaternion(const V &v);
M mounting_dcm(const QuatArray &orientation, const QuatArray &misalignment);
V rotate_inertial_to_sensor(const V &field, const QuatArray &attitude, const QuatArray &orientation,
                            const QuatArray &misalignment);
V rotate_body_to_sensor(const V &body, const QuatArray &orientation, const QuatArray &misalignment);
M attitude_vector_jacobian_quaternion(const V &vector, const QuatArray &delta);
M attitude_vector_jacobian_mrp(const V &vector, const V &delta);
M attitude_vector_jacobian_angle(const V &vector, const V &delta);

} // namespace omni::hardware::sensors::kernels
#endif
