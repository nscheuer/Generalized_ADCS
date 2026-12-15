#pragma once

#include "rotation_types.hpp"

#include <pybind11/numpy.h>

#include <string>

namespace omni::rotations::bindings {
// Eigen's vector caster also accepts a column matrix. Check the original
// dimensions before passing the data to the native rotation functions.
template <typename Vector>
Vector read_vector(const pybind11::array_t<double> &value, const char *name) {
  constexpr int width = Vector::RowsAtCompileTime;
  if (value.ndim() != 1 || value.shape(0) != width) {
    throw pybind11::value_error(std::string(name) + " must have shape (" +
                                std::to_string(width) + ",)");
  }
  const auto input = value.unchecked<1>();
  Vector result;
  for (int i = 0; i < width; ++i) {
    result[i] = input(i);
  }
  return result;
}

template <typename Rotation>
Rotation from_axis_angle(const pybind11::array_t<double> &axis, double angle) {
  return Rotation::from_axis_angle(read_vector<Vector3>(axis, "axis"), angle);
}

template <typename Rotation>
Rotation from_rotation_vector(const pybind11::array_t<double> &vector) {
  return Rotation::from_rotation_vector(
      read_vector<Vector3>(vector, "rotation_vector"));
}
} // namespace omni::rotations::bindings
