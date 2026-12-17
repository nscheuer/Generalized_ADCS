#pragma once

#include "augmented_ukf_detail.hpp"
#include <stdexcept>

namespace omni::hardware::estimator {
inline void check_bias_map(
    const Eigen::Matrix<Eigen::Index, Eigen::Dynamic, Eigen::Dynamic> &map,
    const std::vector<Sensor> &sensors, Eigen::Index n_bias) {
  if (n_bias < 0 || map.rows() > static_cast<Eigen::Index>(sensors.size()) ||
      map.cols() != 2) {
    throw std::invalid_argument("sensor_bias_map must have two columns and at most one row per sensor");
  }
  for (Eigen::Index i = 0; i < map.rows(); ++i) {
    const auto offset = map(i, 0);
    const auto width = map(i, 1);
    if (offset == -1 && width == -1) {
      continue;
    }
    const int expected =
        detail::sensor_bias_width(sensors[static_cast<std::size_t>(i)].code);
    if (expected == 0 || width != expected || offset < 0 || offset > n_bias - width) {
      throw std::invalid_argument("sensor_bias_map entry outside the configured bias block");
    }
    for (Eigen::Index j = 0; j < i; ++j) {
      const auto other = map(j, 0);
      if (other >= 0 && offset < other + map(j, 1) && other < offset + width) {
        throw std::invalid_argument("overlapping sensor_bias_map rows");
      }
    }
  }
}
} // namespace omni::hardware::estimator
