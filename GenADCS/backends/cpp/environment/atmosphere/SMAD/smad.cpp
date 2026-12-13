#include "smad.hpp"
#include <cmath>
#include <stdexcept>
#include <utility>
namespace omni::environment {
namespace {
Eigen::VectorXd table(const std::array<double, smad_table_size> &values) {
  Eigen::VectorXd result(static_cast<Eigen::Index>(values.size()));
  for (std::size_t i = 0; i < values.size(); ++i) {
    result[static_cast<Eigen::Index>(i)] = values[i];
  }
  return result;
}
} // namespace

double smad_density_altitude(double altitude_km,
                             const Eigen::VectorXd &altitude_table_km,
                             const Eigen::VectorXd &log_density_table) {
  const Eigen::Index last = altitude_table_km.size() - 1;
  const double top = altitude_table_km[last];
  if (altitude_km >= top) {
    const double scale_height =
        (top - altitude_table_km[last - 1]) /
        (log_density_table[last - 1] - log_density_table[last]);
    return std::exp(log_density_table[last]) *
           std::exp(-(altitude_km - top) / scale_height);
  }
  if (std::isnan(altitude_km)) {
    return altitude_km;
  }
  if (altitude_km <= altitude_table_km[0]) {
    return std::exp(log_density_table[0]);
  }
  Eigen::Index j = 0;
  while (altitude_table_km[j + 1] <= altitude_km) {
    ++j;
  }
  const double slope = (log_density_table[j + 1] - log_density_table[j]) /
                       (altitude_table_km[j + 1] - altitude_table_km[j]);
  return std::exp(slope * (altitude_km - altitude_table_km[j]) +
                  log_density_table[j]);
}

SMADAtmosphere::SMADAtmosphere()
    : SMADAtmosphere(table(smad_altitude_km), table(smad_density_kg_m3)) {}

SMADAtmosphere::SMADAtmosphere(Eigen::VectorXd altitude_km,
                               Eigen::VectorXd density_kg_m3)
    : altitude_km_(std::move(altitude_km)),
      density_kg_m3_(std::move(density_kg_m3)) {
  const Eigen::Index n = altitude_km_.size();
  bool valid = n >= 2 && density_kg_m3_.size() == n &&
               altitude_km_.allFinite() && density_kg_m3_.allFinite();
  for (Eigen::Index i = 0; valid && i < n; ++i) {
    valid = altitude_km_[i] >= 0.0 && density_kg_m3_[i] > 0.0 &&
            (i == 0 || altitude_km_[i] > altitude_km_[i - 1]);
  }
  if (!valid) {
    throw std::invalid_argument("altitude and density samples must be finite, "
                                "positive, and strictly ordered");
  }
  if (density_kg_m3_[n - 1] >= density_kg_m3_[n - 2]) {
    throw std::invalid_argument("density must decrease over the last altitude "
                                "interval to extrapolate above it");
  }
  log_density_ = density_kg_m3_.array().log().matrix();
}

double SMADAtmosphere::density(const Eigen::Vector3d &position_inertial_m,
                               double epoch_jd) const {
  static_cast<void>(epoch_jd);
  return interpolate(position_inertial_m.norm() / 1000.0 -
                     smad_earth_radius_km);
}

double SMADAtmosphere::interpolate(double altitude_km) const {
  return smad_density_altitude(altitude_km, altitude_km_, log_density_);
}

Eigen::VectorXd
SMADAtmosphere::interpolate(const Eigen::VectorXd &altitude_km) const {
  Eigen::VectorXd result(altitude_km.size());
  for (Eigen::Index i = 0; i < altitude_km.size(); ++i) {
    result[i] = interpolate(altitude_km[i]);
  }
  return result;
}
} // namespace omni::environment
