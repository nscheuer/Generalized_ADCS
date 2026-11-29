#ifndef ADCS_OMNI_ENVIRONMENT_PLANETARY_BODY_HPP
#define ADCS_OMNI_ENVIRONMENT_PLANETARY_BODY_HPP
#include <string>
namespace omni::environment {
/// @brief Central planetary body physical constants.
struct PlanetaryBody {
  PlanetaryBody(std::string body_name, double mu, double radius);
  std::string name;
  double gravitational_parameter;
  double reference_radius;
};
/// @brief WGS-84 / EGM-96 Earth planetary body constants.
struct Earth final : PlanetaryBody {
  Earth();
};
} // namespace omni::environment
#endif
