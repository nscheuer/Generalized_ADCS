#include "earth.hpp"
namespace omni::environment {
// GM: the TT-compatible value (IERS Conventions (2010), sec. 1.2 and 6.1),
// which is also the GM of the EGM2008 zonal coefficients. Radius: the WGS 84
// semi-major axis, for altitude, eclipse and limb geometry; the zonal
// coefficients carry their own reference radius.
Earth::Earth() : PlanetaryBody("Earth", 3.986004415e14, 6378137.0) {}
} // namespace omni::environment
