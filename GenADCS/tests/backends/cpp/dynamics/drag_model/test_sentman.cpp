// Native tests of the Sentman free-molecular drag kernel.
//
// Expected panel forces are printed by
// GenADCS/tests/conformance/dynamics/drag_model/generate_sentman_literals.py, which
// integrates the drifting-Maxwellian fluxes numerically (no erf closed form,
// no GenADCS code): flat plate, normal +z, area 2 m^2, density 1e-11 kg/m^3,
// 7600 m/s at the stated incidence in the x-z plane, T_inf 900 K, T_wall
// 300 K, alpha 0.93, 16 amu.
#include "check.hpp"
#include "dynamics/drag_model/projected_area.hpp"
#include "dynamics/drag_model/sentman.hpp"
#include <cmath>
#include <stdexcept>
using namespace omni::dynamics;

namespace {
constexpr double kPi = 3.14159265358979323846;

bool close(const V &a, const V &b, double rtol) { return (a - b).norm() <= rtol * b.norm(); }
V incidence(double degrees) {
  const double a = degrees * kPi / 180.0;
  return 7600.0 * V(std::sin(a), 0.0, std::cos(a));
}
bool throws(void (*call)()) {
  try {
    call();
  } catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}
} // namespace

int main() {
  const SentmanParameters p{};
  CHECK(p.gas_temperature == 900.0 && p.wall_temperature == 300.0 && p.accommodation == 0.93 &&
        p.molecular_mass_amu == 16.0);
  Eigen::MatrixXd n(1, 3), arm(1, 3);
  n << 0, 0, 1;
  arm << 0.3, -0.2, 0.5;
  Eigen::VectorXd area(1);
  area << 2.0;
  const QuatVector identity(1, 0, 0, 0);

  // Panel forces against the quadrature reference.
  const struct {
    double degrees;
    V force;
  } cases[] = {
      {0.0, V(0.0, 0.0, -0.0013693593389751833)},
      {30.0, V(-0.0005002162732258916, 0.0, -0.001053120595629143)},
      {60.0, V(-0.0005002162734362537, 0.0, -0.000400556554747748)},
      {90.0, V(-4.1469806579556264e-05, 0.0, -1.2029072995459008e-05)},
  };
  for (const auto &c : cases) {
    const V force = sentman_drag(incidence(c.degrees), identity, 1e-11, n, area, arm, p, false);
    CHECK(close(force, c.force, 1e-12));
    const V torque = sentman_drag(incidence(c.degrees), identity, 1e-11, n, area, arm, p, true);
    CHECK(close(torque, V(arm.row(0).transpose()).cross(c.force), 1e-12));
  }

  // Ram face closed form: C_D = 2 + 1/S^2 + sqrt(pi) v_re/V, C_L = 0.
  const double s = sentman_speed_ratio(7600.0, 900.0, 16.0);
  const double vre = sentman_reemission_ratio(7600.0, 300.0, 0.93, 16.0);
  const auto [cd, cl] = sentman_coefficients(incidence(0.0), n, p);
  CHECK(std::abs(cd[0] - (2.0 + 1.0 / (s * s) + std::sqrt(kPi) * vre)) < 1e-14);
  CHECK(cl[0] == 0.0);
  // Speed ratio and v_re/V by hand: k = 1.380649e-23, amu = 1.66053906660e-27.
  CHECK(std::abs(s - 7600.0 / std::sqrt(2 * 1.380649e-23 * 900.0 / (16.0 * 1.66053906660e-27))) <
        1e-12);
  // Edge-on panel: C_D = 1/(S sqrt(pi)), C_L = 1/(2 S^2) + v_re/(2 V S).
  const auto [cd90, cl90] = sentman_coefficients(V(7600, 0, 0), n, p);
  CHECK(std::abs(cd90[0] - 1.0 / (s * std::sqrt(kPi))) < 1e-15);
  CHECK(std::abs(cl90[0] - (0.5 / (s * s) + 0.5 * vre / s)) < 1e-15);

  // Back face shadowed, zero density and zero speed give zero.
  const V ram = sentman_drag(incidence(0.0), identity, 1e-11, n, area, arm, p, false);
  const V back = sentman_drag(incidence(180.0), identity, 1e-11, n, area, arm, p, false);
  CHECK(back.norm() < 1e-12 * ram.norm());
  CHECK(sentman_drag(incidence(30.0), identity, 0.0, n, area, arm, p, false).norm() == 0.0);
  CHECK(sentman_drag(V::Zero(), identity, 1e-11, n, area, arm, p, true).norm() == 0.0);

  // Cold beam (T_inf -> 0, T_wall = 0, alpha = 1) equals projected-area
  // drag with cd = 2 on a rotated four-panel body.
  Eigen::MatrixXd normals(4, 3), arms(4, 3);
  normals << 0, 0, 1, 0.6, 0.8, 0, -1, 0, 0, 0, -0.8, 0.6;
  arms << 0.1, 0, 0.2, 0, -0.3, 0.1, 0.2, 0.2, 0, -0.1, 0.1, 0.3;
  Eigen::VectorXd areas(4), two(4);
  areas << 0.5, 1.0, 0.25, 2.0;
  two << 2.0, 2.0, 2.0, 2.0;
  const SentmanParameters cold{1e-12, 0.0, 1.0, 16.0};
  const QuatVector q = QuatVector(0.9, 0.2, -0.3, 0.25).normalized();
  const V velocity(3000.0, -5000.0, 4500.0);
  for (bool torque : {false, true}) {
    const V a = sentman_drag(velocity, q, 1e-11, normals, areas, arms, cold, torque);
    const V b = drag(velocity, q, 1e-11, normals, areas, two, arms, torque);
    CHECK(close(a, b, 1e-13));
  }

  // Edge-on thermal floor grows as sqrt(T_inf).
  const auto [cd_cold, cl_cold] =
      sentman_coefficients(V(7600, 0, 0), n, {600.0, 300.0, 0.93, 16.0});
  const auto [cd_hot, cl_hot] = sentman_coefficients(V(7600, 0, 0), n, {1500.0, 300.0, 0.93, 16.0});
  CHECK(std::abs(cd_hot[0] / cd_cold[0] - std::sqrt(1500.0 / 600.0)) < 1e-14);

  // Invalid parameters and mismatched panels.
  CHECK(throws([] { validate_sentman_parameters({900.0, 300.0, 1.5, 16.0}); }));
  CHECK(throws([] { validate_sentman_parameters({0.0, 300.0, 0.9, 16.0}); }));
  CHECK(throws([] { validate_sentman_parameters({900.0, -1.0, 0.9, 16.0}); }));
  CHECK(throws([] { validate_sentman_parameters({900.0, 300.0, 0.9, 0.0}); }));
  CHECK(throws([] { validate_sentman_parameters({std::nan(""), 300.0, 0.9, 16.0}); }));
  CHECK(throws([] {
    Eigen::MatrixXd normals(2, 3);
    normals << 0, 0, 1, 1, 0, 0;
    sentman_face_forces(V(0, 0, 7600), 1e-11, normals, Eigen::VectorXd::Ones(1),
                        SentmanParameters{});
  }));

  // Small positive speed matches formula; zero, negative, and nonfinite reject.
  const double small_speed = 0.5;
  const double expected_vre =
      std::sqrt(0.5 * (1.0 + 0.93 * (4.0 * 1.380649e-23 * 300.0 /
                                         (16.0 * 1.66053906660e-27 * small_speed * small_speed) -
                                     1.0)));
  CHECK(std::abs(sentman_reemission_ratio(small_speed, 300.0, 0.93, 16.0) - expected_vre) <
        1e-12 * expected_vre);
  CHECK(throws([] { sentman_reemission_ratio(0.0, 300.0, 0.93, 16.0); }));
  CHECK(throws([] { sentman_reemission_ratio(-1.0, 300.0, 0.93, 16.0); }));
  CHECK(throws([] { sentman_reemission_ratio(std::nan(""), 300.0, 0.93, 16.0); }));
  CHECK(throws([] { sentman_reemission_ratio(INFINITY, 300.0, 0.93, 16.0); }));
  CHECK(throws([] { sentman_reemission_ratio(-INFINITY, 300.0, 0.93, 16.0); }));
}
