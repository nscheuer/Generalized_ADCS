// Native tests for BFieldGoal, AntiBFieldGoal and PerpBFieldGoal.
//
// Expected values are worked out by hand in this file: the pointing axis from
// the field vector, body +X from the hand-projected along-track direction
// (roll fixed), the shortest-arc attitude from the current one (roll free),
// and the body rate from closed-form rotations of the reference frame.
#include "check.hpp"
#include "environment/native_models.hpp"
#include "hardware/ADCS_subsystem/goals/goals.hpp"
#include "hardware/ADCS_subsystem/state_machine.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

namespace goals = omni::hardware::goals;
using goals::MagneticFieldGoalMode;
using Vec3 = Eigen::Vector3d;

constexpr double kMu = 3.986004418e14;
constexpr double kJd = 2460000.5;

template <typename Fn> void expect_invalid_argument(Fn &&fn) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
}

Eigen::VectorXd make_state(const Vec3 &r, const Vec3 &v) {
  Eigen::VectorXd state = Eigen::VectorXd::Zero(13);
  state[0] = 1.0;
  state.segment<3>(7) = r;
  state.segment<3>(10) = v;
  return state;
}

// r along +X, v along +Y (not circular: |v| = 7.5 km/s).
Eigen::VectorXd equatorial_state() {
  return make_state(Vec3(7.0e6, 0.0, 0.0), Vec3(0.0, 7.5e3, 0.0));
}

// Rows are the body axes in inertial coordinates (Hamilton, scalar first).
Eigen::Matrix3d body_axes(const Eigen::Vector4d &q_in) {
  const Eigen::Vector4d q = q_in / q_in.norm();
  const double w = q[0], x = q[1], y = q[2], z = q[3];
  Eigen::Matrix3d m;
  m << w * w + x * x - y * y - z * z, 2.0 * (x * y - w * z),
      2.0 * (x * z + w * y), 2.0 * (x * y + w * z),
      w * w - x * x + y * y - z * z, 2.0 * (y * z - w * x),
      2.0 * (x * z - w * y), 2.0 * (y * z + w * x),
      w * w - x * x - y * y + z * z;
  return m;
}

bool close(const Vec3 &a, const Vec3 &b, double tol) {
  return (a - b).cwiseAbs().maxCoeff() <= tol;
}

const Vec3 kBoresightZ(0.0, 0.0, 1.0);

goals::GoalReference ref(const Eigen::VectorXd &state, const Vec3 &b,
                         const Vec3 &b_dot, MagneticFieldGoalMode mode,
                         const Vec3 &boresight = kBoresightZ,
                         bool constrain_roll = true) {
  return goals::bfield_reference(state, b, b_dot, mode, boresight, kMu,
                                 constrain_roll);
}

void check_frame(const goals::GoalReference &r, const Vec3 &z, const Vec3 &x,
                 double tol = 1e-14) {
  CHECK(r.first.has_value());
  CHECK(r.second.has_value());
  CHECK(std::abs(r.first->norm() - 1.0) < 1e-15);
  const Eigen::Matrix3d m = body_axes(*r.first);
  CHECK(close(m.row(2).transpose(), z, tol));
  CHECK(close(m.row(0).transpose(), x, tol));
  CHECK(close(m.row(1).transpose(), z.cross(x), tol));
  CHECK(std::abs(m.determinant() - 1.0) < 1e-14);
}

// Body +X expected from the along-track direction t projected normal to z.
Vec3 projected(const Vec3 &t, const Vec3 &z) {
  return (t - t.dot(z) * z).normalized();
}

void test_pointing_directions() {
  const Eigen::VectorXd state = equatorial_state();
  const Vec3 t(0.0, 1.0, 0.0);
  const Vec3 v_hat(0.0, 1.0, 0.0);
  const std::vector<Vec3> fields = {Vec3(0.0, 0.0, 2e-5),
                                    Vec3(1e-5, 2e-5, -3e-5),
                                    Vec3(-4e-6, 1.5e-5, 2.2e-5)};
  for (const Vec3 &b : fields) {
    const Vec3 b_hat = b / b.norm();
    const Vec3 zero = Vec3::Zero();

    check_frame(ref(state, b, zero, MagneticFieldGoalMode::Along), b_hat,
                projected(t, b_hat));
    check_frame(ref(state, b, zero, MagneticFieldGoalMode::Against), -b_hat,
                projected(t, -b_hat));
    const Vec3 perp = b_hat.cross(v_hat).normalized();
    check_frame(ref(state, b, zero, MagneticFieldGoalMode::Perpendicular),
                perp, projected(t, perp));
    // PerpB is perpendicular to B.
    const auto pr = ref(state, b, zero, MagneticFieldGoalMode::Perpendicular);
    CHECK(std::abs(body_axes(*pr.first).row(2).dot(b_hat)) < 1e-15);
  }
}

void test_degenerate_cases() {
  const Vec3 zero = Vec3::Zero();
  const Eigen::VectorXd state = equatorial_state();
  // B along the along-track direction: roll falls back to radial (+X).
  const Vec3 b_t(0.0, 3e-5, 0.0);
  check_frame(ref(state, b_t, zero, MagneticFieldGoalMode::Along),
              Vec3(0.0, 1.0, 0.0), Vec3(1.0, 0.0, 0.0));
  check_frame(ref(state, b_t, zero, MagneticFieldGoalMode::Against),
              Vec3(0.0, -1.0, 0.0), Vec3(1.0, 0.0, 0.0));
  // B along v: PerpB falls back to B_hat x e_x = e_y x e_x = -e_z.
  check_frame(ref(state, b_t, zero, MagneticFieldGoalMode::Perpendicular),
              Vec3(0.0, 0.0, -1.0), Vec3(0.0, 1.0, 0.0));

  // B along v along e_x: second fallback B_hat x e_y = e_z.
  const Eigen::VectorXd state_x =
      make_state(Vec3(0.0, 7.0e6, 0.0), Vec3(-7.5e3, 0.0, 0.0));
  check_frame(ref(state_x, Vec3(2e-5, 0.0, 0.0), zero,
                  MagneticFieldGoalMode::Perpendicular),
              Vec3(0.0, 0.0, 1.0), Vec3(-1.0, 0.0, 0.0));

  // The 1e-6 threshold of 0.2.2: |B_hat x v_hat| = 2e-6 keeps B_hat x v_hat,
  // 5e-7 falls back to B_hat x e_x.
  {
    const Vec3 b(0.0, 1.0, 2e-6);
    const Vec3 b_hat = b.normalized();
    const Vec3 expected = b_hat.cross(Vec3(0.0, 1.0, 0.0)).normalized();
    const auto r = ref(state, b * 3e-5, zero,
                       MagneticFieldGoalMode::Perpendicular);
    CHECK(close(body_axes(*r.first).row(2).transpose(), expected, 1e-12));
    CHECK(close(expected, Vec3(-1.0, 0.0, 0.0), 1e-12));
  }
  {
    const Vec3 b(0.0, 1.0, 5e-7);
    const Vec3 expected = b.normalized().cross(Vec3::UnitX()).normalized();
    const auto r = ref(state, b * 3e-5, zero,
                       MagneticFieldGoalMode::Perpendicular);
    CHECK(close(body_axes(*r.first).row(2).transpose(), expected, 1e-12));
    CHECK(expected[2] < -0.999);
  }

  // Errors: zero field, zero boresight, missing field model.
  expect_invalid_argument([&]() {
    ref(state, zero, zero, MagneticFieldGoalMode::Along);
  });
  expect_invalid_argument([]() {
    const goals::BFieldGoal goal{Vec3(Vec3::Zero())};
    (void)goal;
  });
  expect_invalid_argument([]() {
    const goals::PerpBFieldGoal goal{Vec3(std::nan(""), 0.0, 1.0)};
    (void)goal;
  });
  expect_invalid_argument([&]() {
    goals::AntiBFieldGoal().reference(state, kJd, goals::GoalRuntime{});
  });
}

void test_reference_rates() {
  const Eigen::VectorXd state = equatorial_state();
  const Vec3 r(7.0e6, 0.0, 0.0);
  const Vec3 v(0.0, 7.5e3, 0.0);
  const double n = v.norm() / r.norm();

  // B = r, dB/dt = v: the zenith frame (x along-track, y orbit normal),
  // which turns at n about the orbit normal: body rate [0, n, 0].
  auto a = ref(state, r, v, MagneticFieldGoalMode::Along);
  CHECK(close(*a.second, Vec3(0.0, n, 0.0), 1e-16));
  // -B: the nadir frame, y = -orbit normal: body rate [0, -n, 0].
  a = ref(state, r, v, MagneticFieldGoalMode::Against);
  CHECK(close(*a.second, Vec3(0.0, -n, 0.0), 1e-16));

  // B turning in the orbit plane at omega about +Z: x stays in the plane,
  // y = +Z (along) or -Z (against), so the body rate is [0, +-omega, 0].
  const double phi = 0.3;
  const double omega = 2e-3;
  const Vec3 b(std::cos(phi), std::sin(phi), 0.0);
  const Vec3 b_dot = omega * Vec3(-std::sin(phi), std::cos(phi), 0.0);
  a = ref(state, 3e-5 * b, 3e-5 * b_dot, MagneticFieldGoalMode::Along);
  CHECK(close(*a.second, Vec3(0.0, omega, 0.0), 1e-16));
  a = ref(state, 3e-5 * b, 3e-5 * b_dot, MagneticFieldGoalMode::Against);
  CHECK(close(*a.second, Vec3(0.0, -omega, 0.0), 1e-16));

  // Fixed B along +Z: z fixed, x along-track turning at n: rate [0, 0, n].
  a = ref(state, Vec3(0.0, 0.0, 2e-5), Vec3::Zero(),
          MagneticFieldGoalMode::Along);
  CHECK(close(*a.second, Vec3(0.0, 0.0, n), 1e-16));

  // PerpB with fixed B along +Z: z = e_z x v_hat turns with v_hat at
  // nu = mu / (r^2 |v|) about +Z; y = -Z, so the body rate is [0, -nu, 0].
  const double nu = kMu / (r.squaredNorm() * v.norm());
  a = ref(state, Vec3(0.0, 0.0, 2e-5), Vec3::Zero(),
          MagneticFieldGoalMode::Perpendicular);
  CHECK(close(*a.second, Vec3(0.0, -nu, 0.0), 1e-16));
}

Eigen::Vector4d quat_about_z(double angle) {
  return Eigen::Vector4d(std::cos(angle / 2.0), 0.0, 0.0,
                         std::sin(angle / 2.0));
}

void test_roll_free() {
  const Vec3 zero = Vec3::Zero();
  const Vec3 b(0.0, 0.0, 2e-5);
  // Boresight already on B: the reference keeps the current attitude.
  for (const double angle : {0.0, 0.7, -2.4}) {
    Eigen::VectorXd state = equatorial_state();
    state.head<4>() = quat_about_z(angle);
    const auto r =
        ref(state, b, zero, MagneticFieldGoalMode::Along, kBoresightZ, false);
    CHECK((*r.first - quat_about_z(angle)).cwiseAbs().maxCoeff() <= 1e-15);
  }
  // Rate is z x dz/dt in body axes: B along +Z turning toward +X at omega
  // gives omega e_y. -B is antiparallel to body +Z: a half turn about +Y,
  // q = [0, 0, 1, 0], and (-e_z) x (-omega e_x) = omega e_y is unchanged.
  const double omega = 2e-3;
  const Vec3 b_dot = 2e-5 * omega * Vec3::UnitX();
  const Eigen::VectorXd state = equatorial_state();
  auto r = ref(state, b, b_dot, MagneticFieldGoalMode::Along, kBoresightZ,
               false);
  CHECK((*r.first - Eigen::Vector4d(1.0, 0.0, 0.0, 0.0)).cwiseAbs().maxCoeff() <=
        1e-15);
  CHECK(close(*r.second, Vec3(0.0, omega, 0.0), 1e-18));
  r = ref(state, b, b_dot, MagneticFieldGoalMode::Against, kBoresightZ, false);
  CHECK((*r.first - Eigen::Vector4d(0.0, 0.0, 1.0, 0.0)).cwiseAbs().maxCoeff() <=
        1e-15);
  CHECK(close(*r.second, Vec3(0.0, omega, 0.0), 1e-18));

  // From a general attitude the boresight lands on the roll-fixed +Z.
  Eigen::VectorXd general =
      make_state(Vec3(6.9e6, 1.2e6, -0.4e6), Vec3(-1.1e3, 6.8e3, 3.1e3));
  general.head<4>() = Eigen::Vector4d(0.9, 0.2, -0.3, 0.25).normalized();
  const Vec3 bg(1.3e-5, -2.1e-5, 2.4e-5);
  const Vec3 bg_dot(4e-8, 3e-8, -5e-8);
  for (const auto mode :
       {MagneticFieldGoalMode::Along, MagneticFieldGoalMode::Against,
        MagneticFieldGoalMode::Perpendicular}) {
    const Vec3 z = body_axes(*ref(general, bg, bg_dot, mode).first)
                       .row(2)
                       .transpose();
    for (const Vec3 &bs : {kBoresightZ, Vec3(0.3, -0.5, 0.8).normalized()}) {
      const auto rf = ref(general, bg, bg_dot, mode, bs, false);
      CHECK(close(body_axes(*rf.first).transpose() * bs, z, 1e-14));
    }
  }
}

void test_custom_boresight() {
  const Eigen::VectorXd state = equatorial_state();
  const Vec3 b(1e-5, 2e-5, -3e-5);
  const Vec3 b_hat = b.normalized();
  const Vec3 boresight(0.0, 1.0, 0.0);
  // C(q)^T [0, 1, 0] = row 1 of the body-axes matrix.
  auto r = ref(state, b, Vec3::Zero(), MagneticFieldGoalMode::Along, boresight);
  CHECK(close(body_axes(*r.first).row(1).transpose(), b_hat, 1e-14));
  r = ref(state, b, Vec3::Zero(), MagneticFieldGoalMode::Against, boresight);
  CHECK(close(body_axes(*r.first).row(1).transpose(), -b_hat, 1e-14));
}

// B(r, jd) = B0 + G r + K (jd - jd0) 86400: dB/dt along the arc is G v + K.
class LinearField final : public omni::environment::MagneticFieldModel {
public:
  Vec3 b0{1.0e-5, -2.0e-5, 2.5e-5};
  Eigen::Matrix3d g;
  Vec3 k{1e-12, -2e-12, 3e-12};
  double jd0 = kJd;
  LinearField() {
    g << 1.1e-12, -0.4e-12, 0.2e-12, 0.3e-12, -0.9e-12, 0.5e-12, -0.6e-12,
        0.7e-12, 0.8e-12;
  }
  Vec3 field_inertial_tesla(const Vec3 &position,
                            double jd) const override {
    return b0 + g * position + k * ((jd - jd0) * 86400.0);
  }
};

void test_field_model_rate() {
  auto model = std::make_shared<LinearField>();
  const Eigen::VectorXd state =
      make_state(Vec3(6.9e6, 1.2e6, -0.4e6), Vec3(-1.1e3, 6.8e3, 3.1e3));
  const Vec3 r = state.segment<3>(7);
  const Vec3 v = state.segment<3>(10);
  const Vec3 b_expected = model->b0 + model->g * r;
  // Central difference over +-1 s: exact for a linear field, except that the
  // time step is the rounded Julian-date difference (about 2e-5 relative).
  const double dt_s = ((kJd + 1.0 / 86400.0) - (kJd - 1.0 / 86400.0)) * 86400.0;
  const Vec3 b_dot_expected = model->g * v + model->k * (dt_s / 2.0);
  CHECK(std::abs(dt_s / 2.0 - 1.0) < 1e-4);

  const auto [b, b_dot] = goals::field_and_rate(*model, r, v, kJd, kMu);
  CHECK(close(b, b_expected, 1e-20));
  CHECK(close(b_dot, b_dot_expected, 1e-19));

  goals::GoalRuntime rt;
  rt.mu = kMu;
  rt.magnetic = model;
  const std::vector<std::pair<std::shared_ptr<goals::Goal>, MagneticFieldGoalMode>>
      cases = {{std::make_shared<goals::BFieldGoal>(), MagneticFieldGoalMode::Along},
               {std::make_shared<goals::AntiBFieldGoal>(),
                MagneticFieldGoalMode::Against},
               {std::make_shared<goals::PerpBFieldGoal>(),
                MagneticFieldGoalMode::Perpendicular}};
  for (const auto &[goal, mode] : cases) {
    // The default leaves roll free.
    const auto got = goal->reference(state, kJd, rt);
    const auto want =
        ref(state, b_expected, b_dot_expected, mode, kBoresightZ, false);
    CHECK(std::abs(std::abs(got.first->dot(*want.first)) - 1.0) < 1e-14);
    CHECK(close(*got.second, *want.second, 1e-15));
  }
  {
    const goals::PerpBFieldGoal fixed(std::nullopt, true);
    CHECK(fixed.constrain_roll());
    CHECK(!goals::PerpBFieldGoal().constrain_roll());
    const auto got = fixed.reference(state, kJd, rt);
    const auto want = ref(state, b_expected, b_dot_expected,
                          MagneticFieldGoalMode::Perpendicular);
    CHECK(std::abs(std::abs(got.first->dot(*want.first)) - 1.0) < 1e-14);
    CHECK(close(*got.second, *want.second, 1e-15));
  }
  // The default boresight is +Z.
  CHECK(close(goals::BFieldGoal().boresight(), kBoresightZ, 0.0));
  CHECK(close(goals::BFieldGoal(Vec3(0.0, 2.0, 0.0)).boresight(),
              Vec3(0.0, 1.0, 0.0), 0.0));
}

void test_state_machine_compilation() {
  using namespace omni::hardware;
  auto b_goal = std::make_shared<goals::BFieldGoal>();
  auto anti = std::make_shared<goals::AntiBFieldGoal>(Vec3(0.0, 1.0, 0.0));
  auto perp = std::make_shared<goals::PerpBFieldGoal>();
  GoalTable gt;
  CHECK(gt.register_goal(b_goal) == 1);
  CHECK(gt.register_goal(anti) == 2);
  CHECK(gt.register_goal(perp) == 3);
  CHECK(gt.kinds[1] == GOAL_BFIELD && gt.names[1] == "BFieldGoal");
  CHECK(gt.kinds[2] == GOAL_ANTI_BFIELD && gt.names[2] == "AntiBFieldGoal");
  CHECK(gt.kinds[3] == GOAL_PERP_BFIELD && gt.names[3] == "PerpBFieldGoal");

  GoalTable table;
  controllers::ControllerTable ct;
  ADCSMode point("point", b_goal);
  ADCSStateMachine sm("point", {point}, {{10.0, anti}});
  const ADCSSMRuntime rt = prepare_adcs_sm(&sm, &table, &ct);
  CHECK(rt.goal_kinds[static_cast<std::size_t>(rt.mode_default_goal[0])] ==
        GOAL_BFIELD);
  auto work = init_adcs_work(rt);
  const auto [mode, goal] = step_adcs_sm(10.0, rt, work, -1, -1);
  CHECK(mode == 0);
  CHECK(rt.goal_kinds[static_cast<std::size_t>(goal)] == GOAL_ANTI_BFIELD);

  goals::GoalRuntime grt;
  grt.magnetic = std::make_shared<LinearField>();
  const Eigen::VectorXd state = equatorial_state();
  const auto [q, w] = evaluate_goal(goal, rt, state, kJd, grt);
  const Vec3 b = grt.magnetic->field_inertial_tesla(state.segment<3>(7), kJd);
  CHECK(close(body_axes(q).row(1).transpose(), -b.normalized(), 1e-14));
  CHECK(w.allFinite());
}

} // namespace

int main() {
  try {
    test_pointing_directions();
    test_degenerate_cases();
    test_reference_rates();
    test_custom_boresight();
    test_roll_free();
    test_field_model_rate();
    test_state_machine_compilation();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  std::cout << "bfield goal tests passed\n";
  return 0;
}
