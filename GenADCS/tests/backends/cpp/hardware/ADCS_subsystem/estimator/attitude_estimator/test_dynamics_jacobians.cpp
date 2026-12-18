// Analytic dynamics Jacobians of the attitude filters (issue #882, S4, S6,
// S8) against Richardson-extrapolated central differences.
//
// S4: the process model's d(wdot)/d(dtheta) in the left error
// q_true = Exp(dtheta) q for every modelled torque (magnetorquer, residual
// dipole, gravity gradient, drag, SRP in and out of eclipse, mixed with
// wheels and thruster), with d(wdot)/dw. S6: AugmentedProcess parameter
// columns (biases, inertia with and without gravity gradient, dipole,
// external torque). S8: the standalone augmented prediction.
//
// The reference differences the native acceleration with steps h, h/2, h/4
// and removes the h^2 and h^4 error terms (h = 1e-2 rad for attitude, 1e-3
// of the entry, at least 1e-4, for rates and parameters): about 11 correct
// digits here. Tolerance: 1e-9 of the largest entry of each block. Random
// attitudes keep every drag and SRP panel 0.05 from grazing incidence; the
// switch itself is checked separately.
#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_mekf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_process.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/process_model.hpp"
#include "helpers/math/rotations/attitude_math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace omni::hardware::estimator;
using V3 = Eigen::Vector3d;
using V4 = Eigen::Vector4d;
using Layout = std::array<Eigen::Index, 8>;

namespace {
constexpr double kTolerance = 1e-9;
constexpr double kMu = 3.986004418e14;

// Richardson-extrapolated central difference of f along one direction.
Eigen::VectorXd richardson(const std::function<Eigen::VectorXd(double)> &f, double h) {
  auto central = [&](double step) { return ((f(step) - f(-step)) / (2.0 * step)).eval(); };
  const Eigen::VectorXd d1 = central(h), d2 = central(h / 2), d3 = central(h / 4);
  const Eigen::VectorXd r1 = (4.0 * d2 - d1) / 3.0;
  const Eigen::VectorXd r2 = (4.0 * d3 - d2) / 3.0;
  return (16.0 * r2 - r1) / 15.0;
}

V4 left(const V4 &q, const V3 &e) {
  return omni::math::vec(omni::math::expmap(e) * omni::math::quat(q));
}

using Rate = std::function<V3(const V4 &, const V3 &, const Eigen::VectorXd &)>;

// Numerical [d/d dtheta, d/d w, d/d state] of rate at (q, w, state).
Eigen::MatrixXd numerical(const Rate &rate, const V4 &q, const V3 &w,
                          const Eigen::VectorXd &state) {
  Eigen::MatrixXd result(3, 6 + state.size());
  for (int j = 0; j < 3; ++j) {
    result.col(j) = richardson(
        [&](double s) -> Eigen::VectorXd { return rate(left(q, s * V3::Unit(j)), w, state); },
        1e-2);
    result.col(3 + j) =
        richardson([&](double s) -> Eigen::VectorXd { return rate(q, w + s * V3::Unit(j), state); },
                   1e-3 * std::max(1.0, std::abs(w[j])));
  }
  for (Eigen::Index j = 0; j < state.size(); ++j) {
    result.col(6 + j) = richardson(
        [&](double s) -> Eigen::VectorXd {
          Eigen::VectorXd x = state;
          x[j] += s;
          return rate(q, w, x);
        },
        1e-3 * std::max(0.1, std::abs(state[j])));
  }
  return result;
}

double relative_error(const Eigen::MatrixXd &actual, const Eigen::MatrixXd &expected) {
  const double scale = expected.cwiseAbs().maxCoeff();
  const double error = (actual - expected).cwiseAbs().maxCoeff();
  return scale > 0.0 ? error / scale : error;
}

// Each column block on its own scale: attitude, rate, then the state blocks.
void check_blocks(const Eigen::MatrixXd &actual, const Eigen::MatrixXd &expected,
                  const Layout &meta) {
  std::vector<std::pair<Eigen::Index, Eigen::Index>> blocks = {{0, 3}, {3, 3}};
  if (meta[0] > 0)
    blocks.push_back({6, meta[0]});
  if (meta[1])
    blocks.push_back({6 + meta[2], 6});
  if (meta[3])
    blocks.push_back({6 + meta[4], 3});
  if (meta[5])
    blocks.push_back({6 + meta[6], 3});
  for (const auto &[first, width] : blocks) {
    CHECK(relative_error(actual.middleCols(first, width), expected.middleCols(first, width)) <
          kTolerance);
  }
}

Layout layout(Eigen::Index n_bias, bool inertia, bool dipole, bool torque) {
  Layout meta{n_bias, 0, 0, 0, 0, 0, 0, 0};
  Eigen::Index index = n_bias;
  const std::array<std::pair<int, Eigen::Index>, 3> blocks = {
      std::pair<int, Eigen::Index>{1, 6}, {3, 3}, {5, 3}};
  const std::array<bool, 3> on = {inertia, dipole, torque};
  for (int k = 0; k < 3; ++k) {
    if (on[k]) {
      meta[blocks[k].first] = 1;
      meta[blocks[k].first + 1] = index;
      index += blocks[k].second;
    }
  }
  meta[7] = index;
  return meta;
}

struct Random {
  std::mt19937 engine;
  explicit Random(unsigned seed) : engine(seed) {}
  double normal() { return std::normal_distribution<double>()(engine); }
  double uniform(double a, double b) {
    return std::uniform_real_distribution<double>(a, b)(engine);
  }
  V3 vector() { return V3(normal(), normal(), normal()); }
  V3 unit() { return vector().normalized(); }
  V4 quaternion() { return V4(normal(), normal(), normal(), normal()).normalized(); }
};

struct Case {
  unsigned flags = 0;
  Eigen::Matrix3d inertia;
  Eigen::MatrixXd wheel_axes = Eigen::MatrixXd(0, 3), mtq_axes = Eigen::MatrixXd(0, 3);
  Eigen::VectorXd wheel_inertias = Eigen::VectorXd(0);
  Eigen::MatrixXd normals, arms, optical;
  Eigen::VectorXd areas, drag;
  V3 dipole;
  ProcessInputs inputs;
  Layout meta{};
  V4 q;
  V3 w;
  Eigen::VectorXd state = Eigen::VectorXd(0);

  ProcessModel model() const {
    return ProcessModel(flags, inertia, wheel_axes, wheel_inertias, mtq_axes,
                        Eigen::VectorXd::Zero(wheel_axes.rows() + mtq_axes.rows()), normals, arms,
                        areas, drag, optical, dipole, kMu);
  }
  // (rate, [d/d dtheta, d/d w, d/d state]) of the process at the step start.
  V3 rate(const V4 &x, const V3 &v, const Eigen::VectorXd &s) const {
    AugmentedProcess process(model(), inputs, meta);
    return process.acceleration(x, v, s);
  }
  Eigen::MatrixXd analytic() const {
    AugmentedProcess process(model(), inputs, meta);
    Eigen::MatrixXd result(3, 6 + state.size());
    result.rightCols(state.size()) = process.parameter_jacobian(q, w, state);
    result.leftCols<6>() =
        error_jacobians(q, w, process.model(), process.inputs()).first.bottomRows<3>();
    return result;
  }
  bool grazing(const V4 &x) const {
    const Eigen::Matrix3d rot = omni::math::quat(x).normalized().toRotationMatrix();
    std::vector<V3> directions;
    if (flags & kDrag)
      directions.push_back(rot * inputs.start.segment<3>(3).normalized());
    if (flags & kSrp)
      directions.push_back(
          rot * (V3(inputs.end.segment<3>(9)) - V3(inputs.start.segment<3>(0))).normalized());
    for (const V3 &d : directions)
      if ((normals * d).cwiseAbs().minCoeff() < 0.05)
        return true;
    return false;
  }
};

// Disturbance flags, magnetorquers, wheels, illumination.
struct Disturbance {
  std::string name;
  unsigned flags;
  bool magnetorquers, wheels;
  double illumination;
};
const std::vector<Disturbance> kDisturbances = {
    {"magnetorquer", 0, true, false, 1.0},
    {"residual_dipole", kResidualDipole, false, false, 1.0},
    {"gravity_gradient", kGravityGradient, false, false, 1.0},
    {"drag", kDrag, false, false, 1.0},
    {"srp", kSrp, false, false, 1.0},
    {"srp_eclipse", kSrp, false, false, 0.35},
    {"wheels", 0, false, true, 1.0},
    {"thruster", kThruster, false, false, 1.0},
    {"mixed", kGravityGradient | kResidualDipole | kDrag | kSrp | kThruster, true, true, 1.0},
};

Case make_case(const Disturbance &d, unsigned seed, Layout meta = Layout{}) {
  Random rng(seed);
  Case c;
  c.flags = d.flags;
  c.inertia =
      Eigen::Vector3d(rng.uniform(0.05, 0.2), rng.uniform(0.05, 0.2), rng.uniform(0.05, 0.2))
          .asDiagonal();
  c.inertia(0, 1) = c.inertia(1, 0) = rng.uniform(-0.005, 0.005);
  c.inertia(0, 2) = c.inertia(2, 0) = rng.uniform(-0.005, 0.005);
  c.inertia(1, 2) = c.inertia(2, 1) = rng.uniform(-0.005, 0.005);
  const int n_w = d.wheels ? 3 : 0;
  c.wheel_axes.resize(n_w, 3);
  c.wheel_inertias.resize(n_w);
  for (int i = 0; i < n_w; ++i) {
    c.wheel_axes.row(i) = rng.unit().transpose();
    c.wheel_inertias[i] = rng.uniform(1e-5, 1e-4);
  }
  if (d.magnetorquers)
    c.mtq_axes = Eigen::Matrix3d::Identity();
  const int panels = 6;
  c.normals.resize(panels, 3);
  c.arms.resize(panels, 3);
  c.optical.resize(panels, 3);
  c.areas.resize(panels);
  c.drag.resize(panels);
  for (int i = 0; i < panels; ++i) {
    c.normals.row(i) = rng.unit().transpose();
    c.arms.row(i) = 0.1 * rng.vector().transpose();
    c.areas[i] = rng.uniform(0.01, 0.1);
    c.drag[i] = rng.uniform(1.8, 2.6);
    const V3 o(rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0, 1));
    c.optical.row(i) = (o / o.sum()).transpose();
  }
  c.dipole = 0.02 * rng.vector();
  ProcessInputs &u = c.inputs;
  u.commands.resize(n_w + c.mtq_axes.rows());
  for (int i = 0; i < n_w; ++i)
    u.commands[i] = 1e-4 * rng.normal();
  for (Eigen::Index i = 0; i < c.mtq_axes.rows(); ++i)
    u.commands[n_w + i] = 0.2 * rng.normal();
  u.momentum.resize(n_w);
  for (int i = 0; i < n_w; ++i)
    u.momentum[i] = 1e-2 * rng.normal();
  const V3 position = 7.0e6 * rng.unit();
  u.start.segment<3>(0) = position;
  u.end.segment<3>(0) = position + 7.5e3 * rng.unit();
  u.start.segment<3>(3) = u.end.segment<3>(3) = 7.6e3 * rng.unit();
  u.start.segment<3>(6) = 3e-5 * rng.vector();
  u.end.segment<3>(6) = u.start.segment<3>(6) + 1e-7 * rng.vector();
  u.end.segment<3>(9) = 1.496e11 * rng.unit();
  u.end[12] = 1e-11;
  u.end[13] = d.illumination;
  u.end.segment<3>(14) = 1e-5 * rng.vector();
  c.meta = meta;
  c.state = 0.01 * Eigen::VectorXd::NullaryExpr(meta[7], [&]() { return rng.normal(); });
  if (meta[1]) {
    const Eigen::Matrix3d j = c.inertia * rng.uniform(0.9, 1.1);
    c.state.segment<6>(meta[2]) << j(0, 0), j(1, 1), j(2, 2), j(0, 1), j(0, 2), j(1, 2);
  }
  if (meta[5])
    c.state.segment<3>(meta[6]) = 1e-5 * rng.vector();
  c.w = 0.01 * rng.vector();
  do {
    c.q = rng.quaternion();
  } while (c.grazing(c.q));
  return c;
}

Eigen::MatrixXd reference(const Case &c) {
  return numerical(
      [&](const V4 &x, const V3 &v, const Eigen::VectorXd &s) { return c.rate(x, v, s); }, c.q, c.w,
      c.state);
}

const Disturbance &disturbance(const std::string &name) {
  return *std::find_if(kDisturbances.begin(), kDisturbances.end(),
                       [&](const Disturbance &d) { return d.name == name; });
}

void torque_attitude_and_rate_blocks() {
  for (const Disturbance &d : kDisturbances) {
    for (unsigned seed = 0; seed < 8; ++seed) {
      const Case c = make_case(d, seed);
      const Eigen::MatrixXd analytic = c.analytic();
      if (d.name == "wheels" || d.name == "thruster")
        CHECK(analytic.leftCols<3>().cwiseAbs().maxCoeff() == 0.0);
      else
        CHECK(analytic.leftCols<3>().cwiseAbs().maxCoeff() > 0.0);
      check_blocks(analytic, reference(c), c.meta);
    }
  }
}

void parameter_columns() {
  struct Parameters {
    Layout meta;
    std::string disturbance;
  };
  const std::vector<Parameters> configs = {
      {layout(3, false, false, false), "mixed"},
      {layout(0, true, false, false), "wheels"},
      {layout(0, true, false, false), "gravity_gradient"},
      {layout(0, false, true, false), "magnetorquer"},
      {layout(0, false, false, true), "thruster"},
      {layout(2, true, true, true), "mixed"},
  };
  for (const Parameters &p : configs) {
    for (unsigned seed = 0; seed < 8; ++seed) {
      const Case c = make_case(disturbance(p.disturbance), seed, p.meta);
      const Eigen::MatrixXd analytic = c.analytic();
      if (p.meta[0] > 0)
        CHECK(analytic.middleCols(6, p.meta[0]).cwiseAbs().maxCoeff() == 0.0);
      check_blocks(analytic, reference(c), c.meta);
    }
  }
}

// One panel with normal +x at n . u = incidence and the identity attitude.
Case switching_case(bool drag, double incidence) {
  Case c = make_case(disturbance(drag ? "drag" : "srp"), 3);
  c.normals = Eigen::RowVector3d(1.0, 0.0, 0.0);
  c.arms = c.arms.topRows(1).eval();
  c.areas = c.areas.head(1).eval();
  c.drag = c.drag.head(1).eval();
  c.optical = c.optical.topRows(1).eval();
  c.q = V4(1.0, 0.0, 0.0, 0.0);
  const double side = std::sqrt(1.0 - incidence * incidence);
  const V3 direction(incidence, 0.6 * side, 0.8 * side);
  if (drag)
    c.inputs.start.segment<3>(3) = c.inputs.end.segment<3>(3) = 7.6e3 * direction;
  else
    c.inputs.end.segment<3>(9) = V3(c.inputs.start.segment<3>(0)) + 1.496e11 * direction;
  return c;
}

// At grazing incidence the panel is off; just on the other side the
// derivative has the panel's term with the cosine terms gone: drag
// -c u n^T, SRP -P A ((a + d) s n^T + (2 d / 3) n n^T). The torque is
// continuous. Away from the switch each side matches its smooth branch.
void panel_switching() {
  for (const bool drag : {true, false}) {
    const double eps = 1e-9;
    const Case surface = switching_case(drag, 0.0), off = switching_case(drag, -eps),
               on = switching_case(drag, eps);
    const V3 normal(1.0, 0.0, 0.0);
    const V3 arm = surface.arms.row(0).transpose();
    Eigen::Matrix3d d_force;
    V3 u;
    if (drag) {
      u = surface.inputs.start.segment<3>(3);
      d_force = -0.5 * surface.inputs.end[12] * surface.areas[0] * surface.drag[0] * u *
                normal.transpose();
    } else {
      const V3 delta =
          V3(surface.inputs.end.segment<3>(9)) - V3(surface.inputs.start.segment<3>(0));
      u = delta.normalized();
      const double ratio = 149597870700.0 / delta.norm();
      const double pressure = 1361.0 / 299792458.0 * ratio * ratio * surface.inputs.end[13];
      const double diffuse = surface.optical(0, 1), absorbed = surface.optical(0, 2);
      d_force = -pressure * surface.areas[0] *
                ((absorbed + diffuse) * u * normal.transpose() +
                 (2.0 / 3.0) * diffuse * normal * normal.transpose());
    }
    const Eigen::Matrix3d jump =
        -surface.inertia.inverse() * omni::math::skew(arm) * d_force * omni::math::skew(u);
    CHECK(jump.cwiseAbs().maxCoeff() > 0.0);
    const V3 rate_on = on.rate(on.q, on.w, on.state), rate_off = off.rate(off.q, off.w, off.state);
    CHECK((rate_on - rate_off).cwiseAbs().maxCoeff() < 1e-6 * rate_on.cwiseAbs().maxCoeff());
    const Eigen::Matrix3d at_surface = surface.analytic().leftCols<3>();
    const Eigen::Matrix3d off_side = off.analytic().leftCols<3>();
    const Eigen::Matrix3d on_side = on.analytic().leftCols<3>();
    CHECK((at_surface - off_side).cwiseAbs().maxCoeff() < 1e-6 * jump.cwiseAbs().maxCoeff());
    CHECK(relative_error(on_side - off_side, jump) < 1e-6);
    for (const double incidence : {-0.2, 0.2}) {
      const Case c = switching_case(drag, incidence);
      check_blocks(c.analytic(), reference(c), c.meta);
    }
  }
}

void standalone_augmented_jacobian() {
  struct Config {
    Layout meta;
    bool field;
  };
  const std::vector<Config> configs = {
      {layout(3, false, false, true), true}, {layout(0, true, false, false), true},
      {layout(0, false, true, false), true}, {layout(0, false, true, false), false},
      {layout(2, true, true, true), true},
  };
  for (const Config &config : configs) {
    for (unsigned seed = 0; seed < 8; ++seed) {
      Random rng(100 + seed);
      const Layout &meta = config.meta;
      Eigen::VectorXd state =
          0.01 * Eigen::VectorXd::NullaryExpr(meta[7], [&]() { return rng.normal(); });
      Eigen::Matrix3d nominal =
          Eigen::Vector3d(rng.uniform(0.05, 0.2), rng.uniform(0.05, 0.2), rng.uniform(0.05, 0.2))
              .asDiagonal();
      nominal(0, 1) = nominal(1, 0) = 0.004;
      if (meta[1]) {
        const Eigen::Matrix3d j = nominal * rng.uniform(0.9, 1.1);
        state.segment<6>(meta[2]) << j(0, 0), j(1, 1), j(2, 2), j(0, 1), j(0, 2), j(1, 2);
      }
      if (meta[5])
        state.segment<3>(meta[6]) = 1e-5 * rng.vector();
      const V4 q = rng.quaternion();
      const V3 w = 0.01 * rng.vector(), torque = 1e-5 * rng.vector(), h = 1e-2 * rng.vector();
      const V3 field = config.field ? V3(3e-5 * rng.vector())
                                    : V3::Constant(std::numeric_limits<double>::quiet_NaN());
      const Eigen::MatrixXd analytic =
          omega_dot_jacobian(q, w, state, meta, nominal, torque, h, field);
      const Eigen::MatrixXd expected = numerical(
          [&](const V4 &x, const V3 &v, const Eigen::VectorXd &s) {
            return omega_dot(x, v, s, meta, nominal, torque, h, field);
          },
          q, w, state);
      if (meta[0] > 0)
        CHECK(analytic.middleCols(6, meta[0]).cwiseAbs().maxCoeff() == 0.0);
      if (!config.field)
        CHECK(analytic.leftCols<3>().cwiseAbs().maxCoeff() == 0.0);
      check_blocks(analytic, expected, meta);
    }
  }
}
} // namespace

int main() {
  torque_attitude_and_rate_blocks();
  parameter_columns();
  panel_switching();
  standalone_augmented_jacobian();
  return 0;
}
