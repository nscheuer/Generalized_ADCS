// CoupledDOP853 treats reaction-wheel saturation as an event.
//
// A wheel at its momentum limit that is pushed further out is held, which
// makes the right-hand side discontinuous. Expected values do not come from
// GenADCS: closed-form solutions when the total angular momentum is zero (then
// w x H = 0 and the motion is piecewise linear in time) and conservation of
// inertial angular momentum. Conventions: J is the total inertia including the
// rotors, h is each wheel's momentum along its unit axis a, a command u puts
// +a u on the body and -u on the rotor, and H_b = J w + sum a h.
#include "propagation/coupled_propagators/integrate.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace omni::propagation;
using M3 = Eigen::Matrix3d;
using V3 = Eigen::Vector3d;

void check(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

Runtime wheel_runtime(const M3 &inertia, const Eigen::MatrixXd &axes,
                      double rotor, const Eigen::VectorXd &commands,
                      const Eigen::VectorXd &limits) {
  Runtime runtime;
  runtime.mu = 3.986004418e14;
  runtime.radius = 6378137.0;
  runtime.mass = 12.0;
  runtime.inertia = inertia;
  runtime.inverse_inertia = inertia.inverse();
  M3 bus = inertia;
  for (Eigen::Index i = 0; i < axes.rows(); ++i) {
    bus -= rotor * axes.row(i).transpose() * axes.row(i);
  }
  runtime.inverse_bus_inertia = bus.inverse();
  runtime.wheel_axes = axes;
  runtime.wheel_inertias = Eigen::VectorXd::Constant(axes.rows(), rotor);
  runtime.wheel_commands = commands;
  runtime.wheel_max_momentum = limits;
  return runtime;
}

Vector initial_state(const V3 &rate, Eigen::Index wheels) {
  Vector y = Vector::Zero(13 + wheels);
  y.segment<4>(0) = Eigen::Vector4d(0.9, 0.1, -0.3, 0.2).normalized();
  y.segment<3>(4) = rate;
  y[7] = 7.0e6;
  y[11] = 7500.0;
  return y;
}

Trajectory run(const Runtime &runtime, const Vector &y, double dt, double tf, double max_step) {
  return integrate_dop853(y, 2461000.5, dt, tf, runtime, 1e-9, Vector::Constant(y.size(), 1e-12),
                          max_step, 1e-6, {}, 1);
}

// Inertial-to-body DCM of a scalar-first quaternion q_body<-inertial.
M3 dcm(const Vector &y) {
  const Eigen::Vector4d q = y.segment<4>(0).normalized();
  const V3 v = q.tail<3>();
  M3 skew;
  skew << 0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0;
  return (q[0] * q[0] - v.dot(v)) * M3::Identity() + 2 * v * v.transpose() +
         2 * q[0] * skew;
}

// Zero-momentum gyrostat rates: [J, A^T; Jw A, I] [wdot; hdot] = [0; -u] for
// free wheels, hdot = 0 for held ones.
void zero_momentum_rates(const M3 &inertia, const Eigen::MatrixXd &axes,
                         double rotor, const Eigen::VectorXd &commands,
                         const std::vector<bool> &held, V3 &wdot,
                         Eigen::VectorXd &hdot) {
  std::vector<Eigen::Index> free;
  for (Eigen::Index k = 0; k < axes.rows(); ++k) {
    if (!held[static_cast<std::size_t>(k)]) free.push_back(k);
  }
  const auto size = static_cast<Eigen::Index>(3 + free.size());
  Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(size, size);
  Eigen::VectorXd rhs = Eigen::VectorXd::Zero(size);
  matrix.topLeftCorner<3, 3>() = inertia;
  for (std::size_t row = 0; row < free.size(); ++row) {
    const auto r = static_cast<Eigen::Index>(3 + row);
    matrix.block<3, 1>(0, r) = axes.row(free[row]).transpose();
    matrix.block<1, 3>(r, 0) = rotor * axes.row(free[row]);
    matrix(r, r) = 1.0;
    rhs[r] = -commands[free[row]];
  }
  const Eigen::VectorXd solution = matrix.fullPivLu().solve(rhs);
  wdot = solution.head<3>();
  hdot = Eigen::VectorXd::Zero(axes.rows());
  for (std::size_t row = 0; row < free.size(); ++row) {
    hdot[free[row]] = solution[static_cast<Eigen::Index>(3 + row)];
  }
}

struct Phase {
  double start;
  V3 w, wdot;
  Eigen::VectorXd h, hdot;
};

// Piecewise-linear solution from rest with h = 0: each phase ends when the
// next free wheel reaches its limit, which is then held.
std::vector<Phase> zero_momentum_phases(const M3 &inertia,
                                        const Eigen::MatrixXd &axes,
                                        double rotor,
                                        const Eigen::VectorXd &commands,
                                        const Eigen::VectorXd &limits,
                                        double tf) {
  const Eigen::Index n = axes.rows();
  std::vector<bool> held(static_cast<std::size_t>(n), false);
  std::vector<Phase> phases;
  Phase phase{0.0, V3::Zero(), V3::Zero(), Eigen::VectorXd::Zero(n),
              Eigen::VectorXd::Zero(n)};
  while (true) {
    zero_momentum_rates(inertia, axes, rotor, commands, held, phase.wdot,
                        phase.hdot);
    for (Eigen::Index k = 0; k < n; ++k) {
      if (held[static_cast<std::size_t>(k)]) {
        // The reference assumes no wheel is released again.
        std::vector<bool> trial = held;
        trial[static_cast<std::size_t>(k)] = false;
        V3 wdot;
        Eigen::VectorXd hdot;
        zero_momentum_rates(inertia, axes, rotor, commands, trial, wdot, hdot);
        check(hdot[k] * phase.h[k] > 0, "reference wheel released");
      }
    }
    double duration = 1e300;
    Eigen::Index next = -1;
    for (Eigen::Index k = 0; k < n; ++k) {
      if (!held[static_cast<std::size_t>(k)] && phase.hdot[k] != 0) {
        const double target = std::copysign(limits[k], phase.hdot[k]);
        const double tau = (target - phase.h[k]) / phase.hdot[k];
        if (tau < duration) {
          duration = tau;
          next = k;
        }
      }
    }
    phases.push_back(phase);
    if (next < 0 || phase.start + duration >= tf) {
      return phases;
    }
    phase.start += duration;
    phase.w += phase.wdot * duration;
    phase.h += phase.hdot * duration;
    phase.h[next] = std::copysign(limits[next], phase.hdot[next]);
    held[static_cast<std::size_t>(next)] = true;
  }
}

// Body at rest, one wheel on the z principal axis, constant command: w_z =
// u t / (J_zz - Jw) and h = -u t J_zz / (J_zz - Jw) until h reaches -limit
// at the crossing time, on a sample time (5.0) or between two (5.25); then
// the wheel is held and w_z = limit / J_zz.
void single_axis_saturation(double crossing, double dt) {
  const M3 inertia = V3(0.0333, 0.0333, 0.00667).asDiagonal();
  const double rotor = 5e-6, command = 2e-4, bus = inertia(2, 2) - rotor;
  const double limit = command * crossing * inertia(2, 2) / bus;
  Eigen::MatrixXd axes(1, 3);
  axes << 0, 0, 1;
  const Runtime runtime =
      wheel_runtime(inertia, axes, rotor, Eigen::VectorXd::Constant(1, command),
                    Eigen::VectorXd::Constant(1, limit));
  // Leave steps uncapped so one accepted interval can span many output rows.
  const auto out =
      run(runtime, initial_state(V3::Zero(), 1), dt, 20.0, std::numeric_limits<double>::infinity());
  check(out.times.size() == static_cast<std::size_t>(20.0 / dt) + 1,
        "single axis: missing dense output");
  check(std::abs(out.times.back() - 20.0) < 1e-12, "single axis: tf");
  for (std::size_t i = 0; i < out.times.size(); ++i) {
    const double t = out.times[i];
    const Vector &y = out.states[i];
    check(y[4] == 0 && y[5] == 0, "single axis: off-axis rate");
    // Integrate the linear spin-up and subsequent coast analytically.
    const double spin = std::min(t, crossing);
    const double angle = command / bus * spin * (t - 0.5 * spin);
    const double cosine = y.head<4>().dot(out.states.front().head<4>());
    check(std::abs(cosine - std::cos(0.5 * angle)) < 1e-7, "single axis: dense attitude");
    if (t < crossing) {
      check(std::abs(y[6] - command * t / bus) <= 1e-12 * command * t / bus,
            "single axis: rate before saturation");
      check(std::abs(y[13] + command * t * inertia(2, 2) / bus) <=
                1e-12 * limit,
            "single axis: momentum before saturation");
    } else {
      check(std::abs(y[6] - limit / inertia(2, 2)) <=
                1e-12 * limit / inertia(2, 2),
            "single axis: rate after saturation");
      check(y[13] == -limit, "single axis: wheel not held at its limit");
    }
  }
}

void skewed_wheels_from_rest(double dt) {
  M3 inertia;
  inertia << 0.13, 0.01, -0.005, 0.01, 0.10, 0.003, -0.005, 0.003, 0.12;
  Eigen::MatrixXd axes(3, 3);
  axes << 1, 0, 0, 0, 0.6, 0.8, 0, 0, 1;
  const Eigen::VectorXd commands = Eigen::Vector3d(-4e-4, 3e-4, 2e-4);
  const Eigen::VectorXd limits = Eigen::Vector3d(0.006, 0.004, 0.01);
  const double tf = 60.0;
  const auto phases =
      zero_momentum_phases(inertia, axes, 1e-3, commands, limits, tf);
  check(phases.size() == 4, "skewed wheels: every wheel saturates once");
  const Runtime runtime = wheel_runtime(inertia, axes, 1e-3, commands, limits);
  const auto out =
      run(runtime, initial_state(V3::Zero(), 3), dt, tf, std::numeric_limits<double>::infinity());
  check(std::abs(out.times.back() - tf) < 1e-12, "skewed wheels: tf");
  double worst_w = 0, worst_h = 0;
  for (std::size_t i = 0; i < out.times.size(); ++i) {
    const double t = out.times[i];
    std::size_t p = 0;
    while (p + 1 < phases.size() && phases[p + 1].start <= t) ++p;
    const double since = t - phases[p].start;
    const V3 w = phases[p].w + phases[p].wdot * since;
    const Eigen::VectorXd h = phases[p].h + phases[p].hdot * since;
    worst_w = std::max(
        worst_w, (out.states[i].segment<3>(4) - w).cwiseAbs().maxCoeff());
    worst_h =
        std::max(worst_h, (out.states[i].tail(3) - h).cwiseAbs().maxCoeff());
    check((out.states[i].tail(3).cwiseAbs() - limits).maxCoeff() <= 0,
          "skewed wheels: momentum above its limit");
  }
  std::printf("skewed wheels dt=%g: max |w - ref| %.2e, max |h - ref| %.2e\n",
              dt, worst_w, worst_h);
  check(worst_w <= 1e-12 && worst_h <= 1e-12, "skewed wheels: reference");
  check(out.states.back().tail(3).cwiseAbs() == limits,
        "skewed wheels: wheels not held at their limits");
}

// A tumbling body with a tilted wheel driven into its limit: no external
// torque acts, so the inertial angular momentum C(q)^T H_b stays constant.
void tumbling_body_conserves_momentum(double dt) {
  M3 inertia;
  inertia << 0.13, 0.01, -0.005, 0.01, 0.10, 0.003, -0.005, 0.003, 0.12;
  Eigen::MatrixXd axes(1, 3);
  axes << 0.6, 0, 0.8;
  const Runtime runtime =
      wheel_runtime(inertia, axes, 1e-3, Eigen::VectorXd::Constant(1, -1e-3),
                    Eigen::VectorXd::Constant(1, 0.01));
  // Preserve the original accuracy budget. Output rows no longer cap step size.
  const auto out = run(runtime, initial_state(V3(0.3, -0.4, 0.5), 1), dt, 40.0, dt);
  check(std::abs(out.times.back() - 40.0) < 1e-12, "tumbling: tf");
  const auto momentum = [&](const Vector &y) {
    return V3(dcm(y).transpose() *
              (inertia * y.segment<3>(4) + axes.row(0).transpose() * y[13]));
  };
  const V3 initial = momentum(out.states.front());
  double drift = 0;
  for (const auto &y : out.states) {
    drift = std::max(drift, (momentum(y) - initial).norm());
    check(std::abs(y[13]) <= 0.01, "tumbling: momentum above its limit");
  }
  std::printf("tumbling dt=%g: |dH|/|H| %.2e\n", dt, drift / initial.norm());
  check(drift <= 1e-10 * initial.norm(), "tumbling: momentum not conserved");
  check(std::abs(out.states.back()[13]) == 0.01,
        "tumbling: wheel not held at its limit");
}
} // namespace

int main() {
  for (const double dt : {0.5, 1.0}) {
    single_axis_saturation(5.0, dt);
    single_axis_saturation(5.25, dt);
    skewed_wheels_from_rest(dt);
    tumbling_body_conserves_momentum(dt);
  }
  return 0;
}
