#pragma once
#include "_coupled_dynamics.hpp"
#include <functional>
#include <vector>
#include <functional>
namespace omni::propagation {
/// Cooperative Ctrl-C flag checked by native integration loops.
void set_interrupted(bool value);
/// Whether the cooperative Ctrl-C flag is set.
bool interrupted();
/// Coupled integration output containing elapsed times (s) and state vectors.
struct Trajectory {
  std::vector<double> times;
  std::vector<Vector> states;
};
/// Observer of an accepted step: elapsed time (s), state, whether the row is
/// recorded, and the whole number of dt steps completed (-1 when the step ends
/// between stops or on a tf that is not one). Returns true if it changed the
/// runtime.
using Observer = std::function<bool(double, const Vector &, bool, long long)>;
using SignalCheck = std::function<void()>;
using Progress = std::function<void(std::size_t)>;
/// Integrate coupled 6-DOF dynamics with fixed-step RK4.
Trajectory integrate_rk4(Vector, double, double, double, const Runtime &,
                         const Progress &, std::size_t, const Observer & = {},
                         const SignalCheck & = {});
/// Integrate coupled 6-DOF dynamics with adaptive DOP853.
/// An optional stop_every lets the observer update the plant between
/// recorded rows. It must divide record_every. Zero uses the recording grid.
Trajectory integrate_dop853(Vector, double, double, double, const Runtime &,
                            double, Vector, double, double, const Progress &,
                            std::size_t, const Observer & = {},
                            const SignalCheck & = {}, std::size_t stop_every = 0);
} // namespace omni::propagation
