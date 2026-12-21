#pragma once
#include "_coupled_dynamics.hpp"
#include <cstddef>
#include <functional>
#include <optional>
#include <vector>
namespace omni::propagation {
/// Cooperative Ctrl-C flag checked by native integration loops.
void set_interrupted(bool value);
/// Whether the cooperative Ctrl-C flag is set.
bool interrupted();
/// Most DOP853 trial steps (accepted and rejected) one run may take. It matches
/// the Python and Rust backends.
inline constexpr std::size_t kMaxDop853Trials = 2147483647;
/// Throw std::invalid_argument unless every state component is finite and the
/// position (components 7..9) is at least `radius` from the body centre.
/// `elapsed_s` is only reported in the message.
void check_integration_state(const Vector &y, double radius, double elapsed_s);
/// Coupled integration output containing elapsed times (s) and state vectors.
struct Trajectory {
  std::vector<double> times;
  std::vector<Vector> states;
};
/// Observer of a step or interpolated output: elapsed time (s), state, whether the row is
/// recorded, and the whole number of dt steps completed (-1 when the step ends
/// between stops or on a tf that is not one). Returns true if it changed the
/// runtime.
using Observer = std::function<bool(double elapsed_s, const Vector &state, bool recorded,
                                    long long completed_steps)>;
using SignalCheck = std::function<void()>;
using Progress = std::function<void(std::size_t steps_advanced)>;
/// Integrate coupled 6-DOF dynamics with fixed-step RK4.
/// Start at UTC Julian date jd with state y. Step by dt seconds until tf seconds.
Trajectory integrate_rk4(Vector y, double jd, double dt, double tf,
                         const Runtime &p, const Progress &progress,
                         std::size_t record_every, const Observer &observe = {},
                         const SignalCheck &check_signal = {});
/// Integrate coupled 6-DOF dynamics with adaptive DOP853.
/// Start at UTC Julian date jd with state y. Times and step limits are in seconds.
/// stop_every sets the clock for physical events, independently of output.
/// Zero means no scheduled events. If omitted, a user-supplied observer
/// may change the plant on each recorded row, as in earlier versions.
/// Interpolated rows get step -1 and must not change the plant.
Trajectory integrate_dop853(Vector y, double jd, double dt, double tf,
                            const Runtime &p, double rtol, Vector atol,
                            double max_step, double min_step,
                            const Progress &progress, std::size_t record_every,
                            const Observer &observe = {},
                            const SignalCheck &check_signal = {},
                            std::optional<std::size_t> stop_every = std::nullopt);
} // namespace omni::propagation
