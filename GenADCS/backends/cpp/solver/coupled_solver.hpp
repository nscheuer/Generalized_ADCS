#pragma once

#include <stdexcept>
#include <utility>

namespace omni::solver {

namespace detail {
void validate_coupled_solver_options(double final_time, int chunk_steps);
}

/// Native solver that owns a coupled orbit-attitude propagator.
template <typename Propagator> struct CoupledSolver {
  Propagator propagator;
  double tf;
  bool progress;
  int progress_chunk_steps;

  /// Construct and validate a CoupledSolver.
  CoupledSolver(Propagator propagator_value, double final_time,
                bool show_progress = true, int chunk_steps = 500)
      : propagator(std::move(propagator_value)), tf(final_time),
        progress(show_progress), progress_chunk_steps(chunk_steps) {
    detail::validate_coupled_solver_options(tf, progress_chunk_steps);
  }

  /// Return the propagator time step in seconds.
  auto dt() const -> decltype(propagator.dt()) { return propagator.dt(); }

  /// Advance the coupled orbit and attitude by one propagator step.
  template <typename State, typename Satellite, typename Environment,
            typename Dynamics>
  decltype(auto) step(State &&state, Satellite &&satellite,
                      Environment &&environment, Dynamics &&dynamics) const {
    return propagator.step(std::forward<State>(state),
                           std::forward<Satellite>(satellite),
                           std::forward<Environment>(environment),
                           std::forward<Dynamics>(dynamics));
  }
};

} // namespace omni::solver
