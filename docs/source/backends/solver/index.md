# Solver

The `solver` domain provides the top-level simulation solver composition and wrappers around orbital, attitude, and coupled propagators.

A simulation can be configured in one of two mutually exclusive modes:

1. **Split mode**: separate `OrbitalSolver` and `AttitudeSolver` instances with matching time steps $\Delta t_{\text{orb}} = \Delta t_{\text{att}}$ and a finite nonnegative final time $t_f \ge 0$.
2. **Coupled mode**: a single `CoupledSolver` that jointly integrates orbital and attitude dynamics.

```{image} /_static/diagrams/solvers_propagators-light.svg
:class: only-light
:alt: Solver holds either a CoupledSolver with a coupled RK4 or DOP853 propagator, or an OrbitalSolver and an AttitudeSolver with their propagators.
```

```{image} /_static/diagrams/solvers_propagators-dark.svg
:class: only-dark
:alt: Solver holds either a CoupledSolver with a coupled RK4 or DOP853 propagator, or an OrbitalSolver and an AttitudeSolver with their propagators.
```

For a walkthrough with a runnable comparison, see {doc}`/learning_genadcs/solvers_and_propagators`.

## Solver methods available from Python

`GenADCS` exports the Python configuration classes. Passing `backend="Rust"`
or `backend="C"` to `simulate()` selects the simulation implementation.
If you import the wrappers directly from `GenADCS.backends.python.solver`,
`GenADCS.backends.cpp.solver` or `GenADCS.backends.rust.solver`, these are the
methods and properties available on the wrappers themselves.

| Wrapper member | Python | C++ | Rust |
|---|---|---|---|
| `CoupledSolver.step` | Yes | Yes | Yes |
| `OrbitalSolver.step` and `OrbitalSolver.integrate` | No | Yes | No |
| `Solver.mode` | No | No | Yes |

On all three backends, `solver.coupled is None` identifies a split
`Solver`. For an orbital step, use the [orbital propagator](../propagation/orbital_propagators.md)
held in `orbital_solver.propagator`. The `AttitudeSolver` wrapper has no
`step` or `integrate` method. See the [attitude propagators](../propagation/attitude_propagators.md)
for standalone support.

## Timing and recorded samples

Schedules use elapsed seconds from the start of the run. If a command falls
between two ticks, it takes effect on the next tick of its state machine.
For example, with a 0.1 s step and a state machine running every step, a
command at 0.3 s fires on step 3. A command at 0.3001 s waits until step 4.

The solvers use integer step numbers to schedule measurements and output.
They allow a relative difference of four times binary64 machine epsilon
when checking whether an elapsed time is on the grid. This keeps a decimal
endpoint such as 0.6 s on the sixth 0.1 s step. A run ending at
0.5999999999999 s still integrates the partial step, but it does not
produce a sixth sensor tick. With `ResultsFormat(N=3)`, the first run
records rows at 0, 0.3 and 0.6 s and the shorter run records only 0 and 0.3 s.
`simulate()` and `simulate_constellation()` warn once, on every backend,
when `tf` is not on that recording grid, a whole step that is a multiple of
`ResultsFormat.N`, because the state at `tf` is then not in the result.

```{toctree}
:maxdepth: 1

solver
attitude_solver
orbital_solver
coupled_solver
```
