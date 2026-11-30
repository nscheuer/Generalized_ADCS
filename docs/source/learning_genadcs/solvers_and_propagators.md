# Solvers and propagators

A **propagator** advances the state by one step. A **solver** holds the
propagator, the end time and the progress-bar settings. You choose between two
paths:

- **Coupled**: orbit and attitude are integrated together in one state vector.
  Use this when they affect each other, for example through drag torque or
  gravity gradient.
- **Split**: a Keplerian orbit and the attitude are stepped side by side.
  Faster, and enough when the orbit is two-body.

```{image} /_static/diagrams/solvers_propagators-light.svg
:class: only-light
:alt: Solver holds either a CoupledSolver with a CoupledRK4 or CoupledDOP853 propagator, or an OrbitalSolver and an AttitudeSolver. The orbital solver uses Keplerian (SGP4 is not implemented); the attitude solver uses RK4 or Reference (adaptive RK45 is not implemented).
```

```{image} /_static/diagrams/solvers_propagators-dark.svg
:class: only-dark
:alt: Solver holds either a CoupledSolver with a CoupledRK4 or CoupledDOP853 propagator, or an OrbitalSolver and an AttitudeSolver. The orbital solver uses Keplerian (SGP4 is not implemented); the attitude solver uses RK4 or Reference (adaptive RK45 is not implemented).
```

| Propagator | Path | Use it for |
|---|---|---|
| `CoupledRK4Propagator(dt)` | coupled | the default: fixed step, predictable cost |
| `CoupledDOP853Propagator(dt, rtol, atol)` | coupled | high accuracy; adaptive steps that still stop on every ADCS tick |
| `KeplerianOrbitalPropagator(dt)` | split, orbit | two-body orbits, exact and fast |
| `RK4AttitudePropagator(dt)` | split, attitude | attitude dynamics on a Keplerian orbit |
| `ReferenceAttitudePropagator(dt, mode)` | split, attitude | a prescribed attitude: `"nadir"`, `"along-track"` or `"sun"` |

`SGP4OrbitalPropagator` and `AdaptiveRK45AttitudePropagator` exist but raise
`NotImplementedError` in 0.3.0.

## Example: three ways to run the same spacecraft

```{literalinclude} ../../../GenADCS/examples/learning_genadcs/solvers.py
:language: python
:start-at: "solvers = {"
:end-before: "print(f\"backend"
```

On a torque-free, two-body problem all three agree:

```console
$ python GenADCS/examples/learning_genadcs/solvers.py Rust
backend: Rust  (Python times include Numba compilation on the first run)
  coupled RK4            11,355 samples    0.02 s
  coupled DOP853         11,355 samples    0.02 s
  split Keplerian + RK4  11,355 samples    0.01 s
  coupled RK4            final attitude differs from coupled RK4 by 0.0e+00
  coupled DOP853         final attitude differs from coupled RK4 by 1.6e-09
  split Keplerian + RK4  final attitude differs from coupled RK4 by 0.0e+00
```

## Rules the solvers check

- A `Solver` takes either `coupled=` or both `orbital=` and `attitude=`, never
  a mix. Both halves of a split solver must use the same `dt`.
- The split path supports a Keplerian orbit with RK4 or Reference attitude.
- A `CoupledSolver` can be passed to `simulate()` directly, or wrapped as
  `Solver(coupled=...)`.

For the equations behind each propagator, see the
{doc}`propagation API reference </backends/propagation/index>`.
