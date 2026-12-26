---
myst:
  html_meta:
    description: "Simulate homogeneous or heterogeneous satellite constellations in parallel across Python, C++, and Rust with a shared epoch and SimulationResult container."
---

# Constellations

`simulate_constellation()` propagates a fleet of $S$ satellites at a shared UTC
epoch (`epoch_jd`) and records every member onto a common output grid in a
single `SimulationResult`. Members can be clones of one spacecraft design in
different orbital planes, or completely distinct spacecraft with their own
geometry, actuators, sensors, subsystem clock dividers (`adcs.N`, `obc.N`),
controllers, and onboard state machines.

```{image} /_static/diagrams/constellation_execution-light.svg
:class: only-light
:alt: Shared fleet context (Environment, common epoch_jd, Solver, ResultsFormat(N), base seed) and per-satellite configurations (sat_000 through sat_{S-1}, broadcast from 1 object or given as S distinct objects) enter simulate_constellation(), which validates the entire fleet upfront, runs the chosen Propagator (coupled or split) across worker threads onto a shared output grid, and returns one SimulationResult.
```

```{image} /_static/diagrams/constellation_execution-dark.svg
:class: only-dark
:alt: Shared fleet context (Environment, common epoch_jd, Solver, ResultsFormat(N), base seed) and per-satellite configurations (sat_000 through sat_{S-1}, broadcast from 1 object or given as S distinct objects) enter simulate_constellation(), which validates the entire fleet upfront, runs the chosen Propagator (coupled or split) across worker threads onto a shared output grid, and returns one SimulationResult.
```

Before advancing tick `0`, `simulate_constellation()` validates every member's
hardware, dynamics, solver compatibility, and bias layout. Execution then
dispatches according to the solver and backend using up to
`min(S, CPU cores)` worker threads, with results independent of thread count:

- **`CoupledRK4Propagator`**: advances the fleet synchronously across worker
  threads on Python (Numba), C++, and Rust. Custom Python controllers or
  estimators and live OBC sessions step in chronological order, breaking
  simultaneous ticks in satellite index order (`0 .. S-1`).
- **`CoupledDOP853Propagator` and split `Solver(orbital=..., attitude=...)`**:
  integrate one complete trajectory per satellite onto the shared recording
  grid—across parallel worker threads on C++ and Rust (and native fleets with
  per-estimator model overrides), and sequentially in input order on Python.

## Shared vs. per-satellite configuration

`states` must be a nonempty sequence of `State` instances; its length $S$ sets
the constellation size. Other per-spacecraft inputs accept either **one**
instance (broadcast to all $S$ members) or a **sequence of $S$** instances
paired by index with `states`:

| Argument | Scope | Behavior |
|---|---|---|
| `environment` | Shared (`1`) | Common `PlanetaryBody`, ephemeris, magnetic field, atmosphere, and gravity models. |
| `solver` | Shared (`1`) | Common `CoupledSolver` or split `Solver` (`dt`, `tf`, tolerances). |
| `resultsformat` | Shared (`1`) | Common recording stride `ResultsFormat(N, ...)` and enabled field flags. |
| `backend` | Shared (`1`) | `"Python"`, `"C"` (`"cpp"`), or `"Rust"` (`"rust"`). |
| `seed` | Shared base (`1`) | Integer base seed; member $i$ receives derived stream `_noise_seed(seed, i)`. |
| `satellites` | `1` or sequence of `S` | One `Satellite` broadcast to the fleet, or $S$ heterogeneous `Satellite` designs. |
| `dynamics` | `1` or sequence of `S` | One `DynamicsConfig` broadcast to the fleet, or $S$ per-satellite force/torque configs. |
| `onboard_inputs` | `1` or sequence of `S` | One `OnboardInputs` policy broadcast to the fleet, or one policy per member. |
| `model_satellites` | `1`, `None`, or sequence of `S` | Assumed hardware model for each member's controller and estimator (`None` uses physical truth). |
| `states` | Sequence of `S` | Initial `AttitudeState`, `OrbitalState`, and `WheelMomentumState` for each satellite. |
| `estimator_models` | `None` or sequence of `S` | Optional per-member `(estimator, model_satellite)` override mappings or pairs. |

### Rules the fleet runner checks

- **Common UTC epoch.** Every `state.orbit.julian_date` in `states` must agree
  within $10^{-12}$ days; mismatching epochs raise `ValueError`. That epoch is
  stored once on `SimulationResult.epoch_jd`.
- **Independent deterministic noise streams.** From the base `seed`, member $i$
  gets `_noise_seed(seed, i) = (seed + i * 0x9E3779B97F4A7C15) mod 2**64`,
  giving every spacecraft an independent 64-bit sensor-noise and disturbance
  stream without manual seed bookkeeping.
- **Subsystem attitude estimators.** Python constellations support one
  subsystem attitude estimator (`adcs.estimator`) per satellite (alongside an
  optional `adcs.orbit_estimator`). Keep any custom Python controller or
  estimator state independent across members.
- **Fleet-wide `ResultsFormat` flags.** Requested fields are checked against
  every member upfront: `obc_mode=True` requires every satellite to have an
  `OBCStateMachine`, and `adcs_mode=True` or `adcs_goal=True` requires an
  `ADCSStateMachine` or `OBCStateMachine` on every member. Core attitude
  estimate fields (`estimated_attitude`, `estimated_rate`) fill `NaN` rows for
  unfiltered members when another member requests them.

## `SimulationResult` format for constellations

Single-satellite `simulate()` and multi-satellite `simulate_constellation()`
return the exact same `SimulationResult` class (HDF5 `schema_version = 5`),
populated with keys `"sat_000"` through `"sat_{S-1}"`:

```{image} /_static/diagrams/constellation_result_format-light.svg
:class: only-light
:alt: Integration steps at dt pass through ResultsFormat(N) to record every N-th step across all S satellites into one SimulationResult (HDF5 schema_version = 5) containing shared metadata (epoch_jd, N, backend, configuration) and SatelliteResult entries satellites['sat_000'] through satellites['sat_{S-1}'] with M rows and per-satellite column widths W_0, W_1, C_i.
```

```{image} /_static/diagrams/constellation_result_format-dark.svg
:class: only-dark
:alt: Integration steps at dt pass through ResultsFormat(N) to record every N-th step across all S satellites into one SimulationResult (HDF5 schema_version = 5) containing shared metadata (epoch_jd, N, backend, configuration) and SatelliteResult entries satellites['sat_000'] through satellites['sat_{S-1}'] with M rows and per-satellite column widths W_0, W_1, C_i.
```

- **Numerical key ordering.** Keys use zero-padded indices with at least three
  digits (`"sat_000"`, ..., `"sat_999"`, `"sat_1000"`). `SimulationResult` and
  `SimulationResult.load()` sort keys numerically by index rather than
  lexicographically, so `"sat_1000"` always follows `"sat_999"` and stays
  aligned with `states[1000]`.
- **Shared row count $M$, per-satellite column widths.** Every `SatelliteResult`
  records $M$ rows at `times_s = [0, N*dt, 2*N*dt, ...]`, while hardware-sized
  arrays match that member's device count—for example,
  `satellite_wheel_momenta` has shape `(M, 0)` on a magnetorquer-only CubeSat,
  `(M, 3)` on a three-wheel bus, and `(M, 4)` on a four-wheel pyramid.
- **Per-satellite `adcs.N` ticks.** Estimates and filter diagnostics are
  recorded on each spacecraft's own `adcs.N` sensor ticks and contain `NaN` on
  output rows that fall between ticks. Actuator commands hold their last value
  on the output grid until that member's next control tick.
- **Saving, reloading, and rebuilding.** `.save("fleet.h5")` and
  `SimulationResult.load("fleet.h5")` persist all $S$ satellite groups alongside
  the root `configuration` group (see {doc}`saving_results`). Reconstruct one
  member's hardware with `result.satellites["sat_001"].to_satellite()`, rebuild
  the full call dictionary (`satellites`, `states`, ...) with
  `result.to_inputs()`, or replay the constellation with `result.rerun()`.
- **Plotting and 3-D viewing.** Every built-in `Subplot` accepts a `satellite=`
  key to plot different members side by side, and `viewer()` renders the entire
  fleet and its orbit tracks together in 3-D:

  ```python
  from GenADCS.backends.shared.plotting import BodyAngularRatePlot, Subplot, plot
  from GenADCS.backends.shared.viewer import viewer

  fig, axes = plot(
      result,
      BodyAngularRatePlot(satellite="sat_000", title="sat_000 detumble rates"),
      Subplot("satellite_wheel_momenta", satellite="sat_001", title="sat_001 wheel momenta"),
      Subplot("adcs_mode", satellite="sat_002", title="sat_002 ADCS mode"),
  )
  viewer(result, ephem=environment.ephemeris)
  ```

## Example: a heterogeneous three-satellite fleet

This script flies three different spacecraft simultaneously at a common Julian
date, broadcasting a single `DynamicsConfig` while passing three distinct
`Satellite` designs and initial orbits:

1. **`sat_000`** — a 3U CubeSat (`ADCS N=4`, no reaction wheels) detumbling with
   three magnetorquers and `BDot`.
2. **`sat_001`** — a 6U bus (`ADCS N=2`, three orthogonal reaction wheels)
   slewing onto `SunGoal`.
3. **`sat_002`** — a 12U bus (`ADCS N=1`, four reaction wheels in a pyramid plus
   three magnetorquers) whose `OBCStateMachine` detumbles first and transitions
   to `NadirGoal` pointing once `RateBelow(0.035)`.

```{literalinclude} ../../../GenADCS/examples/learning_genadcs/constellations.py
:language: python
:start-at: import sys
```

Run it on any backend from the repository root:

```console
$ python GenADCS/examples/learning_genadcs/constellations.py C
C: 3 satellites, 601 samples each
  sat_000 (0 wheels (601, 0)): rate 0.1118 -> 0.0403 rad/s
  sat_001 (3 wheels (601, 3)): final Sun pointing error 0.00 deg
  sat_002 (4 wheels (601, 4)): OBC -> nadir at t = 766 s, final error 0.00 deg
$ python GenADCS/examples/learning_genadcs/constellations.py Rust
Rust: 3 satellites, 601 samples each
  sat_000 (0 wheels (601, 0)): rate 0.1118 -> 0.0403 rad/s
  sat_001 (3 wheels (601, 3)): final Sun pointing error 0.00 deg
  sat_002 (4 wheels (601, 4)): OBC -> nadir at t = 766 s, final error 0.00 deg
```
