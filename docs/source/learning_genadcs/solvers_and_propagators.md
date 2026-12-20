# Solvers and propagators

A **propagator** advances the state by one step. A **solver** wraps the
propagator with the end time `tf` and progress-bar settings. GenADCS provides
two integration paths:

- **`CoupledSolver`** (or `Solver(coupled=...)`): integrates the full **6-DOF
  orbit + attitude + wheel momentum** state vector together, including
  **thruster forces and torques** (using spacecraft mass and center of mass).
- **`Solver(orbital=..., attitude=...)`** (split path): pairs an
  `OrbitalSolver` and an `AttitudeSolver` and steps a Keplerian two-body or
  SGP4 orbit and the attitude side by side. The orbit takes no other forces:
  `simulate()` raises a `ValueError` if the configuration has orbit forces or
  thrusters the orbit cannot apply (see *Rules the solvers check* below).

```{image} /_static/diagrams/solvers_propagators-light.svg
:class: only-light
:alt: Solver holds either a CoupledSolver with a CoupledRK4Propagator or CoupledDOP853Propagator, or an OrbitalSolver and an AttitudeSolver. The orbital solver uses KeplerianOrbitalPropagator or SGP4OrbitalPropagator; the attitude solver uses RK4AttitudePropagator or ReferenceAttitudePropagator (AdaptiveRK45AttitudePropagator is not implemented).
```

```{image} /_static/diagrams/solvers_propagators-dark.svg
:class: only-dark
:alt: Solver holds either a CoupledSolver with a CoupledRK4Propagator or CoupledDOP853Propagator, or an OrbitalSolver and an AttitudeSolver. The orbital solver uses KeplerianOrbitalPropagator or SGP4OrbitalPropagator; the attitude solver uses RK4AttitudePropagator or ReferenceAttitudePropagator (AdaptiveRK45AttitudePropagator is not implemented).
```

## Available propagators

| Propagator | Path | How it works & when to use it |
|---|---|---|
| `CoupledRK4Propagator(dt)` | coupled | Fixed-step 4th-order Runge-Kutta on the full 6-DOF + wheel-momentum state. Predictable cost; the default for general missions. |
| `CoupledDOP853Propagator(dt, rtol, atol)` | coupled | Adaptive 8(5,3) Dormand-Prince integrator on the same coupled state. Uses `rtol` and `atol` to control local error between scheduled stops. |
| `KeplerianOrbitalPropagator(dt)` | split, orbit | Analytic two-body Keplerian propagation when orbital perturbations (`J2`, drag, SRP, thrusters) are not needed. |
| `SGP4OrbitalPropagator(dt, tle=None)` | split, orbit | SGP4/SDP4 from a two-line element set, or from a TLE fitted to the initial state. Includes WGS-72 `J2`-`J4` and B* drag, evaluated at absolute time; other orbit forces are rejected. |
| `RK4AttitudePropagator(dt)` | split, attitude | Fixed-step RK4 for attitude and reaction-wheel momentum alongside a Keplerian or SGP4 orbit. |
| `ReferenceAttitudePropagator(dt, mode)` | split, attitude | Prescribed attitude (`"nadir"`, `"along-track"`, or `"sun"`) without integrating Euler's equations — useful for orbit, power, or sensor-geometry studies. |

The Python API exports `AdaptiveRK45AttitudePropagator` as a placeholder.
Its `step()` raises `NotImplementedError` and the split solver rejects it at
setup. Use `RK4AttitudePropagator` for integrated split attitude or
`CoupledDOP853Propagator` for adaptive coupled integration. See the
{ref}`backend support table <solver-backend-support>`
when using custom laws or multiple satellites.

## Choosing between `Solver` (split) and `CoupledSolver`

- **Use `CoupledSolver`** to integrate orbital forces, including zonal gravity,
  drag, solar radiation pressure, third-body gravity and thrust. Thrusters
  apply both forces and torques in coupled mode. Choose
  `CoupledDOP853Propagator` for adaptive error control.
- **Use `Solver(orbital=..., attitude=...)`** for a Keplerian or SGP4 orbit.
  Choose `RK4AttitudePropagator` to integrate the applied torques.
  Choose `ReferenceAttitudePropagator` to prescribe the attitude and inspect
  controller commands without letting those commands change the pointing.

### Closed-loop timing

In `simulate()`, DOP853 stops for scheduled ADCS and OBC updates. It can
interpolate an output inside an accepted step. For example, with the ADCS
running every two ticks and output every three, an update occurs at
`2 * dt` and a recording at `3 * dt`. The next ADCS tick is still at
`4 * dt`. See {ref}`dop853-recording` for step limits and interpolation.

For a fast control loop, start with RK4 and compare runtime at the accuracy
you need. DOP853 can cost more when frequent stops leave little room for
longer steps. Its {ref}`error test <dop853-error-control>`
controls each trial step. Check accuracy over the mission by repeating the
run with tighter tolerances while keeping the subsystem clocks fixed.

(rk4-step-size)=

### RK4 step size

`CoupledRK4Propagator` and `RK4AttitudePropagator` take one RK4 step per
`dt`, on every backend. They split a step only where a wheel reaches its
momentum limit. There is no error control, and no warning when `dt` is too
large. For a linear rotation by an angle $\theta$ per step, RK4 shrinks the
amplitude by a fraction of about $\theta^6/144$ and lags by about
$\theta^5/120$ rad per step. So the error depends on $|\boldsymbol{\omega}|\,dt$ for the
attitude and on the orbital angle per step, $n\,dt$, for the coupled orbit.
With too large a step the attitude falls behind, the rates of a tumbling
body can decay, and a long coupled run drifts along the orbit. Check a
result by halving `dt`, or by rerunning with `CoupledDOP853Propagator`,
which controls its error.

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
- The split path supports a Keplerian or SGP4 orbit with RK4 or Reference
  attitude.
- A split solver rejects nonzero zonal gravity terms, SRP and third-body forces,
  nonzero body-fixed forces and, by default, thrusters with positive thrust
  after bias. A disabled thruster counts because a state machine could enable
  it later. A Keplerian orbit rejects a drag force model. When fitting a TLE
  for SGP4, a projected-area drag force or torque model can supply B\*.
  SGP4 accounts for drag internally.
- Thrusters used for attitude control can run on the split path with
  `Solver(orbital=..., attitude=..., tf=..., ignore_thruster_force=True)`:
  their torque acts on the attitude, their net force is not applied to the
  orbit, and `simulate()` emits one `ThrusterForceIgnoredWarning`. The recorded
  `thruster_force` and `AOCS_force` are then zero, and `thruster_torque` holds
  the torque.
- A `CoupledSolver` can be passed to `simulate()` directly, or wrapped as
  `Solver(coupled=...)`.

For the equations behind each propagator, see the
{doc}`propagation API reference </backends/propagation/index>`.
