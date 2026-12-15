# Detailed Generalized ADCS loop

Inside `simulate()`, every backend runs the same multi-rate operational loop.
The physics is integrated one step at a time, the ADCS sensors, estimator, and
controller run on a slower flight-computer clock, and `SimulationResult` records
outputs on a third clock that you choose.

```{image} /_static/diagrams/simulation_loop_detailed-light.svg
:class: only-light
:alt: Detailed Generalized ADCS operational loop showing Environment, Sensors, Estimator, OBC and ADCS State Machines, Controller and Actuators, Coupled or Split Propagators, and SimulationResult recording.
```

```{image} /_static/diagrams/simulation_loop_detailed-dark.svg
:class: only-dark
:alt: Detailed Generalized ADCS operational loop showing Environment, Sensors, Estimator, OBC and ADCS State Machines, Controller and Actuators, Coupled or Split Propagators, and SimulationResult recording.
```

## Epoch and elapsed time

Set `state.orbit.julian_date` to the starting Julian date in **UTC**.
For example, `2451545.0` here means noon UTC on 1 January 2000. The simulation
converts the epoch for models that need another time scale, including the
TDB dates used to query DE421. Pass `dt` and `tf` in seconds. For a recorded
row `i`, the UTC Julian date used by the simulation is
`result.epoch_jd + sat.times_s[i] / 86400.0`.

The returned rows start at zero and include `tf` only if it lands on a
recording tick. See the {doc}`result field reference </backends/shared/simulationresult>`
for array shapes, units, frames and missing samples.

## Setup before step 0

The shared control-loop helpers live in
`GenADCS/backends/python/propagation/_control_loop.py` and are called by both
the coupled propagators (`coupled_rk4_propagator.py`,
`coupled_dop853_propagator.py`) and the split path (`uncoupled.py`):

| Function | When | What it does |
|---|---|---|
| `prepare_control_loop` | once | Builds the `GoalTable` and `ControllerTable`, compiles the ADCS and OBC state-machine runtimes, and records base wheel/MTQ limits. |
| `init_control_loop_state` | once | Allocates `obc_work`, `adcs_work`, and `ctrl_work`, steps both state machines at `t = 0`, applies initial hardware masks, and syncs actuator enables. |
| `step_control_and_sm` | on SM / ADCS ticks | Steps the OBC state machine every `obc.N` steps and the ADCS state machine every `adcs.N` steps, applies hardware masks, and runs the active controller. |
| `record_control_row` | on record ticks | Writes `sm_trace`, goal/feedforward/reference torque logs, commanded wheel/dipole logs and thruster enable flags into the output buffers. |

Before entering the main time loop, the propagator also samples sensors, runs
the estimator, steps the state machines and controller, and records row `0` at
`t = 0`.

## Step-by-step walkthrough

1. **Propagators & Dynamics (`dt`)** — Each step advances the state vector `y`
   by `dt` using `DynamicsConfig` forces and torques:
   - **Coupled path** (`CoupledRK4Propagator`, `CoupledDOP853Propagator`):
     integrates attitude quaternion, body rates, inertial position, inertial
     velocity, and reaction-wheel momenta together in one state vector.
   - **Split path** (`uncoupled.py`): steps attitude (`RK4AttitudePropagator`
     or `ReferenceAttitudePropagator`) alongside an independent
     `KeplerianOrbitalPropagator`.
   Actuator commands (`wheel_commands`, `dipole_commands`) and thruster on/off
   masks are held constant across the integration step, as on a real flight
   computer.
2. **Environment** — `Environment` supplies the central `PlanetaryBody`,
   optional `EphemerisModel`, `JGravityModel`, `AtmosphericModel`, and
   `MagneticFieldModel` (such as IGRF-14 or CHAOS-8) used by both the dynamics
   and sensor/estimator reference models.
3. **Sensors (every `sensor_every` / `adcs.N` steps)** — `sample_sensors()`
   evaluates each enabled sensor against the true state and reference fields,
   applying orientation, misalignment, bias, noise, and field-of-view /
   occlusion checks.
4. **Estimator (every `sensor_every` / `adcs.N` steps)** — If an estimator is
   configured (`AttitudeMEKF`, `AttitudeEKF`, `AttitudeSequentialUKF`,
   `AttitudeSequentialSRUKF`, `AttitudeBatchedUKF`, or augmented filters
   `AugmentedAttitudeMEKF`, `AugmentedAttitudeUKF`, `AugmentedAttitudeSRUKF`),
   `update_estimator()` or `update_augmented_estimator()` updates `estimate_q`,
   `estimate_w`, covariance `estimate_p`, and any augmented states.
5. **State Machines (`obc.N` and `adcs.N` steps)** —
   - Every `obc.N` steps, `_step_obc_core()` checks FDIR monitors first, then
     telecommands, `Completion`/`After` timers, and `InFOV` triggers, emitting
     pending ADCS mode/goal commands and OBC/telecommand hardware masks.
   - Every `adcs.N` steps, `step_adcs_sm()` applies any pending OBC command and
     the ADCS timeline, updating the active ADCS mode, pointing goal, and
     mode hardware masks (`apply_hw_mask` + `sync_actuator_enable`).
6. **Subsystems & Controller (every `adcs.N` steps)** — `step_controller()`
   evaluates the active pointing goal (`evaluate_goal`) and computes feedback,
   feedforward, and wheel desaturation terms, allocating torque across enabled
   reaction wheels (via pseudo-inverse / null-space projection) and
   magnetorquers into `wheel_commands` and `dipole_commands`.
7. **SimulationResult (every `ResultsFormat.N` steps)** — On record ticks,
   the propagator writes the state row and calls
   `record_control_row()`. When integration finishes, `simulate()` packages the
   recorded arrays into a `SimulationResult`. A row between ADCS ticks repeats
   the held commands, feedforward and reference torque and the active modes;
   the goal is evaluated at that row.

## Three clocks

| Clock | Set by | Example |
|---|---|---|
| Integrator step | the propagator's `dt` | `CoupledRK4Propagator(dt=0.25)` |
| ADCS tick (sensors, estimator, controller) | `ADCSSubsystem(N=...)` | `N=4` → every 1 s |
| Recording | `ResultsFormat(N=...)` | `N=20` → every 5 s |

Actuator commands are held constant between ADCS ticks, as on a real flight
computer. The controller does not command thrusters: an enabled thruster fires
at its set thrust until a state machine switches it off.

## Choosing what to record

`ResultsFormat` has one switch per output. Only the attitude, body rate and
wheel momenta are on by default. To reduce the number of rows, increase
`ResultsFormat.N`. With `dt=0.25`, `adcs.N=4` and `ResultsFormat.N=20`, a
60 s run produces 13 result rows, including the initial row. The estimator
and controller still run on all 61 scheduled ADCS ticks. An end time
between recording ticks adds no row to the public result.

The C++ and Rust propagators retain sampled state and measurement histories
on the output grid, plus at most one internal terminal row. DOP853 still
stops for intermediate updates. Peak memory also includes the solver,
environment data and temporary arrays. Selecting fewer output fields
reduces the final result size without necessarily reducing all of those costs.

```python
from GenADCS import ResultsFormat

ResultsFormat(
    N=4,                          # record every 4th step
    satellite_position=True,      # orbit
    magnetometer_reading=True,    # what the sensor saw
    estimated_attitude=True,      # what the estimator believed
    commanded_wheel_torque=True,  # what the controller asked for
    obc_mode=True, adcs_mode=True,
)
```

Each switch becomes a field on the result:
`result.satellites["sat_000"].magnetometer_reading`.

:::{admonition} Estimates feed the controller
:class: tip

When the satellite has an estimator, the controller acts on the **estimated**
attitude and rate (`estimate_q`, `estimate_w`). Without one, it uses the true
state (`y[0:4]`, `y[4:7]`). This is how sensor noise and estimator error reach
pointing performance.
:::
