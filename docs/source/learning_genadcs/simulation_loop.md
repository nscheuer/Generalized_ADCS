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

## Setup before step 0

The shared control-loop helpers live in
`GenADCS/backends/python/propagation/_control_loop.py` and are called by both
the coupled propagators (`coupled_rk4_propagator.py`,
`coupled_dop853_propagator.py`) and the split path (`uncoupled.py`):

| Function | When | What it does |
|---|---|---|
| `prepare_control_loop` | once | Builds the `GoalTable` and `ControllerTable`, compiles the ADCS and OBC state-machine runtimes, and records base wheel/MTQ limits. |
| `init_control_loop_state` | once | Allocates `obc_work`, `adcs_work`, and `ctrl_work`, steps the OBC and then the ADCS state machine at `t = 0` (OBC conditions see the initial estimate), applies the OBC masks and then the ADCS mode masks, and syncs actuator enables. |
| `step_state_machines` | on SM ticks | Steps the OBC state machine every `obc.N` steps and then the ADCS state machine every `adcs.N` steps, and applies their hardware masks in that order. The coupled loops call it before the tick's sensor sample; the split path does the same steps inline. |
| `step_control_and_sm` | on ADCS ticks | Runs the active controller after the sensor sample and estimator update. It can call `step_state_machines` first, but the loops have already stepped them and pass those flags off. |
| `record_control_row` | on record ticks | Writes `sm_trace`, goal/feedforward/reference torque logs, and commanded wheel/dipole logs into the output buffers. |

At `t = 0` the order is the same as on every later tick. `init_control_loop_state`
steps the OBC and then the ADCS state machine, so an FDIR trip or telecommand at
`t = 0` reaches the ADCS at `t = 0`. The propagator then samples the sensors
with those masks, runs the estimator and the controller, and records row `0`.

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
3. **State Machines (`obc.N` and `adcs.N` steps)** — `step_state_machines()`
   runs first on a tick, before the sensors:
   - Every `obc.N` steps, `_step_obc_core()` checks FDIR monitors first, then
     telecommands, `Completion`/`After` timers, and `InFOV` triggers, emitting
     pending ADCS mode/goal commands and OBC/telecommand hardware masks.
     Estimate conditions (attitude control error, covariance trace) see the
     estimate from the previous ADCS tick, or the initial estimate at `t = 0`
     (the Rust backend still uses the true attitude and no covariance at
     `t = 0`).
   - Every `adcs.N` steps, `step_adcs_sm()` applies any pending OBC command and
     the ADCS timeline, updating the active ADCS mode, pointing goal, and
     mode hardware masks (`apply_hw_mask` + `sync_actuator_enable`). The ADCS
     mode masks come after the OBC masks, so they win.
4. **Sensors (every `sensor_every` / `adcs.N` steps)** — `sample_sensors()`
   evaluates each enabled sensor against the true state and reference fields,
   applying orientation, misalignment, bias, noise, and field-of-view /
   occlusion checks. A reading taken on a switch tick already uses the new
   masks.
5. **Estimator (every `sensor_every` / `adcs.N` steps)** — If an estimator is
   configured (`AttitudeMEKF`, `AttitudeEKF`, `AttitudeSequentialUKF`,
   `AttitudeSequentialSRUKF`, `AttitudeBatchedUKF`, or augmented filters
   `AugmentedAttitudeMEKF`, `AugmentedAttitudeUKF`, `AugmentedAttitudeSRUKF`),
   `update_estimator()` or `update_augmented_estimator()` updates `estimate_q`,
   `estimate_w`, covariance `estimate_p`, and any augmented states.
6. **Subsystems & Controller (every `adcs.N` steps)** — `step_controller()`
   evaluates the active pointing goal (`evaluate_goal`) and computes feedback,
   feedforward, and wheel desaturation terms, allocating torque across enabled
   reaction wheels (via pseudo-inverse / null-space projection) and
   magnetorquers into `wheel_commands` and `dipole_commands`.
7. **SimulationResult (every `ResultsFormat.N` steps)** — On record ticks (and
   at the final step), the propagator writes the state row and calls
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
wheel momenta are on by default, which keeps results small for long runs.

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
