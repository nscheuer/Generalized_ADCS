# The simulation loop

Inside `simulate()`, every backend runs the same loop. The physics is
integrated one step at a time. The ADCS acts on a slower clock, and the
results are recorded on a third clock that you choose.

```{image} /_static/diagrams/simulation_loop-light.svg
:class: only-light
:alt: Before the first step the control loop is prepared. Each step propagates the state, then on sensor ticks samples sensors and updates the estimator, then runs the state machines and controller, then records a row on record ticks.
```

```{image} /_static/diagrams/simulation_loop-dark.svg
:class: only-dark
:alt: Before the first step the control loop is prepared. Each step propagates the state, then on sensor ticks samples sensors and updates the estimator, then runs the state machines and controller, then records a row on record ticks.
```

The diagram follows the coupled propagators in
`GenADCS/backends/python/propagation/_control_loop.py`. Its four functions are
the steps you see above:

| Function | When | What it does |
|---|---|---|
| `prepare_control_loop` | once | Builds the goal and controller tables, compiles the ADCS and OBC state machines, and sets the initial actuator masks. |
| `init_control_loop_state` | once | Creates the work arrays and steps both state machines at t = 0. |
| `step_control_and_sm` | every step | Runs the OBC state machine every `obc.N` steps and the ADCS state machine every `adcs.N` steps, applies sensor and actuator on/off switches, and runs the active controller. |
| `record_control_row` | on record ticks | Writes the modes, goal and control logs you asked for. |

## Three clocks

| Clock | Set by | Example |
|---|---|---|
| Integrator step | the propagator's `dt` | `CoupledRK4Propagator(dt=0.25)` |
| ADCS tick (sensors, estimator, controller) | `ADCSSubsystem(N=...)` | `N=4` → every 1 s |
| Recording | `ResultsFormat(N=...)` | `N=20` → every 5 s |

Actuator commands are held constant between ADCS ticks, as on a real flight
computer. The controller does not command thrusters. An enabled thruster fires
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
attitude and rate. Without one, it uses the true state. This is how sensor
noise and estimator error reach pointing performance.
:::
