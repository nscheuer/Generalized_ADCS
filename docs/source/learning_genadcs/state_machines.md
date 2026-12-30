# Subsystems and state machines

GenADCS separates spacecraft avionics into two subsystems with different clocks
and responsibilities:

- the **OBC subsystem** (`OBCSubsystem`) runs the **OBC state machine**
  (`OBCStateMachine`) and **FDIR** (`FDIR`), deciding *what the mission is
  doing*: checkout, detumbling, nominal operations, a downlink pass, safe mode;
- the **ADCS subsystem** (`ADCSSubsystem`) holds sensors, estimators,
  controllers, actuators, and the **ADCS state machine** (`ADCSStateMachine`),
  deciding *how to point*: each `ADCSMode` pairs a `Goal` (Sun, nadir, a ground
  target) with a `Controller` and the sensors and actuators it needs.

Each OBC `Mode` binds to an ADCS mode (or goal). When the OBC changes mode, it
queues the next mode or goal for the ADCS subsystem.

## Multi-rate execution: every N-steps

Real flight software does not run every task on every physics integration step.
GenADCS models this with integer step dividers `N` relative to the
propagator's base step `dt`:

| Clock | Configured by | Runs every | What runs |
|---|---|---|---|
| Base clock | `propagator.dt` | `dt` | Fixed RK4 step or scheduling interval for adaptive DOP853 |
| ADCS tick | `ADCSSubsystem(N=...)` | `N_adcs` steps (`N_sensor = N_est = N_sm = N_ctrl`) | ADCS mode and masks, sensor sampling, estimator update, controller |
| OBC tick | `OBCSubsystem(N=...)` | `N_obc` steps | FDIR monitors, OBC state machine, telecommand timeline |
| Recording | `ResultsFormat(N=...)` | `N_save` steps | Saves a state and telemetry row to `SimulationResult` |

Between ADCS ticks, actuator commands (wheel torques and magnetorquer dipoles)
are held constant. In `simulate()`, `CoupledDOP853Propagator` stops at
scheduled ADCS updates. The `obc.N` clock adds stops when the OBC has a
state machine. A recording between these updates can use
{ref}`dense output <dop853-recording>` without interrupting the integrator.

```{image} /_static/diagrams/every_n_steps-light.svg
:class: only-light
:alt: Sequence diagram showing multi-rate N-step clocks: the integrator advances every dt, sensors/estimator/ADCS SM/controller run every adcs.N steps, OBC SM and FDIR run every obc.N steps, and ResultsFormat saves every N_save steps.
```

```{image} /_static/diagrams/every_n_steps-dark.svg
:class: only-dark
:alt: Sequence diagram showing multi-rate N-step clocks: the integrator advances every dt, sensors/estimator/ADCS SM/controller run every adcs.N steps, OBC SM and FDIR run every obc.N steps, and ResultsFormat saves every N_save steps.
```

## Setting up ADCS and OBC state machines

1. **ADCS state machine (`ADCSStateMachine`)**: define a list of `ADCSMode`
   entries, each with a `name`, a `Goal` (`NoGoal`, `SunGoal`, `NadirGoal`,
   `CoordinateGoal`, `BFieldGoal`, ...), a `Controller` (`BDot`, `AttitudeController`, ...),
   an optional per-mode `estimator` and hardware masks (`sensors={...}`,
   `actuators={...}`). A switch normally carries the available estimate and
   compatible covariance blocks to the new estimator. After a failure or on
   entry with `reset_estimator=True`, it starts from its own prior. For a
   spacecraft without an OBC, pass a standalone `timeline=[(t, "mode_name"), ...]`.
2. **OBC state machine (`OBCStateMachine`)**: define mission `Mode`s (including
   nested `submodes`, `duration`, `auto_target`, and `bindings={"adcs": ...,
   "sensors": ..., "actuators": ...}`), `Transition(source, target, trigger)`
   rules, and an optional `timeline=[(t, "COMMAND"), ...]`.
3. **FDIR (`FDIR`)**: attach monitors such as `AngularRateMonitor(max_rate=...)`
   and a `safe_mode` target on `OBCSubsystem`.

```{image} /_static/diagrams/state_machine_setup-light.svg
:class: only-light
:alt: Class diagram. Satellite holds an OBCSubsystem and an ADCSSubsystem. The OBC has a state machine of Modes and Transitions with Telecommand, InFOV, Completion, After and FDIRTriggered triggers, plus FDIR monitors. The ADCS has a state machine of ADCSModes.
```

```{image} /_static/diagrams/state_machine_setup-dark.svg
:class: only-dark
:alt: Class diagram. Satellite holds an OBCSubsystem and an ADCSSubsystem. The OBC has a state machine of Modes and Transitions with Telecommand, InFOV, Completion, After and FDIRTriggered triggers, plus FDIR monitors. The ADCS has a state machine of ADCSModes.
```

## Triggers

A `Transition(source, target, trigger)` fires when its trigger does.

| Trigger | Fires when |
|---|---|
| `Telecommand("NAME")` | the command arrives from the timeline. It can also switch sensors or actuators, or set a goal. |
| `After(seconds)` | the source mode has been active this long. It can also be combined with conditions: `After(60) & RateBelow(0.01)`. |
| `Completion()` | the source mode's own `duration` has run out. The source mode needs a `duration`. |
| `MissionTimeAfter(time_s)` | mission elapsed time reaches `time_s` seconds. |
| `HoldFor(trigger, duration)` | a condition trigger stays continuously true for `duration` seconds. |
| `InFOV(lat, lon, alt_km=0, max_off_nadir_deg=45)` | a ground point comes into view. `alt_km` is in km above WGS84. `~InFOV(...)` fires when it leaves. |
| `GroundStationElevationAbove(lat, lon, alt_km=0, min_el_deg=5)` | spacecraft elevation at the station reaches `min_el_deg`. `alt_km` is the station height in km above WGS84. `~(...)` fires when it sinks back below. |
| `InEclipse()` | the spacecraft enters Earth's shadow (umbra or penumbra). `~InEclipse()` fires in full sunlight. |
| `SunAngleBelow(boresight, max_deg)` | the angle between the body `boresight` and the Sun drops below `max_deg`. |
| `SunAngleAbove(boresight, min_deg)` | the angle between the body `boresight` and the Sun climbs above `min_deg`. |
| `AltitudeBelow(alt_m)` | spherical orbital altitude (‖r‖ − R⊕) drops below `alt_m` metres. |
| `AltitudeAbove(alt_m)` | spherical orbital altitude (‖r‖ − R⊕) climbs above `alt_m` metres. |
| `RateBelow(threshold)` / `RateAbove(threshold)` | the body angular-rate magnitude drops below / climbs above the threshold (rad/s). |
| `ACEBelow(threshold)` / `ACEAbove(threshold)` | the attitude control error drops below / climbs above the threshold (rad). |
| `WheelBelow(threshold)` / `WheelAbove(threshold)` | the reaction-wheel momentum magnitude drops below / climbs above the threshold (N m s). |
| `WheelSaturationBelow(fraction)` / `WheelSaturationAbove(fraction)` | the most saturated wheel's momentum fraction drops below / climbs above the fraction. |
| `CovarianceBelow(threshold)` / `CovarianceAbove(threshold)` | the estimator covariance trace(P) drops below / climbs above the threshold. |
| `RateErrorBelow(threshold)` / `RateErrorAbove(threshold)` | the rate tracking error drops below / climbs above the threshold (rad/s). |
| `EstimatorValid()` | the attitude solution is usable, or the mode intentionally runs without an estimator and has no outstanding fault. |
| `EstimatorFailed()` | a previously usable attitude solution was lost or the estimator reported a numerical failure. |
| `FDIRTriggered(monitor)` | never on its own. It chooses where FDIR sends the satellite when a monitor trips in the source mode. |
| `And(...)` / `Or(...)` / `Not(...)` | combine condition triggers with a logical AND, OR, or NOT. |

Covariance and angular-rate thresholds use strict comparisons. Equality
does not trigger a transition or a fault. If a mode has no estimator or
the covariance trace is unavailable (NaN), neither covariance condition
fires and the covariance monitor stays quiet. If the trace overflows to
positive infinity, it exceeds every finite limit. Only the transitions
and monitors you configure can act on that reading.

Both visibility triggers use geodetic latitude and longitude in degrees.
For a station 3,571 metres above the WGS84 ellipsoid, pass `alt_km=3.571`.
The orbital altitude thresholds `AltitudeAbove` and `AltitudeBelow` instead
take `alt_m` in metres. The OBC subtracts
`environment.planetary_body.reference_radius` (6,378,137 m for default Earth)
from the magnitude of the onboard position. Changing this spherical radius
does not change the WGS84 geometry of a ground station.

### Switching to a backup estimator

If your fallback uses `~EstimatorValid()`, it can fire while QUEST, TRIAD
or REQUEST is still acquiring its first solution. At that point both health
conditions are false. Use `EstimatorFailed()` to allow time for acquisition.
After a loss, a later sample can restore the solution before a switch.

Suppose the ADCS modes `track` and `backup` select different estimators.
This OBC switches to the backup after observing a fault for two seconds.
The controller may reuse its last command for up to two ADCS ticks.

```python
from GenADCS.backends.python.hardware import (
    EstimatorFailed, HoldFor, Mode, OBCStateMachine, OBCSubsystem, Transition,
)

mission = OBCStateMachine(
    initial="nominal",
    modes=[
        Mode("nominal", bindings={"adcs": "track"}),
        Mode("fallback", bindings={"adcs": "backup"}),
    ],
    transitions=[
        Transition("nominal", "fallback", HoldFor(EstimatorFailed(), 2.0)),
    ],
)
obc = OBCSubsystem(
    state_machine=mission, N=4, estimator_failure="hold", estimator_hold_ticks=2,
)
```

With a 0.5 s step and `ADCSSubsystem(N=2)`, the ADCS runs every second and
the OBC every two seconds. If the estimator loses its solution at 4 s, the
OBC has already run on that tick. The controller holds at 4 and 5 s and
requests zero at 6 s if the fault persists. The OBC first sees the fault
at 6 s, starts `HoldFor` then and switches at 8 s if the fault is still
present. A successful backup update at 8 s reaches the OBC at 10 s.
See the {doc}`OBC reference </backends/hardware/obc_subsystem>` for the
default error policy and command limits.

### Which pointing goal wins?

A positive `InFOV` used directly as the transition trigger sends its
`goal=` to the ADCS. Without one it constructs a `CoordinateGoal` for the
ground point. Either takes priority over a goal bound to the destination
mode. The third positional argument is altitude in kilometres. Pass
`max_off_nadir_deg` by name to set the cone angle.

For example, let `visible = InFOV(0, -61, max_off_nadir_deg=70)`. Compare
these triggers on a transition to a mode bound to a nadir goal.

| Trigger | Goal sent when it fires |
|---|---|
| `visible` | Point at the coordinate. |
| `~visible` | Use the destination's nadir goal. Negating an `InFOV` clears its goal. |
| `visible & MissionTimeAfter(10)` | Use the destination's nadir goal. |

Inside `And`, `Or`, `Not` or `HoldFor`, the visibility test only contributes
a Boolean. Even a `goal=` on that nested condition has no effect. Bind the
desired goal to the destination mode for a compound condition.

### Geometry notes

- Altitude is **spherical** (‖r‖ − R⊕), not geodetic: a 500 km spherical
  altitude reads about 521 km geodetic at the pole.
- `GroundStationElevationAbove` measures elevation above the **local tangent
  plane** using the WGS84 ellipsoid normal, as the viewer does. Set the same
  elevation mask in both. The trigger checks at OBC ticks, while the viewer
  interpolates between recorded samples.
- `InFOV` requires the target to lie inside the spacecraft's off-nadir cone
  and the spacecraft to be at or above the target's local horizontal. This
  plane passes through the target at its specified height. At 1 km height
  and −0.5° elevation the condition is false, even if the sightline clears
  the ellipsoid. Both visibility triggers ignore terrain and refraction.
- The Sun angle uses the true Sun vector and the **true attitude**, and is
  evaluated even inside the umbra.

`source` can be a mode name, `"parent.child"`, `"parent.*"` for every submode,
or `"*"` for any mode.

Timed transitions (`After`, `Completion`, and a `Mode` with `duration` and
`auto_target`):

- Each one has its own clock, so a mode can have several: with
  `After(2)` to `"b"` and `After(5)` to `"c"` on one mode, the satellite goes to
  `"b"` at 2 s; if the first is `After(2) & condition` and the condition never
  holds, it goes to `"c"` at 5 s.
- The clock starts when the mode the transition is declared on is entered. On a
  submode (`"parent.child"`) it restarts each time that submode is entered. On a
  parent (`"parent"` or `"parent.*"`), or on a parent `Mode` with `duration`, it
  starts when the parent is entered from outside and keeps running while the
  submodes switch. A clock on `"*"` runs across every mode switch.
- A transition that fires restarts its own clock, so a parent-level `After(60)`
  back to the parent's first submode fires every 60 s.
- `Completion()` from a parent uses the parent's `duration`. If the parent has
  none, or the source is `"parent.*"`, every matched submode needs its own
  `duration` and each counts from its own entry.
- When several are due on the same tick, the highest `priority` fires. Ties go
  to the earlier deadline, then to the clock that started first (the outer
  mode), then to the order of declaration, with `auto_target` last.
  An `auto_target` has priority zero. On the same mode, a `Completion()` with
  default priority wins the tie. Giving it negative priority lets the
  `auto_target` win.
- At most one fires per tick, and none on a tick a telecommand already switched
  the mode.

Each subsystem checks deadlines on its own ticks. With 0.3 s between ticks,
an event at 0.9 s is due on the third tick after startup, even though
`3 * 0.3` is slightly less than `0.9` in floating-point arithmetic. An event
at 0.9004 s waits until 1.2 s. This applies to ADCS timelines, OBC commands
and timers, including `HoldFor` and the duration of an `ACEMonitor`.

`HoldFor` timing:

- A mode's conditions are checked on the tick the mode is entered, whatever
  transition entered it, so a `HoldFor` whose condition already holds counts
  from the entry, as `After` does. No transition fires on its mode's entry tick.
- Entering a mode restarts the `HoldFor` timers of its transitions. A timer on a
  transition that is active in both the old and the new mode keeps running, so
  a `HoldFor` from `"parent.*"` survives switches between the submodes, while a
  `HoldFor` from `"parent.child"` restarts each time that child is entered.
- A `HoldFor` transition that fires restarts its timer, like a timed transition.

## What happens on each step

When both clocks tick, the OBC runs first and sees the previous ADCS
update. FDIR runs first within the OBC and a trip ends OBC processing for
that tick. The ADCS applies any pending OBC command, then its own timeline
and hardware masks. It samples sensors and updates the estimator before
running the controller.

At the first tick there is no previous ADCS update. The OBC evaluates
attitude error and covariance using the estimator selected by the initial
ADCS mode, including the initial OBC binding and any ADCS timeline entry
due at zero. A mode-specific prior takes precedence over the subsystem
default. QUEST, TRIAD and REQUEST have no solution yet, so their placeholder
attitude cannot trigger an attitude-error check. This preview does not
consume a command or sensor reading. If the OBC selects another mode, that
mode processes the first sample.

```{image} /_static/diagrams/state_machine_step-light.svg
:class: only-light
:alt: Activity diagram. Every obc.N steps the OBC checks FDIR first, then telecommands, then Completion and After, then InFOV, then switches the new mode's hardware and the telecommand's, and passes the new mode's ADCS binding on. Every adcs.N steps the ADCS applies the OBC command, then its own timeline, then the new ADCS mode's hardware switches if the mode changed. Then the active controller runs.
```

```{image} /_static/diagrams/state_machine_step-dark.svg
:class: only-dark
:alt: Activity diagram. Every obc.N steps the OBC checks FDIR first, then telecommands, then Completion and After, then InFOV, then switches the new mode's hardware and the telecommand's, and passes the new mode's ADCS binding on. Every adcs.N steps the ADCS applies the OBC command, then its own timeline, then the new ADCS mode's hardware switches if the mode changed. Then the active controller runs.
```

## Example: checkout, detumble, Sun pointing and downlink

```{literalinclude} ../../../GenADCS/examples/learning_genadcs/state_machines.py
:language: python
:start-at: "# --- ADCS state machine"
:end-before: "# --- Print every mode change"
```

```{image} /_static/diagrams/state_machine_example-light.svg
:class: only-light
:alt: State-transition diagram for the example OBC state machine showing checkout, detumble, nominal (with nested sun_point and downlink submodes), and safe_mode. Transitions are labeled by trigger type: Timer After(300 s) from checkout to detumble; TC ENTER_NOMINAL (t = 2,400 s) and Condition RateBelow(0.015) & ~InEclipse() from detumble to nominal; Condition in_view & ~InEclipse() and ~in_view | InEclipse() between sun_point and downlink; Condition WheelAbove(0.5) from nominal.* to detumble; and wildcard TC ENTER_SAFE and FDIR AngularRateMonitor(max_rate=0.5) transitions to safe_mode.
```

```{image} /_static/diagrams/state_machine_example-dark.svg
:class: only-dark
:alt: State-transition diagram for the example OBC state machine showing checkout, detumble, nominal (with nested sun_point and downlink submodes), and safe_mode. Transitions are labeled by trigger type: Timer After(300 s) from checkout to detumble; TC ENTER_NOMINAL (t = 2,400 s) and Condition RateBelow(0.015) & ~InEclipse() from detumble to nominal; Condition in_view & ~InEclipse() and ~in_view | InEclipse() between sun_point and downlink; Condition WheelAbove(0.5) from nominal.* to detumble; and wildcard TC ENTER_SAFE and FDIR AngularRateMonitor(max_rate=0.5) transitions to safe_mode.
```

Over three orbits, the spacecraft leaves checkout after 300 s, detumbles until
the `ENTER_NOMINAL` command at 2,400 s, then switches between Sun pointing and
downlink as it passes over the Svalbard ground station:

```console
$ python GenADCS/examples/learning_genadcs/state_machines.py
Python: mode changes
  t =       0 s   OBC checkout           ADCS detumble
  t =     300 s   OBC detumble           ADCS detumble
  t =    2400 s   OBC nominal.sun_point  ADCS sun_point
  t =    7000 s   OBC nominal.downlink   ADCS downlink
  t =    7310 s   OBC nominal.sun_point  ADCS sun_point
  t =   12750 s   OBC nominal.downlink   ADCS downlink
  t =   13050 s   OBC nominal.sun_point  ADCS sun_point
```

The C++ and Rust backends print the same mode changes.

## Things to know

- **ADCS only.** A satellite without an OBC can still switch ADCS modes:
  give `ADCSStateMachine` a `timeline=[(t, "mode_name"), ...]`.
- **Hardware switches persist until changed.** Both coupled and split solvers
  apply the OBC mode's settings first, then the telecommand's. On entry to an
  ADCS mode, its settings apply last. A device omitted from a mask keeps its
  current setting. At startup the initial OBC settings apply even if a
  transition fires immediately.
- **Enabling a thruster fires it.** In an ADCS mode, `actuators={"*": True}`
  can start a burn even when the OBC just disabled the engine. Setup warns if
  a wildcard leaves a thruster enabled without a later explicit entry.
  Thrusters start off by default. Pass `enabled=True` for an initial burn.
  To leave firing decisions to the OBC, name only the groups the ADCS mode
  controls, for example `actuators={"reaction_wheels": True, "magnetorquers": True}`
  on a spacecraft with both groups. Adding `"thrusters": False` at the end
  of a wildcard mask also stops a scheduled burn on mode entry.
- **Priorities** order transitions within one trigger type only. `After`,
  `Completion` and `auto_target` count as one type.
- **Device keys.** On all three backends, `simulate()` resolves keys in
  dictionary order. A later key overrides an earlier one for every device
  they both select. For example, suppose the first two sensors are
  gyroscopes and the spacecraft has three reaction wheels.

  ```python
  from GenADCS.backends.python.hardware import ADCSMode

  mode = ADCSMode(
      "checkout",
      sensors={"Gyroscope": False, 0: True},
      actuators={"reaction_wheels": False, ("reaction_wheel", 0): True},
  )
  ```

  This disables all gyroscopes and reaction wheels, then enables the first
  of each. Other devices keep their settings. A sensor index counts from
  zero in `ADCSSubsystem.sensors`, across all sensor types. For an actuator,
  pair its index with `"reaction_wheel"`, `"magnetorquer"` or `"thruster"`
  to select the list.

  You can also use a device name, a class or class name, a sensor object,
  or an actuator group (`"reaction_wheels"`, `"magnetorquers"`,
  `"thrusters"`). Use `"*"` or `"all"` in either mask, `"sensors"` in
  a sensor mask or `"actuators"` in an actuator mask to select the entire
  list. These wildcards work on an empty list. Any other key that matches
  no device raises `ValueError` at setup.

The full example with imaging, star-tracker switching and FDIR is
`GenADCS/examples/other/hardware/OBC_subsystem/example_obc_state_machine.py`.
