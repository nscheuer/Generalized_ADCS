# State machines

GenADCS has two state machines with different jobs:

- the **OBC state machine** decides *what the mission is doing*: checkout,
  detumbling, nominal operations, a downlink pass, safe mode;
- the **ADCS state machine** decides *how to point*: each ADCS mode pairs a
  goal (Sun, nadir, a ground target) with a controller and the sensors and
  actuators it needs.

Each OBC mode binds to an ADCS mode. When the OBC changes mode, it tells the
ADCS which mode, or which goal, to use next.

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
| `After(seconds)` | the source mode has been active this long. |
| `Completion()` | the source mode's own `duration` has run out. |
| `InFOV(lat, lon, max_off_nadir_deg)` | a ground point comes into view. `~InFOV(...)` fires when it leaves. |
| `FDIRTriggered(monitor)` | never on its own. It chooses where FDIR sends the satellite when a monitor trips in the source mode. |

`source` can be a mode name, `"parent.child"`, `"parent.*"` for every submode,
or `"*"` for any mode.

## What happens on each step

The order is fixed. FDIR comes first and, if it trips, nothing else happens
that step.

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
:end-before: "# --- Run"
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
- **Hardware switches stack, and the last one wins.** On the coupled path, the
  OBC mode's switches apply first, then the telecommand's. When the ADCS mode
  changes, its switches apply last. The split path applies the ADCS mode's
  switches first, then the OBC mode's, then the telecommand's.
- **Priorities** order transitions within one trigger type only.
- **Device keys** in `sensors={...}` and `actuators={...}` can be a class name
  (`"Magnetometer"`), a group (`"reaction_wheels"`, `"thrusters"`, `"*"`), a
  device's `name`,
  or the device object itself.

The full example with imaging, star-tracker switching and FDIR is
`GenADCS/examples/hardware/OBC_subsystem/example_obc_state_machine.py`.
