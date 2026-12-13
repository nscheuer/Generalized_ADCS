# ADCS Subsystem

The `ADCSSubsystem` aggregates the spacecraft's attitude sensors, actuators (reaction wheels and magnetorquers), attitude estimator, attitude/detumbling controllers, pointing goals, and ADCS mode state machine.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.adcs_subsystem
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.state_machine
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware

.. cpp:struct:: ADCSSubsystem

   Attitude Determination and Control System subsystem container.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct ADCSSubsystem

   Attitude Determination and Control System subsystem container.
```

:::

::::

## Goal schedules (`GoalList`)

`GoalList` switches pointing goals at given times, like 0.2.2's `GoalList`.
It builds an `ADCSStateMachine` with one mode and a Goal-only `timeline`, so
every backend runs the schedule natively. Each backend's `hardware` package
exports its own `GoalList`.

```python
from GenADCS.backends.python.hardware import GoalList

gl = GoalList({jd0: NadirGoal(), jd0 + 600 / 86400: SunGoal()}, time_units="julian_date")
adcs = ADCSSubsystem(..., state_machine=gl.adcs_state_machine(controller, state.orbit.julian_date))
```

| `time_units` | Plain number keys mean |
|---|---|
| `"seconds"` (default) | Seconds after `start_julian_date`, or after the run start if none is given |
| `"julian_date"` | Absolute UTC Julian date, the scale of `OrbitalState.julian_date` |
| `"centuries"` | Julian centuries since J2000 on TT (0.2.2's unit), `jd_tt = 2451545 + 36525 T` |

A `datetime` key is always an absolute UTC epoch (naive means UTC).
Centuries are on TT, as in 0.2.2, and are moved to UTC with the backend's
leap-second table (TT − UTC = 69.184 s since 2017), so they work from 1972
on. Otherwise days are 86400 s, as in the simulation loop.

- **Active goal.** At time `t` the goal with the latest time `t_i <= t` is
  active. Before the first time, the first goal is active. An empty list
  means `NoGoal`.
- **Epochs before the start.** The latest goal at or before the run start
  becomes the mode's goal at `t = 0`.
- **Duplicates.** Two keys at the same time after conversion raise
  `ValueError`. `add_goal` replaces only an entry at the same converted time.
  Two entries 0.4 ms apart stay distinct, even when added separately.
- **Conversion.** A Julian date near 2026 has about 40 µs between adjacent
  representable values. We recover a whole millisecond only when converting
  it back gives the identical Julian date. Set `start_julian_date` when
  mixing elapsed seconds and absolute dates so insertion, lookup and
  simulation all use the same origin. Seconds and UTC datetimes keep
  their finer resolution. TT centuries allow one last-place error when
  converting back to seconds. Use elapsed seconds for precise scheduling.
- **Tick comparisons.** The solver, ADCS and OBC allow for binary roundoff
  within four times machine epsilon times the elapsed time. With 0.3 s
  ticks, a 0.9 s switch is due at the third tick after startup. A 0.9004 s
  switch waits until 1.2 s. A real final partial step is recorded once.
  Roundoff at an exact endpoint adds no extra sample.
- **Cadence.** Switches happen on ADCS ticks (`ADCSSubsystem(N=...)`). With
  `N > 1` a switch waits for the next tick, and of several entries due on one
  tick the last one wins.
- **With your own state machine.** `gl.timeline(jd0)` returns
  `[(elapsed_s, goal), ...]` to append to an existing `timeline`. An
  OBC-commanded mode change resets the goal to that mode's default until the
  next entry.

```{eval-rst}
.. automodule:: GenADCS.backends.shared.goal_list
   :members:
   :undoc-members: false
   :show-inheritance:
```
