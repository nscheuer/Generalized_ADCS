# OBC Subsystem

The On-Board Computer (`OBCSubsystem`) executes the mission `StateMachine` and Fault Detection, Isolation, and Recovery (`FDIR`) every $N \ge 1$ simulation steps, and processes time-ordered telecommand timelines $(t_k, \text{cmd}_k, \text{goal}_k)$.

The `state_machine` is optional. Without one the OBC has no modes, so its `FDIR` and timeline have nothing to act on and the simulation runs as it does with no OBC.

## Defining rules and scheduling commands

Build the modes and transitions before constructing the mission. Constructor
lists are copied into tuples. A mode's bindings, its sensor and actuator
masks, and the FDIR rules are read-only. To change a rule, construct a new
mode or state machine. This applies to the Python interface for all three
backends.

A `Telecommand` trigger defines what a mode does when that command arrives.
The time of arrival belongs to the editable OBC schedule.

```python
from GenADCS.backends.python.hardware import (
    Mode, OBCStateMachine, OBCSubsystem, Telecommand, Transition,
)

mission = OBCStateMachine(
    initial="idle",
    modes=[Mode("idle"), Mode("track")],
    transitions=[Transition("idle", "track", Telecommand("START"))],
)
obc = OBCSubsystem(state_machine=mission, N=4)
obc.timeline.append((1.1, "START"))
```

Pass `obc` to the satellite. With a 0.25 s integration step, the first OBC
tick at or after 1.1 s is 2 s. If the new mode commands the ADCS and the
ADCS ticks every three steps, it receives that command at 2.25 s.

Before another run, use `obc.timeline[0] = (2.1, "START")` to reschedule
the command, `obc.timeline[:] = entries` to replace the schedule, or
`obc.timeline.clear()` to remove it. Both `mission.timeline` and
`obc.timeline` accept `(time_s, command)` or `(time_s, command, goal)`.
They own independent copies of their input lists. For equal times the
mission entries precede the subsystem entries, preserving order within each
schedule. Each simulation takes a snapshot at preparation. Editing the
list from a callback affects the next run only.

The [ADCS subsystem](adcs_subsystem.md) has a separate, fixed mode and
goal timeline. It executes on ADCS ticks.

## Swath and timing

Swath-cone (`InFOV`) triggers evaluate whether a WGS84 target $(\phi, \lambda, h)$ lies within the off-nadir cone $\theta \le \theta_{\max}$:

$$\cos\theta = \frac{\mathbf{r}_{\text{sat}} \cdot (\mathbf{r}_{\text{sat}} - \mathbf{r}_{\text{tgt}})}{\|\mathbf{r}_{\text{sat}}\| \, \|\mathbf{r}_{\text{sat}} - \mathbf{r}_{\text{tgt}}\|} \ge \cos\theta_{\max}.$$

## Mode bindings

The simulator reads three case-sensitive keys in `Mode.bindings`.

- `adcs` selects a mode by name, a goal object, or a pair `(mode_name, goal)`.
- `sensors` and `actuators` each take a device mask, for example `{"actuators": {"main": False}}`.

A submode inherits each omitted key separately from its parent.
The simulator warns about `sensor`, `actuator`, `goal` and capitalization mistakes.
It ignores these keys during simulation and leaves other metadata alone.
For example, `{"actuator": {"main": False}}` leaves the thruster enabled if it was already on.
The diagram can display `goal`, but only `adcs` commands that goal.

## Timed transitions

`After`, `Completion` and a `Mode` with `duration` and `auto_target` each keep
their own clock $t_{0,i}$ and become due on the first OBC tick with
$t \ge t_{0,i} + d_i$. With $S_i$ the set of leaf modes the transition is
declared on (one leaf, all submodes of a parent, or every mode for `"*"`), a
switch from leaf $p$ to leaf $q$ sets

$$t_{0,i} \leftarrow \begin{cases} t_{0,i} & p \ne q,\ p \in S_i,\ q \in S_i \\ t & \text{otherwise, if } q \in S_i \end{cases}$$

so a clock on a parent runs across its submode switches and a clock on a leaf
restarts on each entry. A transition that fires also restarts its own clock.
`HoldFor` timers and an `After` inside a condition follow the same rule. When
several timed transitions are due on one tick, the highest priority wins.
Ties go to the earlier deadline, then to the earlier $t_{0,i}$, then to
declaration order. An `auto_target` has priority zero and comes after explicit
transitions in declaration order.

All three backends allow for floating-point roundoff when checking OBC and
ADCS deadlines. At elapsed time $t$, a deadline $D$ is due if
$D - t \le 4 \epsilon |t|$, where $\epsilon = 2^{-52}$ is binary64 machine
epsilon. The same comparison treats deadlines such as $0.3 + 0.6$ and $0.9$
seconds as tied. Two genuinely different deadlines can fall on the same tick
and still be ordered by time.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.OBC_subsystem.obc_subsystem
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.OBC_subsystem.fdir
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.OBC_subsystem.state_machine
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::obc

.. cpp:struct:: OBCSubsystem

   On-Board Computer executing the state machine and FDIR every N steps.

   .. cpp:function:: OBCSubsystem(std::shared_ptr<StateMachine> state_machine = nullptr, std::shared_ptr<FDIR> fdir = nullptr, int N = 1, std::vector<TimelineEntry> timeline = {})

      Construct an OBCSubsystem with optional state machine, FDIR, cadence N, and timeline.

.. cpp:class:: FDIRMonitor

   Base class for compiled FDIR monitors.

.. cpp:class:: AngularRateMonitor

   Trigger an FDIR fault when body angular rate magnitude exceeds max_rate (rad/s).

.. cpp:class:: WheelSaturationMonitor

   Trigger an FDIR fault when the most saturated reaction wheel exceeds max_fraction of its momentum capacity.

.. cpp:class:: ACEMonitor

   Trigger an FDIR fault when attitude control error exceeds max_ace (rad). ``duration`` debounces the fault (the error must stay above ``max_ace`` for at least ``duration`` seconds), and ``modes`` restricts the monitor to the listed OBC modes.

.. cpp:class:: CovarianceMonitor

   Trigger an FDIR fault when the estimator covariance trace(P) exceeds max_trace.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct OBCSubsystem

   On-Board Computer executing the state machine and FDIR every ``N`` steps.

   :field state_machine: Optional ``StateMachine``.
   :field fdir: Optional ``FDIR`` supervisor.
   :field N: Execution cadence in steps.
   :field timeline: Telecommand timeline entries.

.. describe:: trait FDIRMonitor

   Trait implemented by FDIR monitors.

.. describe:: struct AngularRateMonitor

   Trigger an FDIR fault when body angular rate magnitude exceeds ``max_rate`` (rad/s).

   :field max_rate: Maximum allowed angular rate magnitude (rad/s).
   :field name: Monitor name.
   :field target_mode: Optional target mode on fault.

.. describe:: struct WheelSaturationMonitor

   Trigger an FDIR fault when the most saturated reaction wheel exceeds ``max_fraction`` of its momentum capacity.

   :field max_fraction: Maximum allowed wheel saturation fraction.
   :field name: Monitor name.
   :field target_mode: Optional target mode on fault.

.. describe:: struct ACEMonitor

   Trigger an FDIR fault when attitude control error exceeds ``max_ace`` (rad).

   :field max_ace: Maximum allowed attitude control error (rad).
   :field name: Monitor name.
   :field target_mode: Optional target mode on fault.
   :field duration: Debounce window in seconds; ``0.0`` trips on the first exceedance.
   :field modes: Optional OBC modes the monitor is evaluated in; ``None`` evaluates it in every mode.

.. describe:: struct CovarianceMonitor

   Trigger an FDIR fault when the estimator covariance trace(P) exceeds ``max_trace``.

   :field max_trace: Maximum allowed covariance trace.
   :field name: Monitor name.
   :field target_mode: Optional target mode on fault.
```

:::

::::
