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

## Attitude estimator health

By default, `simulate()` stops on a detected numerical failure. To model
onboard recovery, set `estimator_failure` on an `OBCSubsystem` with a state
machine. Define any transition to a backup mode in the mission.

| `estimator_failure` | Detected numerical failure | Loss of a determination solution |
| --- | --- | --- |
| `"raise"` (default) | Stop the simulation with an error. | Request zero and retry on later samples. |
| `"zero"` | Block the failed filter and request zero. | Request zero and retry. |
| `"hold"` | Block the failed filter and hold briefly, then request zero. | Hold briefly, then request zero while retrying. |

For `"hold"`, set `estimator_hold_ticks` to a positive integer. The first
failed **ADCS** update counts as tick one. Leave it at zero for the other
policies.
A hold ends when the solution recovers, the controller changes or the
tick limit expires. Hardware masks and actuator limits still apply.
These rules cover wheel torque and magnetic dipole requests from controllers
that use the estimate. B-dot and B-cross continue to use their sensor
readings. During first acquisition there is no command to hold, so
estimate-dependent requests are zero.

- **Acquisition and loss.** QUEST, TRIAD and REQUEST can lack the geometry
  for a solution. Their missing attitude covariance is an all-NaN $3 \times 3$
  block. Before the first fix, `EstimatorValid()` and `EstimatorFailed()` are
  both false. Losing a fix sets `EstimatorFailed()` until a usable solution
  returns. A mode without an estimator still counts as valid for truth
  feedback unless a previous fault is outstanding.
- **Numerical failure.** The post-update checks reject a zero or non-finite
  quaternion, non-finite rates or augmented states, non-finite entries in
  the required covariance block and variances below $-10^{-12}$. A large
  finite uncertainty alone is a separate condition for `CovarianceAbove`
  or `CovarianceMonitor`. Configuration errors and arbitrary exceptions
  from solvers or user callbacks can still stop the simulation.
- **Recovery.** A blocked filter needs a different estimator or entry to an
  ADCS mode with `reset_estimator=True`. The new estimator uses its own
  prior. The fault clears on a successful update, so switching modes or
  disabling estimation alone cannot clear it.

The OBC observes the latest completed ADCS update. `HoldFor` measures
seconds starting when the OBC first observes its condition. A fault that
clears between OBC ticks can go unseen. See the
{doc}`backup mode example </learning_genadcs/state_machines>`.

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

   .. cpp:function:: OBCSubsystem(std::shared_ptr<StateMachine> state_machine = nullptr, std::shared_ptr<FDIR> fdir = nullptr, int N = 1, std::vector<TimelineEntry> timeline = {}, std::string estimator_failure = "raise", int estimator_hold_ticks = 0)

      Construct the OBC with its state machine, FDIR, cadence, timeline and estimator failure policy.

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
   :field estimator_failure: ``EstimatorFailure::Raise`` (default), ``EstimatorFailure::Zero`` or ``EstimatorFailure::Hold(ticks)``.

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
