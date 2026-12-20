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

If several commands arrive before one OBC poll, each match enters its
destination mode. The OBC applies the mode's hardware switches followed by
the command's switches. Changes persist until another switch names the same
device. For example, disabling a wheel and then disabling a gyro on the same
poll leaves both off. A later ADCS mode entry can override those switches.

The [ADCS subsystem](adcs_subsystem.md) has a separate, fixed mode and
goal timeline. It executes on ADCS ticks, after any pending OBC mode and
goal commands. A scheduled goal can therefore replace a braking goal even
when fault protection selected the braking mode. This is the default.

To protect a recovery target, bind the safe mode to the required ADCS
mode or goal and set `inhibit_adcs_timeline=True` on the FDIR supervisor.

```python
from GenADCS.backends.python.hardware.OBC_subsystem import AngularRateMonitor, FDIR

fdir = FDIR([AngularRateMonitor(0.02)], safe_mode="safe", inhibit_adcs_timeline=True)
```

When a fault trips, the ADCS discards pending scheduled goals and mode
changes due through the OBC poll that clears the fault, including entries
due on that poll. Later entries run normally. The OBC can still command
the ADCS and exit recovery. Entering a mode named `safe` without a fault
does not block the schedule.

Check `goal_rate` and `commanded_wheel_torque` when testing a braking
maneuver. A goal change can leave both mode names unchanged.

## Pausing a simulation to send a command

Use `SimulationSession` when the next command depends on what happens
during the run. It runs the same solver once on a worker thread. Pausing
keeps the filter history, random draws, pending inputs, timers and
controller memory. Ordinary `simulate()` starts no session or worker.

The example below uses the `START` transition defined above. Pass the
satellite with that OBC installed and remove the example's scheduled
`START` so the decision is made during the run. The solver must cover at
least two seconds.

```python
from GenADCS import SimulationSession

obc.timeline.clear()
with SimulationSession(satellite, environment, dynamics, state, solver) as sim:
    snapshot = sim.advance_to(1.1)
    if snapshot.obc_mode == "idle":
        sim.send_command("START")
    result = sim.finish()
```

- `advance_to(t)` pauses immediately **before** the first OBC tick at or
  after `t` seconds. With the clocks above, the call pauses at 2 s.
  `advance_to(0)` permits commands before initialization of the first tick.
  A second request for the current tick returns the same snapshot.
  An earlier time or a request beyond the last OBC tick raises an error.
- `sim.telemetry` is the returned snapshot. It contains `time_s`,
  `obc_mode`, scalar-first quaternion `attitude`, body `rate` (rad/s),
  inertial `position` (m) and `velocity` (m/s), and `wheel_momenta` (N m s).
  These are read-only copies of simulation truth before the OBC decision.
  Use care when modeling ground decisions with limited measurements.
- `send_command("START")` schedules an arrival for the current tick.
  `send_command("START", time_s=3.5)` queues a future arrival. Before the
  first advance, the current time is zero. Commands must exist as triggers
  in this mission. Define their goal and hardware masks in advance. The
  command returns a sequence number. It does not force a mode switch.
- `advance_to` and `finish` resume processing. Fault protection has priority
  and can leave an arrival pending until another tick. At equal times the
  mission schedule precedes the subsystem schedule, then live arrivals
  follow in submission order. A command sent now follows already-due
  arrivals even when the clock rounds slightly below a decimal timestamp.
- `finish()` returns a normal simulation result. Leaving the context without
  finishing cancels the run. Use the session from the creating thread.
  Leave inputs unchanged while the session is open. It accepts decisions
  at pauses only, with no wall-clock deadline or background network input.

### Replay and command outcomes

When commands were submitted, `result.configuration["live_commands"]`
records satellite, sequence, name, submission and arrival times, handling
time and status. An applied command matched a transition, an ignored one
had no match in the active mode, and a pending one remained unprocessed
at the end. Times are in simulated seconds. The normal replay timeline
includes these arrivals after the original subsystem entries. The original
count is `result.configuration["pre_run_command_count"]`. The input satellite
is unchanged. For a rerunnable configuration, saving and reloading the
result and calling `rerun()` reproduces the run without a live source.
The usual restrictions for custom callbacks and model overrides apply.

### Selecting a constellation member

For a coupled RK4 constellation, select one recipient for the lifetime
of the session. Other members retain their own command schedules, even
if all members were built from the same satellite. Each snapshot is for
the selected member. It is not a synchronized observation of the fleet.

```python
with SimulationSession.for_constellation(
    satellites, environment, dynamics, states, solver, recipient="sat_001"
) as sim:
    sim.advance_to(1.1)
    sim.send_command("START")
    fleet_result = sim.finish()
```

## Swath and timing

Swath-cone (`InFOV`) triggers evaluate whether a WGS84 target $(\phi, \lambda, h)$ lies within the off-nadir cone $\theta \le \theta_{\max}$:

$$\cos\theta = \frac{\mathbf{r}_{\text{sat}} \cdot (\mathbf{r}_{\text{sat}} - \mathbf{r}_{\text{tgt}})}{\|\mathbf{r}_{\text{sat}}\| \, \|\mathbf{r}_{\text{sat}} - \mathbf{r}_{\text{tgt}}\|} \ge \cos\theta_{\max}.$$

A direct visibility transition, like a Boolean condition, cannot leave a
mode on the poll that just entered it. If a timer enters coast at 2 s and
the target is already visible, the first visibility exit is at 3 s on a
1 s OBC clock. A continuously true `HoldFor` still starts timing on entry.
Conditions of the initial mode can fire on the first poll.

## Mode bindings

The simulator reads three case-sensitive keys in `Mode.bindings`.

- `adcs` selects a mode by name, a goal object, or a pair `(mode_name, goal)`.
- `sensors` and `actuators` each take a device mask, for example `{"actuators": {"main": False}}`.

An OBC state machine supports top-level modes and one level of submodes.
A submode inherits each omitted key separately from its parent.
If a submode contains another mode, simulation preparation reports the
unsupported path. Move the inner modes up one level and update their
transition targets and bindings.
The simulator warns about `sensor`, `actuator`, `goal` and capitalization mistakes.
It ignores these keys during simulation and leaves other metadata alone.
For example, `{"actuator": {"main": False}}` leaves the thruster enabled if it was already on.
The diagram can display `goal`, but only `adcs` commands that goal.

## Pointing-error persistence

Leave `modes=None` to monitor every mode. To limit coverage, list exact
mode names. For example, `mission` covers all its submodes, `mission.track`
selects one submode, and `track` matches each leaf with that name. Transition
patterns such as `mission.*` do not expand here. Setup rejects any entry
that matches no state, even when other entries match.

An `ACEMonitor` measures continuous time above its threshold. A mode change
preserves that interval if both modes are in the monitor's scope. For example,
a monitor covering both `acquire` and `track` with a two-second duration
trips at 2 s if the pointing error stays high from 0 s and the mode changes
at 1 s. Leaving its scope, a missing reading, a reading at or below the
threshold or a latched fault clears the interval.

When any fault trips, the OBC enters its recovery mode and suspends all
FDIR monitors until a transition to a different state clears the latch.
An overspeed monitor therefore cannot trigger a second fault while the
spacecraft stays in that recovery mode.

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
epsilon. The same comparison treats timed transition deadlines such as
$0.3 + 0.6$ and $0.9$ seconds as tied. Telecommands are sorted by the
stored arrival time before polling. In binary64, `0.3 + 0.6` sorts before
`0.9` even when both are due on the same tick. Use one shared timestamp
when commands must follow the equal-time precedence rule.

## What the flight software can see

Pass an `OnboardInputs` selection to `simulate`, `simulate_constellation`,
`simulate_mc` or a simulation session. For example, to test a controller
with a real attitude filter, a perfectly known orbit and ideal wheel readings,
add this argument to the simulation.

```python
from GenADCS import OnboardInputs

inputs = OnboardInputs(orbit="ideal", wheel_momentum="ideal")
# Pass onboard_inputs=inputs alongside the usual simulation arguments.
```

| Input | Default in `OnboardInputs()` | Explicit alternative |
| --- | --- | --- |
| `attitude` | Active estimator's quaternion | `"ideal"` gives the simulated orientation |
| `angular_rate` | Active rate estimate or an available gyro reading for a determination method | `"ideal"` gives the simulated body rate |
| `orbit` | Navigation prior or latest solution | `"ideal"` gives the simulated position and velocity |
| `wheel_momentum` | No telemetry | `"measured"` uses wheel encoders, `"ideal"` supplies simulated rotor momentum |

Each choice is independent. An ideal orbit leaves the attitude and rate
estimates in use. A fixed quaternion controller can work without an orbit.
For an idealized pointing experiment without an estimator, set
`attitude="ideal"` and `angular_rate="ideal"` and supply the other signals
the experiment needs. A passive spacecraft needs none of these choices.

Hardware knowledge is a separate question. Passing `model_satellite=satellite`
gives the onboard models the spacecraft's hardware parameters. It cannot supply
a missing orbit, attitude, rate or wheel reading. Choose a wheel source
at setup if a consumer in any mode needs momentum. For `"measured"`, fit
each physical wheel with a [speed sensor](actuators.md). The OBC reads
the last completed sample. The controller can use a new reading later
on the same tick.
At time zero the OBC runs before the first sensor sample. A comparison
waiting for a wheel encoder or a gyro used by QUEST, TRIAD or REQUEST is
unknown, even with `on_missing="raise"`. It cannot trip a fault monitor,
fire a transition or start a `HoldFor` timer by itself. At the next OBC
tick a missing reading, for example from a disabled sensor, follows
`on_missing` as usual. This startup rule does not postpone checks for a
missing attitude, navigation solution, covariance or reference rate.

An attitude estimator can wait for a configured receiver's first fix
under either policy. This exception applies to the estimator itself.
With `on_missing="raise"`, a controller or OBC condition that needs the
missing orbit still stops the run. To inhibit those actions instead, choose
`on_missing="inhibit"`. Unknown comparisons cannot select a mode, and a
dependent controller requests zero until it has the inputs it needs.
Independent telecommands, valid alternative transitions and sensor-only
controllers can still run. A numerical estimator failure follows the separate
fault policy below. The OBC uses the prior or the most recent completed
update. A controller can use a measurement made later on that same tick.

For example, B-cross can change the magnetic dipole while an attitude
filter waits for its first GNSS fix. If those commands cannot be replayed,
the filter starts from its prior at the fix and uses the current readings.
With constant commands it predicts over the full wait. This [startup
rule](estimator.md) applies only before the first attitude update. It
cannot reset a running or failed filter.

For a fleet, pass one selection or a list with one per member. The saved run
configuration records the selection for replay. Physics, sensor generation
and truth logs continue to use the simulated state.

Omitting `onboard_inputs` or passing `None` is equivalent to `OnboardInputs()`.
To change the sources for a saved run, call `to_inputs()`, replace the
`onboard_inputs` entry and start a new simulation. This requires
run configuration version 4.

## Body rate for transitions and fault monitors

`RateAbove`, `RateBelow` and `AngularRateMonitor` compare the magnitude of
the onboard body rate. `RateErrorAbove` and `RateErrorBelow` subtract the
goal rate before taking the magnitude. With an active rate filter, the OBC
uses the prior of the selected ADCS mode at time zero, then the last
completed estimate. The OBC runs before sensor sampling, so a gyro update
can change the decision on the next OBC tick at the earliest. Older runs
used the simulated body rate and may switch modes at different times.

QUEST, TRIAD and REQUEST have no rate prior. An enabled gyro can supply a
rate before the first attitude solution, starting at the OBC tick after the
sample. Without a finite gyro reading on the last sample, rate comparisons
are unavailable. A moving free-roll reference also needs an attitude fix.
A failed filter leaves these comparisons unavailable. Use `EstimatorFailed()`
for recovery. A mode without a rate estimate needs an explicit ideal rate
if it uses a rate condition.

### When a reading is unavailable

An unavailable comparison stays unknown under `Not`. For example,
`Not(ACEAbove(0.1))` cannot establish that the pointing error is small
before the first attitude solution. A missing reading breaks a continuous
`HoldFor` interval. An independent true alternative in an OR condition
can still trigger a transition. A measured rate of zero is a valid reading.

Use `Unavailable(condition)` for an explicit recovery transition. For example,
`Unavailable(RateBelow(0.1))` is true when the rate comparison cannot be
made. A known rate above or below the threshold makes this trigger false.
`~Unavailable(condition)` tests whether the answer is known.

The wrapper checks the result of the entire expression. A true alternative
in an OR makes the answer known even if the other comparison lacks a reading.
`HoldFor(Unavailable(RateBelow(0.1)), 2.0)` requires two seconds of
continuous unavailability. This trigger handles its own comparison only.
Other consumers still follow `on_missing`. The trigger checks availability
at the decision time and does not measure the age of a sample.

With the default `on_missing="raise"`, an unresolved comparison stops
the run even if a later transition can fire. The OBC checks general
conditions in descending priority, breaking ties in declaration order.
For example, to leave acquisition when pointing error falls below 0.1 rad
and enter safe mode when that error is unavailable, check recovery first.

```python
from GenADCS.backends.python.hardware import ACEBelow, Transition, Unavailable

aligned = ACEBelow(0.1)
transitions = [
    Transition("acquire", "safe", Unavailable(aligned), priority=1),
    Transition("acquire", "point", aligned),
]
```

To make the two conditions work in either order, use
`~Unavailable(aligned) & aligned` for the transition to `point`.
It evaluates to false when the error is unknown. Use this form also
when the recovery transition must wait for a `HoldFor` timer.

Wheel saturation fractions use the controller model's momentum limits.
The physical wheels still saturate at the spacecraft's actual limits.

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
  returns. With explicit inputs, ideal feedback alone cannot make
  `EstimatorValid()` true. Older runs with implicit sources count a mode
  without an estimator as valid unless a fault is outstanding.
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
