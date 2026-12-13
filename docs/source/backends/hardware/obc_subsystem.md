# OBC Subsystem

The On-Board Computer (`OBCSubsystem`) executes the mission `StateMachine` and Fault Detection, Isolation, and Recovery (`FDIR`) every $N \ge 1$ simulation steps, and processes time-ordered telecommand timelines $(t_k, \text{cmd}_k, \text{goal}_k)$.

The `state_machine` is optional. Without one the OBC has no modes, so its `FDIR` and timeline have nothing to act on and the simulation runs as it does with no OBC.

Swath-cone (`InFOV`) triggers evaluate whether a WGS84 target $(\phi, \lambda, h)$ lies within the off-nadir cone $\theta \le \theta_{\max}$:

$$\cos\theta = \frac{\mathbf{r}_{\text{sat}} \cdot (\mathbf{r}_{\text{sat}} - \mathbf{r}_{\text{tgt}})}{\|\mathbf{r}_{\text{sat}}\| \, \|\mathbf{r}_{\text{sat}} - \mathbf{r}_{\text{tgt}}\|} \ge \cos\theta_{\max}.$$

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
