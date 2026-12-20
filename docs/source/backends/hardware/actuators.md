# Actuators

ADCS actuators convert commanded torques or dipole moments into physical spacecraft control torques:

- **ReactionWheel**: stores rotor angular momentum relative to the body, $h_w = I_w \Omega_w$, along spin axis $\hat{\mathbf{a}}_w$, and applies the commanded torque $\boldsymbol{\tau}_{\text{rw}} = u_w \hat{\mathbf{a}}_w$ to the body, with $\dot{h}_w = -u_w - I_w \left(\hat{\mathbf{a}}_w \cdot \dot{\boldsymbol{\omega}}_b\right)$, subject to maximum torque $\tau_{\max}$ and momentum saturation $|h_w| \le h_{\max}$ (see the mathematical model below).
- **Magnetorquer**: generates magnetic dipole moment $\mathbf{m} = m \, \hat{\mathbf{a}}_m$ ($|m| \le m_{\max}$), producing magnetic torque $\boldsymbol{\tau}_{\text{mtq}} = \mathbf{m} \times \mathbf{B}_{\text{body}}$.
- **Thruster**: produces thrust force $\mathbf{F}_t = F_t \hat{\mathbf{d}}_t$ and moment-arm torque $\boldsymbol{\tau}_t = \mathbf{r}_t \times \mathbf{F}_t$ about the center of mass.

Use built-in actuator instances with `simulate()`. For example, configure
a `ReactionWheel` directly and pass it in `ADCSSubsystem(reaction_wheels=[wheel])`.
At setup, each backend copies the dynamics inputs in device order. Subclass
methods cannot change the compiled actuator equations, so setup rejects
subclasses even when they keep the original class name. Custom controller
and estimator interfaces are unchanged.

For a tilted reaction wheel, set `orientation` to the **actual spin axis**
in body coordinates. For example, a tilt of $\alpha$ radians from +Z toward
+X gives `orientation=(sin(alpha), 0, cos(alpha))`. Leave `misalignment` at
`(0, 0, 0)`. Simulation setup rejects nonzero wheel offsets because the
propagator and allocator use the same installed axis.

## Measuring wheel speed

An encoder measures how fast the rotor spins relative to its housing. Attach one
to each physical wheel and select measured momentum for the onboard software.

```python
import GenADCS as g

encoder = g.WheelSpeedSensor(
    noise=0.02**2,  # variance of white reading noise, (rad/s)^2
    bias=g.RandomWalkBias(0.001, initial_value=0.01),
    resolution=0.005,  # rad/s per count
)
wheel = g.ReactionWheel(
    (0, 0, 0), (0, 0, 1), 1e-5, 0.001, 0.002, speed_sensor=encoder
)
inputs = g.OnboardInputs(wheel_momentum="measured")
outputs = g.ResultsFormat(wheel_speed_reading=True)
```

Use `wheel` in the spacecraft's `reaction_wheels` list. Pass `onboard_inputs=inputs`
and `resultsformat=outputs` to `simulate`. Each wheel owns a copy of its
encoder settings. The motor and encoder have separate `enabled` flags, so
the encoder can still report a coasting wheel after drive power is cut.

Each ADCS sample starts with signed speed $h/I_{\mathrm{rotor}}$ in rad/s.
The encoder applies scale error, adds the current bias and independent
Gaussian noise, then rounds to the nearest count (half counts away from
zero). A zero resolution skips rounding. `WheelSpeedSensor()` gives a
noiseless reading.

The first sample uses the initial bias. With `RandomWalkBias` the offset
then changes by $\sigma_b \sqrt{\Delta t}\,z$ per sample, where $\Delta t$
is the time between samples in seconds and $z$ is a fresh standard normal
draw. In this example the bias starts at 0.01 rad/s and its change over
100 seconds has a standard deviation of 0.01 rad/s. The reading noise has
a standard deviation of 0.02 rad/s each time. Use a scalar `bias` for a
fixed offset or `Bias` to combine diffusion, drift, bounds and scale error.
Each wheel has independent draws for its bias and its reading noise.
Changing the recording interval does not change those draws.

The controller and estimator multiply the same speed reading by the rotor
inertia each assumes. For example, at −100 rad/s a rotor with inertia
$1.05 \times 10^{-5}$ kg·m² stores −1.05 mN·m·s. A model using
$1.00 \times 10^{-5}$ kg·m² infers −1.00 mN·m·s even with a perfect encoder.
Passing `model_satellite=satellite` matches the hardware parameters while
retaining measurement errors. The physical wheel still obeys its actual limits.

See [onboard input timing](obc_subsystem.md) for the first OBC decision
and [attitude estimation](estimator.md) for prediction limits.

## Mathematical Model

For a **ReactionWheel** $w$ with unit spin axis $\hat{\mathbf{a}}_w \in \mathbb{R}^3$, rotor inertia $I_w$, torque limit $\tau_{\max}$, and momentum limit $h_{\max}$, the commanded reaction torque $u_w$ applied to the spacecraft body is saturated to $|u_w| \le \tau_{\max}$:

$$
\boldsymbol{\tau}_{\text{rw}, w} = u_w \hat{\mathbf{a}}_w, \qquad |u_w| \le \tau_{\max}
$$

The wheel angular momentum $h_w$ evolves with body angular acceleration $\dot{\boldsymbol{\omega}}_b$ as:

$$
\dot{h}_w = -u_w - I_w \left(\hat{\mathbf{a}}_w \cdot \dot{\boldsymbol{\omega}}_b\right)
$$

subject to momentum saturation $|h_w| \le h_{\max}$, with $\dot{h}_w = 0$ when $h_w \ge h_{\max}$ and $\dot{h}_w > 0$, or $h_w \le -h_{\max}$ and $\dot{h}_w < 0$. A wheel held at its limit applies none of its commanded torque to the body; its rotor keeps a constant speed relative to the body. Momentum clipped at the end of a step is returned to the body rate, so the total angular momentum is conserved.

For a **Magnetorquer** with unit dipole axis $\hat{\mathbf{a}}_m \in \mathbb{R}^3$ and dipole command $m$ saturated to $|m| \le m_{\max}$, the generated magnetic dipole $\mathbf{m} = m \, \hat{\mathbf{a}}_m$ interacts with the body-frame geomagnetic field $\mathbf{B}_b = R_{b \leftarrow i}(\mathbf{q}) \mathbf{B}_i$ to produce:

$$
\boldsymbol{\tau}_{\text{mtq}} = \mathbf{m} \times \mathbf{B}_b
$$

For both, `orientation` gives only the direction. When a simulation is prepared, each backend divides it by its length to get $\hat{\mathbf{a}}$ and raises `ValueError` if it is zero or not finite, so a pyramid wheel can be written as `(1, 1, 1)`. The rotor inertia, `max_torque`, `max_momentum` and `max_dipole` must be finite and positive; the constructors raise `ValueError` otherwise.

For a **Thruster** $t$ at body-frame position $\mathbf{p}_t$ with moment arm $\mathbf{r}_t = \mathbf{p}_t - \mathbf{r}_{\text{cm}}$, nominal unit direction $\hat{\mathbf{a}}_t$, Euler misalignment $(\phi_x, \phi_y, \phi_z)$, and thrust magnitude $F_t = \max(0, F_{\text{nom}, t} + b_t)$ when enabled, the effective unit thrust direction is $\hat{\mathbf{d}}_t = R_z(\phi_z) R_y(\phi_y) R_x(\phi_x) \hat{\mathbf{a}}_t$, yielding body-frame force and torque:

$$
\mathbf{F}_b = \sum_t F_t \hat{\mathbf{d}}_t, \qquad
\boldsymbol{\tau}_b = \sum_t \mathbf{r}_t \times \left(F_t \hat{\mathbf{d}}_t\right)
$$

## Schedule a fixed group with a minimum on-time

For a dedicated burn and coast simulation, plan the schedule before calling
`simulate()`. Give the helper **every thruster in the subsystem**, in order.
It fires all of them together or leaves all of them off. The longest minimum
in the group sets the lower limit. Opposed jets cancel body force by default.
Use `allow_side_force=True` to permit translation.

```python
from GenADCS import ADCSSubsystem, Thruster
from GenADCS.backends.shared.thruster_pulses import plan_thruster_pulses

jets = [
    Thruster((s * 0.2, 0, 0), (0, s, 0), thrust=0.1, isp=220.0)
    for s in (1.0, -1.0)
]
plan = plan_thruster_pulses(
    jets,
    [0.125, 0.125],
    minimum_on_time_s=[0.1, 0.15],
    interval_s=0.25,
    adcs_period_s=0.125,
)
adcs = ADCSSubsystem(thrusters=jets, state_machine=plan.state_machine, N=1)
```

Use a 0.125 s update period for this example. Each request falls below 0.15 s.
Both jets stay off. Each decision in `plan.pulses` reports a +Z shortfall of
0.005 N m s in `residual_Nms`. With `retry_once=True`, the first request
carries into the second interval. The pair fires from 0.25 to 0.50 s,
delivering 0.010 N m s one interval late. A combined request outside the
allowed range expires in full. Nothing carries beyond the last interval.
Sum `discarded_Nms` to count permanent losses without counting retries twice.

This helper builds its own modes without a controller. Use it for a single
unchanging group of enabled deterministic jets, with no other mode or OBC
commands. Pass the spacecraft's body-frame centre of mass in metres if it
differs from the origin. Keep hardware and configuration fixed throughout.
The numbers describe the plan. Use recorded thruster torque for actual delivery.
Intervals and firing edges must fall exactly on the ADCS grid in decimal
seconds. An off-grid cutoff raises an error. The helper does not allocate
torque between actuators or switch jets inside a solver step.


## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.actuators.reaction_wheel
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.actuators.magnetorquer
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::actuators

.. cpp:class:: ReactionWheel

   Reaction wheel actuator model with torque and angular momentum limits.

.. cpp:class:: Magnetorquer

   Magnetorquer actuator model generating magnetic dipole torque.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct ReactionWheel

   Reaction wheel actuator model with torque and angular momentum limits.

.. describe:: struct Magnetorquer

   Magnetorquer actuator model generating magnetic dipole torque.
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Magnetorquer <../python_reference/hardware/ADCS_subsystem/actuators/magnetorquer>
Reaction Wheel <../python_reference/hardware/ADCS_subsystem/actuators/reaction_wheel>
Thruster <../python_reference/hardware/ADCS_subsystem/actuators/thruster>
```

<!-- Python module pages: generated end -->
