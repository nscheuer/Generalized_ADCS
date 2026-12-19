# Backend support and limitations

Choose a backend with `simulate(..., backend="Python")`, `"C"` for C++, or
`"Rust"`. The names are case-sensitive. Both `simulate()` and
`simulate_constellation()` also accept `"cpp"` and `"rust"`. Passing `"C++"`
or `"python"` raises `ValueError`. For a Python control law or attitude
estimator, select `"Python"`. C++ and Rust reject both kinds of callback
during setup.

## Python callbacks

| What you supply | Numba compiles the function | Call ordinary Python |
|---|---|---|
| [Control law](hardware/controllers/custom.md) | `CustomController(fn)` | `CustomController.from_python(fn)` |
| [Attitude update](hardware/custom_estimator.md) | `CustomEstimator(fn, ...)` | `CustomEstimator.from_python(fn, ...)` |

With JIT enabled, propagation stays compiled. The simulator calls an active
controller on ADCS ticks and an active estimator on sensor ticks. Attach a
custom estimator to `ADCSSubsystem`. Leave a mode's estimator unset to inherit
it. Assigning a custom estimator directly to a mode raises `NotImplementedError`.

Saved runs omit callback code. Use `result.to_inputs()`, reattach the original
controller or estimator, then pass the rebuilt arguments to `simulate()`.

Controllers request attitude and rate estimates by default. To supply
simulated truth, explicitly select `"ideal"` for each signal in
[`OnboardInputs`](hardware/obc_subsystem.md). Replay uses the recorded
selections and requires run configuration version 4.

(solver-backend-support)=
### Choosing an execution path

| Solver and configuration | Python | C++ and Rust |
|---|---|---|
| One satellite, coupled RK4 or DOP853 | Custom controller and subsystem estimator | Built-in laws only |
| One satellite, Keplerian orbit and RK4 attitude | Custom controller and subsystem estimator | Built-in laws only |
| Constellation, coupled RK4 | Keep callback memory per satellite. Use one subsystem estimator per satellite. | Built-in laws only |
| Constellation, DOP853 or split | Run one member at a time. Use one subsystem estimator per satellite. | Built-in laws only |
| Split attitude with `AdaptiveRK45AttitudePropagator` | Unimplemented | Unavailable |

For attitude feedback, configure an estimator or explicitly select the
ideal inputs required by the controller. Choosing an ideal attitude leaves
the rate source unchanged. Check
the first active command, held command, reset after a mode change and actuator
limits against independently calculated values. Test replay with the law
reattached, including any initial state it needs.

## Built-in models on all three backends

The four stages of an [attitude controller](hardware/controllers/index.md)
accept the following built-ins. A custom stage raises `NotImplementedError`
during setup, including in a state machine mode. For a different algorithm,
wrap the whole control law in `CustomController` on Python.

| Stage | Choices |
|---|---|
| Feedback | `MRPFeedbackLinearized`, `QuaternionPD` |
| Feedforward | `Passthrough` |
| Allocation | `L2Allocator`, `LInfinityAllocator`, `LPAllocator`, `QPAllocator` |
| Desaturation | `NoDesaturation`, `HoganSchaubManagement` |

- **[Augmented attitude filters](hardware/estimator.md).** Constant-rate
  propagation supports sensor biases only. Select dynamics to estimate
  inertia, residual dipole or external torque. Select the terms to include
  in `disturbance_torques`. None are included by default.
- **Pointing goals.** Use an exported goal class. All three backends reject
  subclasses with `NotImplementedError` during setup, even when they inherit
  `reference()` unchanged. To change the pointing axis, use `boresight` on
  [goals that support it](hardware/goals.md). For a new law, follow
  [Adding a pointing goal](../contributing/adding_a_goal.md).
- **Sensors.** Use built-in sensor types. The compiled sampler evaluates
  the built-in measurement models. It cannot call a Python override.
- **Fine Sun and Earth sensors.** Give each axis a field-of-view half-angle
  in radians greater than zero and at most π/2. All three backends enforce
  these bounds. An unavailable reading and a finite reading near the edge
  have different [filter behavior](hardware/estimator.md).
- **Sensor errors.** Supply a covariance matrix for Gaussian noise, or
  scalar `noise_variance` for `CoarseSunSensor`. Sensors accept
  [bias models](bias/index.md) except `AutonomousStarTracker`, which applies
  no bias.
- **Noise classes.** All three backends export `Noise`. The C++ package
  does not export `FlickerNoise`, `GaussMarkovNoise`, `GaussianWhiteNoise`,
  `QuantizationNoise` or `UniformNoise`. For portable sensor configurations
  use the sensor's covariance or variance argument.
- **Reaction wheel motors.** The optional [speed encoder](hardware/actuators.md)
  has its own bias and noise. Keep the motor's `bias` and `noise` at zero
  on the simulated satellite. Nonzero values raise `NotImplementedError` during setup.
  To model command uncertainty in a dynamics-based attitude filter, set
  its `control_noise` or set wheel `noise` on a separate
  [model satellite](hardware/satellite.md). Explicit `control_noise` takes
  precedence. These settings affect filter covariance only. Wheel `bias`
  must also be zero on the model.
- **Magnetorquers.** Keep `noise` and `bias` at zero and `misalignment` at
  `(0, 0, 0)`. Nonzero values raise `NotImplementedError`.
- **Forces and torques.** Pass built-in models in the `dynamics` argument of
  `simulate()`. Subclasses raise `TypeError` during dynamics preparation.
  If `Solver.dynamics` also lists models, the lists must match.
- **Thrusters.** Set `noise=0.0` on both the simulated and model satellite.
  Nonzero noise raises `NotImplementedError` at setup. Positive specific
  impulse (`isp`, seconds) is stored for reference. Mass stays constant
  and the simulation does not track propellant consumption.
- **Standalone noise.** Use `Noise(covariance=...)` for direct Gaussian
  samples on any backend. Python and Rust also expose
  `GaussianWhiteNoise(sigma)`. Each object starts at seed zero and keeps
  its own draw count.
  The flicker, Gauss–Markov, quantization and uniform parameter objects
  do not implement sampling: their `apply` raises `NotImplementedError`.
  Invalid parameters, such as a negative standard deviation or step size,
  raise `ValueError` when the object is created.
- **Orbit propagation.** Use a [coupled solver](solver/index.md) to integrate
  orbital forces or thrust. A split solver advances the orbit separately
  using two-body Keplerian propagation or SGP4. To apply only the torque of
  a thruster with nonzero thrust, set `Solver(ignore_thruster_force=True)`.
  The simulator warns that the orbit omits the thruster force.

## Hardware and estimator constraints

- **Wheel mounting, all backends.** Set `ReactionWheel.orientation` to the
  actual spin axis in body coordinates. Leave `misalignment=(0, 0, 0)`.
  Simulation setup rejects a nonzero offset with `NotImplementedError`
  ([#638](https://github.com/nscheuer/Generalized_ADCS/issues/638)).
- **Rust standalone attitude propagation.** Pass `RK4AttitudePropagator`
  to the split solver. Its Rust wrapper has no standalone `step()` method.
  The Python and C++ wrappers expose that method
  ([#638](https://github.com/nscheuer/Generalized_ADCS/issues/638)).

## Differences in the Python interface

The same call gives the same result on all three backends, with the
exceptions below
([#934](https://github.com/nscheuer/Generalized_ADCS/issues/934)).

- **`And` and `Or`, Rust.** Python and C++ take one sequence of at least two
  triggers, `And((a, b))`, and keep it as given. The Rust classes also accept
  the triggers as separate arguments, `And(a, b)`, and put the triggers of an
  `And` inside an `And` (or an `Or` inside an `Or`) directly into `triggers`.
  For code that runs on every backend, pass one sequence and combine nested
  triggers with `&` and `|`, which flatten in the same way on all three.
- **`nrlmsise00_density_geodetic`, C++.** The C++ function takes a tenth
  argument, `ap_array`, the seven-value storm-time Ap history. In Python and
  Rust only `nrlmsise00_density` takes it.
- **Base `AtmosphericModel`, C++.** `density` raises `NotImplementedError`
  on every backend. It is a static method in Python and Rust. In C++ it is an
  instance method and the base class has no constructor, so call
  `atmospheric_density(position_inertial_m, epoch_jd)` for the same error.
- **`DE421` observer, Rust.** `position_eci`, `velocity_eci` and `state_eci`
  take the keyword `observer` as a body name such as `"earth"`. Python and
  C++ also accept a body identifier there.
- **Sequential UKF and SRUKF options.** `alpha` and the arguments after it are
  keyword-only in Python and C++. Rust also accepts them by position, in the
  Python order.
- **Class hierarchy, Rust.** The Rust goal classes all derive directly from
  `Goal`. There is no `OrbitGoal` or `MagneticFieldGoal` base, and
  `CoordinateFMCGoal` is not a subclass of `CoordinateGoal`. In C++
  `MagneticFieldGoal` derives from `Goal`, not from `OrbitGoal`. The Rust
  `Goal` base has no `reference` method. Test for the concrete class, not
  with `isinstance` against an intermediate base.
