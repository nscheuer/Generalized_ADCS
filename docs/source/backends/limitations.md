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

(solver-backend-support)=
### Choosing an execution path

| Solver and configuration | Python | C++ and Rust |
|---|---|---|
| One satellite, coupled RK4 or DOP853 | Custom controller and subsystem estimator | Built-in laws only |
| One satellite, Keplerian orbit and RK4 attitude | Custom controller and subsystem estimator | Built-in laws only |
| Constellation, coupled RK4 | Keep callback memory per satellite. Use one subsystem estimator per satellite. | Built-in laws only |
| Constellation, DOP853 or split | Run one member at a time. Use one subsystem estimator per satellite. | Built-in laws only |
| Split attitude with `AdaptiveRK45AttitudePropagator` | Unimplemented | Unavailable |

For a controller that uses attitude feedback, set an estimator explicitly.
When there is no estimator the controller can receive simulated truth. Check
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
  inertia, residual dipole or external torque.
- **Pointing goals.** Use an exported goal class. All three backends reject
  subclasses with `NotImplementedError` during setup, even when they inherit
  `reference()` unchanged. To change the pointing axis, use `boresight` on
  [goals that support it](hardware/goals.md). For a new law, follow
  [Adding a pointing goal](../contributing/adding_a_goal.md).
- **Sensors.** Use built-in sensor types. The compiled sampler evaluates
  the built-in measurement models. It cannot call a Python override.
- **Sensor errors.** Supply a covariance matrix for Gaussian noise, or
  scalar `noise_variance` for `CoarseSunSensor`. Sensors accept
  [bias models](bias/index.md) except `AutonomousStarTracker`, which applies
  no bias.
- **Reaction wheels.** Keep `bias` and `noise` at zero on the simulated
  satellite. Nonzero values raise `NotImplementedError` during setup.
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
  samples in Python. The flicker, Gauss–Markov, quantization, uniform and
  white-noise parameter objects do not implement standalone sampling.
  Disturbance models that accept `GaussianWhiteNoise` still use its
  standard deviation.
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
- **Augmented filters, all backends.** The augmented MEKF, UKF and square-root
  UKF use their own process models. The plain-filter options `propagation`,
  `disturbance_torques` and `control_noise` do not configure them
  ([#616](https://github.com/nscheuer/Generalized_ADCS/issues/616)).
- **Rust batched UKF.** An update accepts at most 256 scalar rows in the
  stacked measurement. A three-axis gyro contributes three rows. Fine Sun and
  Earth updates run separately. Exceeding the limit raises an error. The
  innovation covariance buffer alone allocates 512 KiB per batched update
  ([#640](https://github.com/nscheuer/Generalized_ADCS/issues/640)).
- **Rust standalone attitude propagation.** Pass `RK4AttitudePropagator`
  to the split solver. Its Rust wrapper has no standalone `step()` method.
  The Python and C++ wrappers expose that method
  ([#638](https://github.com/nscheuer/Generalized_ADCS/issues/638)).
