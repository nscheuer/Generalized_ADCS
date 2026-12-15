# What is new in GenADCS 3.0

GenADCS 3.0 is version 0.3.0 of the package. It is a rewrite of the 0.2.x `ADCS` package: the import name is `GenADCS`, the model is configured with dataclasses, and one configuration runs on a Python, C++ or Rust backend. Read [Migrating from 0.2.x](migrating_from_0_2.md) before you port code. This page lists what is new and what changed in behaviour. Each item names the pull request that made the change, so you can read its discussion in the [GitHub repository](https://github.com/nscheuer/Generalized_ADCS).

## What 3.0 provides

- **One configuration, three backends.** `simulate(satellite, environment, dynamics, state, solver, backend="Python" | "C" | "Rust")` runs the same configuration on each backend. See {doc}`Learning GenADCS <../learning_genadcs/index>`.
- **Mission logic.** OBC and ADCS state machines with transition conditions (conditions on the estimate, the covariance, eclipse, Sun angle, timers and hold-for-duration) and FDIR monitors (#312, #328, #369). A mode can switch the estimator, and the estimate and covariance carry across the switch (#371).
- **Attitude determination.** QUEST and TRIAD as per-mode start-up estimators (#311, #344) and recursive QUEST, `AttitudeREQUEST` (#368).
- **Monte Carlo.** `simulate_mc` and `MonteCarloConfig` (#313). Concurrent runs now keep their own inputs and recording intervals (#406).
- **Your own controller.** `CustomController` takes a Numba function or, with `CustomController.from_python`, an ordinary Python callable on the Python backend (#314). See [custom controllers](../backends/hardware/controllers/custom.md).
- **Your own estimator.** Attach a [custom attitude estimator](../backends/hardware/custom_estimator.md) to the ADCS subsystem on the Python backend (#429). Use `CustomEstimator.from_python` to call ordinary Python at each sensor tick while the simulation loop stays compiled. Use `CustomEstimator` directly for a Numba kernel.
- **Environment.** IGRF-14, WMM2025 (#288) and CHAOS-8.7 magnetic fields, NRLMSISE-00 driven by recorded space-weather indices (#333), the tabulated SMAD atmosphere (#332) and DE421.
- **Star trackers.** Star catalogues, a Moon exclusion cone and a minimum star count (#341), and an Earth-limb clearance on every backend (#310).
- **Sun sensor.** Earth albedo (earthshine) on the coarse Sun sensor (#338).

## Restored from 0.2.x

These 0.2.2 capabilities were missing from early 3.0 builds and are back in all three backends. The pages describe what differs from 0.2.2.

| Capability | Pull request | Page |
| --- | --- | --- |
| Sentman free-molecular drag | #331 | [Drag model](../backends/dynamics/drag_model.md) |
| Constant torque and body-fixed (leak) force | #330 | [Constant torque](../backends/dynamics/constant_torque_model.md), [body-fixed force](../backends/dynamics/body_fixed_force_model.md) |
| Cartesian to Keplerian elements | #329 | [Orbital state](../backends/state/orbital_state.md) |
| SGP4 propagation from a TLE | #334 | [Orbital propagators](../backends/propagation/orbital_propagators.md) |
| GNSS pass-through and the orbit EKF | #335 | [Orbit estimator](../backends/hardware/orbit_estimator.md) |
| Magnetic-field pointing goals | #342 | [Goals](../backends/hardware/goals.md) |
| Per-wheel momentum targets for desaturation | #343 | [Hogan-Schaub desaturation](../backends/hardware/controllers/desaturation/hogan_schaub_desaturation.md) |
| Coordinate-goal boresight, noise offset and bounds, random circular orbit, top-level exports | #320 | [Goals](../backends/hardware/goals.md) |
| Sensor bias models on every sensor | #283 | [Bias](../backends/bias/index.md) |

## Behaviour changes

A result from 3.0 can differ from the same setup on 0.2.2 or on an earlier 3.0 build for the reasons below. A pull request marked "3.0 series" corrected an earlier 3.0 build; it does not change what 0.2.2 did.

### Conventions

- **Attitude quaternion.** The state stores `q_body_from_gcrf`, the rotation from inertial to body. 0.2.2 stored the body-to-inertial quaternion. Take the conjugate when you move a quaternion between them. See [Migrating](migrating_from_0_2.md).
- **Euler angles.** `quaternion_to_euler321` returns the 3-2-1 angles of the body relative to the inertial frame, the same as `EulerAnglePlot` (#357, #270). It applied the 0.2.2 formula to the new quaternion and returned the angles of the inverse attitude before. `MRPPlot` and `RodriguezPlot` plot the parameters of the body relative to the inertial frame (#270).
- **Epoch.** `OrbitalState.julian_date` is a UTC Julian date. Body positions from `OrbitalState.sun_position`, `moon_position` and `body_position` are in metres at the TDB epoch (#301).
- **Result files.** [Saved results](../learning_genadcs/saving_results.md) now include the run configuration and the initial hardware for each satellite (#467). The HDF5 schema numbers are still 5 for a single result and 6 for Monte Carlo. The new loader reads earlier files with those numbers. Older loaders cannot read the new configuration groups.

### Constants (3.0 series)

| Constant | Value | Pull request |
| --- | --- | --- |
| Earth gravitational parameter and J2 to J6 | EGM2008: GM 3.986004415e14 m³/s², J2 = 1.082626173852222e-3, zonal reference radius 6 378 136.3 m. `Earth().reference_radius` stays 6 378 137 m (WGS 84) for altitude, eclipse and limb geometry. | #366 |
| Earth rotation rate | 7.292115e-5 rad/s, the nominal mean angular velocity (WGS 84), in the atmosphere, the forward-motion-compensation goal and the OBC field-of-view condition | #363 |
| Solar radius | 695 700 km, IAU 2015 Resolution B3, in every eclipse test. The SRP shadow, the Sun-sensor visibility and the C++ and Rust OBC `InEclipse` condition used 696 340 km before. | #361 |
| Lunar GM in `LunisolarForceModel` | 4.902800076e12 m³/s², the DE421 value (4.9048695e12 before) | #362 |
| TDB - TT series | 0.001657 sin g + 0.000014 sin 2g seconds; the second coefficient was 0.000022 | #360 |

The C++ and Rust orbit EKFs now use the same EGM2008 gravity scaling as Python (#419). The circular orbit factory uses the simulation's Earth GM by default (#420). The benchmark checks GM and the product $J_2 R^2$ before timing (#421). Archived runs used an earlier reference field.

### Dynamics and actuators (3.0 series)

- **Reaction-wheel saturation.** The momentum of a saturated wheel is conserved in the split RK4 solver and at the end-of-step wheel clip. An initial wheel momentum above its limit becomes body rate instead of being dropped (#273). `CoupledDOP853Propagator` treats saturation as an event (#286).
- **Actuator axes.** A wheel or magnetorquer `orientation` that is not a unit vector is normalised. A zero or non-finite axis, a negative rotor inertia, a non-finite `max_torque` and an invalid `max_dipole` raise `ValueError` (#302).
- **Force and torque totals.** `total_force` and `total_torque` now include the actuators (#480). The [recorded fields](../backends/shared/simulationresult.rst) separate central gravity, environmental disturbances and the spacecraft's own actuation. Force vectors use the inertial frame and torques use the body frame.
- **Model selection.** Put the forces and torques in the `dynamics` argument of `simulate()`. A conflicting nonempty `Solver.dynamics` now raises `ValueError` (#450). Setup also checks that each requested controller stage has an implementation.
- **Split solver.** Choose a Keplerian or SGP4 orbit with RK4 or prescribed attitude. Use a coupled solver to apply additional forces to the orbit. For thruster torque alone, set `ignore_thruster_force=True` on the split solver and expect a warning (#300).
- **Forward-motion compensation.** `CoordinateFMCGoal` is real forward-motion compensation. It was a fixed tilt of arccos(1/`fmc_level`). `fmc_level` is any finite number of at least 1 (#359).
- **Drag.** `dynamics.forces` takes at most one drag force model and `dynamics.torques` at most one drag torque model. A second one raises `ValueError`; an earlier 3.0 build ignored it (#331). A Sentman force and torque pair share their parameters.
- **SGP4.** The [SGP4 and SDP4 propagator](../backends/propagation/orbital_propagators.md) runs on all three backends (#334). When fitting a TLE, a projected-area drag force or torque model can supply B\*. SGP4 uses its own drag law. A propagation error such as orbital decay raises `ValueError`.
- **Desaturation targets.** 3.0 checks each wheel's target at setup and raises `ValueError` if its absolute value exceeds `max_momentum` (#343). In 0.2.2, `MTQ_w_RW` already rejected a positive target component above the corresponding wheel limit. The `MTQ_w_RW_LP` warning concerned direction. If a body-frame target lay outside the span of the wheel axes, the controller projected it onto that span.
- **Integration guards.** `simulate()` checks the initial and accepted states for nonfinite values and positions inside the configured spherical body (#451). It can stop at a step between saved samples. This check does not locate the instant of surface contact.
- **Wheel alignment.** Setup rejects a nonzero `ReactionWheel.misalignment` that earlier builds silently ignored (#464).
- **Prescribed attitude.** The C++ split solver now runs the controller with `ReferenceAttitudePropagator` (#471). You can inspect the commands while the prescribed attitude remains in effect.

### Estimation (3.0 series)

- **Attitude prediction.** The five non-augmented attitude filters now use rigid-body dynamics between measurements by default (#425). Set `propagation="constant_rate"` on the estimator to keep the earlier 3.0 prediction model. See [Attitude estimation](../backends/hardware/estimator.md).
- **UKF tuning.** The augmented UKF and SRUKF now interpret `kappa=None` as `3 - n`, where `n` is the error-state dimension (#483). The six-state sequential, square-root and batched filters still default to zero.
- **UKF covariance reset.** After an attitude correction, the unscented filters use the exact SO(3) left Jacobian to transform the covariance, including cross-covariances with rate and any additional states (#482). A later correction can therefore give a different estimate, even at the same tick.
- **Star tracker dropouts.** The recursive attitude filters skip a tracker quaternion of four zeros and still use other readings at that tick (#515). A zero scalar component alone can represent a valid half turn.
- **Earth rotation.** C++ rounds the linear term in GMST82 before adding the offset, matching Python and Rust on platforms that fuse a multiply and an addition (#536).
- **Singular measurements.** The filters scale the innovation covariance to unit diagonal before testing the Cholesky pivots. A sequential filter skips a singular reading and warns. The batched UKF drops the failing sensor block and retains the usable blocks (#415).
- **Magnetometer bias.** For an unsaturated magnetometer with a fixed bias and a nonzero predicted field, the EKF and MEKF condition the two direction components on the radial reading. When the augmented MEKF estimates that bias it uses all three components. UKFs predict all three at each sigma point (#415). See [Attitude estimator](../backends/hardware/estimator.md).
- **UKF sigma points.** The sequential UKF, SRUKF and batched UKF shrink the sigma-point spread when the attitude sigma exceeds 58.6 degrees instead of clipping the attitude part of long sigma columns (#284). The Rust UKFs solve for the gain instead of inverting the innovation covariance (#285).
- **Augmented filters.** Prediction uses the change in wheel momentum over the sample interval (#452). A wheel held at its limit contributes zero reaction impulse. The recorded normalised estimation error squared (NEES) uses the six attitude and rate components, including when the filter estimates additional states.
- **State covariance.** The UKF and square-root UKF predictors reject a nonfinite input covariance, even for a zero-duration update (#465).
- **Sensor readings.** The accelerometer excludes solar and lunar gravity (#452). In sunlight a back-facing coarse Sun sensor retains a reading on C++ (#472). Its direct signal is zero. The reading can still include bias and noise.
- **Recorded trajectories.** Rust `sample_sensors` now accepts `AttitudeREQUEST` (#475).
- **Fine-sensor visibility.** UKFs use the actual Sun or Earth reading to decide visibility and take the circular mean of the predicted angles (#458). A sigma point outside the field of view no longer vetoes a valid reading.
- **Sensor order.** The Python MEKF and EKF apply sensor updates in the order of the sensor list (#308).
- **Fine Sun and Earth sensors.** Readings that are expected but missing are recorded (#304), and the filters can apply a no-reading update (#307) and a second-order underweighting (#306). Clipped coarse Sun sensor readings are treated as censored (#305). The sequential UKF and SRUKF now enable that underweighting by default. In the off-boresight regression run that starts 160° off, they get below 1° after 4 ticks instead of 105, with 0.096° error and a six-state NEES of 12.2 at tick 30 instead of 39.7° and 6.2 million. Pass `fine_sensor_underweighting=False` for the earlier behaviour.

### Mission logic (3.0 series)

- **Device masks.** A key in an ADCS mode, OBC mode or telecommand now selects the same devices on each backend (#466). Later keys override earlier ones. A key that selects no device raises `ValueError` unless it is a whole-inventory wildcard.
- **t = 0.** The OBC state machine steps first at t = 0, then the ADCS state machine, then the masks and the controller, on every backend and solver (#328). The Python separate solver runs the controller at step 0 (#269). An OBC event can change the ADCS mode and the sensors sampled on that same tick. If both machines switch a device, the entering ADCS mode applies its mask last (#426).
- **Timers.** A timed transition has its own clock, and a hold timer restarts when the state changes unless it is active in both states (#369, #328).

### Plots and viewer (3.0 series)

Body-frame error plots, the vector option, eigenvalue plots and the Close All window were fixed (#347). Viewer frames, UTC timestamps, vizlog channels and timeline boresights were fixed (#348). Viewer exports preserve the recorded eclipse fraction when available (#422).

## Not in 3.0

[Migrating from 0.2.x](migrating_from_0_2.md) lists the 0.2.x features that 3.0 does not provide.
