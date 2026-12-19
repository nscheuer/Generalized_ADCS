# What is new in GenADCS 3.0

GenADCS 3.0 is version 0.3.0 of the package. It is a rewrite of the 0.2.x `ADCS` package: the import name is `GenADCS`, the model is configured with dataclasses, and one configuration runs on a Python, C++ or Rust backend. Read [Migrating from 0.2.x](migrating_from_0_2.md) before you port code. This page lists what is new and what changed in behaviour. Each item names the pull request that made the change, so you can read its discussion in the [GitHub repository](https://github.com/nscheuer/Generalized_ADCS).

## What 3.0 provides

- **One configuration, three backends.** `simulate(satellite, environment, dynamics, state, solver, backend="Python" | "C" | "Rust")` runs the same configuration on each backend. See {doc}`Learning GenADCS <../learning_genadcs/index>`.
- **Mission logic.** OBC and ADCS state machines with transition conditions (conditions on the estimate, the covariance, eclipse, Sun angle, timers and hold-for-duration) and FDIR monitors (#312, #328, #369). A mode can switch the estimator, and the estimate and covariance carry across the switch (#371).
- **Attitude determination.** QUEST and TRIAD as per-mode start-up estimators (#311, #344) and recursive QUEST, `AttitudeREQUEST` (#368).
- **Monte Carlo.** `simulate_mc` and `MonteCarloConfig` (#313). Concurrent runs now keep their own inputs and recording intervals (#406).
- **Your own controller.** `CustomController` takes a Numba function or, with `CustomController.from_python`, an ordinary Python callable on the Python backend (#314). See [custom controllers](../backends/hardware/controllers/custom.md).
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
- **Result files.** Replay now requires run configuration version 4. Every run records the selected onboard inputs and each filter's hardware model, including inherited defaults. Earlier configurations (versions 1–3) raise an unsupported-version error on replay. Recorded samples remain readable in the same HDF5 containers, schema 5 for simulations and schema 6 for ensembles.
- **Native keyword names.** The C++ and Rust bindings take the Python backend's parameter names as keywords. C++ bindings that showed `arg0`-style names now accept keywords. 101 Rust functions and methods changed their keyword names to match (for example `v` to `vector_i`, `jd` to `utc_jd`, `density_kg_m3` to `density`); a call that used an old Rust keyword raises `TypeError`. Positional calls are unchanged (#635).
- **Rotation parameters, `normalized()`.** `Modified_Rodriguez_Parameters.normalized()` returns the primary set (norm at most 1) on the Rust backend, as on Python and C++. Rust returned the same components, so the result of `switch_shadow_set().normalized()` stayed in the shadow set (#934).
- **Rotation parameters, `from_dcm`.** `Modified_Rodriguez_Parameters.from_dcm` and `Rodriguez_Parameters.from_dcm` raise `ValueError` on the Rust backend unless the matrix is a proper rotation (orthonormal with determinant +1), as on Python and C++. Rust converted any 3 x 3 matrix (#934).
- **Rotation parameters, `to_dcm()`.** `to_dcm()` on the two parameter classes returns a 3 x 3 array on the C++ and Rust backends, as on Python and as `Quaternion.to_dcm()` does. It returned a `DCM` object there; call `DCM(parameters.to_dcm())` for one (#934).
- **`read_shc`.** The Rust `read_shc` returns `g` and `h` with shape (epochs, nmax + 1, nmax + 1), as Python and C++ do. It returned each epoch flattened, (epochs, (nmax + 1)²), which `magnetic_field_inertial_tesla` could not take (#934).
- **`validate_seed`.** The Rust `validate_seed` raises `ValueError` for every invalid seed, as Python and C++ do. It raised `TypeError` for a value that is not a number, such as a string or `None` (#934).
- **Base atmosphere density.** `atmospheric_density` and `AtmosphericModel.density` of the C++ backend raise `NotImplementedError`, as on Python and Rust. They raised `RuntimeError` (#934).
- **`DE421` observer.** `observer` of `DE421.position_eci`, `velocity_eci` and `state_eci` is keyword-only on the C++ backend, as on Python and Rust. A positional third argument raises `TypeError` (#934).
- **`recorded_rows`.** The C++ `recorded_rows` takes the keyword `times_s`, as Python and Rust do. The keyword `times` raises `TypeError`; positional calls are unchanged (#934).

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
- **Split solver.** `Solver(orbital=..., attitude=...)` advances a two-body Keplerian orbit. It now raises `ValueError` for orbit force models and for thrusters instead of silently dropping them. `ignore_thruster_force=True` applies the thruster torque only and warns (#300).
- **Split solver steps.** The C++ `Solver(orbital=..., attitude=...)` raises `ValueError` when the two solvers have different `dt`, as Python and Rust do. C++ accepted the pair (#934).
- **`Solver.tf` with a coupled solver.** The Rust `Solver(coupled=...)` keeps `tf` as `None` when it is left out, as Python and C++ do. It stored 0.0, so the warning for a run that leaves the space-weather data took the run length as zero on that backend (#934).
- **Named bias models.** `apply` of the Rust `FixedBias`, `LinearDrift`, `RandomWalkBias` and `ScaleFactorError` takes a 1-D vector with one entry per bias component and raises `ValueError` otherwise, as Python and C++ do. Rust applied the one bias to an array of any shape. Call `broadcast_to(n)` first for a vector of n entries (#934).
- **Forward-motion compensation.** `CoordinateFMCGoal` is real forward-motion compensation. It was a fixed tilt of arccos(1/`fmc_level`). `fmc_level` is any finite number of at least 1 (#359).
- **Coordinate-goal roll.** `CoordinateGoal` and `CoordinateFMCGoal` take `constrain_roll`. `CoordinateGoal` now leaves roll free by default, like the other pointing goals. Pass `constrain_roll=True` for the fixed roll of earlier 3.0 builds, where body +X follows the projected velocity. `CoordinateFMCGoal` still fixes roll by default. An `InFOV` trigger without a `goal` uses the `CoordinateGoal` default. See [Goals](../backends/hardware/goals.md).
- **Goal rates.** `BFieldGoal`, `AntiBFieldGoal`, `PerpBFieldGoal`, `CoordinateGoal` and `CoordinateFMCGoal` compute their reference rate in closed form instead of a central difference over 1 s (0.25 s for `CoordinateFMCGoal`) (#882). The field rate adds the field gradient times the velocity, the Earth's rotation and the secular variation; the coordinate goals use the exact rate of the Earth-orientation matrix. Reference rates change by about the old differencing error, up to 1e-7 rad/s for `CoordinateFMCGoal` at high levels. The field models gain `field_and_rate_inertial_tesla(position, velocity, epoch_jd)` and the frames module `gcrf_to_ecef_matrix_rate`.
- **Drag.** `dynamics.forces` takes at most one drag force model and `dynamics.torques` at most one drag torque model. A second one raises `ValueError`; an earlier 3.0 build ignored it (#331). A Sentman force and torque pair share their parameters.
- **SGP4.** SGP4 and SDP4 run on all three backends on the split solver. Orbit forces raise `ValueError` with it instead of being ignored, and an SGP4 error code (for example a decayed satellite) raises instead of returning NaN, which differs from 0.2.2 (#334).
- **Fitted SGP4 orbits.** Fitting now uses TEME coordinates. This changes every fitted orbit, by up to about 60 m over 24 hours in the tested cases. Replaying a saved run refits the orbit, so an older run can follow a different trajectory. Propagation from an explicitly supplied TLE is unchanged (#1009).
- **Desaturation targets.** 3.0 checks each wheel's target at setup and raises `ValueError` if its absolute value exceeds `max_momentum` (#343). In 0.2.2, `MTQ_w_RW` already rejected a positive target component above the corresponding wheel limit. The `MTQ_w_RW_LP` warning concerned direction. If a body-frame target lay outside the span of the wheel axes, the controller projected it onto that span.
- **Sentman re-emission ratio.** `sentman_reemission_ratio` requires a positive, finite flow speed and raises `ValueError` for zero, negative or non-finite speeds in all three backends; earlier builds raised `ZeroDivisionError` in Python and returned `inf` in C++ and Rust. The aggregate force and coefficient paths still give zero force at rest (#872).
- **Augmented predictor.** Predictor consistency fix for direct raw-command calls: the augmented process predictor subtracts the reaction-wheel rotor spin-axis inertia from the bus inertia, like the truth dynamics and the process model do. No change to `simulate()` (#871).

### Estimation (3.0 series)

- **Singular measurements.** The filters scale the innovation covariance to unit diagonal before testing the Cholesky pivots. A sequential filter skips a singular reading and warns. The batched UKF drops the failing sensor block and retains the usable blocks (#415).
- **Magnetometer bias.** For an unsaturated magnetometer with a fixed bias and a nonzero predicted field, the EKF and MEKF condition the two direction components on the radial reading. When the augmented MEKF estimates that bias it uses all three components. UKFs predict all three at each sigma point (#415). See [Attitude estimator](../backends/hardware/estimator.md).
- **UKF sigma points.** The sequential UKF, SRUKF and batched UKF shrink the sigma-point spread when the attitude sigma exceeds 58.6 degrees instead of clipping the attitude part of long sigma columns (#284). The Rust UKFs solve for the gain instead of inverting the innovation covariance (#285).
- **Sensor order.** The Python MEKF and EKF apply sensor updates in the order of the sensor list (#308).
- **Filter references.** The Rust filter kernels (`step`, `ekf_step`, `ukf_step`, `srukf_step`, `batched_ukf_step` and the augmented steps) accept a `references` array of shape (3, 3) or (4, 3). They read the first three rows: the inertial magnetic field, the vector to the Sun and the vector to the Earth centre. They raised `ValueError` for the four-row array that `attitude_references` returns and that the Python kernels accept. The Python `step` docstring said four rows are required (#934).
- **Sequential UKF and SRUKF constructors.** The Rust and C++ constructors list their options in the Python order: `..., kappa, fine_sensor_underweighting, fine_sensor_no_reading_update, record, ...`. `record` came before the two `fine_sensor_*` options in Rust and between them in C++. Rust accepts these options by position, so a call that passed `record` as the eighth positional argument now raises `TypeError`; pass it by keyword. The options stay keyword-only in C++ and Python (#934).
- **Square-root UKF with a non-finite gain.** The Python `AttitudeSequentialSRUKF` and `AugmentedAttitudeSRUKF` raise `ValueError` ("UKF covariance must be finite: the SRUKF gain is not finite") when the gain of a measurement update is not finite: the cross covariance is not finite, or the solve for the gain overflows (#949). The outcome is the same with Numba on and off. Earlier 3.0 builds raised `numpy.linalg.LinAlgError` with Numba on and could return a non-finite estimate with Numba off. In a simulation this is still an estimator failure, handled by `estimator_failure` of the `OBCSubsystem`.
- **Measurement Jacobians.** The EKF, MEKF and augmented MEKF linearise the magnetometer, coarse and fine Sun and fine Earth sensors, and the EKF its star tracker, with formulas instead of one central difference with a 1e-7 step (#882). Estimates change by about the old differencing error, a relative 1e-9 to 1e-8 in the measurement matrix. A fine sensor whose target is within 1e-7 rad of the field-of-view edge is no longer skipped.
- **Augmented MEKF sensor biases at a limit.** The augmented MEKF no longer moves the bias estimate of a magnetometer axis whose predicted reading is at its saturation, or of a coarse Sun sensor whose predicted reading is held at zero or at saturation (#882). Its measurement matrix had a bias derivative of one there, although the clamp holds the reading, so the filter fitted that bias to the clipped reading and shrank its variance. The derivative is now zero there, as the attitude rows already were. Behind a coarse Sun sensor, a positive bias estimate still reads and is still updated.
- **MEKF star tracker.** The MEKF and augmented MEKF linearise the star-tracker residual `Log(z (M q)*)` exactly, `J_l(-r)^-1 R(M)`, instead of with the mounting rotation `R(M)` alone, which is exact only at a zero residual (#882). The difference grows with the residual, about half its size in radians: unchanged for a converged filter, a different first update after a large attitude error. On a one-tick case with a 0.1 rad prior error the estimate moves by about 2e-7 rad.
- **Process-model Jacobians.** The attitude filters linearise the dynamics with formulas instead of central differences with a 1e-6 step (#882): the derivative of the angular acceleration with respect to attitude (magnetic, gravity-gradient, drag and solar-pressure torques), the augmented MEKF's columns for inertia, residual dipole and external torque, and the standalone augmented MEKF prediction. The transition and process noise are still formed from these with Van Loan's method, so the EKF and MEKF covariance and the process noise of every filter, the UKFs included, change by about the old differencing error, a relative 3e-10 to 5e-8 in the dynamics matrix. A drag or solar-pressure panel exactly edge-on is off in the linearisation, as it already was in the torque. In Python and C++, an augmented process that estimates the residual dipole now switches the dipole torque on, as Rust already did; simulations set it anyway.
- **Exact RK4 transition.** The EKF, MEKF and augmented MEKF propagate the covariance with the exact derivative of the RK4 step their mean takes, through every stage, substep and quaternion renormalisation (#882). It replaces the MEKFs' `exp(F dt)` (with `F` frozen at the step start), the EKF's central differences with a 1e-7 step and the standalone augmented MEKF's third-order Taylor series. The command columns of the held actuator noise and the augmented MEKF's parameter columns come from the same derivative; the acceleration noise stays Van Loan's, now on the analytic `F`. The UKFs keep their sigma points (their held actuator noise changes: next item). The MEKF transition moves by about `dt^2` times the change of `F` over the step: on a mixed-torque case turning at 0.05 rad/s, 1e-4 of its largest entry at a 0.1 s step and 1e-2 at 1 s, and the one-step covariance by 1e-6 and 1e-4; the held-noise columns move by 3e-3 and 3e-2. The EKF's transition changes by the old differencing error (its covariance by about 4e-7 relative on a first tick), its held noise as the MEKF's. The Python EKF now puts the predicted quaternion in the hemisphere of the prior, as C++ and Rust do. A process-model prediction costs about the same in C++ and Rust, the EKF's about half; in Python (compiled) the EKF's is three times faster and the MEKF's twice as slow.
- **UKF actuator noise.** The sequential UKF, the SRUKF, the batched UKF and the augmented UKF and SRUKF take the actuator command noise held over a step (`control_noise`, default each actuator's `noise`) through the exact derivative of the RK4 step with respect to the commands, the command columns the EKF and the MEKFs use (#926). Their sigma points still cover the state only, and the acceleration noise stays Van Loan's. The columns used to be the zero-order hold of the dynamics frozen at the step start, `int exp(F s) B ds`, which differs from the derivative of the step the filter takes by 0.3 % of its largest entry at a 0.1 s step turning 0.005 rad, 3 % at 1 s and 0.05 rad, and 20 % at 2 s and 0.35 rad. Against a Monte Carlo covariance of the propagation under held command errors, the old term was right at 0.1 s and off by up to 14 % at 1 s, 19 % at 5 s and 40 % at 10 s with magnetorquers, and by up to 23 % at 10 s and 10 deg/s with wheels; the new one is within the sampling error (about 1 %) in all 144 cases. In closed loop with wheels, a 10 s step and 12.5 deg/s, the UKF's six-state NEES goes from 7.93 to 5.76 (6 is consistent). Predictions without actuator noise do not change. With actuator noise, the cost of a prediction grows with the number of RK4 substeps (one per 0.1 rad of rotation): in C++ and Rust it is unchanged at one substep, where the derivative costs what the matrix exponential did; at 4 substeps it is 21 to 31 % higher in C++ and 2 to 13 % in Rust (augmented filters: 7 to 15 % and under 5 %), and at 23 substeps 50 to 60 % in C++ and 29 to 37 % in Rust (augmented filters: 16 to 42 % and 7 to 18 %). In Python (compiled) it is 16 to 32 % higher at 1 to 4 substeps (augmented filters: 4 to 16 %).
- **Fine Sun and Earth sensors.** Readings that are expected but missing are recorded (#304), and the filters can apply a no-reading update (#307) and a second-order underweighting (#306). Clipped coarse Sun sensor readings are treated as censored (#305). The sequential UKF and SRUKF now enable that underweighting by default. In the off-boresight regression run that starts 160° off, they get below 1° after 4 ticks instead of 105, with 0.096° error and a six-state NEES of 12.2 at tick 30 instead of 39.7° and 6.2 million. Pass `fine_sensor_underweighting=False` for the earlier behaviour.

### Mission logic (3.0 series)

- **Onboard inputs.** New runs use onboard estimates for attitude, angular
  rate and orbit. A missing required signal stops the run by default.
  Select ideal inputs explicitly, including wheel readings when needed.
  See the [migration guide](migrating_from_0_2.md).


- **Target visibility.** `InFOV` now checks the target's local horizontal and the spacecraft's off-nadir cone on each OBC tick. Direct transitions could previously miss the start of visibility on a climbing orbit.
- **Ground contact.** `GroundStationElevationAbove` now uses the WGS84 local vertical. Earlier builds used the radial direction, which could shift the elevation by about 0.19° at 45° latitude. Recheck contact times and remove any mask adjustment made to compensate for the old calculation.
- **t = 0.** The OBC state machine steps first at t = 0, then the ADCS state machine, then the masks and the controller, on every backend and solver (#328). The Python separate solver runs the controller at step 0 (#269). An OBC event can change the ADCS mode and the sensors sampled on that same tick. If both machines switch a device, the entering ADCS mode applies its mask last (#426).
- **Timers.** A timed transition has its own clock, and a hold timer restarts when the state changes unless it is active in both states (#369, #328).

### Plots and viewer (3.0 series)

Body-frame error plots, the vector option, eigenvalue plots and the Close All window were fixed (#347). Viewer frames, UTC timestamps, vizlog channels and timeline boresights were fixed (#348). Viewer exports preserve the recorded eclipse fraction when available (#422).

## Not in 3.0

[Migrating from 0.2.x](migrating_from_0_2.md) lists the 0.2.x features that 3.0 does not provide.
