# Migrating from 0.2.x

GenADCS 3.0 (package version 0.3.0) is a rewrite, not an upgrade. The 0.2.x package is on PyPI as `generalized-adcs` and imports as `ADCS`. The 3.0 package imports as `GenADCS`. Code written for 0.2.x does not run unchanged: the simulation entry point, the configuration objects and the quaternion convention all differ. The 0.2.2 documentation stays available from the version selector in the sidebar.

Install 3.0 in its own environment, as the two packages are separate. See the {doc}`installation guide <../installation/index>`.

## Check these first

These differences give wrong numbers without an error if you port code line by line.

### The attitude quaternion is conjugated

Both versions use Hamilton quaternions with the scalar first, `[w, x, y, z]`. They store opposite rotations.

| | 0.2.2 | 3.0 |
| --- | --- | --- |
| Stored quaternion | body to inertial: `rot_mat(q)` maps body vectors to inertial vectors | `q_body_from_gcrf`: `quaternion_to_dcm(q)` is the inertial-to-body matrix |

Convert with the conjugate, which negates the vector part:

```python
q_new = np.array([q_old[0], -q_old[1], -q_old[2], -q_old[3]])
```

Convert initial attitudes, goal quaternions and any stored quaternion results. [Rotations](../backends/helpers/math/rotations.md) lists the sign conventions of the MRP, Rodrigues and Euler helpers.

### The epoch is a UTC Julian date, and positions are in metres

0.2.2's `Orbital_State` took its epoch in Julian centuries since J2000 on the TT scale (it converts them with `2451545.0 + 36525.0 * centuries` and reads the ephemeris with `tt_jd`), and its position and velocity in km and km/s. 3.0's `OrbitalState.julian_date` is a UTC Julian date, which the environment models convert to TT and TDB themselves, and its position and velocity are in m and m/s. Convert an old epoch before you use it:

```python
from GenADCS.backends.python.helpers.math.time import tt_jd_to_utc_jd

julian_date = tt_jd_to_utc_jd(2451545.0 + 36525.0 * centuries)
position_m = 1000.0 * position_km
```

TT is 69.184 s ahead of UTC in 2026. Passing the TT date unchanged shifts the Earth-fixed frame, the magnetic field direction and the Sun position by that time.

### Inertia is about the centre of mass

In 0.2.2, `Satellite(mass, COM, J_0, ...)` shifted the inertia `J_0` from the reference origin to the centre of mass. In 3.0, pass the old satellite's `J_COM` directly as `SatelliteGeometry.inertia`. If you only have `J_0`, apply the shift once using the body-frame offset $\mathbf{c}$ from the origin to the centre of mass.

$$J_\mathrm{COM} = J_0 - m\,(\|\mathbf{c}\|^2 I - \mathbf{c}\mathbf{c}^T).$$

Set `center_of_mass` to the same offset. It determines the lever arms for panels, thrusters and body-fixed forces without changing the inertia. A [body-fixed force](../backends/dynamics/body_fixed_force_model.md) at `point_b` has lever arm `point_b - center_of_mass`. With `point_b=None` it acts through the centre of mass and produces no torque. See [Satellite geometry](../backends/hardware/satellite_geometry.md).

### Specify the actual wheel axis

If an old script sets a nonzero `ReactionWheel.misalignment`, put the actual
spin axis in body coordinates in `orientation` and leave `misalignment` at
`(0, 0, 0)`. Earlier 3.0 runs ignored this offset. To reproduce the old
simulated mounting, keep the original `orientation` and clear the offset.

### Desaturation targets are per wheel

0.2.2 took a body-frame 3-vector `h_target`. 3.0 takes the target per reaction wheel, with the limits checked at setup. See [Hogan-Schaub desaturation](../backends/hardware/controllers/desaturation/hogan_schaub_desaturation.md).

## The simulation call

0.2.2:

```python
results = simulate(x, satellite, est_satellite, controller, estimator, orbit_estimator,
                   goal, os0, dt=1.0, tf=500.0, environment=environment)
```

3.0:

```python
from GenADCS import simulate

result = simulate(satellite, environment, dynamics, state, solver, backend="Python")
```

Use `simulate()` for the complete control loop. If an earlier Python script
relied on a coupled propagator’s `integrate()` call to run the controller,
replace that call with the example above. Direct integration propagates
the dynamics alone. Compare the first actuator command and mode transition
as well as the final orbit.

| Concern | 0.2.2 | 3.0 |
| --- | --- | --- |
| Hardware | a `Satellite` plus a separate controller, estimator and orbit estimator passed to `simulate` | `Satellite(geometry=..., adcs=ADCSSubsystem(...), obc=...)`. Sensors, estimator, orbit estimator, controller and ADCS state machine live in `satellite.adcs`. |
| Goals | one `Goal` or a `GoalList` | goals are bound to modes of an ADCS state machine, which an OBC state machine can command. See [Subsystems and state machines](../learning_genadcs/state_machines.md). |
| Disturbances | `*_Disturbance` objects on the satellite | `DynamicsConfig(forces=[...], torques=[...])` of force and torque models. See [Forces and torques](../backends/dynamics/index.md). |
| Time step and end time | `dt`, `tf` arguments | a `Solver` or `CoupledSolver` with a propagator that carries `dt`, and `tf`. See [Solvers](../backends/solver/index.md). |
| State | `State` and `Orbital_State` (`os0`) | `State(attitude=AttitudeState(...), orbit=OrbitalState(...))` |
| Backend | Python with SciPy `solve_ivp` | `backend="Python"`, `"C"` or `"Rust"`; the C++ and Rust backends need the local build. |
| Output | `SimulationResults` | `SimulationResult`: `result.satellites["sat_000"]`, with `times_s` and `fields[...]`. `ResultsFormat` selects what is recorded. |

The 3.0 `simulate` also takes `resultsformat` and `seed`. Sensor noise is keyed on the seed, the tick and the sensor index, so a run does not depend on the recording interval.

### Checking a port against an earlier run

- **Accelerometer.** Check a clean free-fall sample before comparing noisy
  readings. Even with Sun and Moon gravity enabled, it should read zero.
  A 1 mN body-fixed force on a 10 kg satellite gives a specific force of
  $10^{-4}$ m/s² along the force direction.
- **Wheel saturation.** For an augmented filter, compare the change in signed
  wheel momentum over the interval with the requested torque integrated over
  that interval. A wheel that reaches its limit partway through delivers
  only part of the requested impulse.
- **Orbit.** To reproduce an old circular orbit, pass its gravitational parameter in m³/s² as `mu` to `random_circular_orbital_state`. This sets the initial velocity. Check the gravity model used for propagation separately. For a J2 comparison, match both GM and $J_2 R^2$. The WGS 84 radius for altitude is 6,378,137 m and the EGM2008 reference radius is 6,378,136.3 m.
- **Commands.** Check the first sample and each switch tick. The OBC acts before the ADCS mode, then the simulation samples the enabled sensors. An OBC condition at the initial tick sees the estimator prior.
- **Estimation.** If a reading is skipped with an innovation covariance warning, check for redundant measurements or a zero variance in the predicted measurement. Other valid sensor blocks can still update the batched UKF. Keep raw magnetometer readings in tesla, including when estimating a bias.
- **Fine-sensor underweighting.** `AttitudeSequentialUKF` and `AttitudeSequentialSRUKF` now default to `fine_sensor_underweighting=True`. Pass `False` to reproduce a run from an earlier 3.0 build. In the regression run that starts 160° off, the error first falls below 1° at tick 4 instead of 105. Some starts from a wide prior remain slow. See [Attitude estimation](../backends/hardware/estimator.md).
- **Viewer.** Set `ResultsFormat(eclipse_state=True)` to preserve the simulated shadow in a replay. Without recorded fractions the exporter recomputes the shadow with a fixed 6,378,137 m sphere.

## Names

The 3.0 filters, sensors and models are new implementations. The table gives the closest class for each old name. Check the constructor and the API page of the 3.0 class; the arguments are not the same.

| 0.2.2 (`ADCS`) | 3.0 (`GenADCS`) |
| --- | --- |
| `RW`, `MTQ` | `ReactionWheel`, `Magnetorquer` |
| `Gyro`, `MTM` | `Gyroscope`, `Magnetometer` |
| `SunSensor` | `CoarseSunSensor` (single photodiode), `FineSunSensor` (two-axis angle) |
| `GPS` | `GNSS` |
| `StarTrackerQuaternion` | `AutonomousStarTracker` |
| `EKF`, `MEKF` | `AttitudeEKF`, `AttitudeMEKF` |
| `UKF`, `SRUKF` | `AttitudeSequentialUKF`, `AttitudeSequentialSRUKF`, and the new `AttitudeBatchedUKF` |
| `AugmentedMEKF`, `AugmentedUKF`, `AugmentedSRUKF` | `AugmentedAttitudeMEKF`, `AugmentedAttitudeUKF`, `AugmentedAttitudeSRUKF` |
| `Orbit_EKF`, `Orbit_GPS` | `OrbitEKF`, `OrbitGNSS` |
| `Orbital_State` | `OrbitalState` |
| `WMM2025` | `WMM` |
| `Ephemeris`, `DE421` | `DE421` |
| `StarCatalog` | `StarCatalogue` (import it from `GenADCS.backends.python.environment`) |
| `MCConfig`, `simulate_mc` | `MonteCarloConfig` (`MCConfig` is an alias), `simulate_mc` |

## Comparing outputs from earlier 3.0 builds

### Porting configuration inputs

For `CoordinateGoal`, `CoordinateFMCGoal`, `InFOV` and
`GroundStationElevationAbove`, change `alt=1.25` to `alt_km=1.25`.
Both denote 1,250 metres above the reference ellipsoid. Leave the spherical
orbit thresholds `AltitudeBelow` and `AltitudeAbove` in metres (`alt_m`).

Pass flat three-element vectors and four-element scalar-first quaternions.
For a standalone scalar bias model shared across several axes, explicitly
expand it with `model = model.broadcast_to(n)`. Check ADCS binding keys
when constructing a mode.

For `MagSpin`, set the goal’s body boresight to the instrument axis and
choose the momentum axis independently. The goal supplies the target
direction. The controller steers angular momentum `H = Jω` towards it.
An offset instrument can sweep around that direction. A two-vector goal
supplies its first direction, and MagSpin leaves roll uncontrolled.

### Forces and recording

To recover the former force total, request both `gravity_force` and
`environmental_force` and add them. Use `environmental_torque` for the former
torque total. If you use the new totals, remove any separate addition of
actuator effort to avoid counting it twice. Use keyword arguments for
`ResultsFormat`, including `N` for the recording interval.

Use a pair such as `("reaction_wheel", 0)` to select one actuator in a
device mask. A bare integer can index a sensor but cannot identify which
actuator list to use. Put a broad setting first and individual exceptions last.

### Estimation

Augmented MEKF, UKF and square-root UKF simulations also default to dynamics
prediction. A bias-only model can opt into constant rate. Estimating physical
parameters requires dynamics. Check which hardware model each estimator
uses before requesting bias fields. In a mixed fleet, one augmented filter
can have zero bias columns while another has three. Read each satellite’s
array separately. A member without an eligible filter cannot supply an
augmented diagnostic.

When recreating an earlier 3.0 run in code, set `propagation="constant_rate"`
on each `AttitudeEKF`, `AttitudeMEKF`, `AttitudeSequentialUKF`,
`AttitudeBatchedUKF` or `AttitudeSequentialSRUKF` that used the old predictor.
New instances default to `"dynamics"` (#425). This choice affects how the
filter predicts motion between measurements. The simulation still propagates
the spacecraft with its configured solver and dynamics.

For a saved version 1 configuration that predates the predictor options,
the loader restores constant rate automatically. This preserves the choice
of predictor. The covariance reset and other numerical changes below can
still affect the trajectory.

For `AugmentedAttitudeUKF` and `AugmentedAttitudeSRUKF`, set `kappa=0.0`
to reproduce the previous sigma-point scaling (#483). Leaving it at
`None` now selects `3 - n`, even when you enable no additional state
blocks. For example, a twelve-state filter uses `-9`. This option controls
the sigma-point spread. It does not undo the covariance reset change.

When comparing UKF runs, check acquisition separately from steady tracking.
The new reset changes the covariance after a correction. It leaves that
correction unchanged, but the next reading sees the transformed uncertainty.
With a broad initial attitude distribution, a fine sensor can give a large
first correction and leave the filter overconfident. Compare the time to
acquire and the error against the reported uncertainty. If you have an
independent initial attitude, use it. For the sequential UKF and SRUKF,
compare the default with `fine_sensor_underweighting=False` using the same
initial error, sensor geometry and noise seed. The default reduces the
gain on fine Sun and Earth readings. A wide initial distribution can still
lead to slow acquisition. See the [estimator guide](../backends/hardware/estimator.md).

## Repeating a saved 3.0 run

Load the file with a version that understands the HDF5 `configuration` groups.
A file from an earlier 3.0 build can have the same schema number and contain
only the recorded samples and hardware metadata. Check `result.rerunnable`
before calling `result.rerun()`. When it is true, `result.to_inputs()` gives
you the arguments to change for a new run.

A run with a separate controller or estimator satellite uses version 2 of
the saved run configuration. The results schema has its own version.
An earlier reader may display the history and still be unable to reconstruct
the inputs, even if it reports that the run is replayable. Use a reader
that supports version 2 and check each assumed model before rerunning.
When replacing a callback estimator, reconnect any hardware override to
the new estimator object.

A saved [custom controller](../backends/hardware/controllers/custom.md) or
[custom estimator](../backends/hardware/custom_estimator.md) keeps its settings
but omits the callable. Reattach your original law to the inputs before
running again. A Monte Carlo file retains satellite configurations but omits
the run inputs for each member. See [Saving and loading results](../learning_genadcs/saving_results.md).

## Not in 3.0

These 0.2.2 capabilities have no 3.0 equivalent today. Where a restore is planned or under review it is not listed as available until it is merged.

| 0.2.2 capability | In 3.0 |
| --- | --- |
| `AugmentedEKF` | not provided; the augmented filters are `AugmentedAttitudeMEKF`, `AugmentedAttitudeUKF` and `AugmentedAttitudeSRUKF` |
| `SunPair` sensor | not provided |
| `QPW`, `QPG` and `QPC` allocators | not provided; the allocators are `L2Allocator`, `LInfinityAllocator`, `LPAllocator` and `QPAllocator` |
| `GoalList` | replaced by the ADCS state machine |
| `simulate_remote` and the hardware-in-the-loop helpers | not provided |
| The flight-software scheduler | not provided |
| Satellite factory (preset CubeSats and components) | not provided. See the {doc}`satellite factory page <../satellite_factory>`. |
| `DE441` and `DE442` ephemerides | not provided; `DE421` only |
| Actuator-bias estimation | not provided |
| `WarmStart` | replaced by estimate and covariance handoff between estimators, and QUEST and TRIAD start-up (#311, #371) |
| Public `Covariance` class and `MeasurementStack` | not provided |
| Star-direction `StarTracker` | not provided; use `AutonomousStarTracker`. The catalogues are `StarCatalogue.default()` and `StarCatalogue.bright_star()`. |
| Trajectory planner | not part of the 3.0 package |
| 0.2.2 result files | not read: `SimulationResult.load` reads HDF5 schema version 5 only |

Several of these were missing from early 3.0 builds and have since returned: Sentman drag, constant torque and leak force, SMAD atmosphere, recorded space weather, SGP4, orbit estimation, earthshine, star catalogues, the magnetic-field goals, per-wheel desaturation targets and Monte Carlo. See [What is new](0_3_0_whats_new.md).

## What carried over

The physics models, the estimators, the allocators and the Hogan-Schaub desaturation law follow the 0.2.2 implementations where the 3.0 pages say "restores" or "as in 0.2.2". Each such page lists what differs. The 0.2.x papers describe the 0.2.x code, and the paper pages link to it.
