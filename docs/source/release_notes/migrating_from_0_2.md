# Migrating from 0.2.x

GenADCS 3.0 (package version 0.3.0) is a rewrite, not an upgrade. The 0.2.x package is on PyPI as `generalized-adcs` and imports as `ADCS`. The 3.0 package imports as `GenADCS`. Code written for 0.2.x does not run unchanged: the simulation entry point, the configuration objects and the quaternion convention all differ. The 0.2.2 documentation stays available from the version selector in the sidebar.

Install 3.0 in its own environment, as the two packages are separate. See the {doc}`installation guide <../installation/index>`. 3.0 requires Python 3.15 only (`>=3.15,<3.16`) and current dependency floors: NumPy 2.5.5, Numba 0.68.1, SciPy 1.18.1, Matplotlib 3.11.2 and h5py 3.16.0. The free-threaded Python 3.15t build is not supported: the Rust modules use the GIL.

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

### Check inputs that still have the right shape

| Input | What to check in the new simulation |
| --- | --- |
| Orbit elements | `OrbitalState.from_keplerian` and `to_keplerian` use metres and radians. Convert any old kilometre and degree inputs. Rename `from_TLE` and `to_TLE` to `from_tle` and `to_tle`. |
| Panel normal | `SatellitePanel.orientation` takes XYZ Euler angles in radians. For a normal along body +X, use `(0, np.pi / 2, 0)`. Passing `(1, 0, 0)` rotates the local +Z normal by one radian around X. Check the defaults `cd=2.2` and `eta_a=1.0`. |
| Six-state covariance | The MEKF and six-state UKFs take attitude error first and body rate second. To move from rate-first order, permute both rows and columns, including the cross terms. This permutation alone does not convert units or attitude-error conventions. |
| Estimator hardware | Pass your design as `model_satellite` in place of the old `est_satellite`. Use [per-filter overrides](../backends/hardware/satellite.md) when the filters have different calibrations. |

The standard 0.2.2 simulation requested J2 automatically. For a coupled
run with J2 as the only zonal term, include
`ZonalForceModel(geometry, environment, degrees=(2,))` in `DynamicsConfig.forces`.
With no zonal model the orbit has central gravity only unless you add other forces.

Projected-area drag now uses velocity relative to the rotating atmosphere.
The old drag disturbance used inertial velocity. Check both drag force and
torque when comparing runs. To retain date-dependent solar activity,
supply [`space_weather`](../backends/environment/atmosphere.md) to `NRLMSISE00`.
The new default fixes both solar fluxes at 150 sfu and Ap at 4.

Solar radiation pressure now scales as $(\mathrm{AU}/d)^2$ with the
spacecraft-to-Sun distance $d$, about ±3 % over a year, and falls with the
visible fraction of the solar disc in the penumbra. 0.2.2 used the constant
pressure at 1 AU and switched it off in shadow. The Sun direction is now
geometric. 0.2.2 used Skyfield's apparent direction, which differs by about
20 arcseconds, mostly from aberration. See
[Solar radiation pressure](../backends/dynamics/srp_model.md).

The [attitude filters](../backends/hardware/estimator.md) include only the
disturbance torques you select in `disturbance_torques`. The default is empty.
For an estimated sensor bias, set `sensor_bias_psd` to model random walk
in the filter. Its default is zero even when the simulated sensor drifts.

### Sensor and wheel checks

- **Star tracker.** The old `fov` was the full width of the star field. Set
  `star_fov_half_angle` to half that value in radians and set `min_stars`
  explicitly to retain the star-count check (formerly 2, now 0 by default).
  The separate `fov_half_angle` sets the Sun exclusion cone. Its default
  is 30° (π/6); the 0.2.2 `sun_exclusion` default was 25°. Pass
  `fov_half_angle=np.deg2rad(25.0)` to keep the old cone.
- **Tracker noise.** Replace the old four-component additive quaternion noise
  with a 3 × 3 small-rotation covariance in rad². For small independent,
  equal component errors of standard deviation $s$, a starting covariance
  is $4s^2 I_3$. The vector part of a small error quaternion is half its
  rotation vector. Compare angular errors when the old noise was anisotropic.
- **Magnetic feedback.** The old B-dot controller reconstructed the field
  from multiple instruments. Controllers that read a magnetometer directly
  now use the first enabled one with a valid reading. Check the sensor order.
- **Coarse Sun sensors.** Negative noisy readings are now clipped to zero.
  A zero reading can occur with noise enabled.
- **Reaction wheels.** At a momentum limit, a wheel can unload but cannot
  gain more momentum in the saturated direction. Check the applied torque
  as well as the command.

### Desaturation targets are per wheel

0.2.2 took a body-frame 3-vector `h_target`. 3.0 takes the target per reaction wheel, with the limits checked at setup. See [Hogan-Schaub desaturation](../backends/hardware/controllers/desaturation/hogan_schaub_desaturation.md).

## Magnetic controllers

`Wisniewski` is again the 0.2.2 sliding-mode law, with the same gains
`lambda_s` and `lambda_q`, so 0.2.2 gains carry over. Two things differ, as for
`Lovera`: the gyroscopic term is opt-in (below), and when a magnetorquer reaches
its limit 3.0 clips each magnetorquer on its own, so the dipole direction can
change, where 0.2.2 scaled the whole dipole down. The constant-gain PD law with
`kp` and `kd` that carried the name during 3.0 development is now
`WisniewskiPD`, and runs saved with it load as `WisniewskiPD`. See
[Wisniewski](../backends/hardware/controllers/wisniewski.md).

Version 0.2 always added the gyroscopic torque in `Lovera` and `Wisniewski`.
Both now leave it out by default. Magnetorquers can only produce the
part perpendicular to the magnetic field, and that part can slow down settling
or, with stored wheel momentum, worsen the pointing. Pass
`gyro_compensation=True` to restore that term. The actuator clipping
rule still differs from 0.2.2. Compensation can help with
larger wheel momentum, so compare both. Saved configurations without the option
load with it off. `QuaternionPD` and `MRPFeedbackLinearized` always include the
gyroscopic torque. The option does not add feedforward for a changing
reference rate.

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

| Concern | 0.2.2 | 3.0 |
| --- | --- | --- |
| Hardware | a `Satellite` plus a separate controller, estimator and orbit estimator passed to `simulate` | `Satellite(geometry=..., adcs=ADCSSubsystem(...), obc=...)`. Sensors, estimator, orbit estimator, controller and ADCS state machine live in `satellite.adcs`. |
| Goals | one `Goal` or a `GoalList` | goals are bound to modes of an ADCS state machine, which an OBC state machine can command. See [Subsystems and state machines](../learning_genadcs/state_machines.md). |
| Disturbances | `*_Disturbance` objects on the satellite | `DynamicsConfig(forces=[...], torques=[...])` of force and torque models. `forces` and `torques` read back as tuples: assign a new list to add a model, since `append` raises. See [Forces and torques](../backends/dynamics/index.md). |
| Time step and end time | `dt`, `tf` arguments | a `Solver` or `CoupledSolver` with a propagator that carries `dt`, and `tf`. See [Solvers](../backends/solver/index.md). |
| State | `State` and `Orbital_State` (`os0`) | `State(attitude=AttitudeState(...), orbit=OrbitalState(...))` |
| Backend | Python with SciPy `solve_ivp` | `backend="Python"`, `"C"` or `"Rust"`; the C++ and Rust backends need the local build. |
| Output | `SimulationResults` | `SimulationResult`: `result.satellites["sat_000"]`, with `times_s` and `fields[...]`. `ResultsFormat` selects what is recorded. |

The 3.0 `simulate` also takes `resultsformat` and `seed`. The seed, tick and sensor index select the random draw for each sensor. Changing the recording interval preserves these draws. Coupled DOP853 interpolates output between accepted steps. The default maximum step now equals `dt`. Pass `max_step=np.inf` for unrestricted adaptive growth, and check convergence before relying on the result. See {ref}`dop853-recording`.

### Checking a port against an earlier run

- **Orbit.** To reproduce an old circular orbit, pass its gravitational parameter in m³/s² as `mu` to `random_circular_orbital_state`. This sets the initial velocity. Check the gravity model used for propagation separately. For a J2 comparison, match both GM and $J_2 R^2$. The WGS 84 radius for altitude is 6,378,137 m and the EGM2008 reference radius is 6,378,136.3 m.
- **Ground pointing.** `Coordinate_Goal` left roll free and so does `CoordinateGoal` by default. Pass `constrain_roll=True` to put body +X along the projected velocity.
- **Commands.** Check the first sample and each switch tick. The OBC acts before the ADCS mode, then the simulation samples the enabled sensors. An OBC condition at the initial tick sees the estimator prior.
- **Estimation.** If a reading is skipped with an innovation covariance warning, check for redundant measurements or a zero variance in the predicted measurement. Other valid sensor blocks can still update the batched UKF. Keep raw magnetometer readings in tesla, including when estimating a bias.
- **Fine-sensor underweighting.** `AttitudeSequentialUKF` and `AttitudeSequentialSRUKF` now default to `fine_sensor_underweighting=True`. Pass `False` to reproduce a run from an earlier 3.0 build. In the regression run that starts 160° off, the error first falls below 1° at tick 4 instead of 105. Some starts from a wide prior remain slow. `AugmentedAttitudeUKF` and `AugmentedAttitudeSRUKF` also default to `fine_sensor_underweighting=True`; in the same run they reach 1° at tick 4 instead of 69. See [Attitude estimation](../backends/hardware/estimator.md).
- **Viewer.** Set `ResultsFormat(eclipse_state=True)` to preserve the simulated shadow in a replay. Without recorded fractions the exporter recomputes the shadow with a fixed 6,378,137 m sphere.

## Choosing what the flight computer knows

New runs require explicit permission for each ideal reading. A passive
spacecraft still needs no estimator. For a controller with no estimator
and perfectly known attitude, rate and rotor momenta, use this configuration.

```python
from GenADCS import OnboardInputs, simulate

inputs = OnboardInputs(attitude="ideal", angular_rate="ideal", wheel_momentum="ideal")
result = simulate(satellite, environment, dynamics, state, solver, onboard_inputs=inputs)
```

For orbital pointing, add a navigation solution or set `orbit="ideal"`.
If testing a real attitude estimator, leave `attitude` and `angular_rate`
at their defaults. `model_satellite=satellite` changes hardware calibration
only. OBC conditions use the selected orbit and can switch at different
times from older studies. See {doc}`the input choices and recovery behavior
<../backends/hardware/obc_subsystem>`.

New runs store their input choices and hardware assignments in run
configuration version 4, even when every filter inherits the default.
The HDF5 container versions remain 5 for simulations and 6 for ensembles.

Files in these containers still open for analysis. For an earlier run
configuration (versions 1–3), `rerunnable` is false and `to_inputs()` and
`rerun()` raise an unsupported-version error. Use the original build to
replay those runs, or rerun the original setup with explicit onboard
sources and save a new result. Changing the version number in a file
cannot reconstruct the missing inputs.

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
| `BDot`, `MTQ_Lovera`, `MTQ_Wisniewski` | `BDot`, `Lovera`, `Wisniewski` |
| `Fixed_Attitude_Goal`, `No_Goal` | `QuaternionGoal`, `NoGoal` |
| `Nadir_Goal`, `Velocity_Goal`, `Sun_Goal`, `Coordinate_Goal` | `NadirGoal`, `VelocityGoal`, `SunGoal`, `CoordinateGoal` |
| `Drag_Disturbance`, `SRP_Disturbance` | `ProjectedAreaDragTorqueModel`, `ProjectedAreaSRPTorqueModel` for torques. Select the force models separately. |
| `GG_Disturbance`, `Dipole_Disturbance` | `StaticGravityGradientModel`, `StaticResidualDipoleModel` |
| `est_satellite` | `model_satellite` |
| `Orbital_State` | `OrbitalState` |
| `WMM2025` | `WMM` |
| `Ephemeris`, `DE421` | `DE421` |
| `StarCatalog` | `StarCatalogue` (import it from `GenADCS.backends.python.environment`) |
| `MCConfig`, `simulate_mc` | `MonteCarloConfig` (`MCConfig` is an alias), `simulate_mc` |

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
| `BiasWithInstability` (random-walk bias plus a Gauss-Markov bias instability) | not provided; the bias models are `Bias` and `FixedBias` |
| `DensityNoise` (noise given as a density, scaled by the sample time) | not provided; convert the density to per-reading noise yourself: standard deviation $\sqrt{\sigma_n^2 + \eta^2/\Delta t}$ for density $\eta$ and averaging interval $\Delta t$ |
| `WarmStart` | replaced by estimate and covariance handoff between estimators, and QUEST and TRIAD start-up (#311, #371) |
| Public `Covariance` class and `MeasurementStack` | not provided |
| Star-direction `StarTracker` | not provided; use `AutonomousStarTracker`. The catalogues are `StarCatalogue.default()` and `StarCatalogue.bright_star()`. |
| Trajectory planner | not part of the 3.0 package |
| 0.2.2 result files | not read: `SimulationResult.load` reads HDF5 schema version 5 only |

Several of these were missing from early 3.0 builds and have since returned: Sentman drag, constant torque and leak force, SMAD atmosphere, recorded space weather, SGP4, orbit estimation, earthshine, star catalogues, the magnetic-field goals, per-wheel desaturation targets and Monte Carlo. See [What is new](0_3_0_whats_new.md).

## What carried over

The physics models, the estimators, the allocators and the Hogan-Schaub desaturation law follow the 0.2.2 implementations where the 3.0 pages say "restores" or "as in 0.2.2". Each such page lists what differs. The 0.2.x papers describe the 0.2.x code, and the paper pages link to it.
