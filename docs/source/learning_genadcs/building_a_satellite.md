# Building a satellite

A `Satellite` has three parts:

| Part | Class | Holds |
|---|---|---|
| Body | `SatelliteGeometry` | mass, inertia, center of mass, and `SatellitePanel` outer surfaces used by drag and solar-pressure models |
| ADCS | `ADCSSubsystem` | sensors, reaction wheels, magnetorquers, thrusters, the attitude estimator, the controller, and an optional `ADCSStateMachine` |
| OBC | `OBCSubsystem` (optional) | the mission-level `OBCStateMachine` and `FDIR`; see {doc}`state_machines` |

```{image} /_static/diagrams/building_a_satellite-light.svg
:class: only-light
:alt: Zoomed-in class diagram of Satellite, showing SatelliteGeometry with SatellitePanel, ADCSSubsystem with sensors, actuators, AttitudeEstimator, Controller (including AttitudeController's 4-stage Feedforward/Feedback/Allocator/Desaturation pipeline) and ADCSStateMachine, and OBCSubsystem with OBCStateMachine, Mode, Transition, Trigger subclasses, and FDIR.
```

```{image} /_static/diagrams/building_a_satellite-dark.svg
:class: only-dark
:alt: Zoomed-in class diagram of Satellite, showing SatelliteGeometry with SatellitePanel, ADCSSubsystem with sensors, actuators, AttitudeEstimator, Controller (including AttitudeController's 4-stage Feedforward/Feedback/Allocator/Desaturation pipeline) and ADCSStateMachine, and OBCSubsystem with OBCStateMachine, Mode, Transition, Trigger subclasses, and FDIR.
```

## Structure in detail

- **Body (`SatelliteGeometry`).** Only `mass` and `inertia` are required. Add `SatellitePanel` entries when flying with aerodynamic drag or solar radiation pressure models (`ProjectedAreaDrag*`, `ProjectedAreaSRP*`).
- **ADCS (`ADCSSubsystem`).** Holds the hardware lists (`sensors`, `reaction_wheels`, `magnetorquers`, `thrusters`), an optional `AttitudeEstimator` (such as `AttitudeMEKF`, `AttitudeEKF`, or `AttitudeBatchedUKF`), and either a single `Controller` (`BDot`, `BCross`, `Lovera`, `MagSpin`, `Wisniewski`, or the 4-stage `AttitudeController` combining `Feedforward`, `Feedback`, `Allocator`, and `Desaturation`) or an `ADCSStateMachine` of `ADCSMode`s.
- **OBC (`OBCSubsystem`).** Optional mission supervisor running every `obc.N` steps. Its `OBCStateMachine` switches `Mode`s via `Transition` triggers (`Telecommand`, `InFOV`, `Completion`, `After`, `FDIRTriggered`), while `FDIR` monitors faults such as `AngularRateMonitor`.

Forces and torques from the environment are **not** part of the satellite.
They go in `DynamicsConfig(forces=[...], torques=[...])`, so the same
spacecraft can be flown with different disturbance models.

## Example: a detumbling 3U CubeSat

This spacecraft has three magnetorquers, a magnetometer and a gyroscope. A
B-dot controller slows its tumble while a multiplicative extended Kalman filter
(MEKF) estimates its attitude and rate. Gravity-gradient torque acts on it.

```{literalinclude} ../../../GenADCS/examples/learning_genadcs/build_satellite.py
:language: python
:start-at: backend = sys.argv
:end-before: result = simulate(
```

Then run it and ask for the estimated rate as well as the true one:

```{literalinclude} ../../../GenADCS/examples/learning_genadcs/build_satellite.py
:language: python
:start-at: result = simulate(
```

```console
$ python GenADCS/examples/learning_genadcs/build_satellite.py
Python: body rate 0.1118 -> 0.0085 rad/s
estimated final rate: 0.0085 rad/s
```

## Things to know

- **Quaternions are scalar-first**, `(w, x, y, z)`, in the Hamilton convention.
  The attitude quaternion `q` maps inertial (GCRF) components to body
  components ($q_{B \leftarrow I}$).
- **Units.** Use meters, kilograms, seconds and radians for spacecraft
  dynamics, tesla for magnetic field and A·m² for magnetic dipole.
  The geodetic helpers `ecef_to_geodetic` and
  `gcrf_position_to_geodetic` take positions in meters and return latitude
  and longitude in degrees and height in kilometers. Use those same output
  units for `CoordinateGoal` and `CoordinateFMCGoal`.
- **`ADCSSubsystem.N`** sets how often the ADCS runs: sensors, estimator and
  controller run every `N` integrator steps. See {doc}`simulation_loop`.
- **Sensor arguments** are, in order: position, orientation (quaternion),
  misalignment (quaternion), saturation value, noise covariance (3×3) and bias.
- **Imports.** The model classes come from `from GenADCS import ...`. Sensors,
  estimators, controllers and goals can also be imported from there (for
  example `from GenADCS import MRPFeedbackLinearized, NadirGoal`). OBC classes
  are imported from their subpackages under `GenADCS.backends.python.hardware`,
  as in the example.

For every constructor argument, see the {doc}`hardware API reference </backends/hardware/index>`.
