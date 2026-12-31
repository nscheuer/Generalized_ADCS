# Simulation setup

Every GenADCS simulation is assembled from five required building blocks passed to `simulate()`, plus an optional `ResultsFormat` to control which outputs are recorded:

```python
result = simulate(satellite, environment, dynamics, state, solver, resultsformat=...)
```

The diagram below shows the full object hierarchy from top-level inputs on the left to subsystem, environment, dynamics, and propagator components on the right.

```{image} /_static/diagrams/simulation_setup-light.svg
:class: only-light
:alt: Class breakdown of a GenADCS simulation. Minimally required classes (Satellite, SatelliteGeometry, State, AttitudeState, OrbitalState, Environment, PlanetaryBody, DynamicsConfig, CoupledSolver or Solver with propagators) are highlighted in green; optional hardware, environment, disturbance, and output classes are highlighted in yellow.
```

```{image} /_static/diagrams/simulation_setup-dark.svg
:class: only-dark
:alt: Class breakdown of a GenADCS simulation. Minimally required classes (Satellite, SatelliteGeometry, State, AttitudeState, OrbitalState, Environment, PlanetaryBody, DynamicsConfig, CoupledSolver or Solver with propagators) are highlighted in green; optional hardware, environment, disturbance, and output classes are highlighted in yellow.
```

## Minimally required vs. optional

| Input | Minimally required (green) | Optionally added (yellow) |
|---|---|---|
| `Satellite` | `SatelliteGeometry` (`mass`, `inertia`) | `SatellitePanel` list, `ADCSSubsystem` (sensors, actuators, estimator, controller, `ADCSStateMachine`), `OBCSubsystem` |
| `State` | `AttitudeState` + `OrbitalState` | `InternalState` (initial reaction wheel momenta) |
| `Environment` | `PlanetaryBody` (defaults to `Earth()`) | `MagneticFieldModel` (`IGRF14`, `WMM`, `CHAOS8`), `AtmosphericModel` (`NRLMSISE00`, `SMADAtmosphere`), `JGravityModel` (`J2`..`J6`), `EphemerisModel` (`DE421`) |
| `DynamicsConfig` | `DynamicsConfig()` (point-mass gravity + rigid-body kinematics) | `forces=[...]` (`ZonalForceModel`, `LunisolarForceModel`, `ProjectedAreaDragForceModel`, `ProjectedAreaSRPForceModel`, `BodyFixedForceModel`), `torques=[...]` (`StaticGravityGradientModel`, `StaticResidualDipoleModel`, `ProjectedAreaDragTorqueModel`, `ProjectedAreaSRPTorqueModel`, `ConstantTorqueModel`) |
| `CoupledSolver` / `Solver` | `CoupledSolver` with `CoupledRK4Propagator` or `CoupledDOP853Propagator`, or split `Solver` with `OrbitalSolver` + `AttitudeSolver` | — |
| `ResultsFormat` | Omitted (`None` records default state history) | Custom recording cadence `N` and diagnostic flags (`estimated_*`, `commanded_*`, one force or torque field per model, `environmental_force`/`AOCS_force`/`total_force` and the same three for torque, etc.) |

`total_torque` is the environment plus the satellite's own actuators (`environmental_torque` + `AOCS_torque`). `total_force` is `gravity_force` + `environmental_force` + `AOCS_force`, so `total_force / mass` is the acceleration of the centre of mass. `environmental_force` holds the perturbing forces only (zonal terms, third bodies, drag, radiation pressure, leaks): two-body central gravity is about four orders of magnitude larger in low Earth orbit and would hide them, so it is recorded on its own as `gravity_force`. The field table is in {doc}`/backends/shared/simulationresult`.

`SentmanDragForceModel` and `SentmanDragTorqueModel` can take the place of the projected-area drag models; see {doc}`/backends/dynamics/drag_model`.

## Minimal runnable example

This script constructs only the green classes—no panels, sensors, actuators, disturbances, or extra environment models—and integrates 10 minutes of free rigid-body tumbling in a 500 km circular orbit:

```python
import numpy as np
from GenADCS import (
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)

satellite = Satellite(
    geometry=SatelliteGeometry(mass=4.0, inertia=np.diag((0.035, 0.035, 0.008)))
)
environment = Environment(planetary_body=Earth())
dynamics = DynamicsConfig()
initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.01, -0.02, 0.03)),
    orbit=OrbitalState.from_cartesian(
        position=(6_878_137.0, 0.0, 0.0),
        velocity=(0.0, 7_612.6, 0.0),
        julian_date=2_461_000.5,
    ),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=600.0, progress=False)

result = simulate(satellite, environment, dynamics, initial, solver)
run = result.satellites["sat_000"]
print(f"{result.backend}: {len(run.times_s)} samples, final q = {np.round(run.satellite_attitude[-1], 6)}")
```

```console
Python: 1201 samples, final q = [ 0.466789  0.124644  0.627695 -0.610386]
```

From here, see {doc}`building_a_satellite` to add panels, sensors, actuators, estimators, controllers, and an OBC, or {doc}`solvers_and_propagators` to choose between coupled and split integration.
