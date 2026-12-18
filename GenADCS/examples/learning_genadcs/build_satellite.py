"""Learning GenADCS: building a satellite with sensors, actuators and a controller.

A 3U-class spacecraft with three magnetorquers, a magnetometer and a gyroscope
detumbles with a B-dot controller while an MEKF estimates its attitude.
Gravity-gradient torque acts on it, computed from its inertia.

Run from the repository root:
    python GenADCS/examples/learning_genadcs/build_satellite.py [Python|C|Rust]
"""
import sys

import numpy as np

from GenADCS import (
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    DynamicsConfig,
    Earth,
    Environment,
    IGRF14,
    KeplerianOrbitalPropagator,
    Magnetorquer,
    OrbitalSolver,
    OnboardInputs,
    OrbitalState,
    RK4AttitudePropagator,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    Solver,
    State,
    simulate,
)
from GenADCS.backends.python.dynamics import StaticGravityGradientModel
from GenADCS.backends.python.hardware import BDot
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope, Magnetometer

backend = sys.argv[1] if len(sys.argv) > 1 else "Python"  # "Python", "C" or "Rust"
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])  # quaternion, scalar first

# Geometry: mass, inertia and the outer panels (used by drag and SRP models).
# Each panel's orientation is (roll, pitch, yaw) in radians, turning its +z normal
# into the body frame: (0, pi/2, 0) faces +x and (-pi/2, 0, 0) faces +y.
half_pi = np.pi / 2
faces = {  # outward normal: (position, orientation, dimensions)
    "+x": ((0.05, 0.0, 0.0), (0.0, half_pi, 0.0), (0.1, 0.3)),
    "-x": ((-0.05, 0.0, 0.0), (0.0, -half_pi, 0.0), (0.1, 0.3)),
    "+y": ((0.0, 0.05, 0.0), (-half_pi, 0.0, 0.0), (0.1, 0.3)),
    "-y": ((0.0, -0.05, 0.0), (half_pi, 0.0, 0.0), (0.1, 0.3)),
    "+z": ((0.0, 0.0, 0.15), (0.0, 0.0, 0.0), (0.1, 0.1)),
    "-z": ((0.0, 0.0, -0.15), (np.pi, 0.0, 0.0), (0.1, 0.1)),
}
geometry = SatelliteGeometry(
    mass=4.0,
    inertia=np.diag((0.035, 0.035, 0.008)),
    panels=[SatellitePanel(position=p, orientation=o, dimensions=d) for p, o, d in faces.values()],
)

# Actuators: one magnetorquer per body axis, 0.2 A·m² each.
magnetorquers = [
    Magnetorquer(position=(0.0, 0.0, 0.0), orientation=axis, max_dipole=0.2)
    for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
]

# Sensors: position, orientation, misalignment, saturation, noise covariance, bias.
magnetometer = Magnetometer(
    position=np.zeros(3), orientation=IDENTITY, misalignment=IDENTITY,
    saturation_value=1e-3, noise=(5e-8) ** 2 * np.eye(3), bias=np.zeros(3),
)
gyroscope = Gyroscope(
    position=np.zeros(3), orientation=IDENTITY, misalignment=IDENTITY,
    saturation_value=10.0, noise=(1e-4) ** 2 * np.eye(3), bias=np.zeros(3),
)

# Estimator: initial attitude, initial rate, initial covariance, process noise.
mekf = AttitudeMEKF(IDENTITY, np.zeros(3), 1e-2 * np.eye(6), 1e-8 * np.eye(3))

# The ADCS ties it together. N=4: sensors, estimator and controller run every 4th step.
adcs = ADCSSubsystem(
    magnetorquers=magnetorquers,
    sensors=[magnetometer, gyroscope],
    estimator=mekf,
    controller=BDot(gain=2e4),
    N=4,
)
satellite = Satellite(geometry=geometry, adcs=adcs)

environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
dynamics = DynamicsConfig(forces=[], torques=[StaticGravityGradientModel(geometry)])

initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.08, -0.06, 0.05)),
    orbit=OrbitalState.from_cartesian(
        position=(6_878_137.0, 0.0, 0.0),
        velocity=(0.0, 5_382.9, 5_382.9),  # 45° inclination
        julian_date=2_461_000.5,
    ),
)
dt = 0.25
solver = Solver(
    orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt=dt)),
    attitude=AttitudeSolver(RK4AttitudePropagator(dt=dt)),
    tf=5_677.0,
)

result = simulate(
    satellite, environment, dynamics, initial, solver, backend=backend,
    onboard_inputs=OnboardInputs(orbit="ideal"),
    resultsformat=ResultsFormat(N=4, satellite_rate=True, estimated_rate=True),
)

run = result.satellites["sat_000"]
rates = np.linalg.norm(run.satellite_rate, axis=1)
print(f"{result.backend}: body rate {rates[0]:.4f} -> {rates[-1]:.4f} rad/s")
print(f"estimated final rate: {np.linalg.norm(run.estimated_rate[-1]):.4f} rad/s")
