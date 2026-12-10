"""Residual dipole torque: a 3U CubeSat at rest starts turning in Earth's magnetic field.

A 4 kg, 10 x 10 x 30 cm spacecraft in a circular 500 km orbit carries a
residual magnetic dipole of 0.01 A m^2 along its body x axis. It starts with
zero angular velocity. The torque m x B from the IGRF-14 field is the only
torque, and it sets the spacecraft rotating.

Run from the repository root:
    python GenADCS/examples/learning_adcs/disturbance_torques/residual_dipole_torque.py [--save DIR] [--video]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lesson import Lesson  # noqa: E402

from GenADCS import (  # noqa: E402
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    IGRF14,
    OrbitalState,
    Quaternion,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    State,
    simulate,
)
from GenADCS.backends.python.dynamics import StaticResidualDipoleModel  # noqa: E402
from GenADCS.backends.shared.plotting import BodyAngularRatePlot, MagneticTorquePlot, plot  # noqa: E402
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

# The residual dipole torque uses only the dipole and the field. The panels give
# the viewer the 10 x 10 x 30 cm 3U shape; they do not affect this torque model.
size = np.array([0.1, 0.1, 0.3])
normals = {
    "+x": (0.0, np.pi / 2, 0.0), "-x": (0.0, -np.pi / 2, 0.0),
    "+y": (-np.pi / 2, 0.0, 0.0), "-y": (np.pi / 2, 0.0, 0.0),
    "+z": (0.0, 0.0, 0.0), "-z": (np.pi, 0.0, 0.0),
}
panels = []
for name, orientation in normals.items():
    axis = "xyz".index(name[1])
    sign = 1.0 if name[0] == "+" else -1.0
    position = np.zeros(3)
    position[axis] = sign * size[axis] / 2
    width, height = np.delete(size, axis)
    panels.append(SatellitePanel(position=tuple(position), orientation=orientation,
                                 dimensions=(width, height)))

geometry = SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=panels)
satellite = Satellite(geometry=geometry)
environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14(), ephemeris=DE421())
dipole = StaticResidualDipoleModel(dipole_b=np.array([0.01, 0.0, 0.0]))  # A m^2, body frame
dynamics = DynamicsConfig(torques=[dipole])

mu = environment.planetary_body.gravitational_parameter
radius = 6_378_137.0 + 500_000.0
initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
    orbit=OrbitalState.from_cartesian(
        position=(radius, 0.0, 0.0), velocity=(0.0, np.sqrt(mu / radius), 0.0), julian_date=2_461_000.5,
    ),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=900.0, progress=False)
result = simulate(satellite, environment, dynamics, initial, solver, backend=lesson.backend,
                  resultsformat=ResultsFormat(satellite_position=True, satellite_velocity=True, magnetic_torque=True, magnetic_field=True, N=5))

run = result.satellites["sat_000"]
field = np.linalg.norm(np.asarray(run.magnetic_field), axis=1)
torque = np.linalg.norm(np.asarray(run.magnetic_torque), axis=1)
rate = np.rad2deg(np.linalg.norm(np.asarray(run.satellite_rate), axis=1))
print(f"field strength {field.min() * 1e6:.1f} to {field.max() * 1e6:.1f} uT")
print(f"torque magnitude {torque[0] * 1e9:.0f} nN m at start, peak {torque.max() * 1e9:.0f} nN m")
# m x B turns the dipole toward the field, like a compass needle.
dipole_i = np.array([Quaternion(q).body_to_inertial(np.array([1.0, 0.0, 0.0])) for q in run.satellite_attitude])
b_i = np.asarray(run.magnetic_field)
angle = np.rad2deg(np.arccos(np.clip(np.sum(dipole_i * b_i, axis=1) / np.linalg.norm(b_i, axis=1), -1.0, 1.0)))
k = int(np.argmin(angle))
print(f"dipole-to-field angle {angle[0]:.0f} deg at start, minimum {angle[k]:.0f} deg at {run.times_s[k]:.0f} s "
      f"(torque {torque[k] * 1e9:.0f} nN m there), {angle[-1]:.0f} deg at the end")
print(f"body rate after {run.times_s[-1]:.0f} s: {rate[-1]:.2f} deg/s (peak {rate.max():.2f} deg/s)")

fig, _ = plot(
    result,
    MagneticTorquePlot(title="Residual dipole torque (body frame)"),
    BodyAngularRatePlot(title="Body angular rate"),
    title="Residual dipole torque on a 3U CubeSat at 500 km",
    figure_kwargs={"figsize": (9, 6)},
)
lesson.figure(fig, "residual_dipole_torque")
lesson.replay(result, "residual_dipole", ephem=environment.ephemeris, duration_s=10.0,
              keys=[CameraKey(at=0.0, mode="orbit", frame="lvlh", dist_m=2.0, yaw_deg=40.0, pitch_deg=-20.0)])

lesson.done()
