"""Solar radiation pressure torque: a 3U CubeSat flies from sunlight into eclipse.

A 4 kg, 10 x 10 x 30 cm spacecraft in a circular 500 km orbit starts in
sunlight and enters Earth's shadow about 17 minutes later. Its center of mass
sits 2 cm from the geometric center along the long (z) axis, so sunlight on
its faces produces a small torque. The torque drops to zero in eclipse.

Run from the repository root:
    python GenADCS/examples/learning_adcs/disturbance_torques/srp_torque.py [--save DIR] [--video]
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
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    State,
    simulate,
)
from GenADCS.backends.python.dynamics import ProjectedAreaSRPTorqueModel  # noqa: E402
from GenADCS.backends.shared.plotting import EclipseStatePlot, SRPTorquePlot, plot  # noqa: E402
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

# Six outward-facing panels of a 10 x 10 x 30 cm box, long axis along body z.
# eta_s, eta_d and eta_a are the specular, diffuse and absorbed fractions of sunlight.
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
                                 dimensions=(width, height), eta_s=0.3, eta_d=0.3, eta_a=0.4))

geometry = SatelliteGeometry(
    mass=4.0,
    inertia=np.diag((0.0333, 0.0333, 0.00667)),
    panels=panels,
    center_of_mass=(0.0, 0.0, 0.02),
)
satellite = Satellite(geometry=geometry)
environment = Environment(planetary_body=Earth(), ephemeris=DE421())  # DE421 gives the Sun position
dynamics = DynamicsConfig(torques=[ProjectedAreaSRPTorqueModel(geometry)])

# Circular 500 km orbit in the inertial x-y plane, starting 285 deg along it
# (on this date, about 17 minutes before eclipse entry).
mu = environment.planetary_body.gravitational_parameter
radius = 6_378_137.0 + 500_000.0
phase = np.deg2rad(285.0)
speed = np.sqrt(mu / radius)
initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
    orbit=OrbitalState.from_cartesian(
        position=(radius * np.cos(phase), radius * np.sin(phase), 0.0),
        velocity=(-speed * np.sin(phase), speed * np.cos(phase), 0.0),
        julian_date=2_461_000.5,
    ),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=2.0), tf=1500.0, progress=False)
result = simulate(satellite, environment, dynamics, initial, solver, backend=lesson.backend,
                  resultsformat=ResultsFormat(satellite_position=True, satellite_velocity=True, solar_radiation_torque=True, eclipse_state=True, N=5))

run = result.satellites["sat_000"]
light = np.asarray(run.eclipse_state)[:, 0]
magnitude = np.linalg.norm(np.asarray(run.solar_radiation_torque), axis=1)
entry = run.times_s[np.argmax(light < 0.5)]
print(f"eclipse entry at t = {entry:.0f} s ({entry / 60:.1f} min)")
print(f"SRP torque magnitude in sunlight: {magnitude[light == 1.0].min() * 1e9:.2f} to "
      f"{magnitude[light == 1.0].max() * 1e9:.2f} nN m")
print(f"largest SRP torque magnitude in full shadow: {magnitude[light == 0.0].max() * 1e9:.2f} nN m")

fig, _ = plot(
    result,
    SRPTorquePlot(title="SRP torque (body frame)"),
    EclipseStatePlot(title="Sunlight reaching the spacecraft"),
    title="Solar radiation pressure torque at 500 km",
    figure_kwargs={"figsize": (9, 6)},
)
lesson.figure(fig, "srp_torque")
lesson.replay(result, "srp_eclipse", ephem=environment.ephemeris, duration_s=10.0,
              keys=[CameraKey(at=0.0, mode="orbit", frame="lvlh", dist_m=2.0, yaw_deg=40.0, pitch_deg=-20.0)])

lesson.done()
