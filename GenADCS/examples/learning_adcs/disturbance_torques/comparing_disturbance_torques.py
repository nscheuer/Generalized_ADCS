"""Comparing disturbance torques: drag, SRP, gravity gradient and residual dipole together.

A 4 kg, 10 x 10 x 30 cm spacecraft in a circular 500 km orbit feels all four
environmental torques for one orbit. Its center of mass sits 2 cm from the
geometric center along the long (z) axis, and it carries a 0.01 A m^2
residual dipole along body x. A second run with no torques, from the same
start, shows the attitude the spacecraft would have kept.

Run from the repository root:
    python GenADCS/examples/learning_adcs/disturbance_torques/comparing_disturbance_torques.py [--save DIR] [--video]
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
    NRLMSISE00,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    State,
    simulate,
)
from GenADCS.backends.python.dynamics import (  # noqa: E402
    ProjectedAreaDragTorqueModel,
    ProjectedAreaSRPTorqueModel,
    StaticGravityGradientModel,
    StaticResidualDipoleModel,
)
from GenADCS.backends.shared.plotting import Subplot, plot  # noqa: E402
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

# Six outward-facing panels of a 10 x 10 x 30 cm box, long axis along body z,
# with both a drag coefficient and optical properties.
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
    panels.append(SatellitePanel(position=tuple(position), orientation=orientation, dimensions=(width, height),
                                 cd=2.2, eta_s=0.3, eta_d=0.3, eta_a=0.4))

geometry = SatelliteGeometry(
    mass=4.0,
    inertia=np.diag((0.0333, 0.0333, 0.00667)),
    panels=panels,
    center_of_mass=(0.0, 0.0, 0.02),
)
satellite = Satellite(geometry=geometry)
environment = Environment(planetary_body=Earth(), atmosphere=NRLMSISE00(),
                          magnetic_field=IGRF14(), ephemeris=DE421())
disturbances = DynamicsConfig(torques=[
    ProjectedAreaDragTorqueModel(geometry),
    ProjectedAreaSRPTorqueModel(geometry),
    StaticGravityGradientModel(geometry),
    StaticResidualDipoleModel(dipole_b=np.array([0.01, 0.0, 0.0])),
])

mu = environment.planetary_body.gravitational_parameter
radius = 6_378_137.0 + 500_000.0
period = 2.0 * np.pi * np.sqrt(radius**3 / mu)
initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
    orbit=OrbitalState.from_cartesian(
        position=(radius, 0.0, 0.0), velocity=(0.0, np.sqrt(mu / radius), 0.0), julian_date=2_461_000.5,
    ),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=2.0), tf=round(period), progress=False)
fmt = ResultsFormat(satellite_position=True, satellite_velocity=True, aerodynamic_torque=True, solar_radiation_torque=True, gravity_gradient_torque=True,
                    magnetic_torque=True, eclipse_state=True, N=10)
result = simulate(satellite, environment, disturbances, initial, solver,
                  backend=lesson.backend, resultsformat=fmt)
quiet = simulate(satellite, environment, DynamicsConfig(), initial, solver,
                 backend=lesson.backend, resultsformat=ResultsFormat(satellite_position=True, satellite_velocity=True, N=10))

TORQUES = {
    "aerodynamic_torque": "Drag",
    "solar_radiation_torque": "SRP",
    "gravity_gradient_torque": "Gravity gradient",
    "magnetic_torque": "Residual dipole",
}


class DisturbanceMagnitudePlot(Subplot):
    """Magnitude of each recorded disturbance torque on one log-scale panel."""

    def __init__(self, **kwargs):
        super().__init__("aerodynamic_torque", title="Disturbance torque magnitudes",
                         ylabel="Torque [N m]", **kwargs)

    def draw(self, ax, runs, mode):
        sat = runs[0].satellites[self.satellite]
        for field, label in TORQUES.items():
            magnitude = np.linalg.norm(np.asarray(getattr(sat, field)), axis=1)
            ax.plot(sat.times_s, np.where(magnitude > 0.0, magnitude, np.nan), label=label)
        ax.set(title=self.title, xlabel="Time [s]", ylabel=self.ylabel, yscale="log")
        ax.grid(True, which="major", alpha=0.3)
        ax.legend()


run = result.satellites["sat_000"]
print(f"one orbit = {period:.0f} s; sunlit fraction {np.mean(np.asarray(run.eclipse_state)[:, 0]):.2f}")
for field, label in TORQUES.items():
    magnitude = np.linalg.norm(np.asarray(getattr(run, field)), axis=1)
    print(f"{label:>16}: orbit mean {magnitude.mean() * 1e9:8.2f} nN m, peak {magnitude.max() * 1e9:8.2f} nN m")
rate = np.rad2deg(np.linalg.norm(np.asarray(run.satellite_rate), axis=1))
quiet_q = np.asarray(quiet.satellites["sat_000"].satellite_attitude)[-1]
drift = np.rad2deg(2.0 * np.arccos(min(1.0, abs(float(np.dot(np.asarray(run.satellite_attitude)[-1], quiet_q))))))
print(f"with disturbances: body rate {rate[-1]:.2f} deg/s after one orbit; "
      f"attitude {drift:.0f} deg from the torque-free run")

fig, _ = plot(result, DisturbanceMagnitudePlot(),
              title="Four disturbance torques on a 3U CubeSat at 500 km", figure_kwargs={"figsize": (9, 5)})
lesson.figure(fig, "environmental_torques")
camera = [CameraKey(at=0.0, mode="orbit", frame="lvlh", dist_m=1.5, yaw_deg=-140.0, pitch_deg=18.0)]
lesson.replay(result, "environmental_with_disturbances", ephem=environment.ephemeris, duration_s=12.0, keys=camera)
lesson.replay(quiet, "environmental_without_disturbances", ephem=environment.ephemeris, duration_s=12.0, keys=camera)

lesson.done()
