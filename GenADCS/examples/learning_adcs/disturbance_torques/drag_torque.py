"""Drag torque: a 3U CubeSat turns its long axis toward the flow at 300 km.

A 4 kg, 10 x 10 x 30 cm spacecraft starts 45 deg from its flight direction,
without a spin. Its center of mass sits 2 cm forward of the geometric center
along the long (z) axis, so the center of pressure trails behind it and
aerodynamic drag is a restoring torque. A second, torque-free run with the
same start shows what the angle would do without drag.

Run from the repository root:
    python GenADCS/examples/learning_adcs/disturbance_torques/drag_torque.py [--save DIR] [--video]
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
    NRLMSISE00,
    OrbitalState,
    Quaternion,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    State,
    simulate,
)
from GenADCS.backends.python.dynamics import ProjectedAreaDragTorqueModel  # noqa: E402
from GenADCS.backends.shared.plotting import AerodynamicTorquePlot, Subplot, plot  # noqa: E402
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

# Six outward-facing panels of a 10 x 10 x 30 cm box, long axis along body z.
# Panel orientation is (roll, pitch, yaw) applied to a +z normal.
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
                                 dimensions=(width, height), cd=2.2))

geometry = SatelliteGeometry(
    mass=4.0,
    inertia=np.diag((0.0333, 0.0333, 0.00667)),
    panels=panels,
    center_of_mass=(0.0, 0.0, 0.02),  # 2 cm toward the +z end
)
satellite = Satellite(geometry=geometry)
environment = Environment(planetary_body=Earth(), atmosphere=NRLMSISE00(), ephemeris=DE421())
drag = ProjectedAreaDragTorqueModel(geometry)

# Circular 300 km orbit: position along inertial x, velocity along inertial y.
mu = environment.planetary_body.gravitational_parameter
radius = 6_378_137.0 + 300_000.0
orbit = OrbitalState.from_cartesian(
    position=(radius, 0.0, 0.0), velocity=(0.0, np.sqrt(mu / radius), 0.0), julian_date=2_461_000.5,
)

# Long axis (body z) 45 deg from the velocity, in the orbit plane; body x along the orbit normal.
angle = np.deg2rad(45.0)
body_z = np.array([np.sin(angle), np.cos(angle), 0.0])
body_x = np.array([0.0, 0.0, 1.0])
inertial_to_body = np.vstack([body_x, np.cross(body_z, body_x), body_z])
start = Quaternion.from_dcm(inertial_to_body).components
initial = State(attitude=AttitudeState(orientation=start, rates=(0.0, 0.0, 0.0)), orbit=orbit)

solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=390.0, progress=False)
fmt = ResultsFormat(satellite_position=True, satellite_velocity=True, aerodynamic_torque=True, N=5)
with_drag = simulate(satellite, environment, DynamicsConfig(torques=[drag]), initial, solver,
                     backend=lesson.backend, resultsformat=fmt)
without_drag = simulate(satellite, environment, DynamicsConfig(), initial, solver,
                        backend=lesson.backend, resultsformat=fmt)


class LongAxisToVelocityPlot(Subplot):
    """Angle between the body z axis and the inertial velocity, one line per run."""

    def __init__(self, run_labels, **kwargs):
        super().__init__("satellite_attitude", title="Long axis to velocity", ylabel="Angle [deg]", **kwargs)
        self.run_labels = run_labels

    def _series(self, run):
        sat = run.satellites[self.satellite]
        long_axis = np.array([Quaternion(q).body_to_inertial(np.array([0.0, 0.0, 1.0]))
                              for q in sat.satellite_attitude])
        velocity = np.asarray(sat.satellite_velocity)
        cosine = np.sum(long_axis * velocity, axis=1) / np.linalg.norm(velocity, axis=1)
        return sat.times_s, np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0)))

    def draw(self, ax, runs, mode):
        for run, label, style in zip(runs, self.run_labels, ("-", "--")):
            times, degrees = self._series(run)
            ax.plot(times, degrees, style, label=label)
        ax.set(title=self.title, xlabel="Time [s]", ylabel=self.ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()


alignment = LongAxisToVelocityPlot(("With drag", "Without drag"))
for label, result in (("with drag", with_drag), ("without drag", without_drag)):
    _, degrees = alignment._series(result)
    print(f"{label}: long axis to velocity {degrees[0]:.1f} deg -> {degrees[-1]:.1f} deg "
          f"(smallest {degrees.min():.1f} deg)")
torque = np.asarray(with_drag.satellites["sat_000"].aerodynamic_torque)
print(f"peak drag torque magnitude = {np.linalg.norm(torque, axis=1).max() * 1e9:.0f} nN m")

fig, _ = plot([with_drag, without_drag], alignment, AerodynamicTorquePlot(title="Drag torque (body frame)"),
              title="Drag torque on a 3U CubeSat at 300 km", figure_kwargs={"figsize": (9, 6)})
lesson.figure(fig, "drag_torque")
lesson.replay(with_drag, "drag_torque", ephem=environment.ephemeris, duration_s=10.0,
              keys=[CameraKey(at=0.0, mode="orbit", frame="lvlh", dist_m=1.6, yaw_deg=-60.0, pitch_deg=60.0)])

lesson.done()
