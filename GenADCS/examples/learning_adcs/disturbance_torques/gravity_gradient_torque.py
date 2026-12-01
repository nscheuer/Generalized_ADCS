"""Gravity-gradient torque: stable and unstable orientations of a 3U CubeSat.

A 4 kg, 10 x 10 x 30 cm spacecraft in a circular 500 km orbit turns once per
orbit, as if it were holding a fixed attitude relative to Earth. In the first
run its long (z) axis starts 10 deg from nadir; in the second, a wide (y) axis
starts 10 deg from nadir, which puts the long axis 10 deg from the flight
direction. Gravity gradient is the only torque.

Run from the repository root:
    python GenADCS/examples/learning_adcs/disturbance_torques/gravity_gradient_torque.py [--save DIR] [--video]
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
    Quaternion,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    State,
    simulate,
)
from GenADCS.backends.python.dynamics import StaticGravityGradientModel  # noqa: E402
from GenADCS.backends.shared.plotting import Subplot, plot  # noqa: E402
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

# Gravity-gradient dynamics use only the inertia matrix. The panels give the
# viewer the long 3U shape; they do not affect this torque model.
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
environment = Environment(planetary_body=Earth(), ephemeris=DE421())
dynamics = DynamicsConfig(torques=[StaticGravityGradientModel(geometry)])

# Circular 500 km orbit: position along inertial x, velocity along y, orbit normal along z.
mu = environment.planetary_body.gravitational_parameter
radius = 6_378_137.0 + 500_000.0
orbital_rate = np.sqrt(mu / radius**3)  # rad/s
orbit = OrbitalState.from_cartesian(
    position=(radius, 0.0, 0.0), velocity=(0.0, np.sqrt(mu / radius), 0.0), julian_date=2_461_000.5,
)

# Body x lies along the orbit normal in both runs; the near-nadir axis is tilted
# 10 deg toward the flight direction. The body turns at the orbital rate about x.
tilt = np.deg2rad(10.0)
near_nadir = np.array([-np.cos(tilt), np.sin(tilt), 0.0])
body_x = np.array([0.0, 0.0, 1.0])
starts = {
    "long_axis_near_nadir": np.vstack([body_x, np.cross(near_nadir, body_x), near_nadir]),  # body z near nadir
    "wide_axis_near_nadir": np.vstack([body_x, near_nadir, np.cross(body_x, near_nadir)]),  # body y near nadir
}
solver = CoupledSolver(CoupledRK4Propagator(dt=5.0), tf=6000.0, progress=False)
fmt = ResultsFormat(satellite_velocity=True, satellite_position=True, gravity_gradient_torque=True, N=4)
runs = {}
for name, inertial_to_body in starts.items():
    initial = State(
        attitude=AttitudeState(orientation=Quaternion.from_dcm(inertial_to_body).components,
                               rates=(orbital_rate, 0.0, 0.0)),
        orbit=orbit,
    )
    runs[name] = simulate(satellite, environment, dynamics, initial, solver,
                          backend=lesson.backend, resultsformat=fmt)


class LongAxisToVerticalPlot(Subplot):
    """Angle between the body z axis and the local vertical (nadir or zenith), one line per run."""

    def __init__(self, run_labels, **kwargs):
        super().__init__("satellite_attitude", title="Long axis to local vertical", ylabel="Angle [deg]", **kwargs)
        self.run_labels = run_labels
        self.legend = True

    def _series(self, run):
        sat = run.satellites[self.satellite]
        long_axis = np.array([Quaternion(q).body_to_inertial(np.array([0.0, 0.0, 1.0]))
                              for q in sat.satellite_attitude])
        position = np.asarray(sat.satellite_position)
        cosine = np.abs(np.sum(long_axis * position, axis=1)) / np.linalg.norm(position, axis=1)
        return sat.times_s, np.rad2deg(np.arccos(np.clip(cosine, 0.0, 1.0)))

    def draw(self, ax, runs, mode):
        for run, label in zip(runs, self.run_labels):
            times, values = self._series(run)
            ax.plot(times, values, label=label)
        ax.set(title=self.title, xlabel="Time [s]", ylabel=self.ylabel)
        ax.grid(True, alpha=0.3)
        if self.legend:
            ax.legend(loc="upper right")


class TorqueMagnitudePlot(LongAxisToVerticalPlot):
    """Gravity-gradient torque magnitude in nN m, one line per run."""

    def __init__(self, run_labels):
        super().__init__(run_labels)
        self.title, self.ylabel = "Gravity-gradient torque magnitude", "Torque [nN m]"
        self.legend = False

    def _series(self, run):
        sat = run.satellites[self.satellite]
        return sat.times_s, 1e9 * np.linalg.norm(np.asarray(sat.gravity_gradient_torque), axis=1)


labels = ("Long axis near nadir", "Wide axis near nadir")
angle, magnitude = LongAxisToVerticalPlot(labels), TorqueMagnitudePlot(labels)
for name, result in runs.items():
    _, degrees = angle._series(result)
    _, torque = magnitude._series(result)
    print(f"{name}: long axis to vertical {degrees[0]:.1f} deg at start, range {degrees.min():.1f} to "
          f"{degrees.max():.1f} deg; torque {torque[0]:.1f} nN m at start, peak {torque.max():.1f} nN m")

fig, _ = plot(list(runs.values()), angle, magnitude,
              title="Gravity gradient on a 3U CubeSat at 500 km", figure_kwargs={"figsize": (9, 6)})
lesson.figure(fig, "gravity_gradient_torque")
for name, result in runs.items():
    stable = name.startswith("long")
    lesson.replay(result, "gravity_gradient_stable" if stable else "gravity_gradient_unstable",
                  ephem=environment.ephemeris, duration_s=5.0,
                  keys=[CameraKey(at=0.0, mode="orbit", frame="lvlh", dist_m=1.8, yaw_deg=-90.0, pitch_deg=10.0)],
                  supersample=1, fps=10.0, width=960, height=540, quality="balanced")

lesson.done()
