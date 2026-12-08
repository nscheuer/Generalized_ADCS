"""Detumbling: eight B-dot runs from random post-deployment states.

After deployment the 4 kg 3U CubeSat spins at an uncertain rate. Each of eight
runs draws, from its own seed, a random attitude, a random spin of 1 to 5 deg/s
about a random axis, and a random place on a circular 51.6 deg orbit of 7000 km
radius (about 620 km altitude): a random right ascension of the ascending node
and argument of latitude. Three magnetorquers and a magnetometer run B-dot for 6000 s, about one orbit.
The figure shows the spread of the body rates across the runs.

Run from the repository root:
    python GenADCS/examples/learning_adcs/first_mission/detumbling.py [--save DIR] [--video]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lesson import Lesson  # noqa: E402

from GenADCS import (  # noqa: E402
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    IGRF14,
    Magnetorquer,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    State,
    simulate,
)
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine, BDot  # noqa: E402
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NoGoal  # noqa: E402
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer  # noqa: E402
from GenADCS.backends.shared.plotting import BodyAngularRatePlot, Subplot, plot  # noqa: E402
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)
IDENTITY = (1.0, 0.0, 0.0, 0.0)  # quaternion, scalar first

# The magnetorquer lesson's B-dot setup: three 0.2 A m^2 torquers and a magnetometer.
magnetorquers = [
    Magnetorquer(position=(0.0, 0.0, 0.0), orientation=axis, max_dipole=0.2)
    for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
]
magnetometer = Magnetometer(
    position=np.zeros(3), orientation=np.array(IDENTITY), misalignment=np.array(IDENTITY),
    saturation_value=1e-3, noise=(5e-8) ** 2 * np.eye(3), bias=np.zeros(3),
)
adcs = ADCSSubsystem(
    magnetorquers=magnetorquers,
    sensors=[magnetometer],
    N=1,  # sensors and controller run every step (1 s)
    state_machine=ADCSStateMachine(
        initial="detumble",
        modes=[ADCSMode("detumble", goal=NoGoal(), controller=BDot(gain=5e4))],
    ),
)
# The six 10 x 10 x 30 cm panels of the 3U CubeSat (as in mission_pointing.py).
size = np.array([0.1, 0.1, 0.3])
normals = {
    "+x": (0.0, np.pi / 2, 0.0), "-x": (0.0, -np.pi / 2, 0.0),
    "+y": (-np.pi / 2, 0.0, 0.0), "-y": (np.pi / 2, 0.0, 0.0),
    "+z": (0.0, 0.0, 0.0), "-z": (np.pi, 0.0, 0.0),
}
panels = []
for name, orientation in normals.items():
    axis = "xyz".index(name[1])
    position = np.zeros(3)
    position[axis] = (1.0 if name[0] == "+" else -1.0) * size[axis] / 2
    panels.append(SatellitePanel(position=tuple(position), orientation=orientation,
                                 dimensions=tuple(np.delete(size, axis))))
geometry = SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=panels)
satellite = Satellite(geometry=geometry, adcs=adcs)
environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14(), ephemeris=DE421())
dynamics = DynamicsConfig(forces=[], torques=[])
mu = environment.planetary_body.gravitational_parameter


def unit(vector):
    return vector / np.linalg.norm(vector)


def random_initial_state(rng, radius=7_000_000.0, inclination_deg=51.6, julian_date=2_461_000.5):
    """A random attitude, a 1-5 deg/s spin about a random axis, a random place on a fixed circular orbit."""
    attitude = unit(rng.standard_normal(4))
    rates = np.deg2rad(rng.uniform(1.0, 5.0)) * unit(rng.standard_normal(3))
    raan, latitude = rng.uniform(0.0, 2.0 * np.pi, 2)  # ascending node, argument of latitude
    inc = np.deg2rad(inclination_deg)
    node = np.array([np.cos(raan), np.sin(raan), 0.0])
    normal = np.array([np.sin(raan) * np.sin(inc), -np.cos(raan) * np.sin(inc), np.cos(inc)])
    position = radius * (np.cos(latitude) * node + np.sin(latitude) * np.cross(normal, node))
    velocity = np.sqrt(mu / radius) * (-np.sin(latitude) * node + np.cos(latitude) * np.cross(normal, node))
    return State(
        attitude=AttitudeState(orientation=attitude, rates=rates),
        orbit=OrbitalState.from_cartesian(position=position, velocity=velocity, julian_date=julian_date),
    )


solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=6_000.0, progress=False)
results = []
for seed in range(8):
    rng = np.random.default_rng(seed)
    results.append(simulate(satellite, environment, dynamics, random_initial_state(rng), solver,
                            backend=lesson.backend, seed=seed, resultsformat=ResultsFormat(satellite_position=True, satellite_velocity=True, N=10)))

# ---------------------------------------------------------------- numbers
t = results[0].satellites["sat_000"].times_s
speeds = np.array([np.rad2deg(np.linalg.norm(r.satellites["sat_000"].satellite_rate, axis=1)) for r in results])
for seed, speed in enumerate(speeds):
    above = np.flatnonzero(speed >= 0.5)  # samples at or above 0.5 deg/s
    if above.size == 0:
        when = "always below 0.5 deg/s"
    elif above[-1] == len(speed) - 1:
        when = "still above 0.5 deg/s at the end"
    else:
        when = f"stays below 0.5 deg/s from {t[above[-1] + 1] / 60:.1f} min"
    print(f"run {seed}: |w| {speed[0]:.2f} -> {speed[-1]:.3f} deg/s, {when}")
for minutes in (0, 15, 30, 45, 60, 90):
    i = np.argmin(np.abs(t - 60.0 * minutes))
    print(f"t = {minutes:2d} min: |w| from {speeds[:, i].min():.2f} to {speeds[:, i].max():.2f} deg/s "
          f"(median {np.median(speeds[:, i]):.2f})")
print(f"final |w| at {t[-1]:.0f} s: {speeds[:, -1].min():.3f} to {speeds[:, -1].max():.3f} deg/s")


class SpeedPlot(Subplot):
    """Angular speed |w| of each run in deg/s."""

    def __init__(self, **kwargs):
        super().__init__("satellite_rate", ylabel="Speed [deg/s]", **kwargs)

    def draw(self, ax, runs, mode):
        for run in runs:
            sat = run.satellites[self.satellite]
            ax.plot(sat.times_s, np.rad2deg(np.linalg.norm(sat.satellite_rate, axis=1)), alpha=0.8)
        ax.axhline(0.5, color="k", linestyle="--", linewidth=1, label="0.5 deg/s")
        ax.set(title=self.title, xlabel="Time [s]", ylabel=self.ylabel, yscale="log")
        ax.grid(True, alpha=0.3)
        ax.legend()


fig, _ = plot(
    results,
    BodyAngularRatePlot(title="Body angular rate, eight runs", colors=("C0", "C1", "C2")),
    SpeedPlot(title="Angular speed of each run"),
    layout=(2, 1),
    mode="spaghetti",
    title="B-dot detumbling from random deployment states",
    figure_kwargs={"figsize": (9, 7)},
)
lesson.figure(fig, "detumbling_mc")
lesson.replay(results[0], "detumbling", ephem=environment.ephemeris, duration_s=12.0,
              keys=[CameraKey(at=0.0, mode="orbit", frame="lvlh", dist_m=1.5,
                              yaw_deg=-140.0, pitch_deg=25.0)])

lesson.done()
