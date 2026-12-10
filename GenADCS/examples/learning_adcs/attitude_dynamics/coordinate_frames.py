"""Coordinate frames: inertial (I), body (B) and orbit (O) frames along one orbit.

A slowly tumbling 3U CubeSat flies one orbit at 500 km, 45 deg inclination.
From its recorded position, velocity and attitude the script builds the
rotation matrices R_BI (inertial to body) and R_OI (inertial to orbit),
draws the three frames in 3-D, and checks that the same nadir vector,
expressed in each frame, is related by those matrices.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_dynamics/coordinate_frames.py [--save DIR]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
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
    State,
    simulate,
)

lesson = Lesson(__doc__)

# A 3U CubeSat tumbling slowly on a 500 km, 45-degree orbit, for one orbit.
geometry = SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[])
satellite = Satellite(geometry=geometry)
environment = Environment(planetary_body=Earth(), ephemeris=DE421())
initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.002, -0.001, 0.003)),
    orbit=OrbitalState.from_cartesian(
        position=(6_878_137.0, 0.0, 0.0), velocity=(0.0, 5_382.9, 5_382.9), julian_date=2_461_000.5,
    ),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=5_677.0, progress=False)
result = simulate(satellite, environment, DynamicsConfig(forces=[], torques=[]), initial, solver,
                  backend=lesson.backend,
                  resultsformat=ResultsFormat(N=20, satellite_position=True, satellite_velocity=True))
run = result.satellites["sat_000"]


def R_BI(q):
    """Inertial-to-body rotation matrix from a GenADCS attitude quaternion."""
    return Quaternion(q).to_dcm()


def R_OI(r, v):
    """Inertial-to-orbit matrix for this lesson's frame: x along-track, z nadir, y = z cross x."""
    z = -r / np.linalg.norm(r)                 # nadir
    y = -np.cross(r, v)
    y /= np.linalg.norm(y)                     # minus the orbit normal
    x = np.cross(y, z)                         # along-track
    return np.vstack((x, y, z))                # rows are the O axes in I


# The same vector in three frames: v^B = R_BI v^I and v^O = R_OI v^I.
k = len(run.times_s) // 4  # a quarter of the way around the orbit
r, v, q = run.satellite_position[k], run.satellite_velocity[k], run.satellite_attitude[k]
nadir_I = -r / np.linalg.norm(r)
nadir_B = R_BI(q) @ nadir_I
nadir_O = R_OI(r, v) @ nadir_I
R_BO = R_BI(q) @ R_OI(r, v).T  # orbit to body
print(f"t = {run.times_s[k]:.0f} s")
print("  nadir in I:", np.round(nadir_I, 4) + 0.0)
print("  nadir in O:", np.round(nadir_O, 4) + 0.0)
print("  nadir in B:", np.round(nadir_B, 4) + 0.0)
print(f"  |R_BO nadir_O - nadir_B| = {np.linalg.norm(R_BO @ nadir_O - nadir_B):.1e}")

# ---------------------------------------------------------------- figures
RE = 6_378_137.0
COLORS = ("tab:red", "tab:green", "tab:blue")  # x, y, z
samples = np.linspace(0, len(run.times_s) - 1, 9)[:-1].astype(int)


def scene(title):
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(projection="3d")
    u, w = np.mgrid[0:2 * np.pi:25j, 0:np.pi:13j]
    ax.plot_wireframe(RE * np.cos(u) * np.sin(w), RE * np.sin(u) * np.sin(w), RE * np.cos(w),
                      color="0.75", linewidth=0.4)
    p = run.satellite_position
    ax.plot(p[:, 0], p[:, 1], p[:, 2], color="0.3", linewidth=1.2, label="orbit")
    lim = 7.5e6
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-lim, lim), title=title)
    ax.set_box_aspect((1, 1, 1), zoom=1.3)
    ax.set_axis_off()
    ax.view_init(elev=22, azim=-60)
    return fig, ax


def triad(ax, origin, rows, length, labels, head=0.2):
    for axis, color, label in zip(rows, COLORS, labels):
        ax.quiver(*origin, *(length * axis), color=color, linewidth=2, arrow_length_ratio=head)
        if label:
            tip = origin + 1.15 * length * axis
            ax.text(*tip, label, color=color, fontsize=11)


fig, ax = scene(r"Inertial frame $\mathcal{I}$, fixed with the stars")
triad(ax, np.zeros(3), np.eye(3), 8.0e6, (r"$x_\mathcal{I}$", r"$y_\mathcal{I}$", r"$z_\mathcal{I}$"), head=0.1)
lesson.figure(fig, "inertial_frame")

fig, ax = scene(r"Orbit frame $\mathcal{O}$: $x$ along-track, $z$ nadir")
for i, k in enumerate(samples):
    rows = R_OI(run.satellite_position[k], run.satellite_velocity[k])
    labels = (r"$x_\mathcal{O}$", r"$y_\mathcal{O}$", r"$z_\mathcal{O}$") if i == 0 else (None,) * 3
    triad(ax, run.satellite_position[k], rows, 2.0e6, labels)
lesson.figure(fig, "orbit_frame")

fig, ax = scene(r"Body frame $\mathcal{B}$, fixed to the tumbling spacecraft")
for i, k in enumerate(samples):
    rows = R_BI(run.satellite_attitude[k])  # rows are the B axes in I
    labels = (r"$x_\mathcal{B}$", r"$y_\mathcal{B}$", r"$z_\mathcal{B}$") if i == 0 else (None,) * 3
    triad(ax, run.satellite_position[k], rows, 2.0e6, labels)
lesson.figure(fig, "body_frame")

lesson.done()
