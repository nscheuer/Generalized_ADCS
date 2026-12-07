"""J2 perturbation: two-body, J2 and J2-J6 gravity on the same orbit.

A 4 kg CubeSat starts at about 500 km altitude on a 49.8 deg inclined orbit and
is propagated for two days three times: with central (two-body) gravity
only, with J2, and with J2 through J6. The script compares the orbits and the
drift of the ascending node, and prints the J2 node rate from theory.

Run from the repository root:
    python GenADCS/examples/learning_adcs/orbital_perturbations/j2_perturbation.py [--save DIR]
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
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.dynamics import ZonalForceModel  # noqa: E402

lesson = Lesson(__doc__)

geometry = SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[])
satellite = Satellite(geometry=geometry)
environment = Environment(planetary_body=Earth())
initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
    orbit=OrbitalState.from_cartesian(
        position=(6_878_000.0, 0.0, 0.0), velocity=(0.0, 4_900.0, 5_800.0), julian_date=2_461_000.5,
    ),
)
# Two days; a 20 s step is plenty for the orbit, and nothing turns the body.
solver = CoupledSolver(CoupledRK4Propagator(dt=20.0), tf=2 * 86_400.0, progress=False)

# The gravity model: degrees=() is central gravity only, (2,) adds J2,
# and (2, 3, 4, 5, 6) adds J2 through J6.
MODELS = {"J0": (), "J2": (2,), "J6": (2, 3, 4, 5, 6)}
runs = {}
for name, degrees in MODELS.items():
    dynamics = DynamicsConfig(forces=[ZonalForceModel(geometry, environment, degrees=degrees)], torques=[])
    result = simulate(satellite, environment, dynamics, initial, solver, backend=lesson.backend,
                      resultsformat=ResultsFormat(N=3, satellite_position=True, satellite_velocity=True))
    runs[name] = result.satellites["sat_000"]


def node_and_inclination(r, v):
    """Right ascension of the ascending node and inclination [deg] from r, v."""
    h = np.cross(r, v)
    node = np.unwrap(np.arctan2(h[:, 0], -h[:, 1]))
    incl = np.arccos(h[:, 2] / np.linalg.norm(h, axis=1))
    return np.rad2deg(node), np.rad2deg(incl)


# Secular J2 node rate from theory, for comparison.
mu, RE, J2 = 3.986004418e14, 6_378_137.0, 1.08262668e-3
r0, v0 = np.array(initial.orbit.position), np.array(initial.orbit.velocity)
a = 1.0 / (2.0 / np.linalg.norm(r0) - v0 @ v0 / mu)
e = np.linalg.norm(np.cross(v0, np.cross(r0, v0)) / mu - r0 / np.linalg.norm(r0))
i0 = np.arccos(np.cross(r0, v0)[2] / np.linalg.norm(np.cross(r0, v0)))
n = np.sqrt(mu / a**3)
node_rate = -1.5 * n * J2 * (RE / (a * (1 - e**2))) ** 2 * np.cos(i0)
print(f"a = {a / 1e3:.1f} km, e = {e:.4f}, i = {np.rad2deg(i0):.2f} deg, "
      f"period = {2 * np.pi / n / 60:.1f} min")
print(f"theory (J2, secular): node drift {np.rad2deg(node_rate) * 86_400:+.3f} deg/day")

elements = {}
for name, run in runs.items():
    days = run.times_s / 86_400.0
    node, incl = node_and_inclination(run.satellite_position, run.satellite_velocity)
    elements[name] = (days, node - node[0], incl)
    slope = np.polyfit(days, node - node[0], 1)[0]
    print(f"{name}: node drift {slope:+.3f} deg/day, change after 2 days {node[-1] - node[0]:+.3f} deg, "
          f"inclination {incl.min():.3f} .. {incl.max():.3f} deg")
gap = np.linalg.norm(runs["J6"].satellite_position[-1] - runs["J2"].satellite_position[-1])
print(f"final position difference J6 vs J2: {gap / 1e3:.1f} km; "
      f"J2 vs J0: {np.linalg.norm(runs['J2'].satellite_position[-1] - runs['J0'].satellite_position[-1]) / 1e3:.0f} km")

# ---------------------------------------------------------------- figures
COLORS = {"J0": "tab:gray", "J2": "tab:blue", "J6": "tab:orange"}
LABELS = {"J0": "two-body (J0)", "J2": "J2", "J6": "J2 through J6"}

fig = plt.figure(figsize=(13, 4.8))
for idx, (name, run) in enumerate(runs.items(), start=1):
    ax = fig.add_subplot(1, 3, idx, projection="3d")
    u, w = np.mgrid[0:2 * np.pi:25j, 0:np.pi:13j]
    ax.plot_wireframe(RE * np.cos(u) * np.sin(w), RE * np.sin(u) * np.sin(w), RE * np.cos(w),
                      color="0.8", linewidth=0.3)
    p = run.satellite_position
    ax.plot(p[:, 0], p[:, 1], p[:, 2], color=COLORS[name], linewidth=0.5)
    lim = 7.0e6
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-lim, lim), title=f"{LABELS[name]}, 2 days")
    ax.set_box_aspect((1, 1, 1), zoom=1.2)
    ax.set_axis_off()
    ax.view_init(elev=90, azim=-90)  # looking down from above the north pole
lesson.figure(fig, "j2_orbits")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
for name, (days, dnode, incl) in elements.items():
    ax1.plot(days, dnode, color=COLORS[name], label=LABELS[name])
    ax2.plot(days, incl, color=COLORS[name], label=LABELS[name])
ax1.plot(days, np.rad2deg(node_rate) * 86_400 * days, "k--", linewidth=1, label="J2 theory")
ax1.set(ylabel="Change in node [deg]", title="Ascending node (RAAN)")
ax2.set(ylabel="Inclination [deg]", xlabel="Time [days]", title="Inclination")
for ax in (ax1, ax2):
    ax.grid(alpha=0.3)
ax1.legend()
fig.tight_layout()
lesson.figure(fig, "j2_elements")

lesson.done()
