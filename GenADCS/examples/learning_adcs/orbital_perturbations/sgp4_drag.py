"""Drag-driven orbit decay: a 3U CubeSat at 300 km, with and without drag.

The same 4 kg 3U CubeSat starts at the two-body circular speed for 300 km,
inclined 50 deg (in the J2 field the orbit is really about 288 x 300 km), and
is propagated for two days twice, both times with J2 gravity: once with
aerodynamic drag (NRLMSISE-00 atmosphere, projected-area drag model) and once
without. The difference in semi-major axis shows how drag removes orbital
energy. SGP4 is not available in GenADCS 0.3.0, so the drag is integrated
directly in the coupled solver instead of through an SGP4 B* term.

Run from the repository root:
    python GenADCS/examples/learning_adcs/orbital_perturbations/sgp4_drag.py [--save DIR]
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
    NRLMSISE00,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    State,
    simulate,
)
from GenADCS.backends.python.dynamics import ProjectedAreaDragForceModel, ZonalForceModel  # noqa: E402
from GenADCS.backends.shared.plotting import AltitudePlot, AtmosphericDensityPlot, plot  # noqa: E402

lesson = Lesson(__doc__)

# A 4 kg, 10 x 10 x 30 cm 3U CubeSat. Drag acts on its six outer panels.
geometry = SatelliteGeometry(
    mass=4.0,
    inertia=np.diag((0.0333, 0.0333, 0.00667)),
    panels=[
        SatellitePanel(position=(0.05, 0.0, 0.0), orientation=(0.0, np.pi / 2, 0.0), dimensions=(0.1, 0.3), cd=2.2),
        SatellitePanel(position=(-0.05, 0.0, 0.0), orientation=(0.0, -np.pi / 2, 0.0), dimensions=(0.1, 0.3), cd=2.2),
        SatellitePanel(position=(0.0, 0.05, 0.0), orientation=(-np.pi / 2, 0.0, 0.0), dimensions=(0.1, 0.3), cd=2.2),
        SatellitePanel(position=(0.0, -0.05, 0.0), orientation=(np.pi / 2, 0.0, 0.0), dimensions=(0.1, 0.3), cd=2.2),
        SatellitePanel(position=(0.0, 0.0, 0.15), orientation=(0.0, 0.0, 0.0), dimensions=(0.1, 0.1), cd=2.2),
        SatellitePanel(position=(0.0, 0.0, -0.15), orientation=(np.pi, 0.0, 0.0), dimensions=(0.1, 0.1), cd=2.2),
    ],
)
satellite = Satellite(geometry=geometry)
environment = Environment(planetary_body=Earth(), atmosphere=NRLMSISE00())

# Two-body circular speed at 300 km, inclined 50 degrees (about 288 x 300 km with J2).
mu, RE = 3.986004418e14, 6_378_137.0
radius = RE + 300e3
speed = np.sqrt(mu / radius)
initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
    orbit=OrbitalState.from_cartesian(
        position=(radius, 0.0, 0.0),
        velocity=(0.0, speed * np.cos(np.deg2rad(50.0)), speed * np.sin(np.deg2rad(50.0))),
        julian_date=2_461_000.5,
    ),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=20.0), tf=2 * 86_400.0, progress=False)
gravity = ZonalForceModel(geometry, environment, degrees=(2,))
CASES = {
    "with drag": DynamicsConfig(forces=[gravity, ProjectedAreaDragForceModel(geometry)], torques=[]),
    "without drag": DynamicsConfig(forces=[gravity], torques=[]),
}
results = {
    name: simulate(satellite, environment, dynamics, initial, solver, backend=lesson.backend,
                   resultsformat=ResultsFormat(N=3, satellite_position=True, satellite_velocity=True,
                                               atmospheric_density=True))
    for name, dynamics in CASES.items()
}

# ---------------------------------------------------------------- numbers


def semi_major_axis(run):
    """Osculating semi-major axis [m] from the vis-viva equation."""
    r = np.linalg.norm(run.satellite_position, axis=1)
    v2 = np.sum(run.satellite_velocity**2, axis=1)
    return 1.0 / (2.0 / r - v2 / mu)


drag, free = (results[name].satellites["sat_000"] for name in CASES)
days = drag.times_s / 86_400.0
delta_a = semi_major_axis(drag) - semi_major_axis(free)
# Average over one orbit to remove the twice-per-orbit J2 wiggle.
per_orbit = int(round(2 * np.pi * np.sqrt(radius**3 / mu) / np.diff(drag.times_s)[0]))
mean_delta_a = np.convolve(delta_a, np.ones(per_orbit) / per_orbit, mode="valid")
mean_days = days[per_orbit // 2: per_orbit // 2 + mean_delta_a.size]
rate = np.polyfit(mean_days, mean_delta_a, 1)[0]
print(f"orbit-averaged semi-major axis difference after 2 days: {mean_delta_a[-1] / 1e3:.2f} km "
      f"(average {rate / 1e3:.2f} km/day)")
gap = np.linalg.norm(drag.satellite_position[-1] - free.satellite_position[-1])
print(f"final position difference: {gap / 1e3:.0f} km")
rho = drag.atmospheric_density
print(f"density along the orbit: {rho.min():.2e} .. {rho.max():.2e} kg/m^3, mean {rho.mean():.2e}")

# The same spacecraft as an SGP4 B* term, and a simple decay estimate.
mean_area = sum(p.dimensions[0] * p.dimensions[1] for p in geometry.panels) / 4.0
ballistic = 2.2 * mean_area / geometry.mass  # C_D A / m [m^2/kg]
print(f"mean projected area {mean_area:.3f} m^2, C_D A / m = {ballistic:.4f} m^2/kg, "
      f"equivalent B* = {0.5 * 0.15696615 * ballistic:.3e} / Earth radius")
print(f"estimate da/dt = -rho (C_D A/m) sqrt(mu a) = "
      f"{-rho.mean() * ballistic * np.sqrt(mu * radius) * 86_400 / 1e3:.2f} km/day")

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(days, delta_a / 1e3, color="tab:blue", alpha=0.35, linewidth=0.8, label="osculating")
ax.plot(mean_days, mean_delta_a / 1e3, color="tab:blue", linewidth=2, label="averaged over one orbit")
ax.legend()
ax.set(xlabel="Time [days]", ylabel="Semi-major axis difference [km]",
       title="Effect of drag: semi-major axis with drag minus without drag")
ax.grid(alpha=0.3)
fig.tight_layout()
lesson.figure(fig, "drag_decay")

fig, _ = plot(
    results["with drag"],
    AltitudePlot(),
    AtmosphericDensityPlot(),
    title="Two days at 300 km with drag",
    figure_kwargs={"figsize": (9, 6)},
)
lesson.figure(fig, "drag_altitude")

lesson.done()
