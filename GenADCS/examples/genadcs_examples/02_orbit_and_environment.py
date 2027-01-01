"""02 - Orbit and environment: Earth, DE421 and IGRF14 with J2 gravity.

What it teaches: an ``Environment`` carrying a planetary body, an ephemeris
(DE421) and a magnetic-field model (IGRF14), and a ``ZonalForceModel`` with
degree 2 (the J2 perturbation) propagating a circular 500 km orbit. The
spacecraft is still bare -- no ADCS -- so this is pure orbital dynamics.

Builds on: 01_satellite_geometry (same 3U geometry, now in an environment
with forces acting on its orbit).

Run from the repository root:
    python GenADCS/examples/genadcs_examples/02_orbit_and_environment.py [C|Rust|Python] [--show] [--save DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from GenADCS import (
    DE421,
    IGRF14,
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
from GenADCS.backends.python.dynamics import ZonalForceModel
from GenADCS.backends.shared.plotting import AltitudePlot, VelocityPlot, plot


def main(backend: str = "C", show: bool = False, save: Path | None = None):
    if not show:
        matplotlib.use("Agg")

    earth = Earth()
    geometry = SatelliteGeometry(mass=4.0, inertia=np.diag((0.03, 0.03, 0.01)), panels=[])
    satellite = Satellite(geometry=geometry)
    environment = Environment(planetary_body=earth, ephemeris=DE421(), magnetic_field=IGRF14())
    dynamics = DynamicsConfig(
        forces=[ZonalForceModel(geometry, environment, degrees=(2,))], torques=[]
    )
    initial = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.01, -0.015, 0.02)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 7_612.6, 0.0),
            julian_date=2_461_000.5,
        ),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=600.0, progress=False)
    result = simulate(
        satellite,
        environment,
        dynamics,
        initial,
        solver,
        backend=backend,
        resultsformat=ResultsFormat(N=5, satellite_position=True, satellite_velocity=True),
    )

    run = result.satellites["sat_000"]
    radius = earth.reference_radius
    altitude = np.linalg.norm(run.satellite_position, axis=1) - radius
    speed = np.linalg.norm(run.satellite_velocity, axis=1)
    print(f"{result.backend}: {len(run.times_s)} samples over {run.times_s[-1]:.0f} s (J2 orbit)")
    print(f"altitude: {altitude[0] / 1000:.1f} -> {altitude[-1] / 1000:.1f} km")
    print(f"speed: {speed[0]:.1f} -> {speed[-1]:.1f} m/s")

    fig, _ = plot(
        result,
        AltitudePlot(title="Altitude (J2 orbit)"),
        VelocityPlot(title="Velocity"),
        layout=(2, 1),
        title="02 - J2 orbit in DE421 / IGRF14 environment",
        show=show,
    )
    if save is not None:
        save.mkdir(parents=True, exist_ok=True)
        fig.savefig(save / "02_orbit_and_environment.png", dpi=150)
        print(f"saved {save / '02_orbit_and_environment.png'}")
    if not show:
        import matplotlib.pyplot as plt

        plt.close(fig)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", nargs="?", default="C", choices=("C", "Rust", "Python"))
    parser.add_argument("--show", action="store_true", help="display the figure interactively")
    parser.add_argument("--save", type=Path, default=None, help="directory for the PNG figure")
    args = parser.parse_args()
    main(backend=args.backend, show=args.show, save=args.save)
