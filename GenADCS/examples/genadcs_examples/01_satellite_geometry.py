"""01 - Satellite geometry: a bare 3U with panels, no ADCS.

What it teaches: ``SatelliteGeometry`` (mass, inertia, outer panels), a
``Satellite`` with no ADCS hardware, and a torque-free attitude run. There is
no controller, estimator, sensor or actuator yet -- the spacecraft simply
tumbles, so its body-rate magnitude stays (nearly) constant.

Builds on: nothing. This is the first example in the series; every later
example adds one piece of hardware or software to this geometry.

Run from the repository root:
    python GenADCS/examples/genadcs_examples/01_satellite_geometry.py [Rust|C|Python] [--show] [--save DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from GenADCS import (
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    State,
    simulate,
)
from GenADCS.backends.shared.plotting import (
    BodyAngularRatePlot,
    SatelliteAttitudeQuaternionPlot,
    plot,
)


def make_3u_panels() -> list[SatellitePanel]:
    """The six outer faces of a 10 x 10 x 30 cm 3U CubeSat (long axis +Z)."""
    return [
        SatellitePanel(
            position=(0.05, 0.0, 0.0), orientation=(0.0, np.pi / 2, 0.0), dimensions=(0.3, 0.1)
        ),
        SatellitePanel(
            position=(-0.05, 0.0, 0.0), orientation=(0.0, -np.pi / 2, 0.0), dimensions=(0.3, 0.1)
        ),
        SatellitePanel(
            position=(0.0, 0.05, 0.0), orientation=(-np.pi / 2, 0.0, 0.0), dimensions=(0.1, 0.3)
        ),
        SatellitePanel(
            position=(0.0, -0.05, 0.0), orientation=(np.pi / 2, 0.0, 0.0), dimensions=(0.1, 0.3)
        ),
        SatellitePanel(
            position=(0.0, 0.0, 0.15), orientation=(0.0, 0.0, 0.0), dimensions=(0.1, 0.1)
        ),
        SatellitePanel(
            position=(0.0, 0.0, -0.15), orientation=(np.pi, 0.0, 0.0), dimensions=(0.1, 0.1)
        ),
    ]


def main(backend: str = "Rust", show: bool = False, save: Path | None = None):
    if not show:
        matplotlib.use("Agg")

    geometry = SatelliteGeometry(
        mass=4.0,
        inertia=np.diag((0.03, 0.03, 0.01)),
        panels=make_3u_panels(),
    )
    satellite = Satellite(geometry=geometry)  # no ADCS subsystem at all
    environment = Environment(planetary_body=Earth())
    initial = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.08, -0.06, 0.05)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 7_612.6, 0.0),
            julian_date=2_461_000.5,
        ),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=120.0, progress=False)
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        initial,
        solver,
        backend=backend,
    )

    run = result.satellites["sat_000"]
    rates = np.linalg.norm(run.satellite_rate, axis=1)
    print(
        f"{result.backend}: 3U mass {geometry.mass} kg, {len(geometry.panels)} panels, "
        f"{len(run.times_s)} samples"
    )
    print(
        f"torque-free body rate: {rates[0]:.4f} -> {rates[-1]:.4f} rad/s "
        f"(change {rates[-1] - rates[0]:+.2e})"
    )
    print("final attitude quaternion:", np.round(run.satellite_attitude[-1], 6))

    fig, _ = plot(
        result,
        SatelliteAttitudeQuaternionPlot(title="Attitude quaternion"),
        BodyAngularRatePlot(title="Body angular rate"),
        layout=(2, 1),
        title="01 - Torque-free 3U (no ADCS)",
        show=show,
    )
    if save is not None:
        save.mkdir(parents=True, exist_ok=True)
        fig.savefig(save / "01_satellite_geometry.png", dpi=150)
        print(f"saved {save / '01_satellite_geometry.png'}")
    if not show:
        import matplotlib.pyplot as plt

        plt.close(fig)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", nargs="?", default="Rust", choices=("Rust", "C", "Python"))
    parser.add_argument("--show", action="store_true", help="display the figure interactively")
    parser.add_argument("--save", type=Path, default=None, help="directory for the PNG figure")
    args = parser.parse_args()
    main(backend=args.backend, show=args.show, save=args.save)
