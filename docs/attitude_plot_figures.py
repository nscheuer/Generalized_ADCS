"""Regenerate the attitude-parameter gallery images for the plotting docs.

Writes ``EulerAnglePlot.png``, ``MRPPlot.png`` and ``RodriguezPlot.png`` in
``docs/source/_static/api/plots/`` from a short torque-free tumble, drawn with
the current plot classes. Before drawing, it checks the sign convention on a
pure +z spin: +0.01 rad/s for 17.5 s must plot yaw +0.175 rad (+10.03 deg),
sigma_z +0.04378 and rho_z +0.08772.

Usage, from the repository root::

    python docs/attitude_plot_figures.py [Python|C|Rust] [--out DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

from GenADCS import (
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
from GenADCS.backends.shared.plotting import EulerAnglePlot, MRPPlot, RodriguezPlot, plot

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "docs" / "source" / "_static" / "api" / "plots"
PANELS = (EulerAnglePlot, MRPPlot, RodriguezPlot)


def tumble(backend, rates, tf, dt):
    """Torque-free rotation from the identity attitude."""
    initial = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=rates),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 7_612.6, 0.0),
            julian_date=2_461_000.5,
        ),
    )
    return simulate(
        Satellite(
            geometry=SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])
        ),
        Environment(planetary_body=Earth()),
        DynamicsConfig(forces=[], torques=[]),
        initial,
        CoupledSolver(CoupledRK4Propagator(dt=dt), tf=tf, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(satellite_attitude=True),
    )


def check_signs(backend):
    """A +z spin must give positive yaw, sigma_z and rho_z, and no x or y part."""
    result = tumble(backend, (0.0, 0.0, 0.01), tf=17.5, dt=0.5)
    angle = 0.01 * 17.5
    expected = {
        EulerAnglePlot: (0.0, 0.0, angle),
        MRPPlot: (0.0, 0.0, np.tan(angle / 4)),
        RodriguezPlot: (0.0, 0.0, np.tan(angle / 2)),
    }
    for panel, want in expected.items():
        _, values = panel()._series(result)
        np.testing.assert_allclose(values[-1], want, atol=1e-9, err_msg=panel.__name__)
        print(f"sign check {panel.__name__}: {np.array2string(values[-1], precision=5)}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("backend", nargs="?", default="Python", choices=("Python", "C", "Rust"))
    parser.add_argument(
        "--out", type=Path, default=OUT, help=f"output folder (default: {OUT.relative_to(REPO)})"
    )
    args = parser.parse_args()
    check_signs(args.backend)

    # About 2 rad of rotation in 15 s: below 180 degrees, so the Rodrigues
    # parameters stay finite and the MRP stays on the principal set.
    result = tumble(args.backend, (0.05, -0.075, 0.1), tf=15.0, dt=0.1)
    args.out.mkdir(parents=True, exist_ok=True)
    for panel in PANELS:
        # Same size and resolution as the other gallery images: 768 x 480 px.
        fig, ax = plot(result, panel(), figure_kwargs={"figsize": (6.4, 4.0)})
        if ax.texts:  # plot() draws "Unable to plot data" instead of raising
            raise RuntimeError(f"{panel.__name__}: {ax.texts[0].get_text()}")
        path = args.out / f"{panel.__name__}.png"
        fig.savefig(path, dpi=120)
        print(
            f"wrote {path}  last value {np.array2string(panel()._series(result)[1][-1], precision=4)}"
        )


if __name__ == "__main__":
    main()
