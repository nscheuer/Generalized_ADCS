"""Learning GenADCS: plotting results and saving them for the 3-D viewer.

Runs a short tumbling simulation, draws attitude and body-rate plots, saves
them as a PNG, saves the result to HDF5, and writes a ``.vizlog`` file that
the GenADCS 3-D viewer can open.

Run from the repository root:
    python GenADCS/examples/learning_genadcs/plotting.py [Python|C|Rust] [--save DIR] [--show]
"""
import argparse
import warnings
from pathlib import Path

import matplotlib

import numpy as np

from GenADCS import (
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SimulationResult,
    State,
    simulate,
)
from GenADCS.backends.shared.plotting import (
    BodyAngularRatePlot,
    SatelliteAttitudeQuaternionPlot,
    plot,
)
from GenADCS.backends.shared.viewer import results_to_vizlog

parser = argparse.ArgumentParser()
parser.add_argument("backend", nargs="?", default="Python", choices=("Python", "C", "Rust"))
parser.add_argument("--save", type=Path, default=Path("learning_genadcs_output"))
parser.add_argument("--show", action="store_true", help="open the plot window")
args = parser.parse_args()
if not args.show:
    matplotlib.use("Agg")  # draw off-screen, for scripts and CI
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
args.save.mkdir(parents=True, exist_ok=True)

geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])
environment = Environment(planetary_body=Earth(), ephemeris=DE421())
initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.01, -0.015, 0.02)),
    orbit=OrbitalState.from_cartesian(
        position=(6_878_137.0, 0.0, 0.0), velocity=(0.0, 7_612.6, 0.0), julian_date=2_461_000.5,
    ),
)
result = simulate(
    Satellite(geometry=geometry),
    environment,
    DynamicsConfig(forces=[], torques=[]),
    initial,
    CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=1_200.0, progress=False),
    backend=args.backend,
    # Record every 4th step, and add position and velocity for the viewer.
    resultsformat=ResultsFormat(N=4, satellite_position=True, satellite_velocity=True),
)

# 1. Plots: one panel per Subplot; plot() returns a Matplotlib figure.
fig, _ = plot(
    result,
    SatelliteAttitudeQuaternionPlot(title="Attitude quaternion"),
    BodyAngularRatePlot(title="Body angular rate"),
    title=f"Tumbling spacecraft ({result.backend} backend)",
    figure_kwargs={"figsize": (10, 6)},
    show=args.show,
)
fig.savefig(args.save / "attitude_and_rate.png", dpi=150)

# 2. Results on disk: HDF5, readable from any backend.
result.save(args.save / "tumble.h5")
reloaded = SimulationResult.load(args.save / "tumble.h5")
assert np.allclose(reloaded.satellites["sat_000"].satellite_attitude,
                   result.satellites["sat_000"].satellite_attitude)

# 3. The 3-D viewer: write a .vizlog. Open it with
#    python -m GenADCS.backends.shared.viewer view <file>
vizlog = results_to_vizlog(result, args.save / "tumble.vizlog", ephem=environment.ephemeris, overwrite=True)
print(f"wrote {args.save / 'attitude_and_rate.png'}, {args.save / 'tumble.h5'} and {vizlog}")
