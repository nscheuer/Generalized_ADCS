"""Run a 30-day J2-perturbed DOP853 simulation with Godot visualization and a lat-lon plot.

Run from the repository root:
    venv/bin/python GenADCS/examples/other/plotting/position/J2.py
"""

# Select the backend for this example: "rust", "cpp", or "python".
backend = "cpp"

if backend not in ("rust", "cpp", "python"):
    raise ValueError("backend must be rust, cpp, or python")


from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from GenADCS import (
    AttitudeState,
    CoupledDOP853Propagator,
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
from GenADCS.backends.shared.plotting import LatLonPlot, plot
from GenADCS.backends.shared.viewer import viewer


def main():
    dt = 120.0
    duration_days = 30.0
    tf = duration_days * 86_400.0
    geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)))
    satellite = Satellite(geometry=geometry)
    environment = Environment(planetary_body=Earth())
    dynamics = DynamicsConfig(
        forces=[ZonalForceModel(geometry, environment, degrees=(2,))], torques=[]
    )
    # 500 km circular orbit at ~45 deg inclination to highlight J2 nodal precession.
    state = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 5_383.0, 5_383.0),
            julian_date=2_461_000.5,
        ),
    )
    solver = CoupledSolver(CoupledDOP853Propagator(dt=dt), tf=tf)
    result = simulate(
        satellite,
        environment,
        dynamics,
        state,
        solver,
        resultsformat=ResultsFormat(
            satellite_attitude=True,
            satellite_rate=True,
            satellite_wheel_momenta=False,
            satellite_position=True,
            satellite_velocity=True,
        ),
        backend={"python": "Python", "cpp": "C", "rust": "Rust"}[backend],
    )
    viewer(result, ephem=environment.ephemeris)
    fig, _ = plot(
        result,
        LatLonPlot(linewidth=0.5),
        figure_kwargs={"figsize": (11, 5)},
        show=True,
    )
    print(f"Displayed J2 plot with {len(result.satellites['sat_000'].times_s)} samples")
    plt.show()
    return result


if __name__ == "__main__":
    main()
