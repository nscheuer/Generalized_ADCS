"""Run a 40,000-step DOP853 simulation and save the quaternion plot.

Run from the repository root:
    venv/bin/python GenADCS/examples/plotting/attitude/aerodynamic_torque.py
"""

# Select the backend for this example: "rust", "cpp", or "python".
backend = "python"

if backend not in ("rust", "cpp", "python"):
    raise ValueError("backend must be rust, cpp, or python")


from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from GenADCS import (
    AttitudeState,
    CoupledDOP853Propagator,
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
from GenADCS.backends.python.dynamics import (
    ProjectedAreaDragForceModel,
    ProjectedAreaDragTorqueModel,
    ZonalForceModel,
)
from GenADCS.backends.shared.plotting import AerodynamicTorquePlot, plot


def main():
    dt = 0.25
    steps = 1_000
    geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[SatellitePanel(position=(0.0, 0.5, 0.0), orientation=(0.0, 0.0, 0.0), dimensions=(1.0, 1.0))])
    satellite = Satellite(geometry=geometry)
    environment = Environment(planetary_body=Earth(), atmosphere=NRLMSISE00())
    dynamics = DynamicsConfig(forces=[ZonalForceModel(geometry, environment, degrees=(2,))], torques=[ProjectedAreaDragTorqueModel(geometry)])
    state = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0),
                               rates=(0.01, -0.015, 0.02)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 7_612.6, 0.0), julian_date=2_461_000.5,
        ),
    )
    solver = CoupledSolver(CoupledDOP853Propagator(dt=dt), tf=steps * dt)
    result = simulate(
        satellite, environment, dynamics, state, solver,
        resultsformat=ResultsFormat(satellite_attitude=False, satellite_rate=False, satellite_wheel_momenta=False, relative_atmospheric_velocity=True, aerodynamic_torque=True),
        backend={"python": "Python", "cpp": "C", "rust": "Rust"}[backend],
    )
    fig, _ = plot(
        result,
        AerodynamicTorquePlot(),
        figure_kwargs={"figsize": (11, 5)}, show=True,
    )
    print(f"Displayed plot with {len(result.satellites['sat_000'].times_s)} samples")
    plt.show()
    return result


if __name__ == "__main__":
    main()
