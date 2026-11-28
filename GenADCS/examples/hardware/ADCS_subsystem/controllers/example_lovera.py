"""Single-state pointing example using the Lovera magnetorquer-only controller.

Uses ``KeplerianOrbitalPropagator`` + ``RK4AttitudePropagator`` in an inclined
LEO orbit so the geomagnetic field rotates in inertial space and provides full
three-axis controllability.

Run from the repository root with:
``venv/bin/python GenADCS/examples/hardware/ADCS_subsystem/controllers/example_lovera.py``
"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import Earth, Environment, IGRF14
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    ADCSSubsystem,
    Lovera,
    Magnetorquer,
    Satellite,
    SatelliteGeometry,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer
from GenADCS.backends.python.propagation import (
    KeplerianOrbitalPropagator,
    RK4AttitudePropagator,
)
from GenADCS.backends.python.simulate import ResultsFormat, simulate
from GenADCS.backends.python.solver import AttitudeSolver, OrbitalSolver, Solver
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State
from GenADCS.backends.shared.plotting import (
    BodyAngularRatePlot,
    CommandedMagneticDipolePlot,
    SatelliteAttitudeQuaternionPlot,
    plot,
)


def main(show: bool = True):
    dt = 0.5
    geometry = SatelliteGeometry(
        mass=12.0,
        inertia=np.diag((0.15, 0.12, 0.08)),
        panels=[],
    )
    magnetorquers = [
        Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 5.0),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 5.0),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 5.0),
    ]
    magnetometer = Magnetometer(
        position=np.zeros(3),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        misalignment=np.array([1.0, 0.0, 0.0, 0.0]),
        saturation_value=1.0,
        noise=1e-18 * np.eye(3),
        bias=np.zeros(3),
    )
    state_machine = ADCSStateMachine(
        initial="pointing",
        modes=[
            ADCSMode(
                name="pointing",
                goal=QuaternionGoal((1.0, 0.0, 0.0, 0.0)),
                controller=Lovera(kp=1e-6, kd=5e-4, epsilon=1.0),
            )
        ],
    )
    satellite = Satellite(
        geometry=geometry,
        adcs=ADCSSubsystem(
            magnetorquers=magnetorquers,
            sensors=[magnetometer],
            N=4,
            state_machine=state_machine,
        ),
    )
    environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    q0 = np.array([np.cos(0.25), np.sin(0.25), 0.0, 0.0])
    state = State(
        attitude=AttitudeState(q0, (0.0005, -0.0005, 0.0005)),
        orbit=OrbitalState.from_cartesian(
            (6_878_137.0, 0.0, 0.0),
            (0.0, 5_382.9, 5_382.9),
            2_461_000.5,
        ),
    )
    solver = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt)),
        attitude=AttitudeSolver(RK4AttitudePropagator(dt)),
        tf=5_600.0,
        progress=True,
    )
    result = simulate(
        satellite,
        environment,
        DynamicsConfig([], []),
        state,
        solver,
        resultsformat=ResultsFormat(
            N=20,
            satellite_attitude=True,
            satellite_rate=True,
            commanded_magnetic_dipole=True,
        ),
    )
    plot(
        result,
        SatelliteAttitudeQuaternionPlot(),
        BodyAngularRatePlot(),
        CommandedMagneticDipolePlot(),
        layout=(3, 1),
        title="Lovera Pointing (Keplerian + RK4)",
        show=show,
    )
    if show:
        import matplotlib.pyplot as plt

        plt.show()
    return result


if __name__ == "__main__":
    main()
