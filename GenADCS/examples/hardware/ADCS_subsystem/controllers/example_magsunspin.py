"""Single-state Sun-pointing example using SunMagSpin with full coupled dynamics.

Uses ``CoupledSolver`` (``CoupledRK4Propagator``) with atmospheric drag,
solar radiation pressure, zonal harmonics, lunisolar gravity, gravity gradient,
and residual magnetic dipole disturbances, and ``SunGoal`` as the pointing
target.

Run from the repository root with:
``venv/bin/python GenADCS/examples/hardware/ADCS_subsystem/controllers/example_magsunspin.py``
"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.dynamics import (
    LunisolarForceModel,
    ProjectedAreaDragForceModel,
    ProjectedAreaDragTorqueModel,
    ProjectedAreaSRPForceModel,
    ProjectedAreaSRPTorqueModel,
    StaticGravityGradientModel,
    StaticResidualDipoleModel,
    ZonalForceModel,
)
from GenADCS.backends.python.environment import (
    DE421,
    Earth,
    Environment,
    IGRF14,
    NRLMSISE00,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    ADCSSubsystem,
    Magnetorquer,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    SunMagSpin,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import SunGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer
from GenADCS.backends.python.propagation import CoupledRK4Propagator
from GenADCS.backends.python.simulate import ResultsFormat, simulate
from GenADCS.backends.python.solver import CoupledSolver
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State
from GenADCS.backends.shared.plotting import (
    AbsolutePointingErrorPlot,
    AerodynamicTorquePlot,
    BodyAngularRatePlot,
    CommandedMagneticDipolePlot,
    GravityGradientTorquePlot,
    MagneticTorquePlot,
    SRPTorquePlot,
    SatelliteAttitudeQuaternionPlot,
    plot,
)


def main(show: bool = True):
    dt = 0.25
    panels = [
        SatellitePanel((0.05, 0.0, 0.0), (0.0, np.pi / 2, 0.0), (0.1, 0.3)),
        SatellitePanel((-0.05, 0.0, 0.0), (0.0, -np.pi / 2, 0.0), (0.1, 0.3)),
        SatellitePanel((0.0, 0.05, 0.0), (-np.pi / 2, 0.0, 0.0), (0.3, 0.1)),
        SatellitePanel((0.0, -0.05, 0.0), (np.pi / 2, 0.0, 0.0), (0.3, 0.1)),
        SatellitePanel((0.0, 0.0, 0.15), (0.0, 0.0, 0.0), (0.1, 0.1)),
        SatellitePanel((0.0, 0.0, -0.15), (np.pi, 0.0, 0.0), (0.1, 0.1)),
    ]
    geometry = SatelliteGeometry(
        mass=4.0,
        inertia=np.diag((8.3e-3, 8.3e-3, 3.3e-3)),
        panels=panels,
    )
    magnetorquers = [
        Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.2),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.2),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.2),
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
        initial="sun_pointing",
        modes=[
            ADCSMode(
                name="sun_pointing",
                goal=SunGoal(),
                controller=SunMagSpin(
                    axis=(0.0, 0.0, 1.0),
                    target_momentum=7.0e-4,
                    tol_ss=0.26,
                    tol_p=0.15,
                    k=1e5,
                ),
            )
        ],
    )
    satellite = Satellite(
        geometry=geometry,
        adcs=ADCSSubsystem(
            magnetorquers=magnetorquers,
            sensors=[magnetometer],
            N=2,
            state_machine=state_machine,
        ),
    )
    environment = Environment(
        planetary_body=Earth(),
        atmosphere=NRLMSISE00(),
        ephemeris=DE421(),
        magnetic_field=IGRF14(),
    )
    dynamics = DynamicsConfig(
        forces=[
            ZonalForceModel(geometry, environment, degrees=(2, 3, 4, 5, 6)),
            ProjectedAreaDragForceModel(geometry),
            ProjectedAreaSRPForceModel(geometry),
            LunisolarForceModel(geometry, environment.ephemeris),
        ],
        torques=[
            ProjectedAreaDragTorqueModel(geometry),
            ProjectedAreaSRPTorqueModel(geometry),
            StaticGravityGradientModel(geometry),
            StaticResidualDipoleModel((0.0005, -0.0003, 0.0004)),
        ],
    )
    # 600 km SSO-like inclined orbit, initial ~10 deg/s per axis
    state = State(
        attitude=AttitudeState((1.0, 0.0, 0.0, 0.0), (0.15, -0.15, 0.15)),
        orbit=OrbitalState.from_cartesian(
            (6_978_137.0, 0.0, 0.0),
            (0.0, -658.6, 7_528.2),
            2_461_000.5,
        ),
    )
    solver = CoupledSolver(
        CoupledRK4Propagator(dt=dt),
        tf=5_800.0,
        progress=True,
    )
    result = simulate(
        satellite,
        environment,
        dynamics,
        state,
        solver,
        backend="Python",
        resultsformat=ResultsFormat(
            N=20,
            satellite_attitude=True,
            satellite_rate=True,
            goal_attitude=True,
            commanded_magnetic_dipole=True,
            aerodynamic_torque=True,
            solar_radiation_torque=True,
            gravity_gradient_torque=True,
            magnetic_torque=True,
        ),
    )
    plot(
        result,
        SatelliteAttitudeQuaternionPlot(),
        AbsolutePointingErrorPlot(option="magnitude"),
        BodyAngularRatePlot(),
        CommandedMagneticDipolePlot(),
        AerodynamicTorquePlot(),
        SRPTorquePlot(),
        GravityGradientTorquePlot(),
        MagneticTorquePlot(),
        title="SunMagSpin Sun-Pointing (Python, Coupled Full Dynamics)",
        show=show,
    )
    return result


if __name__ == "__main__":
    main()
