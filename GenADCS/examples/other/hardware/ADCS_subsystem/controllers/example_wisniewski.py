"""Single-state pointing example using the Wisniewski sliding-mode law (0.2.2).

Uses ``CoupledSolver`` (``CoupledRK4Propagator``) with atmospheric drag,
solar radiation pressure, zonal harmonics, lunisolar gravity, gravity gradient,
and residual magnetic dipole disturbances.

Run from the repository root with:
``venv/bin/python GenADCS/examples/other/hardware/ADCS_subsystem/controllers/example_wisniewski.py``
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[6]))

BACKEND = "Python"  # "Python", "C", or "Rust"

from GenADCS import (
    DE421,
    IGRF14,
    NRLMSISE00,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    Magnetorquer,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    State,
    simulate,
)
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
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine, Wisniewski
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer
from GenADCS.backends.shared.plotting import (
    AbsolutePointingErrorPlot,
    AerodynamicTorquePlot,
    BodyAngularRatePlot,
    CommandedMagneticDipolePlot,
    GravityGradientTorquePlot,
    MagneticTorquePlot,
    SatelliteAttitudeQuaternionPlot,
    SRPTorquePlot,
    plot,
)


def main(show: bool = True):
    dt = 0.5
    panels = [
        SatellitePanel((0.15, 0.0, 0.0), (0.0, np.pi / 2, 0.0), (0.3, 0.4)),
        SatellitePanel((-0.15, 0.0, 0.0), (0.0, -np.pi / 2, 0.0), (0.3, 0.4)),
        SatellitePanel((0.0, 0.15, 0.0), (-np.pi / 2, 0.0, 0.0), (0.4, 0.3)),
        SatellitePanel((0.0, -0.15, 0.0), (np.pi / 2, 0.0, 0.0), (0.4, 0.3)),
        SatellitePanel((0.0, 0.0, 0.2), (0.0, 0.0, 0.0), (0.3, 0.3)),
        SatellitePanel((0.0, 0.0, -0.2), (np.pi, 0.0, 0.0), (0.3, 0.3)),
    ]
    geometry = SatelliteGeometry(
        mass=12.0,
        inertia=np.diag((0.15, 0.12, 0.08)),
        panels=panels,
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
                controller=Wisniewski(lambda_s=0.003, lambda_q=0.0002),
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
    q0 = np.array([np.cos(0.25), np.sin(0.25), 0.0, 0.0])
    state = State(
        attitude=AttitudeState(q0, (0.0005, -0.0005, 0.0005)),
        orbit=OrbitalState.from_cartesian(
            (6_878_137.0, 0.0, 0.0),
            (0.0, 5_382.9, 5_382.9),
            2_461_000.5,
        ),
    )
    solver = CoupledSolver(
        CoupledRK4Propagator(dt=dt),
        tf=5_600.0,
        progress=True,
    )
    result = simulate(
        satellite,
        environment,
        dynamics,
        state,
        solver,
        backend=BACKEND,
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
        onboard_inputs=OnboardInputs(attitude="ideal", angular_rate="ideal"),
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
        title=f"Wisniewski Pointing ({BACKEND}, Coupled Full Dynamics)",
        show=show,
    )
    if show:
        import matplotlib.pyplot as plt

        plt.show()
    return result


if __name__ == "__main__":
    main()
