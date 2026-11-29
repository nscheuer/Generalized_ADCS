"""Example: AugmentedAttitudeSRUKF estimating external disturbance torques."""

# Select the backend for this example: "rust", "cpp", or "python".
backend = "cpp"

from importlib import import_module
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import numpy as np

from GenADCS.backends.shared.plotting import (
    EstimatedExternalTorquePlot,
    EstimatedRatePlot,
    plot,
)


def run_example(*, show: bool = True, backend: str = backend):
    if backend not in ("rust", "cpp", "python"):
        raise ValueError("backend must be rust, cpp, or python")
    _config = import_module(f"GenADCS.backends.{backend}.config")
    DynamicsConfig = _config.DynamicsConfig
    _dynamics = import_module(f"GenADCS.backends.{backend}.dynamics")
    StaticGravityGradientModel, StaticResidualDipoleModel = (
        _dynamics.StaticGravityGradientModel,
        _dynamics.StaticResidualDipoleModel,
    )
    _environment = import_module(f"GenADCS.backends.{backend}.environment")
    DE421, Earth, Environment, IGRF14 = (
        _environment.DE421,
        _environment.Earth,
        _environment.Environment,
        _environment.IGRF14,
    )
    _hardware = import_module(f"GenADCS.backends.{backend}.hardware")
    Satellite, SatelliteGeometry = _hardware.Satellite, _hardware.SatelliteGeometry
    _adcs = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem")
    ADCSSubsystem, AugmentedAttitudeSRUKF = _adcs.ADCSSubsystem, _adcs.AugmentedAttitudeSRUKF
    _sensors = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.sensors")
    AutonomousStarTracker, Gyroscope = _sensors.AutonomousStarTracker, _sensors.Gyroscope
    _propagation = import_module(f"GenADCS.backends.{backend}.propagation")
    CoupledRK4Propagator = _propagation.CoupledRK4Propagator
    _simulate = import_module(f"GenADCS.backends.{backend}.simulate")
    ResultsFormat, simulate = _simulate.ResultsFormat, _simulate.simulate
    _solver = import_module(f"GenADCS.backends.{backend}.solver")
    CoupledSolver = _solver.CoupledSolver
    _state = import_module(f"GenADCS.backends.{backend}.state")
    AttitudeState, OrbitalState, State = (
        _state.AttitudeState,
        _state.OrbitalState,
        _state.State,
    )

    identity = np.array([1.0, 0.0, 0.0, 0.0])
    true_rate = np.array([0.005, -0.003, 0.004])

    gyro = Gyroscope(np.zeros(3), identity, identity, 10.0, np.eye(3) * 1e-10, np.zeros(3))
    tracker = AutonomousStarTracker(
        np.zeros(3),
        identity,
        identity,
        1.0,
        np.eye(3) * 1e-8,
        np.zeros(3),
        fov_half_angle=np.deg2rad(5.0),
    )

    p0 = np.diag([1e-3] * 3 + [1e-5] * 3 + [1e-8] * 3)
    estimator = AugmentedAttitudeSRUKF(
        quaternion=identity,
        rate=true_rate,
        covariance=p0,
        acceleration_psd=1e-12,
        estimate_external_torque=True,
        initial_external_torque=np.zeros(3),
        external_torque_psd=1e-12,
    )
    satellite = Satellite(
        SatelliteGeometry(12.0, np.diag([0.13, 0.10, 0.05]), []),
        ADCSSubsystem(sensors=[gyro, tracker], estimator=estimator),
    )
    state = State(
        AttitudeState(identity, true_rate),
        OrbitalState.from_cartesian((6878137.0, 0.0, 0.0), (0.0, 7612.6, 0.0), 2461000.5),
    )
    env = Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14())
    dynamics = DynamicsConfig(
        torques=[
            StaticGravityGradientModel(satellite.geometry),
            StaticResidualDipoleModel(np.array([0.2, -0.15, 0.1])),
        ]
    )
    result = simulate(
        satellite,
        env,
        dynamics,
        state,
        CoupledSolver(CoupledRK4Propagator(1.0), tf=240.0, progress=False),
        resultsformat=ResultsFormat(
            estimated_attitude=True,
            estimated_rate=True,
            estimated_external_torque=True,
            total_torque=True,
        ),
    )
    sat_res = result.satellites["sat_000"]
    print(f"[{backend}] Final estimated external torque:", sat_res.estimated_external_torque[-1])
    plot(result, EstimatedRatePlot(), EstimatedExternalTorquePlot(), layout=(1, 2), show=show)
    if show:
        import matplotlib.pyplot as plt
        plt.show()
    return result


if __name__ == "__main__":
    run_example(show=True, backend=backend)
