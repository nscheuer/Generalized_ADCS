"""Example: AugmentedAttitudeSRUKF estimating single and multiple sensor biases."""

# Select the backend for this example: "rust", "cpp", or "python".
backend = "python"

from importlib import import_module
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import numpy as np

from GenADCS.backends.shared.plotting import (
    EstimatedAttitudePlot,
    EstimatedBiasPlot,
    EstimatedRatePlot,
    plot,
)


def run_example(*, multi_sensor: bool = True, show: bool = True, backend: str = backend):
    if backend not in ("rust", "cpp", "python"):
        raise ValueError("backend must be rust, cpp, or python")
    _config = import_module(f"GenADCS.backends.{backend}.config")
    DynamicsConfig = _config.DynamicsConfig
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
    AutonomousStarTracker, Gyroscope, Magnetometer = (
        _sensors.AutonomousStarTracker,
        _sensors.Gyroscope,
        _sensors.Magnetometer,
    )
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
    true_rate = np.array([0.02, -0.015, 0.025])
    true_gyro_bias = np.array([4.0e-3, -3.0e-3, 2.5e-3])
    true_mag_bias = np.array([2.0e-6, -1.5e-6, 1.0e-6])

    gyro = Gyroscope(
        np.zeros(3),
        identity,
        identity,
        10.0,
        np.eye(3) * 1e-8,
        true_gyro_bias,
        estimate_bias=True,
    )
    tracker = AutonomousStarTracker(
        np.zeros(3),
        identity,
        identity,
        1.0,
        np.eye(3) * 1e-7,
        np.zeros(3),
        fov_half_angle=np.deg2rad(5.0),
    )
    sensors = [gyro, tracker]
    if multi_sensor:
        mag = Magnetometer(
            np.zeros(3),
            identity,
            identity,
            1e-3,
            np.eye(3) * 1e-13,
            true_mag_bias,
            estimate_bias=True,
        )
        sensors.append(mag)

    n_bias = 6 if multi_sensor else 3
    p0 = np.diag([1e-2] * 3 + [1e-3] * 3 + [1e-4] * n_bias)
    estimator = AugmentedAttitudeSRUKF(
        quaternion=np.array([np.cos(0.05), np.sin(0.05), 0.0, 0.0]),
        rate=true_rate + np.array([1e-3, -1e-3, 1e-3]),
        covariance=p0,
        acceleration_psd=1e-8,
        sensor_bias_psd=1e-12,
    )
    satellite = Satellite(
        SatelliteGeometry(12.0, np.diag([0.13, 0.10, 0.05]), []),
        ADCSSubsystem(sensors=sensors, estimator=estimator),
    )
    state = State(
        AttitudeState(identity, true_rate),
        OrbitalState.from_cartesian((6878137.0, 0.0, 0.0), (0.0, 7612.6, 0.0), 2461000.5),
    )
    env = Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14())
    result = simulate(
        satellite,
        env,
        DynamicsConfig(),
        state,
        CoupledSolver(CoupledRK4Propagator(0.5), tf=120.0, progress=False),
        resultsformat=ResultsFormat(
            estimated_attitude=True,
            estimated_rate=True,
            estimated_sensor_biases=True,
        ),
    )
    sat_res = result.satellites["sat_000"]
    print(f"[{backend}] Final estimated biases:", sat_res.estimated_sensor_biases[-1])
    plot(result, EstimatedAttitudePlot(), EstimatedRatePlot(), EstimatedBiasPlot(), layout=(1, 3), show=show)
    if show:
        import matplotlib.pyplot as plt
        plt.show()
    return result


if __name__ == "__main__":
    run_example(multi_sensor=True, show=True, backend=backend)
