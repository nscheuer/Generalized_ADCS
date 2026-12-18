"""Plot the six-error-state AttitudeSequentialSRUKF with Keplerian + RK4 propagation."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

# Select the backend for the estimator and the complete simulation.
backend = "python"

if backend not in ("cpp", "python", "rust"):
    raise ValueError("backend must be 'cpp', 'python', or 'rust'")

from GenADCS.backends.shared.plotting import (
    AbsoluteKnowledgeErrorQuaternionPlot,
    AbsoluteKnowledgeErrorRatePlot,
    EstimatedAttitudeCovariancePlot,
    EstimatedAttitudePlot,
    EstimatedRateCovariancePlot,
    EstimatedRatePlot,
    KalmanGainPlot,
    MeasurementInnovationCovariancePlot,
    MeasurementInnovationPlot,
    MeasurementResidualPlot,
    NormalizedEstimationErrorSquaredPlot,
    NormalizedInnovationSquaredPlot,
    plot,
)


def run_example(*, backend=backend, progress=False):
    """Run the six-error-state SRUKF with Keplerian orbit and RK4 attitude propagation."""

    if backend not in ("cpp", "python", "rust"):
        raise ValueError("backend must be 'cpp', 'python', or 'rust'")
    from GenADCS import (
        ADCSSubsystem,
        AttitudeSolver,
        AttitudeState,
        DE421,
        DynamicsConfig,
        Earth,
        Environment,
        IGRF14,
        KeplerianOrbitalPropagator,
        OnboardInputs,
        OrbitalSolver,
        OrbitalState,
        RK4AttitudePropagator,
        ResultsFormat,
        Satellite,
        SatelliteGeometry,
        Solver,
        State,
        simulate,
    )
    from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import (
        AttitudeSequentialSRUKF,
    )
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
        CoarseSunSensor,
        FineEarthSensor,
        FineSunSensor,
        Gyroscope,
        Magnetometer,
    )


    identity = np.array([1.0, 0.0, 0.0, 0.0])
    true_rate = np.array([0.01, -0.015, 0.02])
    initial_rate = true_rate + np.array([1e-3, -1e-3, 2e-3])
    initial_attitude = np.array([np.cos(0.1), np.sin(0.1), 0.0, 0.0])
    gyroscope = Gyroscope(
        np.zeros(3), identity, identity, 0.2, np.eye(3) * 1e-8,
        np.array([1.2e-5, -0.8e-5, 0.5e-5]),
    )
    magnetometer = Magnetometer(
        np.array([0.35, 0.0, 0.0]), identity, identity, 8e-4,
        np.eye(3) * 80e-9**2, np.array([12e-9, -8e-9, 5e-9]),
    )
    attitude_sensors = [gyroscope, magnetometer]
    for axis in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]):
        attitude_sensors.append(CoarseSunSensor(
            np.zeros(3), identity, identity, np.asarray(axis, dtype=float),
            1.0, 2.5, 2.5e-5**2, 0.0, np.deg2rad(80.0),
        ))
    attitude_sensors.extend([
        FineSunSensor(np.array([0.4, 0.0, 0.2]), identity, identity,
                      np.eye(2) * np.deg2rad(0.003)**2, np.zeros(2),
                      np.deg2rad([35.0, 35.0])),
        FineEarthSensor(np.array([0.0, 0.0, -0.4]), identity, identity,
                        np.eye(2) * np.deg2rad(0.005)**2, np.zeros(2),
                        np.deg2rad([30.0, 30.0])),
    ])
    estimator = AttitudeSequentialSRUKF(
        initial_attitude, initial_rate, np.eye(6) * 1e-2, 1e-8
    )
    satellite = Satellite(
        SatelliteGeometry(12.0, np.diag([0.13, 0.10, 0.05]), []),
        ADCSSubsystem(sensors=attitude_sensors, estimator=estimator),
    )
    state = State(
        AttitudeState(identity, true_rate),
        OrbitalState.from_cartesian(
            (6_878_137.0, 0.0, 0.0), (0.0, 7_612.6, 0.0), 2_461_000.5
        ),
    )
    solver = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt=0.25)),
        attitude=AttitudeSolver(RK4AttitudePropagator(dt=0.25)),
        tf=10_000.0,
        progress=progress,
    )
    results_format = ResultsFormat(
        satellite_attitude=True,
        satellite_rate=True,
        estimated_attitude=True,
        estimated_rate=True,
        estimated_covariance=True,
        estimated_attitude_covariance=True,
        estimated_rate_covariance=True,
        measurement_innovation=True,
        measurement_innovation_covariance=True,
        normalized_innovation_squared=True,
        normalized_estimation_error_squared=True,
        measurement_residual=True,
        kalman_gain=True,
    )
    return simulate(
        satellite,
        Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        solver,
        backend={"python": "Python", "cpp": "C", "rust": "Rust"}[backend],
        resultsformat=results_format,
        seed=7,
        onboard_inputs=OnboardInputs(orbit="ideal"),
    )


def main():
    result = run_example(backend=backend, progress=True)
    plot(
        result,
        EstimatedAttitudePlot(),
        EstimatedRatePlot(),
        EstimatedAttitudeCovariancePlot(option="individual"),
        EstimatedRateCovariancePlot(option="individual"),
        AbsoluteKnowledgeErrorQuaternionPlot(option="magnitude"),
        AbsoluteKnowledgeErrorRatePlot(option="magnitude"),
        MeasurementInnovationPlot(option="individual"),
        MeasurementInnovationCovariancePlot(option="trace"),
        MeasurementResidualPlot(option="individual"),
        NormalizedInnovationSquaredPlot(),
        NormalizedEstimationErrorSquaredPlot(),
        KalmanGainPlot(option="trace"),
        layout=(4, 3),
        title="AttitudeSequentialSRUKF: Keplerian Orbit and RK4 Attitude Propagation",
        show=True,
    )
    import matplotlib.pyplot as plt

    plt.show()
    return result


if __name__ == "__main__":
    main()
