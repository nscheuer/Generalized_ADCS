"""Common observable MEKF simulation for estimator plots."""

# Select the backend for this example: "rust", "cpp", or "python".
backend = "python"

if backend not in ("rust", "cpp", "python"):
    raise ValueError("backend must be rust, cpp, or python")


import numpy as np


def run_example(progress=True, backend=backend):
    if backend not in ("rust", "cpp", "python"):
        raise ValueError("backend must be rust, cpp, or python")
    from GenADCS import (
        ADCSSubsystem,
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
        State,
        simulate,
    )
    from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeMEKF
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
        AutonomousStarTracker,
        Gyroscope,
    )

    identity = np.array([1., 0., 0., 0.])
    rate = np.array([.01, -.015, .02])
    gyro = Gyroscope(np.zeros(3), identity, identity, 10., np.eye(3) * 1e-8, np.zeros(3))
    tracker = AutonomousStarTracker(np.zeros(3), identity, identity, 1.,
                                    np.eye(3) * 1e-6, np.zeros(3),
                                    fov_half_angle=np.deg2rad(5.))
    initial_attitude = np.array([np.cos(.1), np.sin(.1), 0., 0.])
    estimator = AttitudeMEKF(initial_attitude, rate + np.array([1e-3, -1e-3, 2e-3]),
                             np.eye(6) * 1e-2, 1e-8)
    satellite = Satellite(SatelliteGeometry(12., np.diag([.13, .1, .05]), []),
                          ADCSSubsystem(sensors=[gyro, tracker], estimator=estimator))
    state = State(AttitudeState(identity, rate),
                  OrbitalState.from_cartesian((6878137., 0., 0.), (0., 7612.6, 0.), 2461000.5))
    return simulate(satellite, Environment(planetary_body=Earth(), ephemeris=DE421()),
                    DynamicsConfig(), state, CoupledSolver(CoupledRK4Propagator(.25),
                    tf=120., progress=progress), resultsformat=ResultsFormat(
                    satellite_attitude=True, satellite_rate=True, estimated_attitude=True,
                    estimated_rate=True, estimated_attitude_covariance=True,
                    estimated_rate_covariance=True, measurement_innovation=True,
                    measurement_innovation_covariance=True,
                    normalized_innovation_squared=True,
                    normalized_estimation_error_squared=True,
                    measurement_residual=True, kalman_gain=True), backend={"python": "Python", "cpp": "C", "rust": "Rust"}[backend])
