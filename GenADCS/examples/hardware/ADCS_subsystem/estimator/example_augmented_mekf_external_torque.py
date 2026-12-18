"""Example: AugmentedAttitudeMEKF estimating external disturbance torques."""

# Select the backend for this example: "rust", "cpp", or "python".
backend = "python"

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

import numpy as np

from GenADCS.backends.shared.plotting import (
    EstimatedExternalTorquePlot,
    EstimatedRatePlot,
    plot,
)


def run_example(*, show: bool = True, backend: str = backend):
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
        IGRF14,
        OrbitalState,
        ResultsFormat,
        Satellite,
        SatelliteGeometry,
        State,
        simulate,
    )
    from GenADCS.backends.python.dynamics import (
        ConstantTorqueModel,
        StaticGravityGradientModel,
    )
    from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AugmentedAttitudeMEKF
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
        AutonomousStarTracker,
        Gyroscope,
    )

    identity = np.array([1.0, 0.0, 0.0, 0.0])
    true_rate = np.array([0.005, -0.003, 0.004])
    true_torque = np.array([4e-6, -3e-6, 2e-6])  # N m, unknown to the filter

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
    estimator = AugmentedAttitudeMEKF(
        quaternion=identity,
        rate=true_rate,
        covariance=p0,
        acceleration_psd=1e-12,
        estimate_external_torque=True,
        initial_external_torque=np.zeros(3),
        external_torque_psd=1e-14,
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
            ConstantTorqueModel(true_torque),
        ]
    )
    result = simulate(
        satellite,
        env,
        dynamics,
        state,
        CoupledSolver(CoupledRK4Propagator(1.0), tf=240.0, progress=False),
        backend={"python": "Python", "cpp": "C", "rust": "Rust"}[backend],
        resultsformat=ResultsFormat(
            estimated_attitude=True,
            estimated_rate=True,
            estimated_external_torque=True,
            environmental_torque=True,
        ),
    )
    sat_res = result.satellites["sat_000"]
    print(f"[{backend}] Final estimated external torque:", sat_res.estimated_external_torque[-1])
    print(f"[{backend}] Constant torque applied:      ", true_torque)
    plot(result, EstimatedRatePlot(), EstimatedExternalTorquePlot(), layout=(1, 2), show=show)
    if show:
        import matplotlib.pyplot as plt
        plt.show()
    return result


if __name__ == "__main__":
    run_example(show=True, backend=backend)
