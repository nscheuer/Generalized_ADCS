"""EKF with disturbance torque estimation: an augmented MEKF learns an unmodeled body torque.

The same tumbling 3U CubeSat, sensors and gyro bias as the bias-estimation
lesson. Gravity-gradient and residual-dipole torques act on the spacecraft,
but the filter has no model of either. Instead it estimates attitude, rate,
the three gyro biases and a three-axis external torque in the body frame,
starting from zero torque.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_estimation/ekf_disturbance_torque_estimation.py [--save DIR] [--video]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lesson import Lesson  # noqa: E402

from GenADCS import (  # noqa: E402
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
from GenADCS.backends.python.dynamics import StaticGravityGradientModel, StaticResidualDipoleModel  # noqa: E402
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (  # noqa: E402
    AugmentedAttitudeMEKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (  # noqa: E402
    CoarseSunSensor,
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd  # noqa: E402
from GenADCS.backends.shared.plotting import (  # noqa: E402
    AbsoluteKnowledgeErrorQuaternionPlot,
    EstimatedBiasPlot,
    EstimatedExternalTorquePlot,
    plot,
)

lesson = Lesson(__doc__)
if lesson.backend == "C":
    # 0.3.0 converts a Python AugmentedAttitudeMEKF for the C backend using
    # attribute names the Python class does not have, so use the C++ filter
    # directly (same constructor arguments).
    from GenADCS.backends.cpp.hardware.ADCS_subsystem.estimator import AugmentedAttitudeMEKF  # noqa: F811

environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14(), ephemeris=DE421())
jd0 = 2_461_000.5
sun_position = 1000.0 * environment.ephemeris.position(0, utc_jd_to_tdb_jd(jd0))  # m, Earth-centered
sun_distance = np.linalg.norm(sun_position)
sun_direction = sun_position / sun_distance

identity = np.array([1.0, 0.0, 0.0, 0.0])
gyro_bias = np.array([0.002, -0.0015, 0.001])  # rad/s, unknown to the filter
gyroscope = Gyroscope(position=np.zeros(3), orientation=identity, misalignment=identity,
                      saturation_value=10.0, noise=0.001**2 * np.eye(3), bias=gyro_bias,
                      estimate_bias=True)
magnetometer = Magnetometer(position=np.zeros(3), orientation=identity, misalignment=identity,
                            saturation_value=1e-3, noise=(2e-6) ** 2 * np.eye(3), bias=np.zeros(3))


def sun_sensor(normal):
    """A coarse Sun sensor whose full reading is about 1 (sensitivity = 1 / Sun distance)."""
    settings = dict(position=np.zeros(3), orientation=identity, misalignment=identity,
                    normal=np.asarray(normal, dtype=float), sensitivity=1.0 / sun_distance,
                    saturation_value=1.0, noise_variance=0.03**2, bias=0.0,
                    fov_half_angle=np.deg2rad(90.0))
    if lesson.backend == "C":
        # 0.3.0 converts a Python CoarseSunSensor for the C backend with its
        # arguments in the wrong order, so build the C++ sensor directly.
        from GenADCS.backends.cpp.hardware.ADCS_subsystem.sensors import CoarseSunSensor as CppCoarseSunSensor

        return CppCoarseSunSensor(*settings.values())
    return CoarseSunSensor(**settings)


sun_sensors = [sun_sensor(n) for n in np.vstack((np.eye(3), -np.eye(3)))]  # +x +y +z -x -y -z

# The true torques: gravity gradient and a residual dipole. The filter models neither.
geometry = SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[])
dynamics = DynamicsConfig(forces=[], torques=[
    StaticGravityGradientModel(geometry),
    StaticResidualDipoleModel(dipole_b=np.array([0.04, -0.03, 0.02])),  # A m^2, body frame
])

# State: [attitude error (3), rate (3), gyro bias (3), external torque (3)].
true_rate = np.array([0.01, -0.008, 0.012])  # rad/s
q_guess = np.array([0.98, 0.1, 0.1, 0.1]) / np.linalg.norm([0.98, 0.1, 0.1, 0.1])
covariance = np.diag([0.2**2] * 3 + [0.003**2] * 3 + [0.004**2] * 3 + [(5e-6) ** 2] * 3)
mekf = AugmentedAttitudeMEKF(q_guess, true_rate, covariance, 1e-9 * np.eye(3),
                             sensor_bias_psd=1e-12,
                             estimate_external_torque=True, external_torque_psd=1e-14)

satellite = Satellite(
    geometry=geometry,
    adcs=ADCSSubsystem(sensors=sun_sensors + [magnetometer, gyroscope], estimator=mekf, N=10),
)

radius = 6_378_137.0 + 500_000.0
tangent = np.cross(sun_direction, (0.0, 0.0, 1.0))
tangent /= np.linalg.norm(tangent)
speed = np.sqrt(environment.planetary_body.gravitational_parameter / radius)
initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=tuple(true_rate)),
    orbit=OrbitalState.from_cartesian(position=radius * sun_direction, velocity=speed * tangent, julian_date=jd0),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=1500.0, progress=False)
result = simulate(satellite, environment, dynamics, initial, solver, backend=lesson.backend, seed=17,
                  resultsformat=ResultsFormat(N=10, estimated_attitude=True, estimated_rate=True,
                                              estimated_sensor_biases=True, estimated_external_torque=True,
                                              total_torque=True))

run = result.satellites["sat_000"]
dots = np.abs(np.sum(np.asarray(run.satellite_attitude) * np.asarray(run.estimated_attitude), axis=1))
error = np.rad2deg(2.0 * np.arccos(np.clip(dots, 0.0, 1.0)))
late = run.times_s >= run.times_s[-1] / 2
true_torque = np.asarray(run.total_torque)
torque = np.asarray(run.estimated_external_torque)
torque_error = np.linalg.norm(torque - true_torque, axis=1)
print(f"true torque magnitude {np.linalg.norm(true_torque, axis=1).min() * 1e6:.2f} "
      f"to {np.linalg.norm(true_torque, axis=1).max() * 1e6:.2f} uN m")
print(f"second half: attitude error mean {error[late].mean():.1f} deg (max {error[late].max():.1f}); "
      f"torque error mean {torque_error[late].mean() * 1e6:.2f} uN m")
bias = np.asarray(run.estimated_sensor_biases)
print(f"final gyro bias {np.array2string(bias[-1] * 1e3, precision=2)} mrad/s (true {gyro_bias * 1e3})")

fig, axes = plot(
    result,
    AbsoluteKnowledgeErrorQuaternionPlot(option="magnitude", title="Attitude knowledge error"),
    EstimatedBiasPlot(title="Gyro bias: estimate (solid) and true value (dashed)", ylabel="Bias [rad/s]",
                      labels=("x", "y", "z")),
    EstimatedExternalTorquePlot(title="Body torque: estimate (solid) and true value (dashed)",
                                labels=("x", "y", "z")),
    title="Augmented MEKF estimating gyro bias and disturbance torque",
    figure_kwargs={"figsize": (9, 9)},
)
lesson.figure(fig, "ekf_disturbance_torque_estimation")

lesson.done()
