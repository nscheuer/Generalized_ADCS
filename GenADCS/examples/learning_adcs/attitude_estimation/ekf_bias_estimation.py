"""EKF with bias estimation: an augmented MEKF learns the gyroscope bias while it tracks attitude.

The same tumbling 3U CubeSat, sensors and noise as the extended Kalman filter
lesson. Now the filter does not know the gyro bias. It is flown twice with the
same noise: once ignoring the bias (bias state frozen at zero) and once
estimating the three bias components, starting from zero.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_estimation/ekf_bias_estimation.py [--save DIR] [--video]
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
# estimate_bias=True tells the augmented filter to estimate this sensor's bias
# instead of subtracting the configured value.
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

radius = 6_378_137.0 + 500_000.0
tangent = np.cross(sun_direction, (0.0, 0.0, 1.0))
tangent /= np.linalg.norm(tangent)
speed = np.sqrt(environment.planetary_body.gravitational_parameter / radius)
true_rate = np.array([0.01, -0.008, 0.012])  # rad/s
initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=tuple(true_rate)),
    orbit=OrbitalState.from_cartesian(position=radius * sun_direction, velocity=speed * tangent, julian_date=jd0),
)
q_guess = np.array([0.98, 0.1, 0.1, 0.1]) / np.linalg.norm([0.98, 0.1, 0.1, 0.1])


def fly(bias_sigma):
    """Run the filter; bias_sigma = 0 freezes the bias estimate at zero."""
    # State: [attitude error (3), rate (3), gyro bias (3)].
    covariance = np.diag([0.2**2] * 3 + [0.003**2] * 3 + [bias_sigma**2] * 3)
    mekf = AugmentedAttitudeMEKF(q_guess, true_rate, covariance, 1e-7 * np.eye(3),
                                 sensor_bias_psd=1e-12 if bias_sigma > 0 else 0.0)
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[]),
        adcs=ADCSSubsystem(sensors=sun_sensors + [magnetometer, gyroscope], estimator=mekf, N=10),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=1200.0, progress=False)
    return simulate(satellite, environment, DynamicsConfig(forces=[], torques=[]), initial, solver,
                    backend=lesson.backend, seed=17,
                    resultsformat=ResultsFormat(N=10, estimated_attitude=True, estimated_rate=True,
                                                estimated_sensor_biases=True))


ignored = fly(bias_sigma=0.0)
estimated = fly(bias_sigma=0.004)


def angle_error_deg(run):
    """Rotation angle between the true and estimated attitude, in degrees."""
    dots = np.abs(np.sum(np.asarray(run.satellite_attitude) * np.asarray(run.estimated_attitude), axis=1))
    return np.rad2deg(2.0 * np.arccos(np.clip(dots, 0.0, 1.0)))


for name, result in (("bias ignored", ignored), ("bias estimated", estimated)):
    run = result.satellites["sat_000"]
    late = run.times_s >= 600.0
    error = angle_error_deg(run)
    rate_error = np.rad2deg(np.linalg.norm(np.asarray(run.estimated_rate) - np.asarray(run.satellite_rate), axis=1))
    print(f"{name}: after 600 s attitude error mean {error[late].mean():.1f} deg (max {error[late].max():.1f}), "
          f"rate error mean {rate_error[late].mean():.3f} deg/s")
run = estimated.satellites["sat_000"]
bias = np.asarray(run.estimated_sensor_biases)
for t_check in (300.0, 1200.0):
    k = np.searchsorted(run.times_s, t_check)
    print(f"bias estimate at {run.times_s[k]:.0f} s: {np.array2string(bias[k] * 1e3, precision=2)} mrad/s "
          f"(true {np.array2string(gyro_bias * 1e3, precision=2)})")

fig, axes = plot(
    estimated,
    AbsoluteKnowledgeErrorQuaternionPlot(option="magnitude", title="Attitude knowledge error",
                                         labels=("bias estimated",)),
    EstimatedBiasPlot(title="Gyro bias: estimate (solid) and true value (dashed)", ylabel="Bias [rad/s]",
                      labels=("x", "y", "z")),
    title="Augmented MEKF: ignoring versus estimating gyro bias",
    figure_kwargs={"figsize": (9, 7)},
)
ignored_run = ignored.satellites["sat_000"]
axes[0].plot(ignored_run.times_s, angle_error_deg(ignored_run), color="#c0392b", label="bias ignored")
axes[0].legend()
lesson.figure(fig, "ekf_bias_estimation")

lesson.done()
