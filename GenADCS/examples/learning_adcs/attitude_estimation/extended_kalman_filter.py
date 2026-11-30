"""Extended Kalman filter: a multiplicative EKF (MEKF) tracks a tumbling 3U CubeSat.

A 4 kg 3U CubeSat in a circular 500 km orbit tumbles slowly. It carries six
coarse Sun sensors (one on each face), a three-axis magnetometer and a
three-axis gyroscope, all sampled every 10 s. An AttitudeMEKF starts 20 deg
away from the true attitude and corrects itself as readings arrive.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_estimation/extended_kalman_filter.py [--save DIR] [--video]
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
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import AttitudeMEKF  # noqa: E402
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (  # noqa: E402
    CoarseSunSensor,
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd  # noqa: E402
from GenADCS.backends.shared.plotting import (  # noqa: E402
    AbsoluteKnowledgeErrorQuaternionPlot,
    AbsoluteKnowledgeErrorRatePlot,
    plot,
)
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14(), ephemeris=DE421())
jd0 = 2_461_000.5
sun_position = 1000.0 * environment.ephemeris.position(0, utc_jd_to_tdb_jd(jd0))  # m, Earth-centered
sun_distance = np.linalg.norm(sun_position)
sun_direction = sun_position / sun_distance

# Sensors, sampled every 10 s (N=10 steps of 1 s).
identity = np.array([1.0, 0.0, 0.0, 0.0])
gyro_bias = np.array([0.002, -0.0015, 0.001])  # rad/s
gyroscope = Gyroscope(position=np.zeros(3), orientation=identity, misalignment=identity,
                      saturation_value=10.0, noise=0.001**2 * np.eye(3), bias=gyro_bias)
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

# The filter: initial attitude about 23 deg off, initial rate, covariance
# [attitude error (rad), rate error (rad/s)], and angular-acceleration noise.
true_rate = np.array([0.01, -0.008, 0.012])  # rad/s
q_guess = np.array([0.98, 0.1, 0.1, 0.1]) / np.linalg.norm([0.98, 0.1, 0.1, 0.1])
mekf = AttitudeMEKF(q_guess, true_rate, np.diag([0.2**2] * 3 + [0.003**2] * 3), 1e-7 * np.eye(3))

satellite = Satellite(
    geometry=SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[]),
    adcs=ADCSSubsystem(sensors=sun_sensors + [magnetometer, gyroscope], estimator=mekf, N=10),
)

# Circular 500 km orbit whose plane contains the Sun direction; start on the day side.
radius = 6_378_137.0 + 500_000.0
tangent = np.cross(sun_direction, (0.0, 0.0, 1.0))
tangent /= np.linalg.norm(tangent)
speed = np.sqrt(environment.planetary_body.gravitational_parameter / radius)
initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=tuple(true_rate)),
    orbit=OrbitalState.from_cartesian(position=radius * sun_direction, velocity=speed * tangent, julian_date=jd0),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=1200.0, progress=False)
result = simulate(satellite, environment, DynamicsConfig(forces=[], torques=[]), initial, solver,
                  backend=lesson.backend, seed=17,
                  resultsformat=ResultsFormat(N=10, estimated_attitude=True, estimated_rate=True,
                                              estimated_attitude_covariance=True))

run = result.satellites["sat_000"]


def angle_error_deg(q_true, q_est):
    """Rotation angle between the true and estimated attitude, in degrees."""
    dots = np.abs(np.sum(np.asarray(q_true) * np.asarray(q_est), axis=1))
    return np.rad2deg(2.0 * np.arccos(np.clip(dots, 0.0, 1.0)))


error = angle_error_deg(run.satellite_attitude, run.estimated_attitude)
sigma = np.rad2deg(np.sqrt(np.trace(np.asarray(run.estimated_attitude_covariance).reshape(-1, 3, 3), axis1=1, axis2=2)))
rate_error = np.rad2deg(np.linalg.norm(np.asarray(run.estimated_rate) - np.asarray(run.satellite_rate), axis=1))
t = run.times_s
print(f"initial guess error: {angle_error_deg([initial.attitude.orientation], [q_guess])[0]:.1f} deg")
for t_check in (0.0, 60.0, 300.0):
    k = np.searchsorted(t, t_check)
    print(f"attitude error at {t[k]:.0f} s: {error[k]:.1f} deg (filter 1-sigma {sigma[k]:.1f} deg)")
late = t >= 600.0
print(f"after 600 s: attitude error mean {error[late].mean():.1f} deg, max {error[late].max():.1f} deg; "
      f"rate error mean {rate_error[late].mean():.3f} deg/s")

fig, axes = plot(
    result,
    AbsoluteKnowledgeErrorQuaternionPlot(option="magnitude", title="Attitude knowledge error"),
    AbsoluteKnowledgeErrorRatePlot(option="magnitude", title="Rate knowledge error"),
    title="MEKF with coarse Sun sensors, magnetometer and gyroscope",
    figure_kwargs={"figsize": (9, 6)},
)
axes[0].plot(t, sigma, color="black", linestyle="--", linewidth=1, label="filter 1-sigma")
axes[0].legend()
lesson.figure(fig, "extended_kalman_filter")

lesson.done()
