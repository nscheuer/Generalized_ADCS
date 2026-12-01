"""Sensor occlusion: an augmented MEKF keeps estimating attitude through eclipse.

The same tumbling 3U CubeSat, sensors, noise and gyro bias estimator as the
bias-estimation lesson, flown for a full orbit. In Earth's shadow the six
coarse Sun sensors have no reading, so the filter has only the gyroscope and
the magnetometer until the spacecraft is back in sunlight.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_estimation/sensor_occlusion.py [--save DIR] [--video]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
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
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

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

true_rate = np.array([0.01, -0.008, 0.012])  # rad/s
q_guess = np.array([0.98, 0.1, 0.1, 0.1]) / np.linalg.norm([0.98, 0.1, 0.1, 0.1])
# State: [attitude error (3), rate (3), gyro bias (3)].
covariance = np.diag([0.2**2] * 3 + [0.003**2] * 3 + [0.004**2] * 3)
mekf = AugmentedAttitudeMEKF(q_guess, true_rate, covariance, 1e-7 * np.eye(3), sensor_bias_psd=1e-12)
satellite = Satellite(
    geometry=SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[]),
    adcs=ADCSSubsystem(sensors=sun_sensors + [magnetometer, gyroscope], estimator=mekf, N=10),
)

# Circular 500 km orbit whose plane contains the Sun direction: it starts on the
# day side and passes through Earth's shadow on the far side.
radius = 6_378_137.0 + 500_000.0
tangent = np.cross(sun_direction, (0.0, 0.0, 1.0))
tangent /= np.linalg.norm(tangent)
speed = np.sqrt(environment.planetary_body.gravitational_parameter / radius)
initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=tuple(true_rate)),
    orbit=OrbitalState.from_cartesian(position=radius * sun_direction, velocity=speed * tangent, julian_date=jd0),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=6000.0, progress=False)
result = simulate(satellite, environment, DynamicsConfig(forces=[], torques=[]), initial, solver,
                  backend=lesson.backend, seed=17,
                  resultsformat=ResultsFormat(satellite_position=True, satellite_velocity=True, N=10, estimated_attitude=True, estimated_attitude_covariance=True,
                                              coarse_sun_sensor_reading=True, eclipse_state=True))

run = result.satellites["sat_000"]
t_min = run.times_s / 60.0
dots = np.abs(np.sum(np.asarray(run.satellite_attitude) * np.asarray(run.estimated_attitude), axis=1))
error = np.rad2deg(2.0 * np.arccos(np.clip(dots, 0.0, 1.0)))
# Filter's own 1-sigma attitude uncertainty, from the trace of its 3x3 attitude covariance.
sigma = np.rad2deg(np.sqrt(np.trace(np.asarray(run.estimated_attitude_covariance).reshape(-1, 3, 3),
                                    axis1=1, axis2=2)))
css = np.asarray(run.coarse_sun_sensor_reading)
sunlit = np.asarray(run.eclipse_state)[:, 0] > 0.0

dark = np.flatnonzero(~sunlit)
print(f"eclipse from {t_min[dark[0]]:.0f} to {t_min[dark[-1]]:.0f} min; "
      f"Sun sensor readings in eclipse: {np.count_nonzero(np.isfinite(css[~sunlit]))} of {css[~sunlit].size}")
before = (run.times_s >= 600.0) & (t_min < t_min[dark[0]])
after = t_min > t_min[dark[-1]] + 10.0
print(f"sunlit before eclipse: error mean {error[before].mean():.1f} deg, 1-sigma mean {sigma[before].mean():.1f} deg")
print(f"in eclipse: error mean {error[~sunlit].mean():.1f} deg (max {error[~sunlit].max():.1f}), "
      f"1-sigma {sigma[dark[0]]:.1f} -> {sigma[dark[-1]]:.1f} deg")
print(f"sunlit after eclipse (+10 min): error mean {error[after].mean():.1f} deg, "
      f"1-sigma mean {sigma[after].mean():.1f} deg")

fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
axes[0].plot(t_min, error, color="#2563a6", linewidth=1, label="attitude error")
axes[0].plot(t_min, sigma, color="black", linestyle="--", linewidth=1, label="filter 1-sigma")
axes[0].set(ylabel="Angle [deg]", title="Attitude knowledge error")
axes[0].legend(loc="upper right")
axes[1].plot(t_min, css[:, 0], color="#e6a700", linewidth=1, label="Sun sensor +x")
axes[1].plot(t_min, css[:, 3], color="#7a4fb5", linewidth=1, label="Sun sensor -x")
axes[1].set(ylabel="Reading", ylim=(-0.1, 1.1), title="Two opposing coarse Sun sensors")
axes[1].legend(loc="upper right")
axes[2].plot(t_min, np.asarray(run.eclipse_state)[:, 0], color="#333333")
axes[2].set(xlabel="Time [min]", ylabel="Fraction", ylim=(-0.05, 1.05), title="Sunlight on the spacecraft")
for ax in axes:
    ax.fill_between(t_min, 0, 1, where=~sunlit, transform=ax.get_xaxis_transform(), color="lightgray", alpha=0.5)
    ax.grid(alpha=0.3)
axes[1].text(t_min[dark].mean(), 0.5, "eclipse: no Sun readings", ha="center", color="#555555")
fig.suptitle("Attitude estimation through eclipse")
fig.tight_layout()
lesson.figure(fig, "sensor_occlusion")
yaw = np.degrees(np.arctan2(-sun_direction[1], -sun_direction[0])) + 12.0
pitch = np.degrees(np.arcsin(-sun_direction[2]))
lesson.replay(result, "sensor_occlusion", ephem=environment.ephemeris, duration_s=5.0,
              keys=[CameraKey(at=0.0, mode="orbit", frame="inertial", dist_m=1.5,
                              yaw_deg=yaw, pitch_deg=pitch)],
              overlays={**{f"hardware_sensor_coarsesunsensor{i}": True for i in range(6)},
                        "vector_@boresight:boresight": False}, model="icecube", supersample=1,
              fps=10.0, width=960, height=540, quality="balanced")

lesson.done()
