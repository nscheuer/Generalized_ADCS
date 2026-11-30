"""Why filter: the raw readings of a tumbling 3U CubeSat's attitude sensors.

A 4 kg 3U CubeSat in a circular 500 km orbit tumbles slowly. It carries six
coarse Sun sensors (one on each face), a three-axis gyroscope with a fixed bias
and a three-axis magnetometer, all sampled every 10 s. There is no estimator:
the script only plots the twelve raw measurements.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_estimation/why_filter.py [--save DIR]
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
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (  # noqa: E402
    CoarseSunSensor,
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd  # noqa: E402

lesson = Lesson(__doc__)

environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14(), ephemeris=DE421())
jd0 = 2_461_000.5
sun_position = 1000.0 * environment.ephemeris.position(0, utc_jd_to_tdb_jd(jd0))  # m, Earth-centered
sun_distance = np.linalg.norm(sun_position)
sun_direction = sun_position / sun_distance

# Sensors: position, orientation, misalignment, saturation, noise covariance, bias.
identity = np.array([1.0, 0.0, 0.0, 0.0])
gyroscope = Gyroscope(position=np.zeros(3), orientation=identity, misalignment=identity,
                      saturation_value=10.0, noise=0.001**2 * np.eye(3),
                      bias=np.array([0.002, -0.0015, 0.001]))  # rad/s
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
satellite = Satellite(
    geometry=SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[]),
    adcs=ADCSSubsystem(sensors=sun_sensors + [gyroscope, magnetometer], N=10),  # sampled every 10 s
)

# Circular 500 km orbit whose plane contains the Sun direction; start on the day side.
radius = 6_378_137.0 + 500_000.0
tangent = np.cross(sun_direction, (0.0, 0.0, 1.0))
tangent /= np.linalg.norm(tangent)
speed = np.sqrt(environment.planetary_body.gravitational_parameter / radius)
initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.01, -0.008, 0.012)),
    orbit=OrbitalState.from_cartesian(position=radius * sun_direction, velocity=speed * tangent, julian_date=jd0),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=600.0, progress=False)
result = simulate(satellite, environment, DynamicsConfig(forces=[], torques=[]), initial, solver,
                  backend=lesson.backend, seed=17,
                  resultsformat=ResultsFormat(N=10, coarse_sun_sensor_reading=True, gyroscope_reading=True,
                                              magnetometer_reading=True))

run = result.satellites["sat_000"]
t = run.times_s
sun = np.asarray(run.coarse_sun_sensor_reading)
gyro = np.asarray(run.gyroscope_reading)
mag = np.asarray(run.magnetometer_reading)
print(f"{t.size} samples over {t[-1]:.0f} s")
print(f"Sun sensor readings: {np.nanmin(sun):.2f} to {np.nanmax(sun):.2f}")
print(f"gyro readings: {gyro.min():.4f} to {gyro.max():.4f} rad/s")
print(f"magnetometer field strength: {np.linalg.norm(mag, axis=1).min() * 1e6:.1f} "
      f"to {np.linalg.norm(mag, axis=1).max() * 1e6:.1f} uT")

panels = (
    [(sun[:, i], f"Sun {name}", "Reading") for i, name in enumerate(("+X", "+Y", "+Z", "-X", "-Y", "-Z"))]
    + [(gyro[:, i], f"Gyro {name}", "Rate [rad/s]") for i, name in enumerate("XYZ")]
    + [(mag[:, i] * 1e6, f"Mag {name}", "Field [uT]") for i, name in enumerate("XYZ")]
)
fig, axes = plt.subplots(4, 3, figsize=(12, 11), sharex=True)
for ax, (values, title, ylabel) in zip(axes.ravel(), panels):
    ax.plot(t, values, marker=".", linewidth=1)
    ax.set(title=title, ylabel=ylabel)
    ax.grid(alpha=0.3)
for ax in axes[-1]:
    ax.set_xlabel("Time [s]")
fig.suptitle("Raw sensor measurements")
fig.tight_layout()
lesson.figure(fig, "why_filter")

lesson.done()
