"""Attitude determination: TRIAD from coarse Sun sensors and a magnetometer.

The same tumbling 3U CubeSat and sensors as the "Why filter" lesson. At each
10 s sample, the six coarse Sun sensor readings give the Sun direction in the
body frame and the magnetometer gives the magnetic field direction. The
simulation's inertial Sun and field directions stand in for the onboard orbit
and field models. TRIAD (written out below in NumPy) turns the two pairs of
directions into an attitude, which is compared with the true attitude.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_estimation/attitude_determination.py [--save DIR]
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
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import quaternion_to_dcm  # noqa: E402
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd  # noqa: E402

lesson = Lesson(__doc__)

environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14(), ephemeris=DE421())
jd0 = 2_461_000.5
sun_position = 1000.0 * environment.ephemeris.position(0, utc_jd_to_tdb_jd(jd0))  # m, Earth-centered
sun_distance = np.linalg.norm(sun_position)
sun_direction = sun_position / sun_distance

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
                  resultsformat=ResultsFormat(N=10, coarse_sun_sensor_reading=True, magnetometer_reading=True,
                                              relative_sun_vector=True, magnetic_field=True))


def unit(v):
    return v / np.linalg.norm(v)


def triad(b1, b2, r1, r2):
    """TRIAD: the rotation matrix A with b = A r, trusting the first pair of directions most."""
    tb = np.column_stack((b1, unit(np.cross(b1, b2)), np.cross(b1, unit(np.cross(b1, b2)))))
    tr = np.column_stack((r1, unit(np.cross(r1, r2)), np.cross(r1, unit(np.cross(r1, r2)))))
    return tb @ tr.T


run = result.satellites["sat_000"]
sun_readings = np.asarray(run.coarse_sun_sensor_reading)    # six photodiodes
mag_readings = np.asarray(run.magnetometer_reading)         # T, body frame
sun_reference = np.asarray(run.relative_sun_vector)         # m, inertial frame
field_reference = np.asarray(run.magnetic_field)            # T, inertial frame

times, errors = [], []
for k, t in enumerate(run.times_s):
    if not (np.any(np.isfinite(sun_readings[k])) and np.all(np.isfinite(mag_readings[k]))):
        continue  # no Sun or field reading (for example, in eclipse)
    # A sensor facing away from the Sun reads 0 (NaN on the C backend).
    sun = np.nan_to_num(sun_readings[k])
    # Opposite faces see opposite halves of the sky: (+x) - (-x) etc. is the Sun direction.
    sun_body = unit(sun[:3] - sun[3:])
    mag_body = unit(mag_readings[k])
    sun_ref, mag_ref = unit(sun_reference[k]), unit(field_reference[k])
    if abs(np.dot(sun_ref, mag_ref)) > 0.99:
        continue  # TRIAD cannot resolve nearly parallel directions
    A_triad = triad(sun_body, mag_body, sun_ref, mag_ref)
    A_true = quaternion_to_dcm(np.asarray(run.satellite_attitude[k]))
    cos_angle = (np.trace(A_true @ A_triad.T) - 1.0) / 2.0
    times.append(t)
    errors.append(np.rad2deg(np.arccos(np.clip(cos_angle, -1.0, 1.0))))
times, errors = np.array(times), np.array(errors)
angle = np.rad2deg(np.arccos(np.clip(np.sum(sun_reference * field_reference, axis=1)
                                     / np.linalg.norm(sun_reference, axis=1)
                                     / np.linalg.norm(field_reference, axis=1), -1.0, 1.0)))
print(f"TRIAD solutions: {times.size} of {run.times_s.size} samples")
print(f"angle between Sun and field directions: {angle.min():.0f} to {angle.max():.0f} deg")
print(f"TRIAD attitude error: mean {errors.mean():.1f} deg, median {np.median(errors):.1f} deg, "
      f"max {errors.max():.1f} deg")

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(times, errors, marker=".", linewidth=1, color="#2563a6")
ax.set(xlabel="Time [s]", ylabel="Attitude error [deg]", ylim=(0, None),
       title="TRIAD attitude error (coarse Sun sensors + magnetometer)")
ax.grid(alpha=0.3)
fig.tight_layout()
lesson.figure(fig, "attitude_determination")

lesson.done()
