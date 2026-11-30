"""Warm start: start an MEKF from a QUEST attitude instead of a blind guess.

The same 3U CubeSat, sensors, noise and gyro bias estimator as the
bias-estimation lesson, but the spacecraft starts 90 deg away from the identity
attitude. The filter is flown twice with the same noise: a cold start from the
identity attitude and zero rate, and a warm start whose attitude comes from
QUEST (written out below in NumPy) on the first Sun and magnetic field
directions and whose rate is the first gyro reading.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_estimation/warm_start.py [--save DIR]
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
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import dcm_to_quaternion  # noqa: E402
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd  # noqa: E402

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

radius = 6_378_137.0 + 500_000.0
tangent = np.cross(sun_direction, (0.0, 0.0, 1.0))
tangent /= np.linalg.norm(tangent)
speed = np.sqrt(environment.planetary_body.gravitational_parameter / radius)
true_attitude = (np.sqrt(0.5), 0.5, 0.5, 0.0)  # 90 deg from identity
initial = State(
    attitude=AttitudeState(orientation=true_attitude, rates=(0.01, -0.008, 0.012)),
    orbit=OrbitalState.from_cartesian(position=radius * sun_direction, velocity=speed * tangent, julian_date=jd0),
)


def fly(q0, w0, attitude_sigma):
    """Run the augmented MEKF from the initial estimate (q0, w0); the gyro bias starts at zero."""
    # State: [attitude error (3), rate (3), gyro bias (3)].
    covariance = np.diag([attitude_sigma**2] * 3 + [0.003**2] * 3 + [0.004**2] * 3)
    mekf = AugmentedAttitudeMEKF(q0, w0, covariance, 1e-7 * np.eye(3), sensor_bias_psd=1e-12)
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[]),
        adcs=ADCSSubsystem(sensors=sun_sensors + [magnetometer, gyroscope], estimator=mekf, N=10),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=600.0, progress=False)
    # The same seed gives both runs the same sensor noise.
    return simulate(satellite, environment, DynamicsConfig(forces=[], torques=[]), initial, solver,
                    backend=lesson.backend, seed=17,
                    resultsformat=ResultsFormat(N=10, estimated_attitude=True, coarse_sun_sensor_reading=True,
                                                magnetometer_reading=True, gyroscope_reading=True,
                                                relative_sun_vector=True, magnetic_field=True))


def quest(body, reference, weights):
    """QUEST (Shuster): the quaternion that best rotates the reference directions onto the body directions.

    Returns a GenADCS (scalar-first) quaternion q with body = quaternion_to_dcm(q) @ reference.
    """
    B = sum(a * np.outer(b, r) for a, b, r in zip(weights, body, reference))
    S = B + B.T
    z = sum(a * np.cross(b, r) for a, b, r in zip(weights, body, reference))
    sigma = np.trace(B)
    kappa = np.trace(np.linalg.det(S) * np.linalg.inv(S))  # trace of adj(S)
    delta = np.linalg.det(S)
    a, b = sigma**2 - kappa, sigma**2 + z @ z
    c, d = delta + z @ S @ z, z @ S @ S @ z
    lam = float(np.sum(weights))  # Newton's method on the characteristic equation, from sum of weights
    for _ in range(10):
        f = lam**4 - (a + b) * lam**2 - c * lam + (a * b + c * sigma - d)
        lam -= f / (4 * lam**3 - 2 * (a + b) * lam - c)
    alpha = lam**2 - sigma**2 + kappa
    gamma = (lam + sigma) * alpha - delta
    x = (alpha * np.eye(3) + (lam - sigma) * S + S @ S) @ z
    q_vec, q_s = x / np.hypot(gamma, np.linalg.norm(x)), gamma / np.hypot(gamma, np.linalg.norm(x))
    # Shuster's attitude matrix for (vector, scalar) quaternions, then GenADCS's convention.
    A = (q_s**2 - q_vec @ q_vec) * np.eye(3) + 2 * np.outer(q_vec, q_vec) - 2 * q_s * np.array(
        [[0.0, -q_vec[2], q_vec[1]], [q_vec[2], 0.0, -q_vec[0]], [-q_vec[1], q_vec[0], 0.0]])
    return dcm_to_quaternion(A)


def unit(v):
    return v / np.linalg.norm(v)


# Cold start: identity attitude and zero rate, with a wide attitude uncertainty.
cold = fly(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), attitude_sigma=0.5)

# Warm start: QUEST on the first sample's Sun and field directions, and the first gyro reading.
# The first readings do not depend on the filter, so they are taken from the cold run.
first = cold.satellites["sat_000"]
sun = np.nan_to_num(np.asarray(first.coarse_sun_sensor_reading[0]))  # facing away: 0 (NaN on the C backend)
sun_body = unit(sun[:3] - sun[3:])  # (+x) - (-x), (+y) - (-y), (+z) - (-z)
mag_body = unit(np.asarray(first.magnetometer_reading[0]))
sun_ref, mag_ref = unit(np.asarray(first.relative_sun_vector[0])), unit(np.asarray(first.magnetic_field[0]))
weights = np.array([1 / 0.04**2, 1 / 0.06**2])  # inverse squared direction noise [rad]
q_quest = quest([sun_body, mag_body], [sun_ref, mag_ref], weights / weights.sum())
w_gyro = np.asarray(first.gyroscope_reading[0])  # still contains the gyro bias
warm = fly(q_quest, w_gyro, attitude_sigma=0.1)


def angle_error_deg(run):
    """Rotation angle between the true and estimated attitude, in degrees."""
    dots = np.abs(np.sum(np.asarray(run.satellite_attitude) * np.asarray(run.estimated_attitude), axis=1))
    return np.rad2deg(2.0 * np.arccos(np.clip(dots, 0.0, 1.0)))


quest_error = np.rad2deg(2 * np.arccos(min(1.0, abs(np.dot(q_quest, true_attitude)))))
print(f"QUEST initial attitude error: {quest_error:.1f} deg (cold start: 90.0 deg)")
for name, result in (("cold", cold), ("warm", warm)):
    run = result.satellites["sat_000"]
    error = angle_error_deg(run)
    settled = np.flatnonzero(error > 5.0)
    settle_time = run.times_s[settled[-1] + 1] if settled.size and settled[-1] + 1 < error.size else 0.0
    print(f"{name} start: error {error[0]:.1f} deg after the first update, below 5 deg from "
          f"{settle_time:.0f} s on; mean after 300 s {error[run.times_s >= 300].mean():.1f} deg")

fig, ax = plt.subplots(figsize=(9, 4.5))
for name, result, color in (("Cold start", cold, "#c0392b"), ("Warm start (QUEST)", warm, "#2563a6")):
    run = result.satellites["sat_000"]
    ax.plot(run.times_s, angle_error_deg(run), color=color, label=name)
ax.set(xlabel="Time [s]", ylabel="Attitude angle error [deg]", title="MEKF initial attitude: cold versus warm start")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
lesson.figure(fig, "warm_start")

lesson.done()
