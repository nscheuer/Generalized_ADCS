"""EKF with residual dipole estimation: an augmented MEKF learns the spacecraft's magnetic dipole.

The same tumbling 3U CubeSat, sensors and gyro bias as the bias-estimation
lesson, but the spacecraft now carries a fixed residual magnetic dipole. Its
torque m x B changes the spacecraft's motion. The augmented MEKF estimates
attitude, rate, the three gyro biases and the three dipole components, starting
from a zero dipole.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_estimation/ekf_residual_dipole_estimation.py [--save DIR] [--video]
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
from GenADCS.backends.python.dynamics import StaticResidualDipoleModel  # noqa: E402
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
    EstimatedResidualDipolePlot,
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

# The true residual dipole acts in the dynamics; the filter does not know it.
true_dipole = np.array([0.04, -0.03, 0.02])  # A m^2, body frame
dynamics = DynamicsConfig(forces=[], torques=[StaticResidualDipoleModel(dipole_b=true_dipole)])

# State: [attitude error (3), rate (3), gyro bias (3), residual dipole (3)].
true_rate = np.array([0.01, -0.008, 0.012])  # rad/s
q_guess = np.array([0.98, 0.1, 0.1, 0.1]) / np.linalg.norm([0.98, 0.1, 0.1, 0.1])
covariance = np.diag([0.2**2] * 3 + [0.003**2] * 3 + [0.004**2] * 3 + [0.1**2] * 3)
mekf = AugmentedAttitudeMEKF(q_guess, true_rate, covariance, 1e-9 * np.eye(3),
                             sensor_bias_psd=1e-12,
                             estimate_residual_dipole=True, residual_dipole_psd=1e-8)

satellite = Satellite(
    geometry=SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[]),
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
                                              estimated_sensor_biases=True, estimated_residual_dipole=True))

run = result.satellites["sat_000"]
dots = np.abs(np.sum(np.asarray(run.satellite_attitude) * np.asarray(run.estimated_attitude), axis=1))
error = np.rad2deg(2.0 * np.arccos(np.clip(dots, 0.0, 1.0)))
late = run.times_s >= run.times_s[-1] / 2
rate = np.rad2deg(np.linalg.norm(np.asarray(run.satellite_rate), axis=1))
print(f"body rate {rate[0]:.2f} -> {rate[-1]:.2f} deg/s (max {rate.max():.2f})")
print(f"second half: attitude error mean {error[late].mean():.1f} deg (max {error[late].max():.1f})")
dipole = np.asarray(run.estimated_residual_dipole)
bias = np.asarray(run.estimated_sensor_biases)
for t_check in (600.0, 1200.0, run.times_s[-1]):
    k = np.searchsorted(run.times_s, t_check)
    print(f"t = {run.times_s[k]:.0f} s: dipole estimate {np.array2string(dipole[k], precision=3)} A m^2, "
          f"gyro bias {np.array2string(bias[k] * 1e3, precision=2)} mrad/s")
print(f"true dipole {true_dipole} A m^2, true gyro bias {gyro_bias * 1e3} mrad/s")

fig, axes = plot(
    result,
    AbsoluteKnowledgeErrorQuaternionPlot(option="magnitude", title="Attitude knowledge error"),
    EstimatedBiasPlot(title="Gyro bias: estimate (solid) and true value (dashed)", ylabel="Bias [rad/s]",
                      labels=("x", "y", "z")),
    EstimatedResidualDipolePlot(title="Residual dipole: estimate (solid) and true value (dashed)",
                                labels=("x", "y", "z")),
    title="Augmented MEKF estimating gyro bias and residual dipole",
    figure_kwargs={"figsize": (9, 9)},
)
lesson.figure(fig, "ekf_residual_dipole_estimation")

lesson.done()
