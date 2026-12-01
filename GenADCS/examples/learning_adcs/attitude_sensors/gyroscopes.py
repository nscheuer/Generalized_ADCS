"""Gyroscope: biased, noisy body-rate measurements during a tumble.

A 4 kg 3U CubeSat tumbles torque-free near its intermediate principal axis
(the Dzhanibekov tumble). A deliberately poor three-axis gyroscope samples
the body rate once per second with 0.05 deg/s white noise per sample and
fixed axis offsets (bias) of 0.2, -0.15 and 0.1 deg/s.

The script plots the true and measured rates and the measurement error, then
integrates the gyro rates from the true starting attitude. Because the gyro
only measures rotation *rate*, the integrated attitude drifts away from the
truth.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_sensors/gyroscopes.py [--save DIR] [--video]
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
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

identity = np.array([1.0, 0.0, 0.0, 0.0])
noise_sigma = np.deg2rad(0.05)                    # rad/s, per sample
bias = np.deg2rad(np.array([0.2, -0.15, 0.1]))    # rad/s, fixed
gyroscope = Gyroscope(
    position=np.zeros(3),
    orientation=identity,          # sensor axes = body axes
    misalignment=identity,         # perfectly mounted
    saturation_value=np.deg2rad(300.0),
    noise=np.eye(3) * noise_sigma**2,   # covariance [(rad/s)^2]
    bias=bias,
)
inertia = np.array([
    [0.0333, 0.0060, 0.0],
    [0.0060, 0.0333, 0.0],
    [0.0, 0.0, 0.00667],
])
satellite = Satellite(
    geometry=SatelliteGeometry(mass=4.0, inertia=inertia, panels=[]),
    adcs=ADCSSubsystem(sensors=[gyroscope], N=20),   # sample every 20 x 0.05 s = 1 s
)
environment = Environment(planetary_body=Earth(), ephemeris=DE421())
initial = State(
    attitude=AttitudeState(orientation=tuple(identity), rates=np.deg2rad((3.5, -3.5, 0.1))),
    orbit=OrbitalState.from_cartesian(
        position=(7_000_000.0, 0.0, 0.0), velocity=(0.0, 7_546.0, 0.0), julian_date=2_461_000.5,
    ),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=0.05), tf=180.0, progress=False)
result = simulate(satellite, environment, DynamicsConfig(forces=[], torques=[]), initial, solver,
                  backend=lesson.backend, seed=17,
                  resultsformat=ResultsFormat(satellite_position=True, satellite_velocity=True, gyroscope_clean=True, gyroscope_reading=True, N=20))

run = result.satellites["sat_000"]
t = run.times_s
true_rate = np.asarray(run.gyroscope_clean)       # noise- and bias-free = true body rate
measured = np.asarray(run.gyroscope_reading)
error = np.rad2deg(measured - true_rate)
print(f"mean gyro error (deg/s): {np.round(error.mean(axis=0), 3)}  (bias {np.rad2deg(bias)})")
print(f"std of gyro error (deg/s): {np.round(error.std(axis=0), 3)}  (noise sigma 0.05)")


def quat_multiply(p, q):
    """Hamilton product of scalar-first quaternions."""
    p0, pv, q0, qv = p[0], p[1:], q[0], q[1:]
    return np.concatenate(([p0 * q0 - pv @ qv], p0 * qv + q0 * pv + np.cross(pv, qv)))


def integrate_rates(rates, dt, q0):
    """Integrate sampled body rates from q0, using the average rate over each step.

    GenADCS attitude quaternions map inertial to body axes, so a body rotation
    by angle phi about axis e multiplies q on the left by (cos(phi/2), -sin(phi/2) e).
    """
    q, history = q0.copy(), [q0.copy()]
    for w in 0.5 * (rates[1:] + rates[:-1]):
        angle = np.linalg.norm(w) * dt
        axis = w / np.linalg.norm(w) if angle > 0 else np.zeros(3)
        q = quat_multiply(np.concatenate(([np.cos(angle / 2)], -np.sin(angle / 2) * axis)), q)
        history.append(q / np.linalg.norm(q))
    return np.array(history)


def angle_between(qa, qb):
    """Rotation angle between two attitude quaternions [deg]."""
    dots = np.abs(np.sum(qa * qb, axis=1)).clip(max=1.0)
    return np.rad2deg(2.0 * np.arccos(dots))


dt = t[1] - t[0]
truth = np.asarray(run.satellite_attitude)
from_truth = integrate_rates(true_rate, dt, truth[0])
from_gyro = integrate_rates(measured, dt, truth[0])
drift_truth = angle_between(from_truth, truth)
drift_gyro = angle_between(from_gyro, truth)
print(f"attitude from integrated true rates: error {drift_truth[-1]:.2f} deg after {t[-1]:.0f} s")
print(f"attitude from integrated gyro rates: error {drift_gyro[-1]:.1f} deg after {t[-1]:.0f} s "
      f"(peak {drift_gyro.max():.1f} deg at {t[drift_gyro.argmax()]:.0f} s)")

fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True,
                         gridspec_kw={"height_ratios": [2, 1, 1]})
for i, (color, name) in enumerate(zip(("C0", "C1", "C2"), "xyz")):
    axes[0].plot(t, np.rad2deg(true_rate[:, i]), color=color, label=f"true $\\omega_{name}$")
    axes[0].plot(t, np.rad2deg(measured[:, i]), color=color, linestyle="--", linewidth=1,
                 label=f"gyro $\\omega_{name}$")
axes[0].set(title="True body rate and gyroscope reading", ylabel="Angular rate [deg/s]")
axes[0].legend(ncol=3, fontsize=9)
axes[0].grid(alpha=0.3)
for i, (color, name) in enumerate(zip(("C0", "C1", "C2"), "xyz")):
    axes[1].plot(t, error[:, i], color=color, linewidth=1, label=f"{name} axis")
    axes[1].axhline(np.rad2deg(bias[i]), color=color, linestyle="--", linewidth=1,
                    label=f"{name} bias ({np.rad2deg(bias[i]):+.2f} deg/s)")
axes[1].axhline(0.0, color="black", linewidth=0.8)
axes[1].set(title="Gyro error: bias plus white noise", ylabel="Reading - true [deg/s]")
axes[1].legend(ncol=3, fontsize=8)
axes[1].grid(alpha=0.3)
axes[2].plot(t, drift_gyro, color="C3", label="integrated gyro rates")
axes[2].plot(t, drift_truth, color="black", linestyle="--", label="integrated true rates")
axes[2].set(title="Attitude error from integrating the rates", xlabel="Time [s]", ylabel="Error [deg]")
axes[2].legend()
axes[2].grid(alpha=0.3)
fig.tight_layout()
lesson.figure(fig, "gyroscope_rates")
lesson.replay(result, "gyroscope_tumble", ephem=environment.ephemeris, duration_s=5.0,
              overlays={"hardware_sensor_gyroscope0": True,
                        "vector_@boresight:boresight": False}, model="icecube", supersample=1,
              fps=10.0, width=960, height=540, quality="balanced",
              keys=[CameraKey(at=0.0, mode="orbit", frame="inertial", dist_m=1.5, yaw_deg=-140.0, pitch_deg=18.0)])

lesson.done()
