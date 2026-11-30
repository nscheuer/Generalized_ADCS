"""Sensor bias: a constant offset that integrates into drift, and a bias that random-walks.

1. A 3U CubeSat sits still for one hour with two gyroscopes. One has only
   white noise (0.01 deg/s per 1 s sample); the other has only a constant
   bias (0.01 deg/s on every axis). Integrating each gyro's rate gives the
   attitude the spacecraft *thinks* it turned through. Bias grows the error
   linearly in time; white noise grows it only with the square root of time.
2. Real biases drift. The ``Bias`` model of GenADCS starts at ``bias`` and
   random-walks with rate ``std_bias``: after a time step dt, the change has
   standard deviation std_bias * sqrt(dt). The script steps that random walk
   for one hour with three rates. (In GenADCS 0.3.0 a sensor's own bias is a
   constant vector, so this part runs the bias model by itself.)

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_sensors/sensor_bias.py [--save DIR]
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
from GenADCS.backends.python.bias import Bias  # noqa: E402
from GenADCS.backends.python.bias.bias import advance_random_walk_bias  # noqa: E402
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope  # noqa: E402

lesson = Lesson(__doc__)

# 1) White noise only vs constant bias only, spacecraft at rest for one hour.
identity = np.array([1.0, 0.0, 0.0, 0.0])
rate_unit = np.deg2rad(0.01)                         # 0.01 deg/s in rad/s
noisy_gyro = Gyroscope(np.zeros(3), identity, identity, 1.0,
                       noise=np.eye(3) * rate_unit**2, bias=np.zeros(3))
biased_gyro = Gyroscope(np.zeros(3), identity, identity, 1.0,
                        noise=np.eye(3) * 1e-18,     # practically noise-free
                        bias=np.full(3, rate_unit))
satellite = Satellite(
    geometry=SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[]),
    adcs=ADCSSubsystem(sensors=[noisy_gyro, biased_gyro], N=1),
)
initial = State(
    attitude=AttitudeState(orientation=tuple(identity), rates=(0.0, 0.0, 0.0)),
    orbit=OrbitalState.from_cartesian(
        position=(6_878_137.0, 0.0, 0.0), velocity=(0.0, 7_612.6, 0.0), julian_date=2_461_000.5,
    ),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=3_600.0, progress=False)
result = simulate(satellite, Environment(planetary_body=Earth()), DynamicsConfig(forces=[], torques=[]),
                  initial, solver, backend=lesson.backend, seed=2,
                  resultsformat=ResultsFormat(gyroscope_reading=True))

run = result.satellites["sat_000"]
t = run.times_s
reading = np.asarray(run.gyroscope_reading).reshape(len(t), 2, 3)
# At rest, the true rate is zero, so the integrated reading is the attitude error
# (small angles: the rotation angles about x, y and z just add up).
dt = t[1] - t[0]
angle = np.rad2deg(np.cumsum(reading, axis=0) * dt)      # deg, shape (time, gyro, axis)
angle_norm = np.linalg.norm(angle, axis=2)
for k, name in enumerate(("white noise only", "constant bias only")):
    print(f"{name}: integrated attitude error after {t[-1] / 60:.0f} min = {angle_norm[-1, k]:.2f} deg")
print(f"expected: bias 0.01 deg/s x sqrt(3) x 3600 s = {0.01 * np.sqrt(3) * 3600:.1f} deg; "
      f"noise about 0.01 deg/s x sqrt(3 x 3600 s x 1 s) = {0.01 * np.sqrt(3 * 3600):.2f} deg (1 sigma)")

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(t / 60.0, angle_norm[:, 1], color="C3", label="constant bias 0.01 deg/s per axis")
ax.plot(t / 60.0, angle_norm[:, 0], color="C0", label="white noise 0.01 deg/s per axis")
ax.set(title="Attitude error from integrating a gyro on a spacecraft at rest",
       xlabel="Time [min]", ylabel="Integrated angle [deg]")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
lesson.figure(fig, "bias_drift")

# 2) Random-walk bias with three rates, stepped every 10 s for one hour.
step, duration = 10.0, 3_600.0
times = np.arange(0.0, duration + step, step)
fig, ax = plt.subplots(figsize=(9, 4.5))
for k, std_bias in enumerate((0.0, 1e-5, 3e-5)):    # (rad/s)/sqrt(s)
    model = Bias(bias=1e-3, std_bias=std_bias, bounds=(-0.02, 0.02))   # rad/s
    values = [model.bias.copy()]
    for tick in range(1, len(times)):
        model.bias = advance_random_walk_bias(model.bias, model.std_bias, *model.bounds, step,
                                              seed=np.uint64(10 + k), tick=tick)
        values.append(model.bias.copy())
    values = np.concatenate(values)
    expected = std_bias * np.sqrt(duration)
    print(f"std_bias = {std_bias:g} (rad/s)/sqrt(s): bias after 1 h = {values[-1]:.5f} rad/s, "
          f"expected spread std_bias*sqrt(3600 s) = {expected:.5f} rad/s")
    ax.plot(times, values, color=f"C{k}", label=f"std_bias = {std_bias:g} (rad/s)/sqrt(s)")
ax.axhline(1e-3, color="black", linestyle="--", linewidth=1, label="initial bias")
ax.set(title="Gyro bias random walk", xlabel="Time [s]", ylabel="Gyro bias [rad/s]")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
lesson.figure(fig, "bias_sigma")

lesson.done()
