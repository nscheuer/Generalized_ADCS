"""Sensor noise: white Gaussian noise with standard deviation sigma, set by a covariance matrix.

1. A 3U CubeSat spins steadily at 0.02 rad/s about body x. It carries three
   identical gyroscopes that differ only in their noise: sigma = 0.0002,
   0.001 and 0.003 rad/s per sample. The plot compares their x readings with
   the true rate.
2. A sensor's noise is a covariance matrix R. With off-diagonal terms the
   noise on two axes is correlated. The script draws samples from two 2x2
   covariances with the ``Noise`` class to show the difference.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_sensors/sensor_noise.py [--save DIR]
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
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope  # noqa: E402
from GenADCS.backends.python.noise import Noise  # noqa: E402

lesson = Lesson(__doc__)

# 1) Three gyroscopes with different white-noise levels.
identity = np.array([1.0, 0.0, 0.0, 0.0])
sigmas = (0.0002, 0.001, 0.003)  # rad/s, one standard deviation per sample
gyroscopes = [
    Gyroscope(
        position=np.zeros(3),
        orientation=identity,
        misalignment=identity,
        saturation_value=1.0,                  # rad/s
        noise=np.eye(3) * sigma**2,            # covariance R = sigma^2 I  [(rad/s)^2]
        bias=np.zeros(3),
    )
    for sigma in sigmas
]
satellite = Satellite(
    geometry=SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[]),
    adcs=ADCSSubsystem(sensors=gyroscopes, N=2),     # sample every 2 x 0.1 s
)
initial = State(
    attitude=AttitudeState(orientation=tuple(identity), rates=(0.02, 0.0, 0.0)),
    orbit=OrbitalState.from_cartesian(
        position=(6_878_137.0, 0.0, 0.0), velocity=(0.0, 7_612.6, 0.0), julian_date=2_461_000.5,
    ),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=0.1), tf=100.0, progress=False)
result = simulate(satellite, Environment(planetary_body=Earth()), DynamicsConfig(forces=[], torques=[]),
                  initial, solver, backend=lesson.backend, seed=11,
                  resultsformat=ResultsFormat(gyroscope_clean=True, gyroscope_reading=True, N=2))

run = result.satellites["sat_000"]
t = run.times_s
# Readings of all gyroscopes side by side: columns 0-2 are gyro 0, 3-5 gyro 1, ...
clean = np.asarray(run.gyroscope_clean).reshape(len(t), len(sigmas), 3)
reading = np.asarray(run.gyroscope_reading).reshape(len(t), len(sigmas), 3)
for k, sigma in enumerate(sigmas):
    error = reading[:, k] - clean[:, k]
    print(f"sigma = {sigma:g} rad/s: std of (reading - true) per axis {np.round(error.std(axis=0), 5)} rad/s")

fig, ax = plt.subplots(figsize=(10, 4.5))
for k, sigma in reversed(list(enumerate(sigmas))):
    ax.plot(t, reading[:, k, 0], color=f"C{k}", linewidth=1, label=f"sigma = {sigma:g} rad/s")
ax.plot(t, clean[:, 0, 0], "k--", linewidth=1, label="true rate")
ax.set(title="Gyroscope x readings with three noise levels", xlabel="Time [s]",
       ylabel="Angular rate [rad/s]")
ax.legend(ncol=2, fontsize=9, loc="upper right")
ax.grid(alpha=0.3)
fig.tight_layout()
lesson.figure(fig, "noise_sigma")

# 2) Independent and correlated noise from a covariance matrix.
rng = np.random.default_rng(1)
covariances = {
    "independent": np.diag((1.0, 1.0)),
    "correlated": np.array([[1.0, 0.8], [0.8, 1.0]]),
}
fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), sharex=True, sharey=True)
for ax, (name, covariance) in zip(axes, covariances.items()):
    noise = Noise(covariance)
    samples = np.array([noise.apply(np.zeros(2), dt=1.0, rng=rng) for _ in range(2000)])
    print(f"{name}: R = {covariance.tolist()}, sample covariance = {np.round(np.cov(samples.T), 2).tolist()}")
    ax.plot(samples[:, 0], samples[:, 1], ".", markersize=2, alpha=0.5)
    ax.set(title=f"{name}: R = {covariance.tolist()}", xlabel="noise on axis 1 [sigma]", aspect="equal")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("noise on axis 2 [sigma]")
fig.tight_layout()
lesson.figure(fig, "noise_covariance")

lesson.done()
