"""GPS (GNSS): noisy position and velocity measurements over one orbit.

A 4 kg 3U CubeSat in a 500 km, 51.6 deg orbit carries a GNSS receiver that
measures its inertial position and velocity every 20 s. The noise is large on
purpose, 500 m and 1 m/s (1 sigma) per axis, so the measurement error is easy
to see. GenADCS 0.3.0 provides the measurements only; it has no orbit
estimator yet.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_sensors/gps.py [--save DIR] [--video]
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
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import GNSS  # noqa: E402
from GenADCS.backends.shared.plotting import GNSSPositionPlot, GNSSVelocityPlot, plot  # noqa: E402
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

position_sigma, velocity_sigma = 500.0, 1.0          # m, m/s
gnss = GNSS(
    noise=np.diag([position_sigma] * 3 + [velocity_sigma] * 3) ** 2,   # 6x6 covariance
    bias=np.zeros(6),                                                  # m, m/s
)
satellite = Satellite(
    geometry=SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[]),
    adcs=ADCSSubsystem(sensors=[gnss], N=2),          # sample every 2 x 10 s
)
environment = Environment(planetary_body=Earth(), ephemeris=DE421())
mu = environment.planetary_body.gravitational_parameter
radius = 6_378_137.0 + 500_000.0
speed = np.sqrt(mu / radius)
inclination = np.deg2rad(51.6)
initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
    orbit=OrbitalState.from_cartesian(
        position=(radius, 0.0, 0.0),
        velocity=(0.0, speed * np.cos(inclination), speed * np.sin(inclination)),
        julian_date=2_461_000.5,
    ),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=10.0), tf=5_700.0, progress=False)
result = simulate(satellite, environment, DynamicsConfig(), initial, solver,
                  backend=lesson.backend, seed=7,
                  resultsformat=ResultsFormat(satellite_position=True, satellite_velocity=True, gnss_clean=True, gnss_reading=True, N=2))

run = result.satellites["sat_000"]
t_min = run.times_s / 60.0
error = np.asarray(run.gnss_reading) - np.asarray(run.gnss_clean)
position_error, velocity_error = error[:, :3], error[:, 3:]
print(f"position error RMS per axis: {np.round(np.sqrt(np.mean(position_error**2, axis=0))).astype(int)} m, "
      f"mean 3-D error {np.mean(np.linalg.norm(position_error, axis=1)):.0f} m")
print(f"velocity error RMS per axis: {np.round(np.sqrt(np.mean(velocity_error**2, axis=0)), 2)} m/s")
angle = np.rad2deg(np.linalg.norm(position_error, axis=1) / radius)
print(f"position error seen from Earth's center: mean {angle.mean() * 3600:.0f} arcsec "
      f"({angle.mean():.4f} deg)")

fig, _ = plot(result, GNSSPositionPlot(title="GNSS position (inertial)"),
              GNSSVelocityPlot(title="GNSS velocity (inertial)"),
              title="GNSS measurements over one orbit", figure_kwargs={"figsize": (9, 7)})
lesson.figure(fig, "gps")

fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
for i, name in enumerate("xyz"):
    axes[0].plot(t_min, position_error[:, i], ".-", linewidth=0.6, markersize=3, color=f"C{i}", label=name)
    axes[1].plot(t_min, velocity_error[:, i], ".-", linewidth=0.6, markersize=3, color=f"C{i}", label=name)
axes[0].set(ylabel="Position error [m]", title="GNSS measurement error (reading - truth)")
axes[1].set(ylabel="Velocity error [m/s]", xlabel="Time [min]")
for ax in axes:
    ax.legend(ncol=3, loc="upper right")
    ax.grid(alpha=0.3)
fig.tight_layout()
lesson.figure(fig, "gps_error")
lesson.replay(result, "gps", ephem=environment.ephemeris, duration_s=5.0,
              overlays={"hardware_sensor_gnss0": True,
                        "vector_@boresight:boresight": False}, model="icecube", supersample=1,
              fps=10.0, width=960, height=540, quality="balanced",
              keys=[CameraKey(at=0.0, mode="earth", frame="inertial", dist_m=2.6e7, yaw_deg=-30.0, pitch_deg=25.0)])

lesson.done()
