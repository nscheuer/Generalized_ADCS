"""Magnetometer: the body-frame magnetic field, with a fixed and a tumbling attitude.

A 4 kg 3U CubeSat in a 500 km, 51.6 deg orbit carries a three-axis
magnetometer (100 nT white noise per axis, no bias). The IGRF-14 model gives
Earth's field.

* Stable: the spacecraft holds a fixed inertial attitude for one orbit. The
  body-frame field still changes, slowly, because the spacecraft moves
  through Earth's field.
* Tumbling: the same spacecraft tumbles near its intermediate axis (the
  Dzhanibekov tumble) for 3 minutes. Now the body-frame field changes fast,
  because the body turns relative to the field.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_sensors/magnetometers.py [--save DIR] [--video]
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
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer  # noqa: E402
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

identity = np.array([1.0, 0.0, 0.0, 0.0])
magnetometer = Magnetometer(
    position=np.zeros(3),
    orientation=identity,
    misalignment=identity,
    saturation_value=1e-4,                 # T (100 uT)
    noise=np.eye(3) * (100e-9) ** 2,       # covariance [T^2]: 100 nT per axis
    bias=np.zeros(3),                      # T
)
environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14(), ephemeris=DE421())
mu = environment.planetary_body.gravitational_parameter
radius = 6_378_137.0 + 500_000.0
speed = np.sqrt(mu / radius)
inclination = np.deg2rad(51.6)
orbit = OrbitalState.from_cartesian(
    position=(radius, 0.0, 0.0),
    velocity=(0.0, speed * np.cos(inclination), speed * np.sin(inclination)),
    julian_date=2_461_000.5,
)
inertia = np.array([
    [0.0333, 0.0060, 0.0],
    [0.0060, 0.0333, 0.0],
    [0.0, 0.0, 0.00667],
])


def run(rates, tf, dt, n):
    """Simulate a torque-free spacecraft and sample the magnetometer every n steps."""
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=4.0, inertia=inertia, panels=[]),
        adcs=ADCSSubsystem(sensors=[magnetometer], N=n),
    )
    initial = State(attitude=AttitudeState(orientation=tuple(identity), rates=rates), orbit=orbit)
    solver = CoupledSolver(CoupledRK4Propagator(dt=dt), tf=tf, progress=False)
    return simulate(satellite, environment, DynamicsConfig(forces=[], torques=[]), initial, solver,
                    backend=lesson.backend, seed=3,
                    resultsformat=ResultsFormat(satellite_velocity=True, magnetometer_clean=True, magnetometer_reading=True,
                                                satellite_position=True, N=n))


def field_figure(result, title, time_unit, scale):
    sat = result.satellites["sat_000"]
    t = sat.times_s / scale
    clean = np.asarray(sat.magnetometer_clean) * 1e9     # nT, noise-free
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for i, name in enumerate("xyz"):
        axes[0].plot(t, clean[:, i] / 1e3, color=f"C{i}", label=f"$B_{name}$")
    axes[0].set(title=title, ylabel="Body-frame field [µT]")
    axes[0].legend(ncol=3, loc="upper right", fontsize=9)
    axes[1].plot(t, np.linalg.norm(clean, axis=1) / 1e3, color="black")
    axes[1].set(xlabel=f"Time [{time_unit}]", ylabel="|B| [µT]")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig, clean


def max_rate_of_change(result, clean):
    t = result.satellites["sat_000"].times_s
    return np.max(np.linalg.norm(np.diff(clean, axis=0), axis=1) / np.diff(t))


# 1) Fixed inertial attitude, one orbit (about 95 minutes).
stable = run(rates=(0.0, 0.0, 0.0), tf=5_700.0, dt=10.0, n=2)
fig, clean = field_figure(stable, "Magnetic field over one orbit, fixed inertial attitude", "min", 60.0)
magnitude = np.linalg.norm(clean, axis=1)
reading = np.asarray(stable.satellites["sat_000"].magnetometer_reading) * 1e9
print(f"stable: |B| {magnitude.min() / 1e3:.1f} to {magnitude.max() / 1e3:.1f} uT, "
      f"max |dB/dt| {max_rate_of_change(stable, clean):.1f} nT/s, "
      f"reading - clean std {np.std(reading - clean):.0f} nT")
lesson.figure(fig, "magnetometer_stable")
lesson.replay(stable, "magnetometer_stable", ephem=environment.ephemeris, duration_s=5.0,
              overlays={"hardware_sensor_magnetometer0": True,
                        "vector_@boresight:boresight": False}, model="icecube", supersample=1,
              fps=10.0, width=960, height=540, quality="balanced",
              keys=[CameraKey(at=0.0, mode="earth", frame="inertial", dist_m=2.6e7, yaw_deg=-30.0, pitch_deg=25.0)])

# 2) Dzhanibekov tumble, 3 minutes.
tumble = run(rates=np.deg2rad((3.5, -3.5, 0.1)), tf=180.0, dt=0.05, n=20)
fig, clean = field_figure(tumble, "Body-frame magnetic field during a tumble", "s", 1.0)
magnitude = np.linalg.norm(clean, axis=1)
print(f"tumble: |B| {magnitude.min() / 1e3:.1f} to {magnitude.max() / 1e3:.1f} uT, "
      f"max |dB/dt| {max_rate_of_change(tumble, clean):.0f} nT/s")
lesson.figure(fig, "magnetometer_tumbling")
lesson.replay(tumble, "magnetometer_tumbling", ephem=environment.ephemeris, duration_s=5.0,
              overlays={"hardware_sensor_magnetometer0": True,
                        "vector_@boresight:boresight": False}, model="icecube", supersample=1,
              fps=10.0, width=960, height=540, quality="balanced",
              keys=[CameraKey(at=0.0, mode="orbit", frame="inertial", dist_m=1.5, yaw_deg=-140.0, pitch_deg=18.0)])

lesson.done()
