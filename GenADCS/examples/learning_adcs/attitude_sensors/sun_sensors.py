"""Coarse Sun sensor: a photodiode reading as the spacecraft turns and passes through eclipse.

A 4 kg 3U CubeSat in a 500 km equatorial-plane orbit carries one coarse Sun
sensor looking along body +z. The spacecraft starts with the sensor pointed
straight at the Sun and turns about body x once every 40 minutes, so the
angle between the sensor and the Sun sweeps from 0 to 180 deg and back. The
orbit passes through Earth's shadow, where the sensor has no reading.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_sensors/sun_sensors.py [--save DIR] [--video]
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
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import CoarseSunSensor  # noqa: E402
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (  # noqa: E402
    axis_angle_to_quaternion,
    quaternion_to_dcm,
)
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd  # noqa: E402
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

environment = Environment(planetary_body=Earth(), ephemeris=DE421())
jd0 = 2_461_000.5
sun_position = 1000.0 * environment.ephemeris.position(0, utc_jd_to_tdb_jd(jd0))  # m, Earth-centered
sun_distance = np.linalg.norm(sun_position)
sun_direction = sun_position / sun_distance

# In GenADCS 0.3.0 the coarse Sun sensor multiplies its sensitivity by the
# spacecraft-to-Sun vector in meters, not by a unit vector. A sensitivity of
# 1 / (Sun distance) gives a full reading of about 1, so reading ~ cos(angle).
identity = np.array([1.0, 0.0, 0.0, 0.0])
sensor_settings = dict(
    position=np.zeros(3),
    orientation=identity,
    misalignment=identity,
    normal=np.array([0.0, 0.0, 1.0]),   # looks along body +z
    sensitivity=1.0 / sun_distance,
    saturation_value=1.0,
    noise_variance=0.01**2,             # 0.01 white noise per sample
    bias=0.0,
    fov_half_angle=np.deg2rad(90.0),
)
if lesson.backend == "C":
    # 0.3.0's automatic conversion of a Python CoarseSunSensor for the C backend
    # passes its arguments in the wrong order, so build the C++ sensor directly.
    from GenADCS.backends.cpp.hardware.ADCS_subsystem.sensors import CoarseSunSensor as CppCoarseSunSensor

    sun_sensor = CppCoarseSunSensor(*sensor_settings.values())
else:
    sun_sensor = CoarseSunSensor(**sensor_settings)
satellite = Satellite(
    geometry=SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[]),
    adcs=ADCSSubsystem(sensors=[sun_sensor], N=1),
)

# Start on the day side, in an orbit whose plane contains the Sun direction,
# so the spacecraft passes through Earth's shadow half an orbit later.
radius = 6_378_137.0 + 500_000.0
tangent = np.cross(sun_direction, (0.0, 0.0, 1.0))
tangent /= np.linalg.norm(tangent)
speed = np.sqrt(environment.planetary_body.gravitational_parameter / radius)
# Attitude that puts the Sun on body +z, then a spin about body x (one turn per 40 min).
q0 = axis_angle_to_quaternion(np.cross(sun_direction, (0.0, 0.0, 1.0)), np.arccos(sun_direction[2]))
initial = State(
    attitude=AttitudeState(orientation=tuple(q0), rates=(2.0 * np.pi / 2400.0, 0.0, 0.0)),
    orbit=OrbitalState.from_cartesian(position=radius * sun_direction, velocity=speed * tangent, julian_date=jd0),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=10.0), tf=6_000.0, progress=False)
result = simulate(satellite, environment, DynamicsConfig(forces=[], torques=[]), initial, solver,
                  backend=lesson.backend, seed=5,
                  resultsformat=ResultsFormat(satellite_position=True, satellite_velocity=True,
                                              coarse_sun_sensor_clean=True, coarse_sun_sensor_reading=True,
                                              relative_sun_vector=True, eclipse_state=True))

run = result.satellites["sat_000"]
t_min = run.times_s / 60.0
clean = np.asarray(run.coarse_sun_sensor_clean)[:, 0]
reading = np.asarray(run.coarse_sun_sensor_reading)[:, 0]
sunlit = np.asarray(run.eclipse_state)[:, 0] > 0.0
# Angle between the sensor axis (body +z) and the Sun, from the true attitude.
sun_inertial = run.relative_sun_vector / np.linalg.norm(run.relative_sun_vector, axis=1, keepdims=True)
sun_body = np.array([quaternion_to_dcm(q) @ s for q, s in zip(run.satellite_attitude, sun_inertial)])
angle = np.rad2deg(np.arccos(np.clip(sun_body[:, 2], -1.0, 1.0)))

lit = sunlit & np.isfinite(clean)
print(f"check: max |clean - max(cos(angle), 0)| in sunlight = "
      f"{np.max(np.abs(clean[lit] - np.maximum(np.cos(np.deg2rad(angle[lit])), 0.0))):.1e}")
dark = np.flatnonzero(~sunlit)
print(f"eclipse from {t_min[dark[0]]:.0f} to {t_min[dark[-1]]:.0f} min "
      f"({(dark[-1] - dark[0] + 1) * 10 / 60:.0f} min); readings in eclipse: "
      f"{np.count_nonzero(np.isfinite(reading[~sunlit]))} of {dark.size}")
facing = lit & (angle < 90.0)
print(f"sunlit samples with the Sun in front of the sensor: {np.count_nonzero(facing)}, "
      f"behind it (reading 0): {np.count_nonzero(lit & (angle >= 90.0))}")
print(f"reading - clean std (Sun in front): {np.std(reading[facing] - clean[facing]):.4f}")

fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
axes[0].plot(t_min, reading, color="#e6a700", linewidth=1, label="sensor reading")
axes[0].plot(t_min, clean, color="black", linewidth=1, linestyle="--", label="clean (no noise)")
axes[0].set(ylabel="Reading", ylim=(-0.05, 1.05), title="Coarse Sun sensor on a turning spacecraft")
axes[0].legend(loc="upper right")
axes[1].plot(t_min, angle, color="#2563a6", label="sensor angle to Sun")
axes[1].axhline(90.0, color="#777777", linestyle="--", linewidth=1, label="edge of sensor view")
axes[1].set(xlabel="Time [min]", ylabel="Angle to Sun [deg]", ylim=(0, 185))
axes[1].legend(loc="upper right")
for ax in axes:
    ax.fill_between(t_min, 0, 1, where=~sunlit, transform=ax.get_xaxis_transform(),
                    color="lightgray", alpha=0.5, label=None)
    ax.grid(alpha=0.3)
axes[0].text(t_min[dark].mean(), 0.5, "eclipse", ha="center", color="#555555")
fig.tight_layout()
lesson.figure(fig, "coarse_sun_sensor")

# View from the anti-Sun side, a little offset, so the Sun appears beside the spacecraft.
yaw = np.degrees(np.arctan2(-sun_direction[1], -sun_direction[0])) + 12.0
pitch = np.degrees(np.arcsin(-sun_direction[2]))
lesson.replay(result, "coarse_sun_sensor", ephem=environment.ephemeris, duration_s=5.0,
              overlays={"hardware_sensor_coarsesunsensor0": True,
                        "vector_@boresight:boresight": False}, model="icecube", supersample=1,
              fps=10.0, width=960, height=540, quality="balanced",
              keys=[CameraKey(at=0.0, mode="orbit", frame="inertial", dist_m=1.5, yaw_deg=yaw, pitch_deg=pitch)])

lesson.done()
