"""Fine Sun sensor: two angles track the Sun while it crosses the sensor's field of view.

A 4 kg 3U CubeSat carries a fine Sun sensor along body +z. As the spacecraft
turns, the sensor reports the Sun's two angular offsets while it remains in
view. It has no measurement in eclipse, and the Sun leaves the field of view
during the eclipse, so the sensor stays without a measurement after sunrise.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_sensors/fine_sun_sensors.py [--save DIR] [--video]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lesson import Lesson  # noqa: E402

from GenADCS import (  # noqa: E402
    ADCSSubsystem, AttitudeState, CoupledRK4Propagator, CoupledSolver, DE421,
    DynamicsConfig, Earth, Environment, OrbitalState, ResultsFormat, Satellite,
    SatelliteGeometry, SatellitePanel, State, simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import FineSunSensor  # noqa: E402
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (  # noqa: E402
    axis_angle_to_quaternion,
)
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd  # noqa: E402
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)
environment = Environment(planetary_body=Earth(), ephemeris=DE421())
jd0 = 2_461_000.5
sun_position = 1000.0 * environment.ephemeris.position(0, utc_jd_to_tdb_jd(jd0))
sun_direction = sun_position / np.linalg.norm(sun_position)
identity = np.array([1.0, 0.0, 0.0, 0.0])
# Two-axis angular noise covariance (rad^2), zero bias, and +/-20 deg half-angle FOV.
sensor = FineSunSensor(
    position=np.zeros(3), orientation=identity, misalignment=identity,
    noise=np.deg2rad(0.02) ** 2 * np.eye(2), bias=np.zeros(2),
    fov_half_angles=np.deg2rad(np.array([20.0, 20.0])),
)
size = np.array([0.1, 0.1, 0.3])
face_orientations = {
    "+x": (0.0, np.pi / 2, 0.0), "-x": (0.0, -np.pi / 2, 0.0),
    "+y": (-np.pi / 2, 0.0, 0.0), "-y": (np.pi / 2, 0.0, 0.0),
    "+z": (0.0, 0.0, 0.0), "-z": (np.pi, 0.0, 0.0),
}
panels = []
for face, orientation in face_orientations.items():
    axis = "xyz".index(face[1])
    position = np.zeros(3)
    position[axis] = (1.0 if face[0] == "+" else -1.0) * size[axis] / 2.0
    width, height = np.delete(size, axis)
    panels.append(SatellitePanel(position=tuple(position), orientation=orientation,
                                 dimensions=(width, height)))
satellite = Satellite(
    geometry=SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=panels),
    adcs=ADCSSubsystem(sensors=[sensor], N=1),
)
radius = 6_378_137.0 + 500_000.0
tangent = np.cross(sun_direction, (0.0, 0.0, 1.0))
tangent /= np.linalg.norm(tangent)
speed = np.sqrt(environment.planetary_body.gravitational_parameter / radius)
# Begin with the +z sensor axis pointed at the Sun, then turn across its FOV.
spin_axis = np.cross(sun_direction, (0.0, 0.0, 1.0))
q0 = axis_angle_to_quaternion(spin_axis, np.arccos(np.clip(sun_direction[2], -1.0, 1.0)))
initial = State(
    attitude=AttitudeState(orientation=tuple(q0), rates=(np.deg2rad(0.01), np.deg2rad(0.004), 0.0)),
    orbit=OrbitalState.from_cartesian(position=radius * sun_direction, velocity=speed * tangent, julian_date=jd0),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=2.0), tf=4500.0, progress=False)
result = simulate(
    satellite, environment, DynamicsConfig(forces=[], torques=[]), initial, solver,
    backend=lesson.backend, seed=11,
    resultsformat=ResultsFormat(satellite_position=True, satellite_velocity=True,
                                fine_sun_sensor_clean=True, fine_sun_sensor_reading=True,
                                relative_sun_vector=True, eclipse_state=True),
)
run = result.satellites["sat_000"]
t_min = run.times_s / 60.0
clean = np.asarray(run.fine_sun_sensor_clean)
reading = np.asarray(run.fine_sun_sensor_reading)
valid = np.all(np.isfinite(reading), axis=1)
sunlit = np.asarray(run.eclipse_state)[:, 0] > 0.0
print(f"fine Sun measurements available at {np.count_nonzero(valid)} of {len(valid)} samples")
print(f"measurements during eclipse: {np.count_nonzero(valid & ~sunlit)}")
lost = np.flatnonzero(sunlit & ~valid)
if lost.size:
    print(f"sunlit samples outside the field of view: {lost.size}, "
          f"from {t_min[lost[0]]:.1f} to {t_min[lost[-1]]:.1f} min")
dark = np.flatnonzero(~sunlit)
print(f"eclipse from {t_min[dark[0]]:.1f} to {t_min[dark[-1]]:.1f} min")
print(f"in-field RMS error: {np.rad2deg(np.sqrt(np.mean((reading[valid] - clean[valid])**2))):.4f} deg")

fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
for i, (label, color) in enumerate(((r"$\alpha$", "#2563a6"), (r"$\beta$", "#e6a700"))):
    axes[i].plot(t_min, np.rad2deg(clean[:, i]), "--", color="black", linewidth=1, label="clean")
    axes[i].plot(t_min, np.rad2deg(reading[:, i]), color=color, linewidth=1, label="sensor reading")
    axes[i].set_ylabel(f"{label} [deg]")
    axes[i].grid(alpha=0.3)
    axes[i].legend(loc="upper right")
for ax in axes:
    ax.fill_between(t_min, 0, 1, where=~sunlit, transform=ax.get_xaxis_transform(), color="lightgray", alpha=0.5)
axes[0].set_title("Fine Sun sensor angles during a spacecraft turn")
axes[1].set_xlabel("Time [min]")
axes[1].set_xlim(0.0, t_min[-1])
out_of_view = sunlit & ~valid
for ax in axes:
    ax.text(t_min[~sunlit].mean(), 0.5, "eclipse", transform=ax.get_xaxis_transform(),
            ha="center", color="#555555")
    if out_of_view.any():
        ax.text(t_min[out_of_view].mean(), 0.5, "Sun outside\nfield of view",
                transform=ax.get_xaxis_transform(), ha="center", color="#555555")
fig.tight_layout()
lesson.figure(fig, "fine_sun_sensor")
yaw = np.degrees(np.arctan2(-sun_direction[1], -sun_direction[0])) + 12.0
pitch = np.degrees(np.arcsin(-sun_direction[2]))
lesson.replay(result, "fine_sun_sensor", ephem=environment.ephemeris, duration_s=5.0,
              keys=[CameraKey(at=0.0, mode="orbit", frame="inertial", dist_m=1.5,
                              yaw_deg=yaw, pitch_deg=pitch)],
              overlays={"hardware_sensor_finesunsensor0": True,
                        "vector_@boresight:boresight": False}, model="icecube", night_vision=False, supersample=1,
              fps=10.0, width=960, height=540, quality="balanced")
lesson.done()
