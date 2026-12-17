"""Star tracker attitude error, Sun exclusion and Earth limb clearance.

A 4 kg 3U CubeSat in a 500 km orbit carries an autonomous star tracker that
looks along body +z and reports the full attitude quaternion. Its noise is
5 arcsec (1 sigma) about each cross-boresight axis and 40 arcsec about the
boresight. The spacecraft turns about the orbit normal once every 20 minutes,
so the boresight sweeps past the Sun and past Earth. The tracker gives no
solution while the Sun is less than 40 deg from the boresight or the
boresight intersects or grazes Earth.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_sensors/star_trackers.py [--save DIR] [--video]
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
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import AutonomousStarTracker  # noqa: E402
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (  # noqa: E402
    dcm_to_quaternion,
    quaternion_to_dcm,
)
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd  # noqa: E402
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

arcsec = np.deg2rad(1.0 / 3600.0)
exclusion = np.deg2rad(40.0)
identity = np.array([1.0, 0.0, 0.0, 0.0])
tracker_settings = dict(
    position=np.zeros(3),
    orientation=identity,              # tracker axes = body axes; boresight is +z
    misalignment=identity,
    saturation_value=1.0,
    noise=np.diag((5.0 * arcsec, 5.0 * arcsec, 40.0 * arcsec)) ** 2,   # rad^2, tracker frame
    bias=np.zeros(3),
    fov_half_angle=exclusion,  # Sun exclusion half-angle about the boresight
)
tracker = AutonomousStarTracker(**tracker_settings)
satellite = Satellite(
    geometry=SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[]),
    adcs=ADCSSubsystem(sensors=[tracker], N=1),
)
environment = Environment(planetary_body=Earth(), ephemeris=DE421())

# An orbit whose plane contains the Sun direction.
jd0 = 2_461_000.5
sun_direction = environment.ephemeris.position(0, utc_jd_to_tdb_jd(jd0))
sun_direction /= np.linalg.norm(sun_direction)
earth_radius = 6_378_137.0  # Spherical Earth used by the tracker limb check, in metres.
radius = earth_radius + 500_000.0
along_track = np.cross(sun_direction, (0.0, 0.0, 1.0))
along_track /= np.linalg.norm(along_track)
speed = np.sqrt(environment.planetary_body.gravitational_parameter / radius)
position, velocity = radius * sun_direction, speed * along_track
orbit_normal = np.cross(position, velocity) / np.linalg.norm(np.cross(position, velocity))
# Body x along the orbit normal, boresight (body z) along the velocity at the start.
body_axes = np.array([orbit_normal, np.cross(along_track, orbit_normal), along_track])  # rows, inertial
q0 = dcm_to_quaternion(body_axes)
assert np.allclose(quaternion_to_dcm(q0), body_axes, atol=1e-9)
initial = State(
    attitude=AttitudeState(orientation=tuple(q0), rates=(2.0 * np.pi / 1200.0, 0.0, 0.0)),
    orbit=OrbitalState.from_cartesian(position=position, velocity=velocity, julian_date=jd0),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=5.0), tf=5_700.0, progress=False)
result = simulate(satellite, environment, DynamicsConfig(forces=[], torques=[]), initial, solver,
                  backend=lesson.backend, seed=7,
                  resultsformat=ResultsFormat(satellite_velocity=True, autonomous_star_tracker_clean=True,
                                              autonomous_star_tracker_reading=True,
                                              satellite_position=True, relative_sun_vector=True))

run = result.satellites["sat_000"]
t_min = run.times_s / 60.0
truth = np.asarray(run.satellite_attitude)
measured = np.asarray(run.autonomous_star_tracker_reading)
valid = np.all(np.isfinite(measured), axis=1)


def error_vector(q_meas, q_true):
    """Small rotation (rad) from the true to the measured attitude, in tracker axes."""
    w1, v1 = q_meas[0], q_meas[1:]
    w2, v2 = q_true[0], -q_true[1:]          # conjugate of the truth
    dq = np.concatenate(([w1 * w2 - v1 @ v2], w1 * v2 + w2 * v1 + np.cross(v1, v2)))
    return 2.0 * np.sign(dq[0]) * dq[1:]


error = np.full((len(t_min), 3), np.nan)
error[valid] = [error_vector(qm, qt) / arcsec for qm, qt in zip(measured[valid], truth[valid])]


def boresight_angle(directions):
    """Angle [deg] between body +z and each inertial direction, using the true attitude."""
    unit = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    z = np.array([(quaternion_to_dcm(q) @ d)[2] for q, d in zip(truth, unit)])
    return np.rad2deg(np.arccos(np.clip(z, -1.0, 1.0)))


sun_angle = boresight_angle(np.asarray(run.relative_sun_vector))
positions = np.asarray(run.satellite_position)
earth_angle = boresight_angle(-positions)
sun_limit = np.rad2deg(exclusion)
earth_limit = np.rad2deg(
    np.arcsin(earth_radius / np.linalg.norm(positions, axis=1)) + tracker.earth_limb_margin
)
sun_gap = sun_angle < sun_limit
earth_gap = earth_angle <= earth_limit
expected_gap = sun_gap | earth_gap
print(f"solutions: {valid.sum()} of {valid.size} samples ({100 * valid.mean():.0f}%)")
print(f"Sun and Earth limb exclusions explain all gaps: {np.array_equal(~valid, expected_gap)}")
print(
    f"gaps from the Sun: {sun_gap.sum()}, from Earth: {earth_gap.sum()}, both: {(sun_gap & earth_gap).sum()} samples"
)
rms = np.sqrt(np.nanmean(error**2, axis=0))
print(f"RMS error about x, y, z (boresight): {rms[0]:.1f}, {rms[1]:.1f}, {rms[2]:.1f} arcsec")

fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
for i, (name, color) in enumerate(zip(("x", "y", "z (boresight)"), ("C0", "C1", "C2"))):
    axes[0].plot(t_min, error[:, i], ".", markersize=3, color=color, label=f"about {name}")
axes[0].set(ylabel="Attitude error [arcsec]", title="Star tracker attitude error")
axes[0].legend(ncol=3, loc="upper right", markerscale=3)
axes[1].plot(t_min, sun_angle, color="#e6a700", label="boresight to Sun")
axes[1].plot(t_min, earth_angle, color="#2563a6", label="boresight to Earth's center")
axes[1].axhline(
    sun_limit,
    color="#e6a700",
    linestyle="--",
    linewidth=1,
    label=f"Sun exclusion ({sun_limit:.0f} deg)",
)
axes[1].plot(t_min, earth_limit, color="#2563a6", linestyle="--", linewidth=1, label="Earth limb")
axes[1].set(xlabel="Time [min]", ylabel="Angle [deg]", ylim=(0, 185))
axes[1].legend(loc="upper right", fontsize=9)
for ax in axes:
    ax.fill_between(t_min, 0, 1, where=~valid, transform=ax.get_xaxis_transform(),
                    color="lightgray", alpha=0.6)
    ax.grid(alpha=0.3)
axes[0].text(0.01, 0.03, "gray: no solution", transform=axes[0].transAxes, color="#555555")
fig.tight_layout()
lesson.figure(fig, "star_tracker")
lesson.replay(result, "star_tracker", ephem=environment.ephemeris, duration_s=5.0, t_end=2_400.0,
              overlays={"hardware_sensor_autonomousstartracker0": True,
                        "vector_@boresight:boresight": False}, model="icecube", supersample=1,
              fps=10.0, width=960, height=540, quality="balanced",
              keys=[CameraKey(at=0.0, mode="orbit", frame="lvlh", dist_m=2.0, yaw_deg=40.0, pitch_deg=-20.0)])

lesson.done()
