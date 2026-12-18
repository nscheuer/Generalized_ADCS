"""Underactuated control (3+1): three magnetorquers and one reaction wheel try to track a ground coordinate.

The 4 kg 3U CubeSat carries three orthogonal magnetorquers, one reaction wheel
along body +x, and a magnetometer. It flies in a circular equatorial orbit at
about 620 km altitude and tracks a ground location (``CoordinateGoal``) 3 deg
north of the ground track, which the spacecraft passes 400 s into the run. The
run ends at 800 s, while the target is still above the horizon. The
``LPAllocator`` splits the desired control torque between the single wheel and
the three magnetorquers via linear programming. Wheel unloading is off: the
``AttitudeController`` keeps its default ``NoDesaturation`` stage.

With these low gains (natural frequency 0.01 rad/s) and 0.2 A m^2 magnetorquers,
the 3+1 does not hold the target through the overhead pass: the error drops to
about 6.5 deg near 250 s, then grows as the line of sight to the target turns
fastest, peaks near 108 deg about 560 s in, and is about 9 deg at 800 s.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_control/underactuated_control.py [--save DIR] [--video]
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
    Magnetorquer,
    OnboardInputs,
    OrbitalState,
    Quaternion,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (  # noqa: E402
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.allocator import LPAllocator  # noqa: E402
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import CoordinateGoal  # noqa: E402
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer  # noqa: E402
from GenADCS.backends.python.helpers.math.frames.conversions import (  # noqa: E402
    ecef_to_gcrf_matrix,
    gcrf_to_ecef_matrix,
)
from GenADCS.backends.shared.plotting import (  # noqa: E402
    AbsolutePointingErrorPlot,
    CommandedMagneticDipolePlot,
    CommandedWheelTorquePlot,
    plot,
)
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

# Six outward-facing panels of a 10 x 10 x 30 cm box, long axis along body z.
size = np.array([0.1, 0.1, 0.3])
normals = {
    "+x": (0.0, np.pi / 2, 0.0), "-x": (0.0, -np.pi / 2, 0.0),
    "+y": (-np.pi / 2, 0.0, 0.0), "-y": (np.pi / 2, 0.0, 0.0),
    "+z": (0.0, 0.0, 0.0), "-z": (np.pi, 0.0, 0.0),
}
panels = []
for name, orientation in normals.items():
    axis = "xyz".index(name[1])
    position = np.zeros(3)
    position[axis] = (1.0 if name[0] == "+" else -1.0) * size[axis] / 2
    panels.append(SatellitePanel(position=tuple(position), orientation=orientation,
                                 dimensions=tuple(np.delete(size, axis))))
geometry = SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=panels)

# 3+1 actuators: three orthogonal magnetorquers (0.2 A m^2) and one 3.6 mN m s-class CubeSat wheel.
magnetorquers = [Magnetorquer(position=(0.0, 0.0, 0.0), orientation=tuple(axis), max_dipole=0.2)
                 for axis in np.eye(3)]
wheels = [ReactionWheel(position=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0),
                        rotational_inertia=5.7e-6, max_torque=0.0023, max_momentum=0.0036)]
magnetometer = Magnetometer(position=np.zeros(3), orientation=np.array([1.0, 0.0, 0.0, 0.0]),
                            misalignment=np.array([1.0, 0.0, 0.0, 0.0]), saturation_value=1.0,
                            noise=1e-18 * np.eye(3), bias=np.zeros(3))

# LPAllocator splits the desired torque between the single wheel and three magnetorquers.
# No desaturation stage is given, so the default NoDesaturation leaves the wheel unloading off.
# Low gains: natural frequency sqrt(kp) = 0.01 rad/s, damping ratio kd / (2 sqrt(kp)) = 0.5.
controller = AttitudeController(
    feedback=MRPFeedbackLinearized(kp=0.0001, kd=0.01),
    feedforward=Passthrough(),
    allocator=LPAllocator(),
)

environment = Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14())

# Circular equatorial orbit, radius 7000 km: position along inertial x, velocity along y.
mu = environment.planetary_body.gravitational_parameter
radius, epoch = 7_000_000.0, 2_461_000.5
orbit = OrbitalState.from_cartesian(position=(radius, 0.0, 0.0),
                                    velocity=(0.0, np.sqrt(mu / radius), 0.0), julian_date=epoch)

# Pick the ground target: the longitude under the spacecraft at t = 400 s, 3 deg north.
t_pass = 400.0
angle = np.sqrt(mu / radius**3) * t_pass
jd_pass = epoch + t_pass / 86_400.0
under_ecef = ecef_to_gcrf_matrix(jd_pass, jd_pass).T @ (radius * np.array([np.cos(angle), np.sin(angle), 0.0]))
target_lon = np.rad2deg(np.arctan2(under_ecef[1], under_ecef[0]))
goal = CoordinateGoal(lat=3.0, lon=round(target_lon, 1), alt_km=0.0)

adcs = ADCSSubsystem(
    reaction_wheels=wheels,
    magnetorquers=magnetorquers,
    sensors=[magnetometer],
    N=1,
    state_machine=ADCSStateMachine(
        initial="point",
        modes=[ADCSMode("point", goal=goal, controller=controller)],
    ),
)
satellite = Satellite(geometry=geometry, adcs=adcs)

# Start 17 deg from zenith-pointing (boresight 163 deg from nadir), at rest; the whole-attitude
# error to the goal is about 116 deg.
initial = State(
    attitude=AttitudeState(orientation=(np.cos(-np.pi / 4 + 0.15), 0.0, np.sin(-np.pi / 4 + 0.15), 0.0), rates=(0.0, 0.0, 0.0)),
    orbit=orbit,
    internal=WheelMomentumState(wheel_momentum=np.zeros(1)),
)
# The target rises before the run starts and sets about 820 s in; CoordinateGoal ignores Earth
# occlusion, so the run stops at 800 s, while the target is still visible.
solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=800.0, progress=False)
result = simulate(
    satellite,
    environment,
    DynamicsConfig(forces=[], torques=[]),
    initial,
    solver,
    backend=lesson.backend,
    onboard_inputs=OnboardInputs(
        attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
    ),
    resultsformat=ResultsFormat(
        satellite_position=True,
        satellite_velocity=True,
        N=2,
        goal_attitude=True,
        commanded_wheel_torque=True,
        commanded_magnetic_dipole=True,
    ),
)

# ---------------------------------------------------------------- numbers
run = result.satellites["sat_000"]
t = run.times_s
q_err = np.array([
    (Quaternion(q_goal).inverse() * Quaternion(q)).components
    for q, q_goal in zip(run.satellite_attitude, run.goal_attitude)
])
err_deg = np.rad2deg(2.0 * np.arccos(np.clip(np.abs(q_err[:, 0]), 0.0, 1.0)))
wheel_torque = np.abs(np.asarray(run.commanded_wheel_torque))
dipole = np.abs(np.asarray(run.commanded_magnetic_dipole))
print(f"initial attitude error {err_deg[0]:.2f} deg, final {err_deg[-1]:.2f} deg, min {err_deg.min():.2f} deg")
settled = np.argmax(err_deg < 10.0)
print(f"error below 10 deg after {t[settled]:.0f} s")
later = slice(settled, None)
print(f"after that: largest error {err_deg[later].max():.1f} deg at {t[later][err_deg[later].argmax()]:.0f} s")
for ti in (300.0, 350.0, 400.0, 450.0, 500.0, 600.0, 700.0):
    print(f"error at {ti:.0f} s: {err_deg[np.argmin(np.abs(t - ti))]:.1f} deg")
# Target elevation above the local horizon (spherical up direction is close enough here).
up = goal.target_ecef_m / np.linalg.norm(goal.target_ecef_m)
sat_ecef = np.array([gcrf_to_ecef_matrix(epoch + ti / 86_400.0, epoch + ti / 86_400.0) @ r
                     for ti, r in zip(t, run.satellite_position)])
line_of_sight = sat_ecef - goal.target_ecef_m
elevation = np.rad2deg(np.arcsin(line_of_sight @ up / np.linalg.norm(line_of_sight, axis=1)))
print(f"target elevation {elevation[0]:.1f} deg at the start, {elevation.max():.1f} deg at most "
      f"({t[elevation.argmax()]:.0f} s), {elevation[-1]:.1f} deg at the end")
print(f"peak wheel torque {wheel_torque.max() * 1e3:.3f} mN m (limit 2.3 mN m)")
print(f"peak commanded dipole {dipole.max() * 1e3:.2f} mA m^2 (limit 200 mA m^2), "
      f"one axis at the limit {np.mean(dipole.max(axis=1) > 0.199) * 100:.0f}% of the time")

fig, _ = plot(
    result,
    AbsolutePointingErrorPlot(option="magnitude", title="Whole-attitude error"),
    CommandedWheelTorquePlot(title="Commanded reaction wheel torque", labels=("x-wheel",)),
    CommandedMagneticDipolePlot(title="Commanded magnetic dipole", labels=("x", "y", "z")),
    layout=(3, 1),
    title="Underactuated 3+1 tracking of a ground coordinate",
    figure_kwargs={"figsize": (9, 8)},
)
lesson.figure(fig, "underactuated_control")
lesson.replay(
    result,
    "underactuated_control",
    ephem=environment.ephemeris,
    duration_s=12.0,
    fps=15.0,
    width=960,
    height=540,  # a smaller GIF than the 1280 x 720, 30 fps default
    night_vision=True,
    model="mirata",
    overlays={"hardware_actuators_mtq": True, "hardware_actuators_rw": True},
    keys=[CameraKey(at=0.0, mode="orbit", frame="inertial", dist_m=1.6, yaw_deg=0.0, pitch_deg=45.0)],
)

lesson.done()
