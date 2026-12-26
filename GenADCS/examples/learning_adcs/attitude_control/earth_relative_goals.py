"""Earth-relative goals: track a ground coordinate, then track nadir.

The 3U CubeSat and four-wheel controller from the reaction-wheel PD lesson fly
an equatorial orbit at about 620 km altitude. They start from the same attitude
as in the pointing-goals lesson. In one run a ``CoordinateGoal`` points body +z
at a ground location 3 deg north of the ground track, which the spacecraft
passes 240 s into the run. In the other a ``NadirGoal`` points body +z at
Earth's center. Both goals move, so the controller tracks a changing reference
with feed-forward rates.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_control/earth_relative_goals.py [--save DIR] [--video]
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
    L2Allocator,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import CoordinateGoal, NadirGoal  # noqa: E402
from GenADCS.backends.python.helpers.math.frames.conversions import ecef_to_gcrf_matrix  # noqa: E402
from GenADCS.backends.shared.plotting import Subplot, plot  # noqa: E402
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

# The same 3U CubeSat and four-wheel pyramid as the reaction-wheel PD lesson.
size = np.array([0.1, 0.1, 0.3])
normals = {
    "+x": (0.0, np.pi / 2, 0.0),
    "-x": (0.0, -np.pi / 2, 0.0),
    "+y": (-np.pi / 2, 0.0, 0.0),
    "-y": (np.pi / 2, 0.0, 0.0),
    "+z": (0.0, 0.0, 0.0),
    "-z": (np.pi, 0.0, 0.0),
}
panels = []
for name, orientation in normals.items():
    axis = "xyz".index(name[1])
    position = np.zeros(3)
    position[axis] = (1.0 if name[0] == "+" else -1.0) * size[axis] / 2
    panels.append(
        SatellitePanel(
            position=tuple(position),
            orientation=orientation,
            dimensions=tuple(np.delete(size, axis)),
        )
    )
geometry = SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=panels)
pyramid = np.array([[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1]], dtype=float)
pyramid /= np.linalg.norm(pyramid, axis=1)[:, None]
wheels = [
    ReactionWheel(
        position=(0.0, 0.0, 0.0),
        orientation=tuple(axis),
        rotational_inertia=3e-5,
        max_torque=1e-3,
        max_momentum=0.02,
    )
    for axis in pyramid
]
environment = Environment(planetary_body=Earth(), ephemeris=DE421())

# Circular equatorial orbit, radius 7000 km: position along inertial x, velocity along y.
mu = environment.planetary_body.gravitational_parameter
radius, epoch = 7_000_000.0, 2_461_000.5
orbit = OrbitalState.from_cartesian(
    position=(radius, 0.0, 0.0), velocity=(0.0, np.sqrt(mu / radius), 0.0), julian_date=epoch
)

# Same start as the pointing-goals lesson: a 120 deg tilt about y, then a 60 deg twist about z.
c, s = np.cos(np.deg2rad(120.0)), np.sin(np.deg2rad(120.0))
tilt = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
c, s = np.cos(np.deg2rad(60.0)), np.sin(np.deg2rad(60.0))
twist = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
start = Quaternion.from_dcm(twist @ tilt).components

# Pick the ground target: the longitude under the spacecraft at t = 240 s, 3 deg north.
t_pass = 240.0
angle = np.sqrt(mu / radius**3) * t_pass
jd_pass = epoch + t_pass / 86_400.0
under_ecef = ecef_to_gcrf_matrix(jd_pass, jd_pass).T @ (
    radius * np.array([np.cos(angle), np.sin(angle), 0.0])
)
target_lon = np.rad2deg(np.arctan2(under_ecef[1], under_ecef[0]))
goals = {
    "coordinate goal": CoordinateGoal(lat=3.0, lon=round(target_lon, 1), alt_km=0.0),
    "nadir goal": NadirGoal(),
}
print(f"ground target: 3.0 deg N, {round(target_lon, 1):.1f} deg E")

solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=480.0, progress=False)
runs = {}
for label, goal in goals.items():
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.004, kd=0.12),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    adcs = ADCSSubsystem(
        reaction_wheels=wheels,
        N=1,
        state_machine=ADCSStateMachine(
            initial="point", modes=[ADCSMode("point", goal=goal, controller=controller)]
        ),
    )
    initial = State(
        attitude=AttitudeState(orientation=start, rates=(0.0, 0.0, 0.0)),
        orbit=orbit,
        internal=WheelMomentumState(wheel_momentum=np.zeros(len(wheels))),
    )
    runs[label] = simulate(
        Satellite(geometry=geometry, adcs=adcs),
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
            goal_rate=True,
        ),
    )


def boresight_error_deg(run):
    """Angle between the body +z axis and the goal's +z axis."""
    sat = run.satellites["sat_000"]
    z = np.array([0.0, 0.0, 1.0])
    actual = np.array([Quaternion(q).body_to_inertial(z) for q in sat.satellite_attitude])
    wanted = np.array([Quaternion(q).body_to_inertial(z) for q in sat.goal_attitude])
    return sat.times_s, np.rad2deg(np.arccos(np.clip(np.sum(actual * wanted, axis=1), -1.0, 1.0)))


def goal_rate_deg(run):
    sat = run.satellites["sat_000"]
    return sat.times_s, np.rad2deg(np.linalg.norm(sat.goal_rate, axis=1))


class TwoRunPlot(Subplot):
    """One line per run from a function of the run."""

    def __init__(self, series, labels, ylabel, **kwargs):
        super().__init__("goal_attitude", ylabel=ylabel, **kwargs)
        self.series, self.run_labels = series, labels

    def draw(self, ax, runs, mode):
        for run, label, style in zip(runs, self.run_labels, ("-", "--")):
            ax.plot(*self.series(run), style, label=label)
        ax.set(title=self.title, xlabel="Time [s]", ylabel=self.ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()


# ---------------------------------------------------------------- numbers
for label, result in runs.items():
    t, error = boresight_error_deg(result)
    _, rate = goal_rate_deg(result)
    settled = t > 150.0
    print(
        f"{label}: boresight error {error[0]:.1f} deg -> below 5 deg after {t[np.argmax(error < 5.0)]:.0f} s; "
        f"after 150 s between {error[settled].min():.3f} and {error[settled].max():.3f} deg; "
        f"goal rate {rate.min():.3f} to {rate.max():.3f} deg/s; "
        f"largest error {error.max():.1f} deg at {t[error.argmax()]:.1f} s"
    )
    # The goal rate is near-constant (the orbital rate), so where its maximum
    # falls is a tie broken by round-off; report it separately from the
    # cross-backend comparison.
    print(f"{label}: largest goal rate at {t[rate.argmax()]:.0f} s")

labels = list(runs)
fig, _ = plot(
    list(runs.values()),
    TwoRunPlot(
        boresight_error_deg,
        labels,
        "Angle [deg]",
        title="Boresight (body +z) to its goal direction",
    ),
    TwoRunPlot(goal_rate_deg, labels, "Rate [deg/s]", title="Goal angular rate"),
    layout=(2, 1),
    title="Tracking Earth-relative goals",
    figure_kwargs={"figsize": (9, 6)},
)
lesson.figure(fig, "earth_relative_goals")
camera = [CameraKey(at=0.0, mode="orbit", frame="lvlh", dist_m=1.6, yaw_deg=-140.0, pitch_deg=25.0)]
lesson.replay(
    runs["coordinate goal"],
    "coordinate_goal",
    ephem=environment.ephemeris,
    duration_s=12.0,
    night_vision=True,
    keys=camera,
)
lesson.replay(
    runs["nadir goal"],
    "nadir_goal",
    ephem=environment.ephemeris,
    duration_s=12.0,
    night_vision=True,
    keys=camera,
)

lesson.done()
