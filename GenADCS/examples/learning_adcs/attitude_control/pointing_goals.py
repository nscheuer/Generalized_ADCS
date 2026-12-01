"""Pointing goals: a full attitude target versus a boresight-only target.

The 3U CubeSat and four-wheel controller from the reaction-wheel PD lesson
start from the same attitude in two runs. Its boresight (body +z) is 120 deg
from inertial +z, and the body is also twisted 60 deg about the boresight.

- A ``QuaternionGoal`` asks for the complete attitude, so the controller must
  also remove the twist.
- A ``VectorGoal`` asks body +z to point along inertial +z. Its roll
  references are chosen from the starting attitude, so the goal keeps the
  twist the spacecraft already has instead of asking for a new one.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_control/pointing_goals.py [--save DIR] [--video]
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
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal, VectorGoal  # noqa: E402
from GenADCS.backends.shared.plotting import Subplot, plot  # noqa: E402
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

# The same 3U CubeSat and four-wheel pyramid as the reaction-wheel PD lesson.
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
pyramid = np.array([[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1]], dtype=float)
pyramid /= np.linalg.norm(pyramid, axis=1)[:, None]
wheels = [ReactionWheel(position=(0.0, 0.0, 0.0), orientation=tuple(axis), rotational_inertia=5e-6,
                        max_torque=1e-3, max_momentum=0.02) for axis in pyramid]
environment = Environment(planetary_body=Earth(), ephemeris=DE421())
mu = environment.planetary_body.gravitational_parameter


# Start: tilt the frame 120 deg about y, then twist it 60 deg about the new z (the boresight).
# Each matrix is an inertial-to-body (frame) rotation.
c, s = np.cos(np.deg2rad(120.0)), np.sin(np.deg2rad(120.0))
tilt = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
c, s = np.cos(np.deg2rad(60.0)), np.sin(np.deg2rad(60.0))
twist = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
start_dcm = twist @ tilt
start = Quaternion.from_dcm(start_dcm).components
boresight_start = start_dcm.T @ np.array([0.0, 0.0, 1.0])  # body +z in inertial coordinates
target = np.array([0.0, 0.0, 1.0])

# Three-axis goal: the whole body frame aligned with the inertial frame.
three_axis = QuaternionGoal((1.0, 0.0, 0.0, 0.0))

# Boresight goal: body +z along inertial +z. The roll reference is where body +x
# ends up after the shortest turn that carries the boresight onto the target.
turn_axis = np.cross(boresight_start, target)
turn_axis /= np.linalg.norm(turn_axis)
turn_angle = np.arccos(np.clip(boresight_start @ target, -1.0, 1.0))
k = np.array([[0.0, -turn_axis[2], turn_axis[1]], [turn_axis[2], 0.0, -turn_axis[0]],
              [-turn_axis[1], turn_axis[0], 0.0]])
shortest_turn = np.eye(3) + np.sin(turn_angle) * k + (1.0 - np.cos(turn_angle)) * k @ k  # Rodrigues
vector_goal = VectorGoal(inertial_vector=target, body_axis=(0.0, 0.0, 1.0),
                         inertial_roll=shortest_turn @ start_dcm.T @ np.array([1.0, 0.0, 0.0]),
                         body_roll=(1.0, 0.0, 0.0))
# The ADCS state machine does not accept VectorGoal yet. A fixed inertial vector
# gives a fixed attitude, so evaluate it once and fly the equivalent quaternion.
vector_quaternion, _ = vector_goal.reference(np.r_[start, np.zeros(9)], 2_461_000.5, None)
boresight_only = QuaternionGoal(vector_quaternion)

solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=300.0, progress=False)
runs = {}
for label, goal in (("three-axis goal", three_axis), ("boresight goal", boresight_only)):
    controller = AttitudeController(feedback=MRPFeedbackLinearized(kp=0.004, kd=0.12),
                                     feedforward=Passthrough(), allocator=L2Allocator())
    adcs = ADCSSubsystem(reaction_wheels=wheels, N=1, state_machine=ADCSStateMachine(
        initial="point", modes=[ADCSMode("point", goal=goal, controller=controller)]))
    initial = State(
        attitude=AttitudeState(orientation=start, rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(7_000_000.0, 0.0, 0.0), velocity=(0.0, np.sqrt(mu / 7_000_000.0), 0.0),
            julian_date=2_461_000.5,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(len(wheels))),
    )
    runs[label] = simulate(Satellite(geometry=geometry, adcs=adcs), environment,
                           DynamicsConfig(forces=[], torques=[]), initial, solver,
                           backend=lesson.backend, resultsformat=ResultsFormat(satellite_position=True, satellite_velocity=True, N=2, goal_attitude=True))


def boresight_error_deg(run):
    sat = run.satellites["sat_000"]
    boresight = np.array([Quaternion(q).body_to_inertial(np.array([0.0, 0.0, 1.0]))
                          for q in sat.satellite_attitude])
    return sat.times_s, np.rad2deg(np.arccos(np.clip(boresight @ target, -1.0, 1.0)))


def three_axis_error_deg(run):
    sat = run.satellites["sat_000"]
    return sat.times_s, np.rad2deg(2.0 * np.arccos(np.clip(np.abs(sat.satellite_attitude[:, 0]), 0.0, 1.0)))


class TwoRunPlot(Subplot):
    """One line per run from a function of the run."""

    def __init__(self, series, labels, **kwargs):
        super().__init__("satellite_attitude", ylabel="Angle [deg]", **kwargs)
        self.series, self.run_labels = series, labels

    def draw(self, ax, runs, mode):
        for run, label, style in zip(runs, self.run_labels, ("-", "--")):
            ax.plot(*self.series(run), style, label=label)
        ax.set(title=self.title, xlabel="Time [s]", ylabel=self.ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()


# ---------------------------------------------------------------- numbers
for label, result in runs.items():
    t, bore = boresight_error_deg(result)
    _, full = three_axis_error_deg(result)
    print(f"{label}: boresight error {bore[0]:.1f} -> {bore[-1]:.3f} deg (below 1 deg after "
          f"{t[np.argmax(bore < 1.0)]:.0f} s); angle from the three-axis target {full[0]:.1f} -> {full[-1]:.2f} deg")

labels = list(runs)
fig, _ = plot(
    list(runs.values()),
    TwoRunPlot(boresight_error_deg, labels, title="Boresight (body +z) to inertial +z"),
    TwoRunPlot(three_axis_error_deg, labels, title="Whole attitude to the three-axis target"),
    layout=(2, 1),
    title="Three-axis goal versus boresight goal",
    figure_kwargs={"figsize": (9, 6)},
)
lesson.figure(fig, "pointing_goals")
camera = [CameraKey(at=0.0, mode="orbit", frame="inertial", dist_m=1.6, yaw_deg=-140.0, pitch_deg=30.0)]
lesson.replay(runs["three-axis goal"], "three_axis_goal", ephem=environment.ephemeris,
              duration_s=10.0, t_end=200.0, night_vision=True, keys=camera)
lesson.replay(runs["boresight goal"], "vector_goal", ephem=environment.ephemeris,
              duration_s=10.0, t_end=200.0, night_vision=True, keys=camera)

lesson.done()
