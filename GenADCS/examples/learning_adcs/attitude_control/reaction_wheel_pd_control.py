"""Reaction-wheel PD control: four wheels turn a 3U CubeSat through 120 degrees.

A 4 kg 3U CubeSat carries four reaction wheels in a pyramid. It starts at rest,
120 deg from a fixed inertial target attitude. A feedback-linearized
proportional-derivative (PD) law on the modified Rodrigues parameter (MRP)
error asks for a body torque, and the L2 (pseudoinverse) allocator splits it
across the four wheels. No disturbance torques act.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_control/reaction_wheel_pd_control.py [--save DIR] [--video]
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
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal  # noqa: E402
from GenADCS.backends.shared.plotting import (  # noqa: E402
    AbsolutePointingErrorPlot,
    CommandedWheelTorquePlot,
    WheelMomentumPlot,
    plot,
)
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

# Six outward-facing panels of a 10 x 10 x 30 cm box, long axis along body z.
# Panel orientation is (roll, pitch, yaw) applied to a +z normal.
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

# Four wheels in a pyramid around body z: rotor inertia 3e-5 kg m^2,
# max torque 1 mN m, max momentum 20 mN m s (about 6400 rpm when full).
pyramid = np.array([[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1]], dtype=float)
pyramid /= np.linalg.norm(pyramid, axis=1)[:, None]
wheels = [ReactionWheel(position=(0.0, 0.0, 0.0), orientation=tuple(axis), rotational_inertia=3e-5,
                        max_torque=1e-3, max_momentum=0.02) for axis in pyramid]

# Feedback-linearized PD on the MRP error, pseudoinverse allocation to the wheels.
controller = AttitudeController(
    feedback=MRPFeedbackLinearized(kp=0.004, kd=0.12),
    feedforward=Passthrough(),
    allocator=L2Allocator(),
)
target = (1.0, 0.0, 0.0, 0.0)  # inertial-to-body quaternion, scalar first
adcs = ADCSSubsystem(
    reaction_wheels=wheels,
    N=1,
    state_machine=ADCSStateMachine(
        initial="point",
        modes=[ADCSMode("point", goal=QuaternionGoal(target), controller=controller)],
    ),
)
satellite = Satellite(geometry=geometry, adcs=adcs)
environment = Environment(planetary_body=Earth(), ephemeris=DE421())
dynamics = DynamicsConfig(forces=[], torques=[])  # no disturbances

# Start at rest, turned 120 deg about body y from the target, wheels at rest.
start = (np.cos(np.pi / 3), 0.0, np.sin(np.pi / 3), 0.0)
mu = environment.planetary_body.gravitational_parameter
initial = State(
    attitude=AttitudeState(orientation=start, rates=(0.0, 0.0, 0.0)),
    orbit=OrbitalState.from_cartesian(
        position=(7_000_000.0, 0.0, 0.0), velocity=(0.0, np.sqrt(mu / 7_000_000.0), 0.0),
        julian_date=2_461_000.5,
    ),
    internal=WheelMomentumState(wheel_momentum=np.zeros(len(wheels))),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=240.0, progress=False)
result = simulate(
    satellite,
    environment,
    dynamics,
    initial,
    solver,
    backend=lesson.backend,
    onboard_inputs=OnboardInputs(attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"),
    resultsformat=ResultsFormat(
        satellite_position=True,
        satellite_velocity=True,
        N=2,
        goal_attitude=True,
        commanded_wheel_torque=True,
    ),
)

# ---------------------------------------------------------------- numbers
run = result.satellites["sat_000"]
t = run.times_s
error = np.rad2deg(2.0 * np.arccos(np.clip(np.abs(run.satellite_attitude @ np.array(target)), 0.0, 1.0)))
h = np.asarray(run.satellite_wheel_momenta)
u = np.asarray(run.commanded_wheel_torque)
rate = np.rad2deg(np.linalg.norm(run.satellite_rate, axis=1))
print(f"attitude error {error[0]:.1f} deg at t = 0")
for limit in (10.0, 1.0, 0.1):
    print(f"error below {limit:g} deg after {t[np.argmax(error < limit)]:.0f} s")
print(f"final error {error[-1]:.4f} deg at t = {t[-1]:.0f} s")
print(f"peak body rate {rate.max():.2f} deg/s at {t[rate.argmax()]:.0f} s")
print(f"peak wheel momentum {np.abs(h).max() * 1e3:.2f} mN m s (limit 20), "
      f"peak wheel torque {np.abs(u).max() * 1e3:.3f} mN m (limit 1)")

fig, _ = plot(
    result,
    AbsolutePointingErrorPlot(option="magnitude", title="Attitude error"),
    WheelMomentumPlot(title="Wheel momentum", labels=("wheel 1", "wheel 2", "wheel 3", "wheel 4")),
    CommandedWheelTorquePlot(title="Commanded wheel torque", labels=("wheel 1", "wheel 2", "wheel 3", "wheel 4")),
    layout=(3, 1),
    title="A 120° turn with four reaction wheels",
    figure_kwargs={"figsize": (9, 8)},
)
lesson.figure(fig, "reaction_wheel_pd")
lesson.replay(result, "reaction_wheel_pd", ephem=environment.ephemeris, duration_s=10.0, night_vision=True,
              keys=[CameraKey(at=0.0, mode="orbit", frame="inertial", dist_m=1.6,
                              yaw_deg=-140.0, pitch_deg=30.0)])

lesson.done()
