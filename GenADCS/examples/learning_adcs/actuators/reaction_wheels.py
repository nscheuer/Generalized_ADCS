"""Reaction wheel: one wheel turns a 3U CubeSat 90 degrees about its long axis.

A 4 kg 3U CubeSat has a single small reaction wheel along its long (z) axis.
An attitude controller commands a 90 deg turn about z. The wheel speeds up,
turning the body the other way, then brakes to stop the body at the target.
No disturbance torques act, so the total angular momentum stays zero.

Run from the repository root:
    python GenADCS/examples/learning_adcs/actuators/reaction_wheels.py [--save DIR] [--video]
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
    BodyAngularRatePlot,
    CommandedWheelTorquePlot,
    WheelSpeedPlot,
    plot,
)
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

# One wheel on the body z axis: position, spin axis, rotor inertia [kg m^2],
# max torque [N m], max momentum [N m s].
wheel = ReactionWheel(position=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 1.0),
                      rotational_inertia=5e-6, max_torque=3e-5, max_momentum=3e-3)

# The goal: turned 90 degrees about z, at rest.
target = (np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4))
controller = AttitudeController(
    feedback=MRPFeedbackLinearized(kp=0.01, kd=0.2),
    feedforward=Passthrough(),
    allocator=L2Allocator(),
)
adcs = ADCSSubsystem(
    reaction_wheels=[wheel],
    N=1,
    state_machine=ADCSStateMachine(
        initial="slew",
        modes=[ADCSMode("slew", goal=QuaternionGoal(target), controller=controller)],
    ),
)
geometry = SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[])
satellite = Satellite(geometry=geometry, adcs=adcs)
environment = Environment(planetary_body=Earth(), ephemeris=DE421())
dynamics = DynamicsConfig(forces=[], torques=[])  # no disturbances

initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
    orbit=OrbitalState.from_cartesian(
        position=(7_000_000.0, 0.0, 0.0), velocity=(0.0, 7_546.0, 0.0), julian_date=2_461_000.5,
    ),
    internal=WheelMomentumState(wheel_momentum=np.zeros(1)),  # wheel starts at rest
)
solver = CoupledSolver(CoupledRK4Propagator(dt=0.1), tf=150.0, progress=False)
result = simulate(
    satellite,
    environment,
    dynamics,
    initial,
    solver,
    backend=lesson.backend,
    onboard_inputs=OnboardInputs(attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"),
    resultsformat=ResultsFormat(
        satellite_position=True, satellite_velocity=True, N=5, commanded_wheel_torque=True
    ),
)

# ---------------------------------------------------------------- numbers
run = result.satellites["sat_000"]
t = run.times_s
h = run.satellite_wheel_momenta[:, 0]
wz = run.satellite_rate[:, 2]
rpm = h / wheel.rotational_inertia * 60.0 / (2.0 * np.pi)
k = np.argmax(np.abs(rpm))
j = np.argmax(np.abs(wz))
print(f"peak wheel speed {rpm[k]:+.0f} rpm at {t[k]:.0f} s; "
      f"peak body rate {np.rad2deg(wz[j]):+.2f} deg/s at {t[j]:.0f} s")
error = np.rad2deg(2.0 * np.arccos(np.clip(np.abs(run.satellite_attitude @ np.array(target)), 0.0, 1.0)))
for when in (30.0, 60.0, 150.0):
    i = np.argmin(np.abs(t - when))
    print(f"t = {t[i]:5.0f} s: error {error[i]:6.2f} deg, wheel {rpm[i]:+7.1f} rpm, "
          f"body rate {np.rad2deg(wz[i]):+.3f} deg/s")
H = geometry.inertia[2, 2] * wz + h
print(f"total angular momentum about z: largest |H| = {np.abs(H).max():.1e} N m s "
      f"(wheel peak |h| = {np.abs(h).max():.1e} N m s)")

fig, _ = plot(
    result,
    WheelSpeedPlot(title="Wheel speed"),
    BodyAngularRatePlot(title="Body angular rate"),
    CommandedWheelTorquePlot(title="Commanded wheel torque"),
    layout=(3, 1),
    title="A 90° turn with one reaction wheel",
    figure_kwargs={"figsize": (9, 8)},
)
lesson.figure(fig, "reaction_wheel_rates")
lesson.replay(result, "reaction_wheel", ephem=environment.ephemeris, duration_s=10.0,
              t_end=90.0,
              overlays={"hardware_actuators_rw": True,
                        "vector_@boresight:boresight": False}, model="icecube", supersample=1,
              fps=10.0, width=960, height=540, quality="balanced",
              keys=[CameraKey(at=0.0, mode="orbit", frame="inertial", dist_m=1.5,
                              yaw_deg=-140.0, pitch_deg=35.0)])

lesson.done()
