"""Magnetorquer-only control: three magnetorquers point a 3U CubeSat over three orbits.

The 4 kg 3U CubeSat has no reaction wheels: three small magnetorquers
(5 mA m^2 each) and a magnetometer are its only control hardware. It starts
at rest, turned 90 deg from a fixed inertial target, in a 45 deg inclined
orbit at about 690 km altitude. The Lovera-Astolfi controller asks for a PD
torque and keeps only the part perpendicular to the measured magnetic field,
which is all a magnetorquer can make. No disturbance torques act.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_control/magnetorquer_only_control.py [--save DIR] [--video]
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
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    State,
    simulate,
)
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine, Lovera  # noqa: E402
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal  # noqa: E402
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer  # noqa: E402
from GenADCS.backends.shared.plotting import (  # noqa: E402
    AbsolutePointingErrorPlot,
    CommandedMagneticDipolePlot,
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

# Three magnetorquers along the body axes, 5 mA m^2 each, and a nearly ideal magnetometer.
magnetorquers = [Magnetorquer(position=(0.0, 0.0, 0.0), orientation=tuple(axis), max_dipole=0.005)
                 for axis in np.eye(3)]
magnetometer = Magnetometer(position=np.zeros(3), orientation=np.array([1.0, 0.0, 0.0, 0.0]),
                            misalignment=np.array([1.0, 0.0, 0.0, 0.0]), saturation_value=1.0,
                            noise=1e-18 * np.eye(3), bias=np.zeros(3))

# Lovera-Astolfi: tau = -(eps^2 kp e_q + eps kd w_e), then m = (B x tau) / |B|^2.
# Gains are 3 x 3 matrices: the C backend currently needs 3 x 3 gain matrices, not scalars.
controller = Lovera(kp=2e-7 * np.eye(3), kd=5e-4 * np.eye(3), epsilon=1.0)
target = (1.0, 0.0, 0.0, 0.0)  # body axes along the inertial axes; boresight (body +z) along inertial +z
adcs = ADCSSubsystem(
    magnetorquers=magnetorquers,
    sensors=[magnetometer],
    N=1,
    state_machine=ADCSStateMachine(
        initial="point",
        modes=[ADCSMode("point", goal=QuaternionGoal(target), controller=controller)],
    ),
)
satellite = Satellite(geometry=geometry, adcs=adcs)
environment = Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14())

# Circular orbit, radius 7071 km, inclined 45 deg. Start at rest, turned 90 deg about body y.
mu = environment.planetary_body.gravitational_parameter
position = np.array([5_000_000.0, 0.0, 5_000_000.0])
speed = np.sqrt(mu / np.linalg.norm(position))
initial = State(
    attitude=AttitudeState(orientation=(np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0), rates=(0.0, 0.0, 0.0)),
    orbit=OrbitalState.from_cartesian(position=tuple(position), velocity=(0.0, speed, 0.0),
                                      julian_date=2_461_000.5),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=2.0), tf=18_000.0, progress=False)
result = simulate(
    satellite,
    environment,
    DynamicsConfig(forces=[], torques=[]),
    initial,
    solver,
    backend=lesson.backend,
    onboard_inputs=OnboardInputs(attitude="ideal", angular_rate="ideal"),
    resultsformat=ResultsFormat(
        satellite_position=True,
        satellite_velocity=True,
        N=5,
        goal_attitude=True,
        commanded_magnetic_dipole=True,
    ),
)

# ---------------------------------------------------------------- numbers
run = result.satellites["sat_000"]
t = run.times_s
period = 2.0 * np.pi * np.sqrt(np.linalg.norm(position) ** 3 / mu)
boresight = np.array([Quaternion(q).body_to_inertial(np.array([0.0, 0.0, 1.0])) for q in run.satellite_attitude])
error = np.rad2deg(np.arccos(np.clip(boresight[:, 2], -1.0, 1.0)))
full = np.rad2deg(2.0 * np.arccos(np.clip(np.abs(run.satellite_attitude[:, 0]), 0.0, 1.0)))
dipole = np.abs(np.asarray(run.commanded_magnetic_dipole))
print(f"orbital period {period:.0f} s; run {t[-1]:.0f} s = {t[-1] / period:.2f} orbits")
for orbits in (1, 2, 3):
    i = np.argmin(np.abs(t - orbits * period))
    print(f"after {orbits} orbit(s), t = {t[i]:.0f} s: boresight error {error[i]:.1f} deg, whole attitude {full[i]:.1f} deg")
print(f"final boresight error {error[-1]:.2f} deg, whole attitude {full[-1]:.2f} deg")
print(f"peak commanded dipole {dipole.max() * 1e3:.2f} mA m^2 (limit 5); after 1000 s {dipole[t > 1000.0].max() * 1e3:.2f} mA m^2")

fig, _ = plot(
    result,
    AbsolutePointingErrorPlot(option="vector", title="Boresight (body +z) error", labels=("boresight",)),
    AbsolutePointingErrorPlot(option="magnitude", title="Whole-attitude error"),
    CommandedMagneticDipolePlot(title="Commanded magnetic dipole", labels=("x", "y", "z")),
    layout=(3, 1),
    title="Pointing with magnetorquers alone",
    figure_kwargs={"figsize": (9, 8)},
)
lesson.figure(fig, "magnetorquer_lovera")
lesson.replay(result, "magnetorquer_lovera", ephem=environment.ephemeris, duration_s=12.0, night_vision=True,
              keys=[CameraKey(at=0.0, mode="orbit", frame="inertial", dist_m=1.6, yaw_deg=0.0, pitch_deg=45.0)])

lesson.done()
