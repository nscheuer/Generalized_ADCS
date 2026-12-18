"""Momentum dumping: magnetorquers unload three reaction wheels while they hold nadir.

The 3U CubeSat, orbit, disturbances and nadir controller from the momentum
accumulation lesson, with three magnetorquers (0.2 A m^2 each) and a
magnetometer added. The wheels start with stored momentum. Hogan-Schaub
momentum management commands a magnetic dipole that makes an outside torque
against the stored momentum, and the wheels hand it off as they hold nadir.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_control/momentum_dumping.py [--save DIR] [--video]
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
    NRLMSISE00,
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
from GenADCS.backends.python.dynamics import (  # noqa: E402
    ProjectedAreaDragTorqueModel,
    ProjectedAreaSRPTorqueModel,
    StaticGravityGradientModel,
    StaticResidualDipoleModel,
)
from GenADCS.backends.python.hardware import (  # noqa: E402
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    HoganSchaubManagement,
    L2Allocator,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NadirGoal  # noqa: E402
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer  # noqa: E402
from GenADCS.backends.shared.plotting import (  # noqa: E402
    AbsolutePointingErrorPlot,
    CommandedMagneticDipolePlot,
    CommandedWheelTorquePlot,
    Subplot,
    plot,
)
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

# Six outward-facing panels of a 10 x 10 x 30 cm box, long axis along body z,
# with drag and SRP properties. The center of mass is 2 cm toward the +z end.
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
                                 dimensions=tuple(np.delete(size, axis)),
                                 cd=2.2, eta_s=0.3, eta_d=0.3, eta_a=0.4))
geometry = SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=panels,
                             center_of_mass=(0.0, 0.0, 0.02))

# Every disturbance torque from the previous unit.
disturbances = [
    ProjectedAreaDragTorqueModel(geometry),
    ProjectedAreaSRPTorqueModel(geometry),
    StaticGravityGradientModel(geometry),
    StaticResidualDipoleModel((0.01, 0.005, -0.007)),  # A m^2
]

# Three orthogonal wheels: rotor inertia 3e-5 kg m^2, 1 mN m, 20 mN m s (about 6400 rpm when full).
wheels = [ReactionWheel(position=(0.0, 0.0, 0.0), orientation=tuple(axis), rotational_inertia=3e-5,
                        max_torque=1e-3, max_momentum=0.02) for axis in np.eye(3)]
# Three magnetorquers (0.2 A m^2 each) and a nearly ideal magnetometer for momentum dumping.
magnetorquers = [Magnetorquer(position=(0.0, 0.0, 0.0), orientation=tuple(axis), max_dipole=0.2)
                 for axis in np.eye(3)]
magnetometer = Magnetometer(position=np.zeros(3), orientation=np.array([1.0, 0.0, 0.0, 0.0]),
                            misalignment=np.array([1.0, 0.0, 0.0, 0.0]), saturation_value=1.0,
                            noise=1e-18 * np.eye(3), bias=np.zeros(3))

# Same nadir controller, plus Hogan-Schaub momentum management:
# m = k_m (h_err x B) / |B|^2 with h_err the wheel momentum minus its target.
# ``gain`` moves momentum between wheels through their null space; three
# orthogonal wheels have no null space, so only ``mtq_gain`` matters here.
controller = AttitudeController(
    feedback=MRPFeedbackLinearized(kp=0.004, kd=0.12),
    feedforward=Passthrough(),
    allocator=L2Allocator(),
    desaturation=HoganSchaubManagement(gain=0.01, target_momentum=0.0, mtq_gain=0.002),
)
adcs = ADCSSubsystem(reaction_wheels=wheels, magnetorquers=magnetorquers, sensors=[magnetometer],
                     N=1, state_machine=ADCSStateMachine(
    initial="nadir", modes=[ADCSMode("nadir", goal=NadirGoal(), controller=controller)]))
satellite = Satellite(geometry=geometry, adcs=adcs)
environment = Environment(planetary_body=Earth(), atmosphere=NRLMSISE00(), ephemeris=DE421(),
                          magnetic_field=IGRF14())

# Circular 500 km orbit inclined 51.6 deg; start pointing at nadir, turning once per orbit.
mu = environment.planetary_body.gravitational_parameter
radius = 6_378_137.0 + 500_000.0
n = np.sqrt(mu / radius**3)
inc = np.deg2rad(51.6)
position = radius * np.array([1.0, 0.0, 0.0])
velocity = np.sqrt(mu / radius) * np.array([0.0, np.cos(inc), np.sin(inc)])
nadir, along = -position / radius, velocity / np.linalg.norm(velocity)
inertial_to_body = np.vstack([along, np.cross(nadir, along), nadir])  # rows: body x, y, z
initial = State(
    attitude=AttitudeState(orientation=Quaternion.from_dcm(inertial_to_body).components, rates=(0.0, -n, 0.0)),
    orbit=OrbitalState.from_cartesian(position=tuple(position), velocity=tuple(velocity), julian_date=2_461_000.5),
    internal=WheelMomentumState(wheel_momentum=np.array([0.004, -0.003, 0.002])),  # N m s, stored at the start
)
period = 2.0 * np.pi / n
solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=round(2.0 * period), progress=False)
result = simulate(
    satellite,
    environment,
    DynamicsConfig(forces=[], torques=disturbances),
    initial,
    solver,
    backend=lesson.backend,
    onboard_inputs=OnboardInputs(
        attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
    ),
    resultsformat=ResultsFormat(
        satellite_position=True,
        satellite_velocity=True,
        N=10,
        goal_attitude=True,
        aerodynamic_torque=True,
        solar_radiation_torque=True,
        gravity_gradient_torque=True,
        magnetic_torque=True,
        commanded_wheel_torque=True,
        commanded_magnetic_dipole=True,
    ),
)


class WheelMomentumMagnitudePlot(Subplot):
    """The three wheel momenta and, in black, the magnitude of their sum."""

    def __init__(self, **kwargs):
        super().__init__("satellite_wheel_momenta", ylabel="Momentum [mN m s]", **kwargs)

    def draw(self, ax, runs, mode):
        sat = runs[0].satellites[self.satellite]
        h = np.asarray(sat.satellite_wheel_momenta) * 1e3
        for k, axis in enumerate("xyz"):
            ax.plot(sat.times_s, h[:, k], label=f"wheel {axis}")
        ax.plot(sat.times_s, np.linalg.norm(h, axis=1), "k", label="magnitude")
        ax.set(title=self.title, xlabel="Time [s]", ylabel=self.ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()


# ---------------------------------------------------------------- numbers
run = result.satellites["sat_000"]
t = run.times_s
h = np.asarray(run.satellite_wheel_momenta)
magnitude = np.linalg.norm(h, axis=1)
print(f"orbital period {period:.0f} s; run {t[-1]:.0f} s")
print(f"wheel momentum magnitude {magnitude[0] * 1e3:.3f} mN m s at the start")
for when in (1000.0, period, 2.0 * period):
    i = np.argmin(np.abs(t - when))
    print(f"t = {t[i]:.0f} s: wheel momentum {np.round(h[i] * 1e3, 3)} mN m s, magnitude {magnitude[i] * 1e3:.3f} mN m s")
half = np.argmax(magnitude < 0.5 * magnitude[0])
print(f"magnitude below half its start after {t[half]:.0f} s")
dipole = np.abs(np.asarray(run.commanded_magnetic_dipole))
wheel_torque = np.abs(np.asarray(run.commanded_wheel_torque))
print(f"peak commanded dipole {dipole.max():.3f} A m^2 (limit 0.2); at the limit "
      f"{np.mean(dipole.max(axis=1) > 0.199) * 100:.0f}% of samples")
print(f"peak commanded wheel torque {wheel_torque.max() * 1e6:.2f} uN m (limit 1000)")
_, error = AbsolutePointingErrorPlot(option="vector")._series(result)
print(f"boresight error after 500 s: {error[t > 500.0].min():.2f} to {error[t > 500.0].max():.2f} deg")

fig, _ = plot(
    result,
    WheelMomentumMagnitudePlot(title="Reaction wheel momentum"),
    AbsolutePointingErrorPlot(option="vector", title="Nadir pointing error (boresight)", labels=("boresight",)),
    layout=(2, 1),
    title="Magnetorquers unload the wheels while they hold nadir",
    figure_kwargs={"figsize": (9, 6)},
)
lesson.figure(fig, "wheel_momentum_dumping")
fig, _ = plot(
    result,
    CommandedMagneticDipolePlot(title="Magnetorquer commands", labels=("x", "y", "z")),
    CommandedWheelTorquePlot(title="Reaction wheel commands", labels=("wheel x", "wheel y", "wheel z")),
    layout=(2, 1),
    title="Actuator commands during momentum dumping",
    figure_kwargs={"figsize": (9, 6)},
)
lesson.figure(fig, "wheel_momentum_dumping_commands")
lesson.replay(result, "wheel_momentum_dumping", ephem=environment.ephemeris, duration_s=12.0,
              night_vision=True,
              keys=[CameraKey(at=0.0, mode="orbit", frame="inertial", dist_m=1.6, yaw_deg=-140.0, pitch_deg=30.0)])

lesson.done()
