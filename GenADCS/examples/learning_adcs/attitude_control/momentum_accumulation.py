"""Momentum accumulation: three reaction wheels hold nadir while disturbances fill them.

A 4 kg 3U CubeSat with three orthogonal reaction wheels points body +z at
nadir for two orbits at 500 km. Drag, solar radiation pressure, gravity
gradient and a residual magnetic dipole all act. The center of mass sits 2 cm
off the geometric center along the long axis, so drag and SRP have a lever
arm. The wheels absorb every disturbance torque, and nothing unloads them.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_control/momentum_accumulation.py [--save DIR] [--video]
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
    L2Allocator,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NadirGoal  # noqa: E402
from GenADCS.backends.shared.plotting import (  # noqa: E402
    AbsolutePointingErrorPlot,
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
controller = AttitudeController(feedback=MRPFeedbackLinearized(kp=0.004, kd=0.12),
                                feedforward=Passthrough(), allocator=L2Allocator())
adcs = ADCSSubsystem(reaction_wheels=wheels, N=1, state_machine=ADCSStateMachine(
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
    internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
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
print(f"orbital period {period:.0f} s; run {t[-1]:.0f} s")
for orbits in (1, 2):
    i = np.argmin(np.abs(t - orbits * period))
    print(f"after {orbits} orbit(s): wheel momentum {np.round(h[i] * 1e3, 3)} mN m s, "
          f"magnitude {np.linalg.norm(h[i]) * 1e3:.3f} mN m s")
print(f"largest magnitude {np.linalg.norm(h, axis=1).max() * 1e3:.3f} mN m s (each wheel holds 20)")
for field in ("aerodynamic_torque", "solar_radiation_torque", "gravity_gradient_torque", "magnetic_torque"):
    torque = np.asarray(getattr(run, field))
    print(f"{field}: peak {np.linalg.norm(torque, axis=1).max() * 1e9:.1f} nN m, "
          f"mean over the run {np.round(torque.mean(axis=0) * 1e9, 2)} nN m")
# What builds up is the inertial integral of the torque, H_I(t) - H_I(0) = int R_IB tau_B dt.
# A constant body-frame torque on a nadir-pointing body turns with it, so most of it cancels.
total = sum(np.asarray(getattr(run, f)) for f in ("aerodynamic_torque", "solar_radiation_torque",
                                                  "gravity_gradient_torque", "magnetic_torque"))
total_inertial = np.array([Quaternion(q).body_to_inertial(tau) for q, tau in zip(run.satellite_attitude, total)])
print(f"total disturbance torque: body-frame mean {np.round(total.mean(axis=0) * 1e9, 1)} nN m, "
      f"inertial mean {np.round(total_inertial.mean(axis=0) * 1e9, 1)} nN m")
gained = np.concatenate([np.zeros((1, 3)), np.cumsum(0.5 * (total_inertial[1:] + total_inertial[:-1])
                                                     * np.diff(t)[:, None], axis=0)])
for orbits in (1, 2):
    i = np.argmin(np.abs(t - orbits * period))
    print(f"inertial momentum added after {orbits} orbit(s): {np.linalg.norm(gained[i]) * 1e3:.3f} mN m s")
_, error = AbsolutePointingErrorPlot(option="vector")._series(result)
print(f"boresight error after the first orbit: {error[t > period].min():.2f} to {error[t > period].max():.2f} deg")

fig, _ = plot(
    result,
    WheelMomentumMagnitudePlot(title="Reaction wheel momentum"),
    AbsolutePointingErrorPlot(option="vector", title="Nadir pointing error (boresight)", labels=("boresight",)),
    layout=(2, 1),
    title="Wheel momentum builds up while holding nadir",
    figure_kwargs={"figsize": (9, 6)},
)
lesson.figure(fig, "wheel_momentum_accumulation")
lesson.replay(result, "wheel_momentum_accumulation", ephem=environment.ephemeris, duration_s=12.0,
              night_vision=True,
              keys=[CameraKey(at=0.0, mode="orbit", frame="inertial", dist_m=1.6, yaw_deg=-140.0, pitch_deg=30.0)])

lesson.done()
