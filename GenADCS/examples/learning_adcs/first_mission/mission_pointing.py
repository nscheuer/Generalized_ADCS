"""Mission pointing: keep the boresight on a ground station during a pass.

After detumbling, the 4 kg 3U CubeSat uses three orthogonal reaction wheels to
point its body +z boresight at a ground station on the equator while it flies
over it. The orbit is circular and equatorial with a 7000 km radius (about
620 km altitude), and the spacecraft passes over the station 240 s into the
480 s window. Each of eight runs draws, from its own seed, small orbit-state
perturbations, an attitude error of 2 to 8 deg about a random axis, and
residual rates of up to 0.1 deg/s per axis left over from detumbling.

Run from the repository root:
    python GenADCS/examples/learning_adcs/first_mission/mission_pointing.py [--save DIR] [--video]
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
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import CoordinateGoal  # noqa: E402
from GenADCS.backends.python.helpers.math.frames.conversions import ecef_to_gcrf_matrix  # noqa: E402
from GenADCS.backends.shared.plotting import Subplot, plot  # noqa: E402
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

# The 3U CubeSat with six panels, and one reaction wheel along each body axis.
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
wheels = [ReactionWheel(position=(0.0, 0.0, 0.0), orientation=tuple(axis), rotational_inertia=3e-5,
                        max_torque=1e-3, max_momentum=0.02) for axis in np.eye(3)]
environment = Environment(planetary_body=Earth(), ephemeris=DE421())
mu = environment.planetary_body.gravitational_parameter

# Nominal pass: circular equatorial orbit, radius 7000 km.
radius, epoch, t_pass = 7_000_000.0, 2_461_000.5, 240.0
r0 = np.array([radius, 0.0, 0.0])
v0 = np.array([0.0, np.sqrt(mu / radius), 0.0])

# The ground station: on the equator, at the longitude under the spacecraft at t = 240 s.
angle = np.sqrt(mu / radius**3) * t_pass
jd_pass = epoch + t_pass / 86_400.0
under_ecef = ecef_to_gcrf_matrix(jd_pass, jd_pass).T @ (radius * np.array([np.cos(angle), np.sin(angle), 0.0]))
station_lon = round(float(np.rad2deg(np.arctan2(under_ecef[1], under_ecef[0]))), 1)
goal = CoordinateGoal(lat=0.0, lon=station_lon, alt_km=0.0)
print(f"ground station: 0.0 deg N, {station_lon:.1f} deg E")


def unit(vector):
    return vector / np.linalg.norm(vector)


def station_gcrf(jd):
    return ecef_to_gcrf_matrix(jd, jd) @ goal.target_ecef_m


# Nominal start attitude: body +z toward the station, body +x along the flight direction.
z_axis = unit(station_gcrf(epoch) - r0)
x_axis = unit(v0 - (v0 @ z_axis) * z_axis)
nominal_dcm = np.vstack([x_axis, np.cross(z_axis, x_axis), z_axis])  # rows: body axes in GCRF


def rotation(axis, angle):
    """DCM of a rotation by ``angle`` about the unit ``axis``."""
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * k @ k


def random_initial_state(rng):
    """Small orbit-state, attitude and rate errors around the nominal pass."""
    error = rotation(unit(rng.standard_normal(3)), np.deg2rad(rng.uniform(2.0, 8.0)))
    attitude = Quaternion.from_dcm(error @ nominal_dcm).components
    rates = np.deg2rad(rng.uniform(-0.1, 0.1, 3))
    orbit = OrbitalState.from_cartesian(position=r0 + rng.normal(0.0, 10.0, 3),
                                        velocity=v0 + rng.normal(0.0, 0.01, 3), julian_date=epoch)
    return State(attitude=AttitudeState(orientation=attitude, rates=rates), orbit=orbit,
                 internal=WheelMomentumState(wheel_momentum=np.zeros(len(wheels))))


controller = AttitudeController(feedback=MRPFeedbackLinearized(kp=0.004, kd=0.12),
                                 feedforward=Passthrough(), allocator=L2Allocator())
adcs = ADCSSubsystem(reaction_wheels=wheels, N=1, state_machine=ADCSStateMachine(
    initial="pass", modes=[ADCSMode("pass", goal=goal, controller=controller)]))
satellite = Satellite(geometry=geometry, adcs=adcs)
solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=480.0, progress=False)
results = []
for seed in range(8):
    rng = np.random.default_rng(seed)
    results.append(
        simulate(
            satellite,
            environment,
            DynamicsConfig(forces=[], torques=[]),
            random_initial_state(rng),
            solver,
            backend=lesson.backend,
            seed=seed,
            onboard_inputs=OnboardInputs(
                attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
            ),
            resultsformat=ResultsFormat(satellite_velocity=True, N=2, satellite_position=True),
        )
    )


# ---------------------------------------------------------------- numbers
def pointing(run):
    """Boresight error to the true station direction, and the station's elevation, in deg."""
    sat = run.satellites["sat_000"]
    jd = epoch + sat.times_s / 86_400.0
    station = np.array([station_gcrf(day) for day in jd])
    line_of_sight = station - sat.satellite_position
    line_of_sight /= np.linalg.norm(line_of_sight, axis=1)[:, None]
    boresight = np.array([Quaternion(q).body_to_inertial(np.array([0.0, 0.0, 1.0]))
                          for q in sat.satellite_attitude])
    error = np.rad2deg(np.arccos(np.clip(np.sum(boresight * line_of_sight, axis=1), -1.0, 1.0)))
    up = station / np.linalg.norm(station, axis=1)[:, None]  # local vertical on the equator
    elevation = 90.0 - np.rad2deg(np.arccos(np.clip(np.sum(-line_of_sight * up, axis=1), -1.0, 1.0)))
    return sat.times_s, error, elevation


t, _, elevation = pointing(results[0])
print(f"station elevation: {elevation.min():.1f} deg at the window edges, {elevation.max():.1f} deg at the pass")
errors = np.array([pointing(run)[1] for run in results])
peak_h = np.array([np.abs(run.satellites["sat_000"].satellite_wheel_momenta).max() for run in results])
print(f"start error: {errors[:, 0].min():.2f} to {errors[:, 0].max():.2f} deg")
for seconds in (30, 60, 120):
    i = np.argmin(np.abs(t - seconds))
    print(f"t = {seconds:3d} s: error {errors[:, i].min():.2f} to {errors[:, i].max():.2f} deg")
spread = errors.max(axis=0) - errors.min(axis=0)
print(f"runs agree within 0.01 deg from {t[np.flatnonzero(spread >= 0.01)[-1] + 1]:.0f} s")
late = errors[:, t >= 120.0]
peak = np.argmax(errors[0] * (t >= 120.0))
dip = np.argmin(np.where(t >= 120.0, errors[0], np.inf))
print(f"after 120 s: max {late.max():.3f} deg (at {t[peak]:.0f} s), min {late.min():.3f} deg "
      f"(at {t[dip]:.0f} s), final {errors[:, -1].max():.3f} deg")
second = np.argmax(errors[0] * (t > t[dip]))
print(f"after the dip: max {errors[0, second]:.3f} deg (at {t[second]:.0f} s)")
print(f"largest wheel momentum: {peak_h.max() * 1e3:.2f} mN m s (limit 20)")


class PointingErrorPlot(Subplot):
    """Boresight-to-station angle of each run, on a log scale."""

    def __init__(self, **kwargs):
        super().__init__("satellite_attitude", ylabel="Error [deg]", **kwargs)

    def draw(self, ax, runs, mode):
        for run in runs:
            times, error, _ = pointing(run)
            ax.plot(times, error, alpha=0.8)
        ax.set(title=self.title, xlabel="Time [s]", ylabel=self.ylabel, yscale="log")
        ax.grid(True, alpha=0.3)


class WheelMomentumPlot(Subplot):
    """Wheel momentum of each run (one line style per wheel)."""

    def __init__(self, **kwargs):
        super().__init__("satellite_wheel_momenta", ylabel="Momentum [mN m s]", **kwargs)

    def draw(self, ax, runs, mode):
        for run in runs:
            sat = run.satellites[self.satellite]
            for wheel, color in enumerate(("C0", "C1", "C2")):
                ax.plot(sat.times_s, 1e3 * sat.satellite_wheel_momenta[:, wheel], color=color, alpha=0.5,
                        label=f"{'xyz'[wheel]} wheel" if run is runs[0] else None)
        ax.set(title=self.title, xlabel="Time [s]", ylabel=self.ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()


fig, _ = plot(
    results,
    PointingErrorPlot(title="Boresight (body +z) to ground station"),
    WheelMomentumPlot(title="Reaction wheel momentum"),
    layout=(2, 1),
    mode="spaghetti",
    title="Ground-station pass, eight runs",
    figure_kwargs={"figsize": (9, 7)},
)
lesson.figure(fig, "ground_pass_mc")
lesson.replay(results[0], "ground_pass", ephem=environment.ephemeris, duration_s=12.0, night_vision=True,
              keys=[CameraKey(at=0.0, mode="orbit", frame="lvlh", dist_m=2.0, yaw_deg=-140.0, pitch_deg=30.0)])

lesson.done()
