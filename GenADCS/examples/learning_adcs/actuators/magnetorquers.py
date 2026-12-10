"""Magnetorquers: a 3U CubeSat detumbles with B-dot control over 90 minutes.

A 4 kg 3U CubeSat spinning at 0.08 rad/s (4.6 deg/s) has three magnetorquers
and a magnetometer. A B-dot controller commands a dipole that opposes the
change of the measured magnetic field; the dipole pushes against Earth's
field and slows the spin.

Run from the repository root:
    python GenADCS/examples/learning_adcs/actuators/magnetorquers.py [--save DIR] [--video]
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
    OrbitalState,
    Quaternion,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine, BDot  # noqa: E402
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NoGoal  # noqa: E402
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer  # noqa: E402
from GenADCS.backends.shared.plotting import (  # noqa: E402
    BodyAngularRatePlot,
    CommandedMagneticDipolePlot,
    plot,
)
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)
IDENTITY = (1.0, 0.0, 0.0, 0.0)  # quaternion, scalar first

# One magnetorquer per body axis, at most 0.2 A m^2 each.
magnetorquers = [
    Magnetorquer(position=(0.0, 0.0, 0.0), orientation=axis, max_dipole=0.2)
    for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
]
# A three-axis magnetometer: position, orientation, misalignment, saturation [T],
# noise covariance [T^2], bias [T].
magnetometer = Magnetometer(
    position=np.zeros(3), orientation=np.array(IDENTITY), misalignment=np.array(IDENTITY),
    saturation_value=1e-3, noise=(5e-8) ** 2 * np.eye(3), bias=np.zeros(3),
)
adcs = ADCSSubsystem(
    magnetorquers=magnetorquers,
    sensors=[magnetometer],
    N=2,  # sensors and controller run every second step (1 s)
    state_machine=ADCSStateMachine(
        initial="detumble",
        modes=[ADCSMode("detumble", goal=NoGoal(), controller=BDot(gain=5e4))],
    ),
)
geometry = SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[])
satellite = Satellite(geometry=geometry, adcs=adcs)
environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14(), ephemeris=DE421())
dynamics = DynamicsConfig(forces=[], torques=[])

initial = State(
    attitude=AttitudeState(orientation=IDENTITY, rates=(0.08, 0.0, 0.0)),
    orbit=OrbitalState.from_cartesian(  # 500 km, 45 deg inclination
        position=(6_878_137.0, 0.0, 0.0), velocity=(0.0, 5_382.9, 5_382.9), julian_date=2_461_000.5,
    ),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=5_400.0, progress=False)
result = simulate(satellite, environment, dynamics, initial, solver, backend=lesson.backend,
                  resultsformat=ResultsFormat(satellite_position=True, satellite_velocity=True, N=4, magnetic_field=True,
                                              commanded_magnetic_dipole=True))

# ---------------------------------------------------------------- numbers
run = result.satellites["sat_000"]
t = run.times_s
rate = np.linalg.norm(run.satellite_rate, axis=1)
print(f"|w|: {np.rad2deg(rate[0]):.2f} deg/s at 0 s", end="")
for minutes in (15, 30, 60, 90):
    i = np.argmin(np.abs(t - 60.0 * minutes))
    print(f", {np.rad2deg(rate[i]):.2f} at {minutes} min", end="")
print()
below = np.flatnonzero(rate < np.deg2rad(0.5))
print(f"first below 0.5 deg/s at {t[below[0]] / 60:.1f} min" if below.size else "never below 0.5 deg/s")
# Magnetorquer torque m x B, with the (inertial) field rotated into the body frame.
field_b = np.array([Quaternion(q).inertial_to_body(b)
                    for q, b in zip(run.satellite_attitude, run.magnetic_field)])
torque = np.cross(run.commanded_magnetic_dipole, field_b)
print(f"field magnitude {np.linalg.norm(field_b, axis=1).min() * 1e6:.1f} .. "
      f"{np.linalg.norm(field_b, axis=1).max() * 1e6:.1f} uT, "
      f"peak magnetorquer torque {np.linalg.norm(torque, axis=1).max():.2e} N m")
print(f"largest commanded dipole on one torquer {np.abs(run.commanded_magnetic_dipole).max():.3f} A m^2 "
      f"(limit 0.2)")

fig, _ = plot(
    result,
    BodyAngularRatePlot(title="Body angular rate"),
    CommandedMagneticDipolePlot(title="Commanded dipole"),
    layout=(2, 1),
    title="B-dot detumble with three magnetorquers",
    figure_kwargs={"figsize": (9, 6)},
)
lesson.figure(fig, "magnetorquer_rates")
# 10 s of simulated time per frame (about 46 deg of the initial spin), so the spin does not alias.
lesson.replay(result, "magnetorquer", ephem=environment.ephemeris, duration_s=18.0, t_end=1_800.0,
              overlays={"hardware_actuators_mtq": True,
                        "vector_@boresight:boresight": False}, model="icecube", supersample=1,
              fps=10.0, width=960, height=540, quality="balanced",
              keys=[CameraKey(at=0.0, mode="orbit", frame="lvlh", dist_m=1.5,
                              yaw_deg=-140.0, pitch_deg=25.0)])

lesson.done()
