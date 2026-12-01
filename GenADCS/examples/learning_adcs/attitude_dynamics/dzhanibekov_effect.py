"""Dzhanibekov effect: torque-free spin near the intermediate principal axis.

A 4 kg 3U CubeSat spins at about 5 deg/s, almost exactly along the body
(1, -1, 0) direction, with a small 0.1 deg/s nudge about z. No torques act.

* With a full inertia matrix (equal x/y products of inertia), (1, -1, 0) is
  the intermediate principal axis: the small nudge grows and the spacecraft
  flips over and back again, again and again.
* With only the diagonal terms, x and y share the largest moment, so
  (1, -1, 0) is a major principal axis and the spin stays steady.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_dynamics/dzhanibekov_effect.py [--save DIR] [--video]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lesson import Lesson  # noqa: E402

from GenADCS import (  # noqa: E402
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.shared.plotting import BodyAngularRatePlot, plot  # noqa: E402
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

# Two inertia matrices for the same 3U CubeSat [kg m^2].
INERTIAS = {
    "full_inertia": np.array([
        [0.0333, 0.0060, 0.0],
        [0.0060, 0.0333, 0.0],
        [0.0,    0.0,    0.00667],
    ]),
    "diagonal_inertia": np.diag((0.0333, 0.0333, 0.00667)),
}
# Spin almost along the body (1, -1, 0) direction, with a small z nudge.
RATES = np.deg2rad((3.5, -3.5, 0.1))

environment = Environment(planetary_body=Earth(), ephemeris=DE421())
dynamics = DynamicsConfig(forces=[], torques=[])  # torque-free


def spin(inertia):
    """Simulate 300 s of torque-free rotation from the identity attitude."""
    satellite = Satellite(geometry=SatelliteGeometry(mass=4.0, inertia=inertia, panels=[]))
    initial = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=RATES),
        orbit=OrbitalState.from_cartesian(
            position=(7_000_000.0, 0.0, 0.0), velocity=(0.0, 7_546.0, 0.0), julian_date=2_461_000.5,
        ),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.05), tf=300.0, progress=False)
    return simulate(satellite, environment, dynamics, initial, solver, backend=lesson.backend,
                    resultsformat=ResultsFormat(satellite_position=True, satellite_velocity=True, N=10))


for name, inertia in INERTIAS.items():
    moments, axes = np.linalg.eigh(inertia)
    print(f"{name}: principal moments {np.round(moments, 5)} kg m^2")
    result = spin(inertia)
    run = result.satellites["sat_000"]
    w = np.rad2deg(run.satellite_rate)
    # A flip shows up as a burst of spin about z: find the peaks of wz.
    flips = [k for k in range(1, len(w) - 1)
             if w[k, 2] > 1.0 and w[k, 2] > w[k - 1, 2] and w[k, 2] >= w[k + 1, 2]]
    print(f"  wx range {w[:, 0].min():+.2f} .. {w[:, 0].max():+.2f} deg/s, "
          f"wz range {w[:, 2].min():+.2f} .. {w[:, 2].max():+.2f} deg/s, "
          f"flips (wz peaks) at {[round(float(run.times_s[k])) for k in flips]} s")
    H = run.satellite_rate @ inertia  # inertia is symmetric
    print(f"  |H| drift {np.ptp(np.linalg.norm(H, axis=1)):.1e} kg m^2/s")

    fig, _ = plot(
        result,
        BodyAngularRatePlot(title="Body angular rate"),
        title=f"Torque-free spin, {name.replace('_', ' ')}",
        figure_kwargs={"figsize": (9, 4)},
    )
    lesson.figure(fig, f"{name}_rates")
    lesson.replay(result, name, ephem=environment.ephemeris, duration_s=12.0,
                  keys=[CameraKey(at=0.0, mode="orbit", frame="inertial", dist_m=1.5,
                                  yaw_deg=-140.0, pitch_deg=18.0)])

lesson.done()
