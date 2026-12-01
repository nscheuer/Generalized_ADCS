"""Euler's equations: a 3U CubeSat spinning freely about a principal axis.

A uniform 4 kg, 10 x 10 x 30 cm spacecraft with no actuators and no torques
spins at 5 deg/s, first about a largest principal axis (x), then about the
smallest one (z). Both spins are steady: torque-free rotation about any
principal axis keeps the rate vector fixed in the body.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_dynamics/euler_equations.py [--save DIR] [--video]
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
from GenADCS.backends.shared.plotting import BodyAngularRatePlot, SatelliteAttitudeQuaternionPlot, plot  # noqa: E402

lesson = Lesson(__doc__)

# A uniform 4 kg, 10 x 10 x 30 cm 3U CubeSat: x and y share the largest moment.
geometry = SatelliteGeometry(mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[])
satellite = Satellite(geometry=geometry)
environment = Environment(planetary_body=Earth(), ephemeris=DE421())
dynamics = DynamicsConfig(forces=[], torques=[])  # torque-free


def spin(rate_deg_s):
    """Simulate one full turn (72 s at 5 deg/s) from the identity attitude."""
    initial = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=np.deg2rad(rate_deg_s)),
        orbit=OrbitalState.from_cartesian(
            position=(7_000_000.0, 0.0, 0.0), velocity=(0.0, 7_546.0, 0.0), julian_date=2_461_000.5,
        ),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.1), tf=72.0, progress=False)
    return simulate(satellite, environment, dynamics, initial, solver, backend=lesson.backend,
                    resultsformat=ResultsFormat(satellite_position=True, satellite_velocity=True, N=5))


for name, rate in (("largest_principal_axis", (5.0, 0.0, 0.0)),
                   ("smallest_principal_axis", (0.0, 0.0, 5.0))):
    result = spin(rate)
    run = result.satellites["sat_000"]
    drift = np.rad2deg(np.max(np.abs(run.satellite_rate - run.satellite_rate[0])))
    print(f"{name}: final q = {np.round(run.satellite_attitude[-1], 4)}, "
          f"largest change in body rate = {drift:.1e} deg/s")

    fig, _ = plot(
        result,
        SatelliteAttitudeQuaternionPlot(title="Attitude quaternion"),
        BodyAngularRatePlot(title="Body angular rate"),
        title=f"Spin about the {name.split('_')[0]} principal axis",
        figure_kwargs={"figsize": (9, 6)},
    )
    lesson.figure(fig, name)
    lesson.replay(result, name, ephem=environment.ephemeris, duration_s=8.0)

lesson.done()
