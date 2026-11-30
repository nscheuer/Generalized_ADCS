"""Learning GenADCS: choosing a solver and propagator.

The same tumbling spacecraft is run three ways:

* coupled RK4: orbit and attitude in one fixed-step integrator;
* coupled DOP853: the same, with an adaptive high-order step;
* split: a Keplerian orbit and an RK4 attitude, stepped side by side.

Run from the repository root:
    python GenADCS/examples/learning_genadcs/solvers.py [Python|C|Rust]
"""
import sys
from time import perf_counter

import numpy as np

from GenADCS import (
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    OrbitalState,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
)

backend = sys.argv[1] if len(sys.argv) > 1 else "Python"  # "Python", "C" or "Rust"

geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])
satellite = Satellite(geometry=geometry)
environment = Environment(planetary_body=Earth())
dynamics = DynamicsConfig(forces=[], torques=[])  # two-body, torque-free: all three should agree
initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.01, -0.015, 0.02)),
    orbit=OrbitalState.from_cartesian(
        position=(6_878_137.0, 0.0, 0.0), velocity=(0.0, 7_612.6, 0.0), julian_date=2_461_000.5,
    ),
)
tf = 5_677.0  # one orbit
dt = 0.5

solvers = {
    "coupled RK4": CoupledSolver(CoupledRK4Propagator(dt=dt), tf=tf, progress=False),
    "coupled DOP853": CoupledSolver(
        CoupledDOP853Propagator(dt=dt, rtol=1e-10, atol=1e-12), tf=tf, progress=False,
    ),
    "split Keplerian + RK4": Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt=dt)),
        attitude=AttitudeSolver(RK4AttitudePropagator(dt=dt)),
        tf=tf,
        progress=False,
    ),
}

print(f"backend: {backend}  (Python times include Numba compilation on the first run)")
final = {}
for name, solver in solvers.items():
    start = perf_counter()
    result = simulate(satellite, environment, dynamics, initial, solver, backend=backend)
    elapsed = perf_counter() - start
    run = result.satellites["sat_000"]
    final[name] = run.satellite_attitude[-1]
    print(f"  {name:<22} {len(run.times_s):>6,} samples  {elapsed:6.2f} s")

reference = final["coupled RK4"]
for name, q in final.items():
    # q and -q are the same rotation, so compare with the sign that matches best.
    error = min(np.linalg.norm(q - reference), np.linalg.norm(q + reference))
    print(f"  {name:<22} final attitude differs from coupled RK4 by {error:.1e}")
