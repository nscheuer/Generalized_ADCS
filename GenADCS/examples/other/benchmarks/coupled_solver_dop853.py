"""Benchmark 4,000,000 coupled dt intervals with DOP853 on Python by default.

Run from the repository root with ``python GenADCS/examples/other/benchmarks/coupled_solver_dop853.py``.
DOP853 may take additional adaptive substeps inside each dt interval.
"""

# Select the backend for this example: "rust", "cpp", or "python".
backend = "rust"

if backend not in ("rust", "cpp", "python"):
    raise ValueError("backend must be rust, cpp, or python")

from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from GenADCS import (
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    NRLMSISE00,
    OrbitalState,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.dynamics import ZonalForceModel


def main():
    steps = 4_000_000
    dt = 0.25
    geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])
    satellite = Satellite(geometry=geometry)
    environment = Environment(
        planetary_body=Earth(), atmosphere=NRLMSISE00(), ephemeris=DE421()
    )
    dynamics = DynamicsConfig(
        forces=[ZonalForceModel(geometry, environment, degrees=(2,))], torques=[]
    )
    state = State(
        attitude=AttitudeState(
            orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.01, -0.015, 0.02)
        ),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 7_612.6, 0.0),
            julian_date=2_461_000.5,
        ),
    )
    solver = CoupledSolver(CoupledDOP853Propagator(dt=dt), tf=steps * dt, progress=True)
    start = perf_counter()
    result = simulate(satellite, environment, dynamics, state, solver, backend={"python": "Python", "cpp": "C", "rust": "Rust"}[backend])
    elapsed = perf_counter() - start
    print(f"Backend: {backend}; integrator: DOP853; elapsed: {elapsed:.2f} s")
    print(f"Recorded samples: {len(result.satellites['sat_000'].times_s):,}; final time: {steps * dt:,.0f} s")
    return result


if __name__ == "__main__":
    main()
