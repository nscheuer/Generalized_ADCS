"""Learning GenADCS: the smallest complete simulation.

A 12 kg spacecraft tumbles for one orbit at 500 km with J2 gravity. The
model is built once with ``from GenADCS import ...``; the backend is the only
thing that changes between runs.

Run from the repository root:
    python GenADCS/examples/learning_genadcs/quickstart.py            # Python
    python GenADCS/examples/learning_genadcs/quickstart.py C          # C++
    python GenADCS/examples/learning_genadcs/quickstart.py Rust       # Rust
"""
import sys

import numpy as np

from GenADCS import (
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.dynamics import ZonalForceModel

backend = sys.argv[1] if len(sys.argv) > 1 else "Python"  # "Python", "C" or "Rust"

# 1. The spacecraft: mass and inertia, no ADCS hardware yet.
geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])
satellite = Satellite(geometry=geometry)

# 2. Where it flies, and which forces act on it.
environment = Environment(planetary_body=Earth())
dynamics = DynamicsConfig(
    forces=[ZonalForceModel(geometry, environment, degrees=(2,))],
    torques=[],
)

# 3. Where it starts: tumbling slowly on a circular 500 km orbit.
initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.01, -0.015, 0.02)),
    orbit=OrbitalState.from_cartesian(
        position=(6_878_137.0, 0.0, 0.0),
        velocity=(0.0, 7_612.6, 0.0),
        julian_date=2_461_000.5,
    ),
)

# 4. How to integrate: fixed-step RK4 for one orbit (about 95 minutes).
solver = CoupledSolver(CoupledRK4Propagator(dt=0.25), tf=5_677.0)

# 5. Run it.
result = simulate(satellite, environment, dynamics, initial, solver, backend=backend)

run = result.satellites["sat_000"]
print(f"{result.backend}: {len(run.times_s):,} samples")
print("final attitude quaternion:", np.round(run.satellite_attitude[-1], 6))
