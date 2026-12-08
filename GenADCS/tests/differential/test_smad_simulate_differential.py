"""simulate() with the tabulated SMAD atmosphere in all three backends."""

from __future__ import annotations

import math

import numpy as np

from GenADCS import (
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SMADAtmosphere,
    State,
    simulate,
)
from GenADCS.backends.python.dynamics import (
    ProjectedAreaDragForceModel,
    ProjectedAreaDragTorqueModel,
)
from GenADCS.backends.python.hardware.satellite_geometry import SatellitePanel

R_E_KM = 6378.1363
OMEGA_EARTH = 7.2921150e-5


def test_simulate_drag_with_smad_matches_hand_formula_in_every_backend() -> None:
    env = Environment(atmosphere=SMADAtmosphere())
    panel = SatellitePanel(
        orientation=(0.0, 0.0, 0.0),
        position=(0.2, 0.0, 0.0),
        dimensions=(1.0, 1.0),
        eta_s=0.0,
        eta_d=0.0,
        eta_a=1.0,
        cd=2.2,
    )
    geometry = SatelliteGeometry(mass=4.0, inertia=np.diag([0.1, 0.12, 0.14]), panels=[panel])
    dynamics = DynamicsConfig(
        forces=[ProjectedAreaDragForceModel(geometry)],
        torques=[ProjectedAreaDragTorqueModel(geometry)],
    )
    radius = (R_E_KM + 400.0) * 1000.0
    speed = math.sqrt(env.planetary_body.gravitational_parameter / radius)
    fmt = ResultsFormat(satellite_velocity=True, aerodynamic_force=True, aerodynamic_torque=True)
    results = {}
    for backend in ("Python", "C", "Rust"):
        state = State(
            AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            OrbitalState.from_cartesian([radius, 0.0, 0.0], [0.0, 0.0, speed], 2451545.0),
        )
        results[backend] = simulate(
            Satellite(geometry),
            env,
            dynamics,
            state,
            CoupledSolver(propagator=CoupledRK4Propagator(1.0), tf=2.0),
            backend=backend,
            resultsformat=fmt,
        ).satellites["sat_000"]

    # Flat plate, normal +Z, identity attitude: table density 3.29e-12 at 400 km.
    v_rel = np.array([0.0, -OMEGA_EARTH * radius, speed])
    norm = float(np.linalg.norm(v_rel))
    expected = -0.5 * 3.29e-12 * norm * 2.2 * (v_rel[2] / norm) * v_rel
    reference = results["Python"]
    for backend, result in results.items():
        force = np.asarray(result.aerodynamic_force)
        np.testing.assert_allclose(force[0], expected, rtol=1e-9, err_msg=backend)
        np.testing.assert_allclose(
            np.asarray(result.aerodynamic_torque)[0], np.cross([0.2, 0.0, 0.0], expected), rtol=1e-9
        )
        np.testing.assert_allclose(
            result.satellite_velocity, reference.satellite_velocity, rtol=1e-12, atol=1e-9
        )
