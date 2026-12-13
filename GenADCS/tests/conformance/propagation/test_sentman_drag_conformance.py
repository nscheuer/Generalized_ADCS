"""Sentman drag through simulate() in every backend.

Each backend is checked against independent expectations: the cold-beam
limit must reproduce projected-area drag with C_d = 2, the recorded
aerodynamic torque must equal the Sentman model evaluated on the recorded
states, and the prepare step must reject conflicting drag models.
"""

import math

import numpy as np
import pytest

from GenADCS import (
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    RK4AttitudePropagator,
    Solver,
    DynamicsConfig,
    Environment,
    NRLMSISE00,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.dynamics import (
    ProjectedAreaDragForceModel,
    ProjectedAreaDragTorqueModel,
    SentmanDragForceModel,
    SentmanDragTorqueModel,
)
from GenADCS.backends.python.hardware.satellite_geometry import SatellitePanel

BACKENDS = ("Python", "C", "Rust")
EPOCH_JD = 2451545.0
FIELDS = ("satellite_attitude", "satellite_rate", "satellite_position", "satellite_velocity",
          "aerodynamic_force", "aerodynamic_torque")


def _geometry(cd: float = 2.2) -> SatelliteGeometry:
    h = math.pi / 2
    faces = [((0.05, 0, 0), (0, h, 0), (0.1, 0.2)), ((-0.05, 0, 0), (0, -h, 0), (0.1, 0.2)),
             ((0, 0.05, 0), (-h, 0, 0), (0.1, 0.2)), ((0, -0.05, 0), (h, 0, 0), (0.1, 0.2)),
             ((0, 0, 0.1), (0, 0, 0), (0.1, 0.1)), ((0, 0, -0.1), (math.pi, 0, 0), (0.1, 0.1)),
             ((0.0, 0.3, 0.1), (0.3, 0.2, 0.1), (0.3, 0.1))]
    return SatelliteGeometry(mass=4.0, inertia=np.diag([0.03, 0.035, 0.02]),
                             panels=[SatellitePanel(p, o, d, cd=cd) for p, o, d in faces],
                             center_of_mass=(0.01, -0.02, 0.005))


def _state() -> State:
    mu = Environment().planetary_body.gravitational_parameter
    r = 6_378_137.0 + 350e3
    v = math.sqrt(mu / r)
    return State(AttitudeState([0.96, 0.1, -0.2, 0.15], [0.01, -0.02, 0.03]),
                 OrbitalState.from_cartesian([r, 0, 0], [0, v * 0.9, v * 0.4358898943540673], EPOCH_JD))


def _solver(kind: str):
    if kind == "dop853":
        return CoupledSolver(propagator=CoupledDOP853Propagator(2.0, rtol=1e-10, atol=1e-12), tf=20.0)
    if kind == "split":
        return Solver(orbital=OrbitalSolver(KeplerianOrbitalPropagator(1.0)),
                      attitude=AttitudeSolver(RK4AttitudePropagator(1.0)), tf=20.0)
    return CoupledSolver(propagator=CoupledRK4Propagator(1.0), tf=20.0)


def _run(backend: str, dynamics: DynamicsConfig, geometry: SatelliteGeometry, kind: str = "rk4"):
    return simulate(Satellite(geometry), Environment(atmosphere=NRLMSISE00()), dynamics, _state(),
                    _solver(kind), backend=backend,
                    resultsformat=ResultsFormat(**{name: True for name in FIELDS})).satellites["sat_000"]


@pytest.mark.parametrize("kind", ("rk4", "dop853", "split"))
@pytest.mark.parametrize("backend", BACKENDS)
def test_cold_beam_simulation_matches_projected_area_with_cd_two(backend: str, kind: str) -> None:
    geometry = _geometry(cd=2.0)
    cold = (1e-12, 0.0, 1.0, 16.0)
    # The split solver propagates the orbit on its own, so it takes torques only.
    forces = (lambda model: []) if kind == "split" else (lambda model: [model])
    sentman = _run(backend, DynamicsConfig(forces=forces(SentmanDragForceModel(geometry, *cold)),
                                           torques=[SentmanDragTorqueModel(geometry, *cold)]), geometry, kind)
    projected = _run(backend, DynamicsConfig(forces=forces(ProjectedAreaDragForceModel(geometry)),
                                             torques=[ProjectedAreaDragTorqueModel(geometry)]), geometry, kind)
    for name in FIELDS:
        expected = getattr(projected, name)
        np.testing.assert_allclose(getattr(sentman, name), expected, rtol=1e-10,
                                   atol=1e-10 * np.abs(expected).max(), err_msg=name)


@pytest.mark.parametrize("backend", BACKENDS)
def test_recorded_torque_equals_the_model_on_recorded_states(backend: str) -> None:
    geometry = _geometry()
    torque_model = SentmanDragTorqueModel(geometry, 1200.0)
    result = _run(backend, DynamicsConfig(forces=[SentmanDragForceModel(geometry, 1200.0)],
                                          torques=[torque_model]), geometry)
    environment = Environment(atmosphere=NRLMSISE00())
    for k in (0, len(result.times_s) - 1):
        expected = torque_model.evaluate(result.satellite_position[k], result.satellite_velocity[k],
                                         result.satellite_attitude[k], EPOCH_JD + result.times_s[k] / 86400.0,
                                         environment)
        np.testing.assert_allclose(result.aerodynamic_torque[k], expected, rtol=1e-12)
    assert np.linalg.norm(result.aerodynamic_torque[0]) > 0.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_simulate_rejects_conflicting_drag_models(backend: str) -> None:
    geometry = _geometry()
    with pytest.raises(ValueError, match="at most one drag force model"):
        _run(backend, DynamicsConfig(forces=[ProjectedAreaDragForceModel(geometry),
                                             SentmanDragForceModel(geometry)]), geometry)
    with pytest.raises(ValueError, match="share gas-surface parameters"):
        _run(backend, DynamicsConfig(forces=[SentmanDragForceModel(geometry)],
                                     torques=[SentmanDragTorqueModel(geometry, 1000.0)]), geometry)
