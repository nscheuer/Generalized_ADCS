"""The integrator stages read a compact record, and it changes no result."""

from importlib import import_module

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.dynamics import (
    LunisolarForceModel,
    ProjectedAreaDragForceModel,
    ProjectedAreaDragTorqueModel,
    ProjectedAreaSRPTorqueModel,
    StaticGravityGradientModel,
    StaticResidualDipoleModel,
)

DT = 0.5
LOOPS = {
    "dop853": "propagation.coupled_propagators.coupled_dop853_propagator",
    "fleet": "simulate_constellation",
}


def _run(kind: str, tables: bool) -> list[np.ndarray]:
    """Two wheels near saturation, with or without table-driven disturbances."""
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    panels = [g.SatellitePanel((0.1, 0.0, 0.05), (0.0, np.pi / 2, 0.0), (0.2, 0.3))]
    geometry = g.SatelliteGeometry(10.0, np.diag([0.13, 0.10, 0.05]), panels)
    environment = g.Environment(
        atmosphere=g.SMADAtmosphere(), ephemeris=g.DE421(), magnetic_field=g.IGRF14()
    )
    torques: list = [StaticGravityGradientModel(geometry)]
    forces: list = []
    if tables:
        torques += [
            ProjectedAreaDragTorqueModel(geometry),
            ProjectedAreaSRPTorqueModel(geometry),
            StaticResidualDipoleModel((0.05, -0.03, 0.04)),
        ]
        forces = [
            ProjectedAreaDragForceModel(geometry),
            LunisolarForceModel(geometry, environment.ephemeris),
        ]
    wheels = [
        g.ReactionWheel((0.0, 0.0, 0.0), axis, 1e-4, 0.01, 0.01)
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    ]
    satellite = g.Satellite(geometry, g.ADCSSubsystem(reaction_wheels=wheels))
    state = g.State(
        g.AttitudeState(identity, np.array([0.01, -0.02, 0.03])),
        g.OrbitalState.from_cartesian(
            [-6_878_137.0, 0.0, 0.0], [0.0, -5383.0, 5383.0], 2461000.5
        ),
        g.WheelMomentumState(wheel_momentum=np.array([0.01, -0.0099])),
    )
    dynamics = g.DynamicsConfig(forces=forces, torques=torques)
    propagator = (
        g.CoupledDOP853Propagator(DT) if kind == "dop853" else g.CoupledRK4Propagator(DT)
    )
    solver = g.CoupledSolver(propagator, tf=10 * DT, progress=False)
    if kind == "fleet":
        result = g.simulate_constellation(
            [satellite, satellite], environment, [dynamics, g.DynamicsConfig()],
            [state, state], solver, backend="Python",
        )
    else:
        result = g.simulate(
            satellite, environment, dynamics, state, solver, backend="Python"
        )
    return [
        array
        for member in result.satellites.values()
        for array in (
            member.satellite_attitude, member.satellite_rate, member.satellite_position,
        )
    ]


@pytest.mark.parametrize("tables", (False, True))
@pytest.mark.parametrize("kind", LOOPS)
def test_compact_stages_match_the_full_runtime(
    kind: str, tables: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    compact = _run(kind, tables)
    used = []

    def keep_everything(runtime):
        used.append(runtime)
        return runtime

    module = import_module(f"GenADCS.backends.python.{LOOPS[kind]}")
    monkeypatch.setattr(module, "_stage_runtime", keep_everything)
    full = _run(kind, tables)
    assert used
    for a, b in zip(compact, full, strict=True):
        np.testing.assert_array_equal(a, b)
