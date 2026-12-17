"""The integrator stages read a compact record, and it changes no result."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python import dynamics as models
from GenADCS.backends.python.dynamics import (
    LunisolarForceModel,
    ProjectedAreaDragForceModel,
    ProjectedAreaDragTorqueModel,
    ProjectedAreaSRPForceModel,
    ProjectedAreaSRPTorqueModel,
    SentmanDragForceModel,
    SentmanDragTorqueModel,
    StaticGravityGradientModel,
    StaticResidualDipoleModel,
)

DT = 0.5
LOOPS = {
    "rk4": "propagation.coupled_propagators.coupled_rk4_propagator",
    "split": "propagation.uncoupled",
    "dop853": "propagation.coupled_propagators.coupled_dop853_propagator",
    "fleet": "simulate_constellation",
}


# A mixed case can hide a missing dependency because any one consumer
# retains all the tables. Exercise each consumer with no other lookup active.
PANEL_FORCES = (
    ProjectedAreaDragForceModel,
    SentmanDragForceModel,
    ProjectedAreaSRPForceModel,
)
FORCES = (*PANEL_FORCES, LunisolarForceModel)
PANEL_TORQUES = (
    ProjectedAreaDragTorqueModel,
    SentmanDragTorqueModel,
    ProjectedAreaSRPTorqueModel,
)
TORQUES = (*PANEL_TORQUES, StaticResidualDipoleModel)


def test_public_dynamics_models_have_a_stage_classification() -> None:
    local = (
        models.BodyFixedForceModel,
        models.ConstantTorqueModel,
        models.ZonalForceModel,
        StaticGravityGradientModel,
    )
    public = {name for name in models.__all__ if name.endswith("Model")}
    assert public == {cls.__name__ for cls in (*local, *FORCES, *TORQUES)}


def _run(kind: str, tables: bool, consumer: type | None = None) -> list[np.ndarray]:
    """Two wheels near saturation, with or without table-driven disturbances."""
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    # At this epoch both the velocity and Sun direction project onto -Y.
    panels = [g.SatellitePanel((0.1, 0.0, 0.05), (np.pi / 2, 0.0, 0.0), (0.2, 0.3))]
    geometry = g.SatelliteGeometry(10.0, np.diag([0.13, 0.10, 0.05]), panels)
    environment = g.Environment(
        atmosphere=g.SMADAtmosphere(), ephemeris=g.DE421(), magnetic_field=g.IGRF14()
    )
    torques: list[object] = [StaticGravityGradientModel(geometry)]
    forces: list[object] = []
    rods: list[g.Magnetorquer] = []
    if consumer is g.Magnetorquer:
        rods = [g.Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.5)]
    elif consumer is StaticResidualDipoleModel:
        torques.append(StaticResidualDipoleModel(np.array([0.05, -0.03, 0.04])))
    elif consumer is LunisolarForceModel:
        forces.append(consumer(geometry, environment.ephemeris))
    elif consumer is not None and consumer in PANEL_FORCES:
        forces.append(consumer(geometry))
    elif consumer is not None and consumer in PANEL_TORQUES:
        torques.append(consumer(geometry))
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
    satellite = g.Satellite(geometry, g.ADCSSubsystem(reaction_wheels=wheels, magnetorquers=rods))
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
    if kind == "split":
        solver = g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(DT)),
            attitude=g.AttitudeSolver(g.RK4AttitudePropagator(DT)),
            tf=10 * DT,
            progress=False,
        )
    else:
        solver = g.CoupledSolver(propagator, tf=10 * DT, progress=False)
    fields = g.ResultsFormat(satellite_position=True, satellite_velocity=True)
    if kind == "fleet":
        result = g.simulate_constellation(
            [satellite, satellite],
            environment,
            [dynamics, g.DynamicsConfig()],
            [state, state],
            solver,
            backend="Python",
            resultsformat=fields,
        )
    else:
        result = g.simulate(
            satellite, environment, dynamics, state, solver, backend="Python", resultsformat=fields
        )
    return [
        array
        for member in result.satellites.values()
        for array in (
            member.satellite_attitude,
            member.satellite_rate,
            member.satellite_position,
            member.satellite_velocity,
        )
    ]


@pytest.mark.parametrize("tables", (False, True))
@pytest.mark.parametrize("kind", ("dop853", "fleet"))
def test_compact_stages_match_the_full_runtime(
    kind: str, tables: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    compact = _run(kind, tables)
    used: list[Any] = []

    def keep_everything(runtime: Any) -> Any:
        used.append(runtime)
        return runtime

    module = import_module(f"GenADCS.backends.python.{LOOPS[kind]}")
    monkeypatch.setattr(module, "_stage_runtime", keep_everything)
    full = _run(kind, tables)
    assert used
    for a, b in zip(compact, full, strict=True):
        assert np.isfinite(a).all()
        np.testing.assert_array_equal(a, b)


# The split solver uses a Kepler orbit and rejects external forces.
@pytest.mark.parametrize(
    "kind,consumer",
    [(kind, model) for kind in ("rk4", "split") for model in (None, *TORQUES, g.Magnetorquer)]
    + [("rk4", model) for model in FORCES],
)
def test_single_consumer_stages_match_full_runtime(
    kind: str, consumer: type | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = import_module(f"GenADCS.backends.python.{LOOPS[kind]}")
    select = module._stage_runtime
    used: list[str] = []

    def select_stages(runtime: Any) -> Any:
        stage = select(runtime)
        assert stage is not runtime
        if consumer is None:
            assert not hasattr(stage, "atmosphere_kind")
        elif consumer in (StaticResidualDipoleModel, g.Magnetorquer):
            assert stage.magnetic_g is runtime.magnetic_g
            assert not hasattr(stage, "atmosphere_kind")
            assert not hasattr(stage, "ephemeris_data")
        elif consumer in (
            ProjectedAreaSRPForceModel,
            ProjectedAreaSRPTorqueModel,
            LunisolarForceModel,
        ):
            assert stage.ephemeris_data is runtime.ephemeris_data
        else:
            assert stage.atmosphere_log_density is runtime.atmosphere_log_density
        if consumer is g.Magnetorquer:
            assert runtime.dipole_commands[0] == 0.0
            # Issue the command after stage selection, when it was still zero.
            runtime.dipole_commands[0] = 0.3
        used.append("compact")
        return stage

    def keep_everything(runtime: Any) -> Any:
        if consumer is g.Magnetorquer:
            runtime.dipole_commands[0] = 0.3
        used.append("full")
        return runtime

    baseline = _run(kind, False)
    monkeypatch.setattr(module, "_stage_runtime", select_stages)
    compact = _run(kind, False, consumer)
    monkeypatch.setattr(module, "_stage_runtime", keep_everything)
    full = _run(kind, False, consumer)
    assert used == ["compact", "full"]
    for a, b in zip(compact, full, strict=True):
        assert np.isfinite(a).all()
        np.testing.assert_array_equal(a, b)
    if consumer is not None:
        # Even the full and compact paths could agree on an inactive model.
        channel = 3 if consumer in FORCES else 1  # velocity or body rate
        assert not np.array_equal(full[channel], baseline[channel])
